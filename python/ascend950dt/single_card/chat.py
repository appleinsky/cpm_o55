"""Local CPM-o Desktop background task model. Text + OpenAI function calls."""

import asyncio
import copy
import json
import re
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from .runners import Stream


@torch.inference_mode()
def text_engine(engine):
    """Share immutable OMOK weights. Text never uses the live decoder's state."""
    text = copy.copy(engine)
    for name, value in vars(engine).items():
        if name.startswith("ws_") or name in (
            "conv_states",
            "rec_states",
            "K_cache",
            "V_cache",
            "cgdr_s_buf",
            "cos_table",
            "sin_table",
        ):
            setattr(text, name, value.clone())
    return text


@torch.inference_mode()
def prepare(b):
    text = text_engine(b.engine)
    stats = {"thinker_steps": 0, "prefill_tokens": 0, "context": 0, "requests": 0}
    b.text_runner = Stream(SimpleNamespace(engine=text, stats=stats))
    b.text_tokenizer = copy.deepcopy(b._processor.tokenizer)
    b.template = Path(b.config.model_path, "chat_template.jinja").read_text(
        encoding="utf-8"
    )
    torch.npu.synchronize()


def fmt(msg):
    m = copy.deepcopy(msg)
    if m["role"] == "developer":
        m["role"] = "system"
    if isinstance(m.get("content"), list):
        if any(part.get("type") != "text" for part in m["content"]):
            raise ValueError("Use the omni endpoint for media")
        m["content"] = "\n".join(part["text"] for part in m["content"])
    for call in m.get("tool_calls") or []:
        f = call["function"]
        if isinstance(f.get("arguments"), str):
            f["arguments"] = json.loads(f["arguments"] or "{}")
    return m


def decode_answer(s, tools):
    s = s.split("</think>")[-1].strip()
    choices = {t["function"]["name"]: t["function"] for t in tools}
    calls = []
    for name, body in re.findall(r"<function=([^>]+)>(.*?)</function>", s, re.DOTALL):
        if name not in choices:
            continue
        params = choices[name].get("parameters", {}).get("properties", {})
        args = {}
        for k, v in re.findall(
            r"<parameter=([^>]+)>(.*?)</parameter>", body, re.DOTALL
        ):
            v = v.strip()
            if params.get(k, {}).get("type") != "string":
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            args[k] = v
        calls.append(
            {
                "id": "call_" + uuid.uuid4().hex[:16],
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
    if calls:
        return {
            "role": "assistant",
            "content": s.partition("<tool_call>")[0].strip() or None,
            "tool_calls": calls,
        }
    return {"role": "assistant", "content": s}


@torch.inference_mode()
def generate(b, req):
    torch.npu.set_device(0)
    llm = b._model.llm
    tok = b.text_tokenizer
    runner = b.text_runner
    runner.reset()
    runner.stat["requests"] += 1
    msgs = [fmt(m) for m in req["messages"]]
    tools = req.get("tools") or []
    if req.get("tool_choice") == "none":
        tools = []
    text = tok.apply_chat_template(
        msgs,
        chat_template=b.template,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(text, add_special_tokens=False)
    if not 0 < len(ids) < runner.e.MAX_SEQ:
        raise ValueError(f"Expected 1-{runner.e.MAX_SEQ - 1} prompt tokens")
    cap = min(
        int(req.get("max_completion_tokens") or req.get("max_tokens") or 2048),
        runner.e.MAX_SEQ - len(ids),
        4096,
    )
    if cap <= 0:
        raise ValueError("Invalid length")
    pos = torch.arange(len(ids) + cap, device=llm.device).reshape(1, 1, -1)
    x = llm.model.embed_tokens(torch.tensor([ids], device=llm.device))
    hidden = runner.prefill(x, pos[:, :, : len(ids)])
    stop = {
        tok.eos_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    }
    generated = []
    for step in range(cap):
        idx = llm.lm_head(hidden[:, -1]).argmax(-1)
        token = int(idx.item())
        if token in stop:
            break
        generated.append(token)
        p = runner.p
        hidden = runner.decode(
            llm.model.embed_tokens(idx[:, None]), pos[:, :, p : p + 1]
        )
    s = tok.decode(generated, skip_special_tokens=False)
    answer = decode_answer(s, tools)
    n = len(generated)
    reason = (
        "tool_calls" if answer.get("tool_calls") else ("length" if n == cap else "stop")
    )
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": b.config.model_name,
        "choices": [{"index": 0, "message": answer, "finish_reason": reason}],
        "usage": {
            "prompt_tokens": len(ids),
            "completion_tokens": n,
            "total_tokens": len(ids) + n,
        },
    }


def attach(api, b):
    api.state.text_job = None

    @api.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [
                {"id": b.config.model_name, "object": "model", "owned_by": "local"}
            ],
        }

    @api.post("/v1/chat/completions")
    async def chat(req: dict):
        if not b.loaded:
            raise HTTPException(503, "Not ready")
        job = api.state.text_job
        if job is not None and not job.done():
            raise HTTPException(429, "Another text task is active")
        # Keep the slot reserved until the worker finishes even if HTTP disconnects.
        api.state.text_job = asyncio.create_task(asyncio.to_thread(generate, b, req))
        try:
            result = await asyncio.shield(api.state.text_job)
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(400, "Invalid chat completion request") from exc
        if not req.get("stream"):
            return result

        def events():
            choice = result["choices"][0]
            delta = choice["message"]
            for i, call in enumerate(delta.get("tool_calls", [])):
                call["index"] = i
            for d, reason in ((delta, None), ({}, choice["finish_reason"])):
                chunk = dict(
                    result,
                    object="chat.completion.chunk",
                    choices=[{"index": 0, "delta": d, "finish_reason": reason}],
                )
                yield "data: " + json.dumps(chunk) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")
