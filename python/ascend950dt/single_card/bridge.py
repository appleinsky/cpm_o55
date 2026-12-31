"""FC integration and loopback-only browser access."""

import asyncio
import base64
import json
import re
from pathlib import Path

from minicpmo.serve import protocol, server
from starlette.middleware.cors import CORSMiddleware

origin_pattern = r"https?://(127\.0\.0\.1|localhost)(:[0-9]+)?"
IDLE_SECONDS = 300


def prepare(app, base, backend):
    raw = Path(base, "assets/ref_audio_zh.wav").read_bytes()
    default_prompt = base64.b64encode(raw).decode("ascii")

    def parse(message, **kw):
        # Desktop sends the duplex policy in mode and the media type in input_mode.
        # The realtime parser expects the media type in mode.
        body = message.get("payload")
        if (
            isinstance(body, dict)
            and body.get("mode") == "full_duplex"
            and body.get("input_mode") in ("audio", "omni")
        ):
            message = dict(message, payload=dict(body, mode=body["input_mode"]))
        try:
            return protocol.parse_session_init(message, **kw)
        except protocol.ProtocolError as e:
            if (
                str(e.message)
                != "tts_prompt_audio is required when generate_audio is true"
            ):
                raise
            payload = dict(message.get("payload") or {})
            payload["tts_prompt_audio"] = default_prompt
            return protocol.parse_session_init(dict(message, payload=payload), **kw)

    server.parse_session_init = parse
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=origin_pattern,
        allow_methods=["GET"],
        allow_headers=["Content-Type"],
    )

    async def local(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            origin = dict(scope["headers"]).get(b"origin", b"").decode("latin1")
            if scope["path"] == "/backend" or (
                origin and not re.fullmatch(origin_pattern, origin)
            ):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await send(
                        {"type": "http.response.start", "status": 403, "headers": []}
                    )
                    await send({"type": "http.response.body", "body": b"Forbidden"})
                return
        if scope["type"] != "websocket" or scope["path"] != "/v1/realtime":
            return await app(scope, receive, send)

        async def receive_live():
            try:
                return await asyncio.wait_for(receive(), IDLE_SECONDS)
            except TimeoutError:
                await send({"type": "websocket.close", "code": 1000, "reason": "idle"})
                return {"type": "websocket.disconnect", "code": 1000}

        async def send_live(msg):
            # Desktop's fallback estimate grows forever even as we evict.
            raw = msg.get("text", "")
            if "response.unit.committed" in raw or "session.created" in raw:
                event = json.loads(raw)
                if event.get("type") in ("response.unit.committed", "session.created"):
                    stats = backend.stats
                    metrics = dict(event.get("metrics") or {})
                    metrics.update(
                        kv_cache_length=stats["context"],
                        processed_tokens=stats["processed_tokens"],
                        window_shifts=stats["window_shifts"],
                    )
                    event["metrics"] = metrics
                    msg = dict(
                        msg,
                        text=json.dumps(
                            event, ensure_ascii=False, separators=(",", ":")
                        ),
                    )
            return await send(msg)

        return await app(scope, receive_live, send_live)

    return local
