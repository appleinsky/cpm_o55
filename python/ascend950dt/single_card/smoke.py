"""Exercise both listeners with silence and a typed request, without a microphone."""

import argparse
import asyncio
import base64
import json
import urllib.request

import websockets

http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(port, path, body=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/{path}",
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with http.open(request, timeout=45) as resp:
        return json.load(resp)


async def run(voice, text):
    state = fetch(voice, "health")
    if (
        not state["loaded"]
        or state["active_sessions"]
        or state["pid"] != fetch(text, "health")["pid"]
    ):
        raise RuntimeError("Expected one idle model on both ports")
    uri = f"ws://127.0.0.1:{voice}/v1/realtime?model=MiniCPM-o-5.5&mode=audio&ref_audio_lang=zh"
    audio = 0
    async with websockets.connect(
        uri, proxy=None, open_timeout=15, close_timeout=5, max_size=8388608
    ) as ws:

        async def send(kind, **fields):
            await ws.send(json.dumps({"type": kind, **fields}))

        async def until(kind):
            nonlocal audio
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 45))
                if msg["type"] in ("session.closed", "error"):
                    raise RuntimeError(str(msg)[:300])
                if msg["type"] == "response.spoken.delta" and msg.get("audio"):
                    audio += len(base64.b64decode(msg["audio"]))
                if msg["type"] == kind:
                    return

        await send(
            "session.init",
            payload={
                "mode": "full_duplex",
                "input_mode": "audio",
                "fc_duplex": True,
                "generate_audio": True,
                "system": {
                    "segments": [
                        {
                            "kind": "text",
                            "text": "你是语音助手，请用中文简短回答用户的提问。",
                        }
                    ],
                    "tools": [],
                },
                "config": {
                    "decoding_policy": "constrained_decoding",
                    "non_spoken_scheduling": "quality",
                },
            },
        )
        await until("session.created")
        await send(
            "input.standalone_event",
            content="请说一句你好，欢迎来到北京。",
            event_id="test-speech",
        )
        task = asyncio.create_task(
            asyncio.to_thread(
                fetch,
                text,
                "v1/chat/completions",
                {
                    "model": state["model"],
                    "messages": [
                        {
                            "role": "user",
                            "content": "输出从1到50的整数，使用英文逗号分隔。",
                        }
                    ],
                    "max_tokens": 180,
                },
            )
        )
        overlap = False
        for _ in range(60):
            if (await asyncio.to_thread(fetch, voice, "health"))["active"] == {
                "voice": 1,
                "text": 1,
            }:
                overlap = True
                break
            if task.done():
                break
            await asyncio.sleep(0.02)
        for i in range(8):
            await send(
                "input.append",
                input={
                    "input_id": f"test-{i}",
                    "audio_base64": base64.b64encode(bytes(64000)).decode(),
                    "sample_rate": 16000,
                    "video_frames": [],
                },
            )
            await until("response.unit.committed")
            if audio and task.done():
                break
        answer = (await task)["choices"][0]["message"]["content"]
        print(
            "PID",
            state["pid"],
            "device",
            state["device"],
            "overlap",
            overlap,
            "audio bytes",
            audio,
            "text",
            answer[:22],
            "...",
            answer[-12:],
        )
        if (
            not overlap
            or not audio
            or not answer
            or not fetch(voice, "omok")["speech"]["npu_attached"]
        ):
            raise RuntimeError("Concurrent generation failed")
        await send("session.close")
    for _ in range(50):
        after = fetch(text, "health")
        if after["pid"] == state["pid"] and after["active_sessions"] == 0:
            print("PASS: both slots released")
            return
        await asyncio.sleep(0.1)
    raise RuntimeError("Slots not released")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice-port", type=int, default=18001)
    parser.add_argument("--text-port", type=int, default=18000)
    args = parser.parse_args()
    asyncio.run(run(args.voice_port, args.text_port))
