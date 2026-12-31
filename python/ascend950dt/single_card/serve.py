"""Run realtime and text inference on one visible 950DT, in a single process."""

import argparse
import os
import socket
from contextlib import ExitStack
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
import uvicorn
from minicpmo.serve.backend import HfModelBackend
from minicpmo.serve.config import ServeConfig
from minicpmo.serve.server import create_app
from transformers import AutoProcessor

from ..bench_950dt_dp2_and_1card import OmniEngine950DT
from ..streaming_speech import speech
from ..streaming_speech.hift_npu import configure_fp32
from ..streaming_speech.session import wrap_synthesis
from . import bridge, chat, loader, runners

HOST = "127.0.0.1"


class StreamingEngine(OmniEngine950DT):
    """Use the benchmark's weight packing and kernel ABI without benchmark inputs."""

    @torch.no_grad()
    def __init__(self, model, kernel_dir):
        self.model = model
        self.llm = model.llm
        self.tts = model.tts
        self.device = torch.device("npu:0")
        self.B_MAX = 1
        self.MAX_SEQ = 32768
        self._init_omok(self.device, 64, kernel_dir)


class SingleCardBackend(HfModelBackend):
    def __init__(self, config, kernel_dir):
        super().__init__(config)
        self.kernel_dir = kernel_dir
        self.stats = {
            "thinker_steps": 0,
            "prefill_tokens": 0,
            "talker_steps": 0,
            "context": 0,
        }

    def _do_load(self):
        torch.npu.set_device(0)
        base = self.config.model_path
        processor = AutoProcessor.from_pretrained(
            base, trust_remote_code=True, local_files_only=True
        )
        model = loader.build(base)
        from minicpmo_local import cap_fc_duplex as fc
        from minicpmo_local import fc_protocol

        self.engine = StreamingEngine(model, self.kernel_dir)
        model.prepare_processor(processor=processor)
        model.init_tts(model_dir=str(Path(base) / "assets/token2wav_causal_vocoder"))
        self.voice_stats = speech.enable(model, base)
        self.voice_tokenizer = model.tts.audio_tokenizer
        self._model = model
        self._processor = processor
        self._fc_protocol = fc_protocol
        chat.prepare(self)
        chat.generate(
            self, {"messages": [{"role": "user", "content": "1+1?"}], "max_tokens": 4}
        )
        self.text_runner.reset()
        for key in self.text_runner.stat:
            self.text_runner.stat[key] = 0
        fc.synthesize_tts_unit = wrap_synthesis(fc.synthesize_tts_unit)
        torch.npu.synchronize()

    async def create_session(self, init):
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        model = self._model
        model.tts.audio_tokenizer = self.voice_tokenizer
        runner = runners.Stream(self, live=True)
        model.llm._llm_runner = runner
        model.tts._tts_runner = runners.Talk(self)
        session = await super().create_session(init)
        return runners.mark_units(session, runner)


def service(model_dir, kernel_dir, ports, device):
    cfg = ServeConfig(
        model_path=str(model_dir),
        model_name="MiniCPM-o-5.5",
        device="npu:0",
        host=HOST,
        port=ports[1],
        init_timeout_seconds=180,
        max_active_sessions=1,
        max_session_seconds=float("inf"),
    )
    backend = SingleCardBackend(cfg, kernel_dir)
    api = create_app(cfg, backend)
    chat.attach(api, backend)

    def activity():
        job = api.state.text_job
        return {
            "voice": api.state.active_count,
            "text": int(job is not None and not job.done()),
        }

    api.router.routes[:] = [
        r for r in api.router.routes if getattr(r, "path", None) != "/health"
    ]

    @api.get("/health")
    async def health():
        active = activity()
        err = backend.load_error or api.state.preload_error
        return {
            "status": "degraded" if err else ("ok" if backend.loaded else "loading"),
            "model": cfg.model_name,
            "loaded": backend.loaded,
            "active_sessions": sum(active.values()),
            "max_active_sessions": 2,
            "active": active,
            "limits": {"voice": 1, "text": 1},
            "device": device,
            "pid": os.getpid(),
            "ports": ports,
        }

    @api.get("/omok")
    async def counters():
        attached = (
            backend.loaded
            and backend._model.tts.audio_tokenizer is backend.voice_tokenizer
        )
        return {
            **backend.stats,
            "loaded": backend.loaded,
            "engine": "OmniEngine950DT",
            "pid": os.getpid(),
            "realtime_idle_seconds": bridge.IDLE_SECONDS,
            "context_limit": backend.engine.MAX_SEQ if backend.loaded else None,
            "device": device,
            "active": activity(),
            "speech": {**getattr(backend, "voice_stats", {}), "npu_attached": attached},
            "text": backend.text_runner.stat if backend.loaded else {},
        }

    return bridge.prepare(api, model_dir, backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Trusted local MiniCPM-o-5_5 snapshot including Python files",
    )
    parser.add_argument("--kernel-dir", type=Path, default=Path("build"))
    parser.add_argument("--text-port", type=int, default=18000)
    parser.add_argument("--voice-port", type=int, default=18001)
    args = parser.parse_args()
    ports = (args.text_port, args.voice_port)
    if len(set(ports)) != 2 or not all(1 <= p <= 65535 for p in ports):
        parser.error("Choose two distinct ports in 1..65535")
    device = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "")
    if not device.isdecimal() or torch.npu.device_count() != 1:
        parser.error(
            "Set ASCEND_RT_VISIBLE_DEVICES to one physical NPU index before launching"
        )
    for path in [
        args.model_dir / "model.safetensors.index.json",
        args.model_dir / "chat_template.jinja",
        args.model_dir / "assets/ref_audio_zh.wav",
        args.kernel_dir / "libomok_thinker_40l_hif8_950dt.so",
        args.kernel_dir / "libomok_talker_20l_950dt.so",
    ]:
        if not path.is_file():
            parser.error(f"Missing {path}")
    torch.npu.set_device(0)
    configure_fp32()
    with ExitStack() as stack:
        sockets = []
        for port in ports:
            sock = stack.enter_context(
                socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            )
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((HOST, port))
            sockets.append(sock)
        app = service(
            args.model_dir.resolve(), args.kernel_dir.resolve(), ports, int(device)
        )
        uvicorn.Server(
            uvicorn.Config(app, host=HOST, port=ports[1], access_log=False)
        ).run(sockets=sockets)


if __name__ == "__main__":
    main()
