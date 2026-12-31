"""Drive both Flow schedules with synthetic codes and a real voice prompt."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from stepaudio2 import Token2wav

from .hift_npu import configure_fp32
from .speech import enable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    root = parser.parse_args().model_dir
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    configure_fp32()
    torch.manual_seed(42)
    checkpoint = root / "assets/token2wav_causal_vocoder"
    tokenizer = Token2wav(str(checkpoint), device="cpu")
    model = SimpleNamespace(tts=SimpleNamespace(audio_tokenizer=tokenizer))
    stats = enable(model, root)
    codes = list(range(125))
    for steps in (10, 5, 10):
        tokenizer.n_timesteps = steps
        if model.init_tts(checkpoint) is not tokenizer:
            raise AssertionError("Accelerated tokenizer replaced")
        tokenizer.set_stream_cache(root / "assets/ref_audio_zh.wav")
        parts = []
        for pos in range(0, len(codes), 25):
            last = pos + 25 == len(codes)
            parts.append(
                tokenizer.stream(
                    codes[pos : pos + 28], last_chunk=last, return_waveform=True
                )
            )
        wave = np.concatenate([part.reshape(-1) for part in parts])
        # 125 codes at 25 Hz plus Token2wav's 160 ms initial pad.
        if wave.size != 123840 or not np.isfinite(wave).all() or not np.any(wave):
            raise AssertionError("Invalid decoded waveform")
        print(steps, "steps", wave.size, "samples", stats)
    if stats["chunks"] != 15 or stats["tts_reuses"] != 3:
        raise AssertionError(stats)


if __name__ == "__main__":
    main()
