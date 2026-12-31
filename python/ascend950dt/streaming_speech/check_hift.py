import argparse
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from stepaudio2.token2wav import BoundedVocoder, load_causal_vocoder

from .hift_npu import NpuHiFT, configure_fp32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vocoder_dir", type=Path)
    args = parser.parse_args()
    torch.npu.set_device(0)
    configure_fp32()
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    torch.manual_seed(42)
    with torch.inference_mode():
        model = load_causal_vocoder(args.vocoder_dir, "cpu")[0]
        ref = BoundedVocoder(model, block_frames=128)
        mels = [torch.randn(1, 80, n) * 1.6 - 5 for n in [50, 50, 50, 50, 50, 22]]
        cpu = [ref.stream(x, finalize=i == len(mels) - 1) for i, x in enumerate(mels)]
        v = NpuHiFT(model)
        x = torch.randn(1, 24000)
        re, im = v.dft.stft(x.npu())
        spec = torch.stft(x, 16, 4, 16, model.stft_window.cpu(), return_complex=True)
        torch.testing.assert_close(re.cpu(), spec.real, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(im.cpu(), spec.imag, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            v.dft.istft(spec.abs().npu(), spec.angle().npu()).cpu(),
            x,
            atol=1e-4,
            rtol=1e-4,
        )
        print(
            "stft error",
            float((re.cpu() - spec.real).abs().max()),
            float((im.cpu() - spec.imag).abs().max()),
        )
        print(
            "istft error",
            float(
                (v.dft.istft(spec.abs().npu(), spec.angle().npu()).cpu() - x)
                .abs()
                .max()
            ),
        )
        for loop in range(2):
            v.reset()
            for i, x in enumerate(mels):
                t = time.monotonic()
                y = v.stream(x, finalize=i == len(mels) - 1)
                ms = round((time.monotonic() - t) * 1000, 2)
                if y.shape != cpu[i].shape or not torch.isfinite(y).all():
                    raise AssertionError("Invalid PCM output")
                if y.numel() and torch.cosine_similarity(y, cpu[i]).item() < 0.999:
                    raise AssertionError(f"Low cosine similarity for chunk {i}")
                print(
                    "HiFT",
                    i,
                    ms,
                    "ms",
                    y.shape,
                    "corr",
                    round(float(torch.cosine_similarity(y, cpu[i])), 5),
                    "peak",
                    float(y.abs().max()),
                )


if __name__ == "__main__":
    main()
