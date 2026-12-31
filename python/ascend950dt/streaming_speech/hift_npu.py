"""Causal HiFT for a single 950DT stream. Only PCM and scalar bookkeeping leave the device."""

import math

import torch
import torch.nn.functional as F
from stepaudio2.causal_vocoder.bounded_vocoder import BoundedVocoder
from stepaudio2.causal_vocoder.convolution import CausalConv1d
from torch.nn.utils import parametrize

DEV = "npu:0"


def configure_fp32():
    """Opt in at process startup. HF32 rounding can accumulate in the oscillator."""
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False


class Fourier16:
    """Real-valued 16 point analysis and overlap-add synthesis with hop 4."""

    def __init__(self, model):
        if model.istft_params["n_fft"] != 16 or model.istft_params["hop_len"] != 4:
            raise ValueError("Expected 16-point STFT with hop length 4")
        w = model.stft_window.cpu().double()
        phase = (
            torch.arange(9)[:, None].double()
            * torch.arange(16)[None, :]
            * (2 * math.pi / 16)
        )
        self.analysis = (torch.cat((phase.cos(), -phase.sin())) * w).float().to(DEV)
        scale = torch.tensor([1] + [2] * 7 + [1]).double() / 16
        self.synthesis = (
            (self.analysis.cpu() * scale.repeat(2)[:, None]).float().to(DEV)
        )
        self.env = w.square().float().reshape(4, 4).to(DEV)

    def stft(self, x):
        padded = torch.cat([x[:, 1:9].flip(1), x, x[:, -9:-1].flip(1)], dim=1)
        frames = padded.unfold(1, 16, 4).contiguous()
        return (frames @ self.analysis.T).transpose(1, 2).chunk(2, dim=1)

    def istft(self, mag, phase):
        mag = mag.clamp_max(100)
        spec = torch.cat((mag * phase.cos(), mag * phase.sin()), dim=1)
        frames = (spec.transpose(1, 2) @ self.synthesis).reshape(1, -1, 4, 4)
        # After centering, the first and last four samples lack one window.
        result = (
            F.pad(frames[:, 2:, 0], (0, 0, 0, 1))
            + frames[:, 1:, 1]
            + frames[:, :-1, 2]
            + F.pad(frames[:, :-2, 3], (0, 0, 1, 0))
        )
        norm = self.env.sum(0)
        return torch.cat(
            (
                result[:, :1] / (norm - self.env[3]),
                result[:, 1:-1] / norm,
                result[:, -1:] / (norm - self.env[0]),
            ),
            1,
        ).flatten(1)


def causal_conv(layer, x, cache=None):
    p = layer.causal_padding
    left = layer.causal_type == "left"
    if cache is not None and cache.shape[-1]:
        x = torch.cat([cache, x] if left else [x, cache], 2)
    elif p:
        x = F.pad(x, (p, 0) if left else (0, p))
    return F.conv1d(
        x, layer.weight, layer.bias, layer.stride, 0, layer.dilation, layer.groups
    )


class NpuHiFT(BoundedVocoder):
    def __init__(self, model):
        super().__init__(model, block_frames=128)
        self.dft = Fourier16(model)
        model._stft = self.dft.stft
        model._istft = self.dft.istft
        for m in list(model.modules()):
            if parametrize.is_parametrized(m, "weight"):
                parametrize.remove_parametrizations(
                    m, "weight", leave_parametrized=True
                )
            elif hasattr(m, "weight_g"):
                torch.nn.utils.remove_weight_norm(m)
            if isinstance(m, CausalConv1d):
                m.forward = causal_conv.__get__(m)
        model.float().to(DEV)
        osc = model.m_source.l_sin_gen
        osc.sine_waves = osc.sine_waves.to(DEV)
        self.harmonics = torch.arange(
            1, model.nb_harmonics + 2, dtype=torch.float32, device=DEV
        )
        self.reset()

    def reset(self):
        self.cache = {
            "mel": torch.empty(1, 80, 0, device=DEV),
            "source": torch.empty(1, 1, 0, device=DEV),
            "phase": torch.zeros(1, 1, self.model.nb_harmonics + 1, device=DEV),
        }
        self.cache.update(
            {
                key: torch.zeros(1, dtype=torch.long)
                for key in (
                    "mel_offset",
                    "source_offset",
                    "source_end",
                    "speech_offset",
                    "finalized",
                )
            }
        )

    def _source(self, f0, offset):
        osc = self.model.m_source.l_sin_gen
        inc = (f0[:, :, None] * self.harmonics / self.model.sampling_rate) * self.hop
        # Keep the running sum small before taking the fractional part.
        phase = (inc - inc.round()).cumsum(1) + self.cache["phase"]
        phase = phase - phase.floor()
        self.cache["phase"] = phase[:, -1:].clone()
        sine = (phase * (2 * math.pi)).sin()
        voiced = (f0[:, :, None] > osc.voiced_threshold).float()
        amp = voiced * osc.noise_std + (1 - voiced) * (osc.sine_amp / 3)
        table = osc.sine_waves
        first = offset * self.hop % table.shape[1]
        count = f0.shape[1] * self.hop
        noise = table[:, first : first + count]
        if noise.shape[1] < count:
            noise = torch.cat([noise, table[:, : count - noise.shape[1]]], 1)
        x = osc.sine_amp * sine * voiced
        exc = x[:, :, None, :] + amp[:, :, None, :] * noise.reshape(
            1, -1, self.hop, noise.shape[-1]
        )
        return self.model.m_source.l_linear(exc.flatten(1, 2)).tanh().transpose(1, 2)

    def _process(self, final):
        c = self.cache
        mo, so, end, emitted = [
            int(c[k].item())
            for k in ("mel_offset", "source_offset", "source_end", "speech_offset")
        ]
        emitted //= self.hop
        received = mo + c["mel"].shape[2]
        if received - (0 if final else self.f0_right) > end:
            start = max(0, end - self.f0_left)
            f0 = self.model.f0_predictor(c["mel"][:, :, start - mo :], finalize=final)[
                :, end - start :
            ]
            src = self._source(f0, end)
            c["source"] = torch.cat([c["source"], src], 2)
            end += f0.shape[1]
            c["source_end"].fill_(end)
        available = end - (0 if final else self.decoder_right)
        out = c["mel"].new_empty(1, 0)
        if available > emitted:
            start = max(0, emitted - self.history)
            speech = self.model.decode(
                c["mel"][:, :, start - mo : end - mo],
                c["source"][:, :, (start - so) * self.hop :],
                finalize=final,
            )
            out = speech[:, (emitted - start) * self.hop :]
            if out.shape[1] != (available - emitted) * self.hop:
                raise RuntimeError("HiFT sample count mismatch")
            emitted = available
            c["speech_offset"].fill_(emitted * self.hop)
        km = max(0, min(emitted - self.history, end - self.f0_left))
        ks = max(0, emitted - self.history)
        c["mel"] = c["mel"][:, :, km - mo :].clone()
        c["source"] = c["source"][:, :, (ks - so) * self.hop :].clone()
        c["mel_offset"].fill_(km)
        c["source_offset"].fill_(ks)
        return out

    @torch.inference_mode()
    def stream(self, mel, finalize=False):
        if self.cache["finalized"].item():
            if mel.shape[2] or not finalize:
                raise ValueError("HiFT stream already finalized")
            return torch.empty(1, 0)
        pieces = mel.to(device=DEV, dtype=torch.float32).split(self.block_frames, 2)
        audio = []
        for i, part in enumerate(pieces):
            self.cache["mel"] = torch.cat([self.cache["mel"], part], 2)
            audio.append(self._process(finalize and i == len(pieces) - 1))
        if finalize:
            self.cache["finalized"].fill_(1)
        return torch.cat(audio, 1).cpu()
