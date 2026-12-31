"""Streaming bridge for 950DT Flow and causal HiFT."""

from __future__ import annotations

from bisect import bisect_left
from pathlib import Path
from time import perf_counter

import torch
from t2w_loader import load_flow_model

from .hift_npu import NpuHiFT
from .session import reuse_tts

FLOW_CACHE_TAIL_FRAMES = 100
DEV = "npu:0"
DT = torch.bfloat16


class NpuFlow(torch.nn.Module):
    def __init__(self, path, stats):
        super().__init__()
        self.flow = load_flow_model(path, DEV, DT)
        self.stats = stats
        self.standard = None
        self.pre_lookahead_len = self.flow.pre_lookahead_len
        self.up_rate = self.flow.up_rate
        for layer in self.flow.decoder.estimator.modules():
            if hasattr(layer, "enable_fused_qkv"):
                layer.enable_fused_qkv()

    def setup_cache(self, tokens, mel, speaker, n_timesteps=10):
        torch.npu.set_device(0)
        self.prompt_frames = mel.shape[1]
        if (
            self.standard
            and mel is self.standard[0]
            and n_timesteps == self.standard[1]
        ):
            return {k: v.clone() for k, v in self.standard[2].items()}
        return self.flow.setup_cache(
            tokens.to(DEV, torch.long),
            mel.to(DEV, DT),
            speaker.to(DEV, DT),
            n_timesteps=n_timesteps,
        )

    def inference_chunk(self, token, spk, cache, last_chunk, n_timesteps=10):
        torch.npu.set_device(0)
        t = perf_counter()
        mel, state = self.flow.inference_chunks(
            [token.to(DEV, torch.long)],
            spk.to(DEV, DT),
            [cache],
            [last_chunk],
            n_timesteps=n_timesteps,
        )[0]
        self.trim_attention_history(cache, mel.shape[2], state)
        result = mel.float()
        torch.npu.current_stream().synchronize()
        self.stats["flow_ms"] = round(1000 * (perf_counter() - t), 1)
        self.stats["chunks"] += 1
        return result, state

    def trim_attention_history(self, previous, frames, state):
        """Preserve the prompt and at most 100 recent frames at each rate."""
        limit = FLOW_CACHE_TAIL_FRAMES
        prompt = self.prompt_frames
        kv = state["estimator_attention_cache"]
        # DiT prepends entire chunks. Inside each chunk, rows run oldest first.
        ends = previous.get("estimator_window_ends")
        boundaries = [frames] + (
            [frames + int(v) for v in ends.tolist()] if ends is not None else []
        )
        if boundaries[-1] + prompt != kv.shape[4]:
            raise ValueError("Unexpected estimator cache length")
        if boundaries[-1] > limit:
            i = bisect_left(boundaries, limit)
            start = boundaries[i - 1] if i else 0
            stop = boundaries[i]
            keep = limit - start
            state["estimator_attention_cache"] = torch.cat(
                (
                    kv.narrow(4, 0, start),
                    kv.narrow(4, stop - keep, keep),
                    kv.narrow(4, boundaries[-1], prompt),
                ),
                dim=4,
            )
            boundaries = boundaries[:i] + [limit]
        state["estimator_window_ends"] = torch.tensor(boundaries, device="cpu")

        kv = state["conformer_attention_cache"]
        if kv.shape[3] <= prompt + limit:
            return
        # The lower conformer layers pack repeated token-rate histories.
        stride = self.flow.up_rate
        lower = len(self.flow.encoder.encoders)

        def tail(x, rate):
            return torch.cat(
                (
                    x.narrow(3, 0, prompt // rate),
                    x.narrow(3, x.shape[3] - limit // rate, limit // rate),
                ),
                dim=3,
            )

        state["conformer_attention_cache"] = torch.cat(
            (tail(kv[:lower], stride).repeat(1, 1, 1, stride, 1), tail(kv[lower:], 1)),
            dim=0,
        )


@torch.inference_mode()
def enable(model, base):
    """Call once after init_tts. A model instance owns exactly one active voice stream."""
    tok = model.tts.audio_tokenizer
    stats = {
        "flow": "950DT-bf16",
        "hift": "950DT-causal-fp32",
        "chunks": 0,
        "voice_hits": 0,
        "flow_ms": 0,
        "hift_ms": 0,
    }
    tok.flow = NpuFlow(Path(base, "assets/token2wav_causal_vocoder"), stats)
    tok.bounded_vocoder = NpuHiFT(tok.hift)
    tok.vocoder_device = torch.device(DEV)
    # NpuFlow applies the native windowing once, before returning each chunk.
    tok._trim_estimator_cache = tok._trim_conformer_cache = lambda *_: None
    reference = Path(base, "assets/ref_audio_zh.wav")
    raw = reference.read_bytes()
    prepare = tok._prepare_prompt
    standard = prepare(str(reference))
    ids, _, speaker, mel, _ = standard
    initial = tok.flow.setup_cache(
        torch.cat([ids, ids[:, :3]], 1), mel, speaker, tok.n_timesteps
    )
    tok.flow.standard = (mel, tok.n_timesteps, initial)
    # Warm the decoder and discard the synthetic stream before accepting requests.
    voc = tok.bounded_vocoder
    for last in (False, False, True):
        wav = voc.stream(mel[:, :50].transpose(1, 2), finalize=last)
        if not torch.isfinite(wav).all():
            raise ValueError("HiFT warmup failed")
    voc.reset()

    def lookup(path):
        if Path(path).read_bytes() == raw:
            stats["voice_hits"] += 1
            return standard
        return prepare(path)

    tok._prepare_prompt = lookup
    vocode = tok._stream_vocode

    def timed(*args, **kwargs):
        t = perf_counter()
        result = vocode(*args, **kwargs)
        stats["hift_ms"] = round(1000 * (perf_counter() - t), 1)
        return result

    tok._stream_vocode = timed
    reuse_tts(model, Path(base, "assets/token2wav_causal_vocoder"), stats)
    return stats
