from collections import deque
from functools import wraps

import torch
from torch.nn import functional as F


def compact(k, v, end, prefix, cut):
    """Keys already have absolute RoPE applied. Preserve that phase and order."""
    if not (0 <= prefix < cut <= end <= k.shape[-2] and k.shape == v.shape):
        raise ValueError("Invalid KV compaction range")
    keep = end - cut
    if keep:
        for cache in (k, v):
            # Source and destination can overlap. Use an independent buffer.
            tail = cache[..., cut:end, :].clone(memory_format=torch.contiguous_format)
            cache[..., prefix : prefix + keep, :].copy_(tail)
            del tail
    return prefix + keep


class Stream:
    def __init__(self, backend, live=False):
        self.e = backend.engine
        self.stat = backend.stats
        self.cache = self
        self.live = live
        self.clear_window()

    def clear_window(self):
        self.p = self.evicted = 0
        self.prefix = None
        self.starts = deque()
        if self.live:
            self.stat.update(
                context=0,
                context_limit=self.e.MAX_SEQ,
                processed_tokens=0,
                evicted_tokens=0,
                window_shifts=0,
                prefix_tokens=0,
                units=0,
                talker_shifts=0,
            )

    def begin_unit(self):
        if self.prefix is None:
            # The system segment has just been prefetched. Leave room for media.
            self.prefix = min(self.p, self.e.MAX_SEQ // 2)
            self.stat["prefix_tokens"] = self.prefix
        if not self.starts or self.starts[-1] != self.p:
            self.starts.append(self.p)
        self.stat["units"] += 1

    def reserve(self, n):
        cap = self.e.MAX_SEQ
        if self.p + n <= cap:
            return
        if not self.live:
            raise ValueError("Text request exceeds the physical context window")
        if self.prefix is None:
            self.prefix = cap // 2
            self.stat["prefix_tokens"] = self.prefix
        # Reclaim about a quarter of the window, aligned to whole 1 s units.
        goal = self.prefix + max(cap // 4, self.p + n - cap)
        cut = next((x for x in self.starts if x >= goal), min(goal, self.p))
        self.p = compact(self.e.K_cache, self.e.V_cache, self.p, self.prefix, cut)
        drop = cut - self.prefix
        self.starts = deque(x - drop for x in self.starts if x >= cut)
        self.evicted += drop
        self.stat["window_shifts"] += 1
        self.stat["evicted_tokens"] = self.evicted
        # No reset of recurrent states, the canvas position emitter, or TTS.

    @torch.inference_mode()
    def reset(self):
        self.e.conv_states.zero_()
        self.e.rec_states.zero_()
        self.clear_window()
        self.stat["context"] = 0

    def get_seq_length(self, *args):
        return self.p

    @torch.no_grad()
    def prefill(self, x, position_ids=None):
        e = self.e
        n = x.shape[1]
        if x.shape[0] != 1:
            raise ValueError("Expected a single stream")
        if n > e.MAX_SEQ // 4:
            step = e.MAX_SEQ // 4
            return torch.cat(
                [
                    self.prefill(
                        x[:, i : i + step],
                        None
                        if position_ids is None
                        else position_ids[..., i : i + step],
                    )
                    for i in range(0, n, step)
                ],
                1,
            )
        self.reserve(n)
        a = self.p
        if self.live and position_ids is None:
            position_ids = torch.arange(
                a + self.evicted, a + self.evicted + n, device=x.device
            )[None, :]
        if position_ids is not None:
            ids = position_ids[-3:] if position_ids.ndim == 3 else position_ids[None]
            cos, sin = e.llm.model.rotary_emb(x.float(), ids)
            e.cos_table[a : a + n].copy_(cos[0])
            e.sin_table[a : a + n].copy_(sin[0])
        if n <= 16:
            outs = [
                e.run_thinker_omok_step(x[:, i].contiguous(), a + i).clone()
                for i in range(n)
            ]
            out = torch.stack(outs, 1)
            self.stat["thinker_steps"] += n
        else:
            outs = [
                e.run_thinker_prefill(x[:, i : i + 256].contiguous(), a + i)
                for i in range(0, n, 256)
            ]
            out = torch.cat(outs, 1)
            self.stat["prefill_tokens"] += n
        self.p += n
        self.stat["context"] = self.p
        if self.live:
            self.stat["processed_tokens"] = self.evicted + self.p
        return out

    decode = prefill


class Talk:
    def __init__(self, backend):
        self.e = backend.engine
        self.stat = backend.stats
        self.evicted = 0

    def reserve(self, absolute, n):
        e = self.e
        if absolute == 0:
            self.evicted = 0
        start = absolute - self.evicted
        if start < 0 or n > e.MAX_SEQ // 2:
            raise ValueError("Invalid Talker block")
        if start + n > e.MAX_SEQ:
            prefix = min(256, e.MAX_SEQ // 8)
            cut = prefix + max(e.MAX_SEQ // 4, start + n - e.MAX_SEQ)
            start = compact(e.t_K_cache, e.t_V_cache, start, prefix, cut)
            self.evicted = absolute - start
            self.stat["talker_shifts"] += 1
        if self.evicted or getattr(e, "_tts_phase_dirty", False):
            # Only unusually long single utterances need positions beyond the
            # precomputed table. Restore base phases on the next turn as well.
            stop = start + n if self.evicted else e.MAX_SEQ
            first = absolute if self.evicted else 0
            inv = 1.0 / (
                10000.0
                ** (torch.arange(0, 64, 2, device=e.device, dtype=torch.float32) / 64.0)
            )
            freq = torch.outer(
                torch.arange(
                    first, first + stop - start, device=e.device, dtype=torch.float32
                ),
                inv,
            )
            angles = torch.cat([freq, freq], dim=-1)
            e.t_cos[start:stop].copy_(angles.cos())
            e.t_sin[start:stop].copy_(angles.sin())
            e._tts_phase_dirty = bool(self.evicted)
        return start

    @torch.no_grad()
    def generate_chunk(
        self,
        tts,
        *,
        inputs_embeds,
        temperature,
        repetition_penalty,
        eos_token,
        force_no_stop,
        max_new_token,
        min_new_tokens,
        past_key_values,
        logits_processors,
        text_start_pos,
    ):
        from minicpmo_local.utils import gen_logits

        e = self.e
        _, processors = gen_logits(
            num_code=tts.config.num_audio_tokens, repetition_penalty=repetition_penalty
        )
        eos = tts.config.num_audio_tokens - 1
        absolute = int(text_start_pos or 0)
        n = inputs_embeds.shape[1]
        if inputs_embeds.shape[0] != 1:
            raise ValueError("Expected one speech stream")
        start = self.reserve(absolute, n + max_new_token)
        if n > 1:
            e.run_talker_prefill(inputs_embeds[:, :-1].contiguous(), start)
        x = inputs_embeds[:, -1].contiguous()
        temp = temperature.flatten()[0].to(x.device)
        tokens = torch.zeros((1, max_new_token, 1), dtype=torch.long, device=x.device)
        for i in range(max_new_token):
            e.run_talker_omok_25(x, start_pos=start + n - 1 + i, num_steps=1)
            self.stat["talker_steps"] += 1
            logits = e.t_logits[:1, : eos + 1].clone() / temp
            if i:
                for processor in processors:
                    logits = processor(tokens[:, :i, 0], logits)
            if force_no_stop or i < min_new_tokens:
                logits[:, eos] = -torch.inf
            tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            tokens[:, i, :] = tok
            if tok.item() == eos:
                break
            x = tts.emb_code[0](tok[:, 0])
        # FC requests 26 positions for 25 audio codes plus one lookahead.
        return tokens[:, :i, :], absolute + n + i


def mark_units(session, runner):
    original = session.duplex.streaming_prefill

    @wraps(original)
    def prefill(*args, **kwargs):
        runner.begin_unit()
        return original(*args, **kwargs)

    session.duplex.streaming_prefill = prefill
    return session
