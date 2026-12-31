"""CPU tests for session reuse and attention history."""

import unittest
from types import SimpleNamespace as NS

import torch

from .session import reuse_tts, wrap_synthesis
from .speech import NpuFlow


class SpeechTests(unittest.TestCase):
    def test_reinit(self):
        tokenizer = NS(n_timesteps=10)
        model = NS(tts=NS(audio_tokenizer=tokenizer))
        stats = {}
        reuse_tts(model, "vocoder", stats)
        self.assertIs(model.init_tts("./vocoder"), tokenizer)
        self.assertIs(model.init_tts(), tokenizer)
        with self.assertRaises(ValueError):
            model.init_tts("other")
        with self.assertRaises(ValueError):
            model.init_tts(n_timesteps=5)
        self.assertEqual(stats["tts_reuses"], 2)

    def test_turn_budget(self):
        wrapped = wrap_synthesis(lambda host, **kwargs: kwargs["max_new_token"])
        for final, cap, expected in [(False, 26, 26), (True, 26, 76), (True, 12, 12)]:
            self.assertEqual(
                wrapped(NS(), end_of_turn=final, max_new_token=cap), expected
            )

    def test_prompt_and_partial_window(self):
        flow = NS(prompt_frames=4, flow=NS(up_rate=2, encoder=NS(encoders=[None])))
        state = {
            "estimator_attention_cache": torch.arange(134).reshape(1, 1, 1, 1, 134, 1),
            "conformer_attention_cache": torch.arange(134)
            .reshape(1, 1, 1, 134, 1)
            .repeat(2, 1, 1, 1, 1),
        }
        prev = {"estimator_window_ends": torch.tensor([50, 100])}
        NpuFlow.trim_attention_history(flow, prev, 30, state)
        self.assertEqual(state["estimator_window_ends"].tolist(), [30, 80, 100])
        self.assertEqual(
            state["estimator_attention_cache"].flatten().tolist(),
            list(range(80)) + list(range(110, 134)),
        )
        conf = state["conformer_attention_cache"]
        self.assertEqual(
            conf[0].flatten().tolist(), ([0, 1] + list(range(84, 134))) * 2
        )
        self.assertEqual(
            conf[1].flatten().tolist(), list(range(4)) + list(range(34, 134))
        )
