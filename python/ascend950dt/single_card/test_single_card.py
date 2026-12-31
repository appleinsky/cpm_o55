"""Small state and admission-control tests. No weights or devices needed."""

import asyncio
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from fastapi import FastAPI, HTTPException

from . import chat
from .runners import Stream, Talk


class StateTests(unittest.TestCase):
    def test_shared_weights_private_thinker_state(self):
        keys = (
            "conv_states",
            "rec_states",
            "K_cache",
            "V_cache",
            "cgdr_s_buf",
            "cos_table",
            "sin_table",
            "ws_hidden",
            "ws_final_bf16",
        )
        engine = NS(
            think_meta=[object()], llm=object(), **{k: torch.ones(2) for k in keys}
        )
        other = chat.text_engine(engine)
        self.assertIs(engine.think_meta, other.think_meta)
        self.assertIs(engine.llm, other.llm)
        # Cold-start warmup resets inference tensors from the normal loader thread.
        Stream(NS(engine=other, stats={})).reset()
        self.assertFalse(other.rec_states.any().item())
        with torch.inference_mode():
            for key in keys:
                getattr(other, key).zero_()
                self.assertTrue(getattr(engine, key).all().item(), key)

    def test_realtime_eviction_keeps_prefix_and_whole_units(self):
        engine = NS(
            MAX_SEQ=16,
            K_cache=torch.arange(16).reshape(1, 16, 1),
            V_cache=torch.arange(16).reshape(1, 16, 1) + 100,
        )
        backend = NS(engine=engine, stats={})
        r = Stream(backend, live=True)
        for r.p in (2, 5, 8, 11, 14):
            r.begin_unit()
        r.reserve(3)
        self.assertEqual((r.p, r.evicted), (8, 6))
        self.assertEqual(list(r.starts), [2, 5, 8])
        self.assertEqual(
            engine.K_cache.flatten()[:8].tolist(), [0, 1, 8, 9, 10, 11, 12, 13]
        )
        self.assertEqual(
            engine.V_cache.flatten()[:8].tolist(),
            [100, 101, 108, 109, 110, 111, 112, 113],
        )
        self.assertEqual(backend.stats["window_shifts"], 1)

    def test_text_never_wraps(self):
        r = Stream(NS(engine=NS(MAX_SEQ=16), stats={}))
        r.p = 14
        with self.assertRaises(ValueError):
            r.reserve(3)
        self.assertEqual(r.p, 14)

    def test_talker_restores_rotary_phase(self):
        engine = NS(
            MAX_SEQ=16,
            t_K_cache=torch.zeros(1, 16, 1),
            t_V_cache=torch.zeros(1, 16, 1),
            t_cos=torch.zeros(16, 64),
            t_sin=torch.zeros(16, 64),
            device="cpu",
        )
        r = Talk(NS(engine=engine, stats={"talker_shifts": 0}))
        self.assertEqual(r.reserve(14, 3), 10)
        self.assertTrue(engine._tts_phase_dirty)
        self.assertEqual(r.reserve(0, 3), 0)
        self.assertFalse(engine._tts_phase_dirty)
        torch.testing.assert_close(engine.t_cos[:, 0], torch.arange(16).float().cos())


class SlotTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_cancel_does_not_release_a_running_text_job(self):
        app = FastAPI()
        chat.attach(app, NS(loaded=True))
        handler = next(
            r.endpoint for r in app.routes if r.path == "/v1/chat/completions"
        )
        started = threading.Event()
        release = threading.Event()

        def blocked(*args):
            started.set()
            release.wait(5)
            return {}

        with patch.object(chat, "generate", side_effect=blocked):
            first = asyncio.create_task(handler({}))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                with self.assertRaises(HTTPException) as exc:
                    await handler({})
                self.assertEqual(exc.exception.status_code, 429)
            finally:
                release.set()
                await app.state.text_job
            self.assertEqual(await handler({}), {})
