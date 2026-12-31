"""Run with the Python standard library, including on a host without an NPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .bench_32k import CASES, WINDOW, measure, summarize


class TestTimings(unittest.TestCase):
    def test_p95_and_deadline(self):
        samples = [1001, 1000] + [900] * 18
        stats = summarize(samples)
        self.assertEqual(stats["p95_ms"], 1000)
        self.assertEqual(stats["median_ms"], 900)
        self.assertEqual(stats["max_ms"], 1001)
        self.assertEqual(stats["at_or_over_1s"], 2)
        self.assertAlmostEqual(stats["rtf"], 0.91005)

    def test_invalid_timings(self):
        for samples in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                summarize(samples)


class TestCycle(unittest.TestCase):
    def setUp(self):
        self.torch = Mock()
        self.torch.isfinite.return_value.all.return_value.item.return_value = True
        self.torch.npu.max_memory_allocated.return_value = 2**30
        self.engine = Mock()
        self.wav = Mock(shape=(2, 24000))
        self.wav.numel.return_value = 48000
        self.engine.run_full_cycle.return_value = self.wav, object()
        self.inputs = [None, None, SimpleNamespace(shape=(2, 80, 100))]

    def run_case(self, case):
        with patch(
            "time.perf_counter_ns",
            side_effect=[0, 2_000_000_000, 3_000_000_000, 3_500_000_000],
        ):
            return measure(
                self.torch, self.engine, self.inputs, case, warmup=1, repeats=1
            )

    def test_context_offsets_and_warmup(self):
        for case, (thinker, talker) in CASES.items():
            with self.subTest(case=case):
                self.engine.reset_mock()
                row = self.run_case(case)
                self.assertEqual(row["samples_ms"], [500])
                self.assertEqual(row["rtf"], 0.5)
                self.assertEqual(row["at_or_over_1s"], 0)
                self.assertEqual(self.engine.clone_cache.call_count, 4)
                self.assertEqual(self.engine.run_full_cycle.call_count, 2)
                for call in self.engine.run_full_cycle.call_args_list:
                    self.assertEqual(call.args[2], 10)
                    self.assertEqual(call.kwargs["thinker_start"], thinker)
                    self.assertEqual(call.kwargs["talker_start"], talker)
                    self.assertEqual(thinker + 98, 98 if case == "short" else WINDOW)
                    self.assertEqual(talker + 35, WINDOW if case == "both_32k" else 35)

    def test_invalid_output(self):
        self.wav.numel.return_value = 47998
        with self.assertRaisesRegex(ValueError, "24 kHz"):
            self.run_case("short")
        self.wav.numel.return_value = 48000
        self.torch.isfinite.return_value.all.return_value.item.return_value = False
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.run_case("thinker_32k")
