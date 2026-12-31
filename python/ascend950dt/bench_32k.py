"""Measure fixed-shape one-second batches, not concurrent client sessions."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

WINDOW = 32768
# The existing cycle consumes 88 + 10 Thinker and 10 + 25 Talker positions.
# Run longest histories first so shorter rows never overwrite a later prefix.
CASES = {
    "both_32k": (WINDOW - 98, WINDOW - 35),
    "thinker_32k": (WINDOW - 98, 0),
    "short": (0, 0),
}


def summarize(ms):
    if not ms or any(not math.isfinite(t) or t <= 0 for t in ms):
        raise ValueError("Expected positive, finite timings")
    mean = statistics.mean(ms)
    return {
        "mean_ms": round(mean, 3),
        "median_ms": round(statistics.median(ms), 3),
        "p95_ms": sorted(ms)[math.ceil(0.95 * len(ms)) - 1],
        "max_ms": max(ms),
        "rtf": round(mean / 1000, 6),
        "at_or_over_1s": sum(t >= 1000 for t in ms),
    }


def measure(torch, engine, inputs, case, warmup, repeats):
    npu = torch.npu
    batch = inputs[2].shape[0]
    thinker, talker = CASES[case]
    ms = []
    npu.reset_peak_memory_stats()
    for i in range(warmup + repeats):
        engine.conv_states.zero_()
        engine.rec_states.zero_()
        caches = [engine.clone_cache(engine.base_cache_10) for _ in range(batch)]
        npu.synchronize()
        start = time.perf_counter_ns()
        wav, hidden = engine.run_full_cycle(
            inputs,
            caches,
            10,
            thinker_start=thinker,
            talker_start=talker,
            return_hidden=True,
        )
        npu.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if wav.shape[0] != batch or wav.numel() != batch * 24000:
            raise ValueError(
                f"Expected 1 s at 24 kHz per stream, got {tuple(wav.shape)}"
            )
        if (
            not torch.isfinite(wav).all().item()
            or not torch.isfinite(hidden).all().item()
        ):
            raise ValueError(
                f"Non-finite output in {case}, batch={batch}, iteration={i}"
            )
        if i >= warmup:
            ms.append(round(elapsed, 3))
        del wav, hidden, caches
    return {
        "case": case,
        "batch": batch,
        "thinker_start": thinker,
        "talker_start": talker,
        **summarize(ms),
        "peak_allocated_gib": round(npu.max_memory_allocated() / 2**30, 3),
        "samples_ms": ms,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--kernel-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--batches", type=int, nargs="+", default=[1, 2, 4, 7, 8, 9, 12, 15]
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1 or min(args.batches) < 1:
        parser.error("Warmups, repeats and batch sizes must be positive")
    args.batches = sorted(set(args.batches))
    if max(args.batches) > 15:
        parser.error("This 96 GiB preset supports up to 15 preallocated 32K slots")
    if not os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal():
        parser.error("Select one idle NPU with ASCEND_RT_VISIBLE_DEVICES")
    return args


def main():
    args = parse_args()
    import torch
    import torch_npu

    from .bench_950dt_dp2_and_1card import OmniEngine950DT

    if torch.npu.device_count() != 1:
        raise RuntimeError("Expected one visible NPU")
    torch.manual_seed(args.seed)
    slots = max(args.batches)
    engine = OmniEngine950DT(
        b_max=slots,
        max_seq=WINDOW,
        model_dir=args.model_dir.resolve(),
        kernel_dir=args.kernel_dir.resolve(),
    )
    report = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "sources_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(__file__).with_name("bench_950dt_dp2_and_1card.py"),
            )
        },
        "window": WINDOW,
        "slots": slots,
        "flow_steps": 10,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "batches": args.batches,
        "rows": [],
    }
    with torch.inference_mode():
        # Keep the same random prefix across all batches. Limit the size of each fill.
        torch.manual_seed(args.seed)
        for cache in (
            engine.K_cache,
            engine.V_cache,
            engine.t_K_cache,
            engine.t_V_cache,
        ):
            for layer in cache:
                layer.normal_(0, 0.1)
        torch.npu.synchronize()
        report["allocated_before_sweep_gib"] = round(
            torch.npu.memory_allocated() / 2**30, 3
        )
        # Recreate identical inputs at a given B for each context length.
        for case in CASES:
            for batch in args.batches:
                torch.manual_seed(args.seed + batch)
                row = measure(
                    torch,
                    engine,
                    engine.make_inputs(batch),
                    case,
                    args.warmup,
                    args.repeats,
                )
                report["rows"].append(row)
                print(
                    case,
                    batch,
                    row["mean_ms"],
                    row["p95_ms"],
                    row["at_or_over_1s"],
                    flush=True,
                )
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
