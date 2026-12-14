"""Static one-layer CUDA Graph ablation, comparing equally scoped launch modes."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from tune_v11 import capture

from pageturn.bench.kernel_fixture import KernelFixture
from pageturn.bench.kernels import _gate
from pageturn.kernels.dispatch import AUTO_DISPATCH, DecodeDispatch, profile_key

CASES = [(1, 8192), (1, 8193), (4, 8193), (1, 16384), (1, 16385), (1, 24577), (1, 32768)]
WARMUP = 30
ROUNDS = 8
REPEATS = 50


def launch_for(fixture, mode, dispatch):
    if mode == "pageturn-int8":
        batch, length = fixture.batch, max(fixture.lengths)
        choice, fallback = dispatch.pick(batch, length)
        fused = dispatch.fuse_append(batch, length)
        scratch = fixture.partials(choice) if choice.splits > 1 else None

        def run():
            if not fused:
                fixture.append(0)
            fixture.decode(0, choice, fused=fused)
            if fixture.seal_destinations.numel():
                fixture.seal(0)

        return run, {
            "choice": choice._asdict(), "fused_append": fused, "fallback": fallback,
            "workspace_bytes": scratch.nbytes if scratch is not None else 0,
            "allocated_scratch_bytes": fixture.scratch.nbytes,
        }
    # Each plan owns its data and temporary storage across both replay modes.
    fixture.flashinfer_workspace = torch.empty_like(fixture.flashinfer_workspace)
    fixed = 16 if mode == "bf16-tc-16" else None
    execute, algorithm, workspace = fixture.flashinfer(mode != "bf16-core", fixed_split_size=fixed)

    def run():
        fixture.append_bf16(0)
        execute(0)

    return run, {"algorithm": algorithm, "workspace_bytes": workspace, "fixed_split_size": fixed}


def timed(launches, records):
    for launch in launches:
        for _ in range(WARMUP):
            launch()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    indices = list(range(len(launches)))
    for rnd in range(ROUNDS):
        shift = rnd // 2
        order = indices[shift:] + indices[:shift]
        for i in order if rnd % 2 == 0 else reversed(order):
            launch = launches[i]
            tick = time.perf_counter_ns()
            start.record()
            for _ in range(REPEATS):
                launch()
            end.record()
            end.synchronize()
            elapsed = (time.perf_counter_ns() - tick) / 1000 / REPEATS
            records[i]["wall_us"].append(elapsed)
            records[i]["events_us"].append(start.elapsed_time(end) * 1000 / REPEATS)
    for row in records:
        row["mean_us"] = statistics.mean(row["wall_us"])


def compare(records):
    # Bootstrap matched rounds and reselect the faster FlashInfer mean on each draw.
    indices = np.random.default_rng(17).integers(0, ROUNDS, (10_000, ROUNDS))
    results = []
    for mode in ("eager", "graph"):
        rows = [r for r in records if r["mode"] == mode]
        durations = np.array([r["wall_us"] for r in rows])
        means = durations.mean(axis=1)
        samples = durations[:, indices].mean(axis=2)
        ratios = samples[0] / samples[1:].min(axis=0)
        results.append({
            "mode": mode, "pt_over_fastest_bf16": float(means[0] / means[1:].min()),
            "paired_95pct": np.quantile(ratios, [0.025, 0.975]).tolist(),
        })
    return results


def benchmark(batch, length, device, dispatch):
    fixture = KernelFixture([length] * batch, 17, "random", 0, device, tune=True)
    launches, records = [], []
    for backend in ("pageturn-int8", "bf16-tc", "bf16-core", "bf16-tc-16"):
        bf16 = backend != "pageturn-int8"
        eager, details = launch_for(fixture, backend, dispatch)
        expected = fixture.expected_bf16 if bf16 else fixture.expected_mixed
        for mode in ("eager", "graph"):
            launch = eager if mode == "eager" else capture(eager).replay
            fixture.poison_combined_destinations(0, bf16=bf16)
            launch()
            errors = _gate(fixture.output, expected)
            fixture.check_combined_destinations(0, bf16=bf16)
            launches.append(launch)
            records.append({
                "backend": backend, "mode": mode, "correctness": "passed", **errors, **details,
                "cache_bytes": fixture.cache_bytes(bf16),
                "logical_bytes": fixture.bf16_live_bytes if bf16 else fixture.int8_live_bytes,
                "seals": 0 if bf16 else fixture.seal_slots.numel(),
                "wall_us": [], "events_us": [],
            })
    timed(launches, records)
    return {"batch": batch, "length": length, "records": records, "ratios": compare(records)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/v1.1/tuning/graph.json"))
    parser.add_argument("--profile", type=Path, default=AUTO_DISPATCH)
    parser.add_argument("--environment", default="local")
    args = parser.parse_args()
    device = torch.device("cuda")
    dispatch = DecodeDispatch(device, args.profile)
    results = {
        "environment": args.environment, "profile_key": profile_key(device), "seed": 17,
        "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        "geometry": [12, 2, 128, 32768], "page_size": 64, "layout": "permuted HND",
        "scope": "single layer, preplanned static append, attention, merge and any final seal",
        "excludes": "metadata, host planning, graph setup, transformer, allocation of arenas",
        "timing": "alternating synchronized wall time and CUDA events per launch on a fixed input",
        "warmup": WARMUP, "rounds": ROUNDS, "repetitions": REPEATS, "cases": [],
    }
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        for batch, length in CASES:
            case = benchmark(batch, length, device, dispatch)
            print(batch, length, case["ratios"], flush=True)
            results["cases"].append(case)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
