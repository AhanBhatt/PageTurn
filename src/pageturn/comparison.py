"""Audit matched raw samples and estimate latency ratios without importing CUDA."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PT = "pageturn-int8"
BF16 = ("bf16-core", "bf16-tc", "bf16-tc-16")
SUITES = ("development", "held_out", "smollm2")


def estimate(samples, draws, rng):
    """Each draw keeps all backends in a round paired, including baseline selection."""
    keys = list(samples)
    matrix = np.asarray(list(samples.values()), dtype=np.float64)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix) & (matrix > 0)):
        raise ValueError("Latency samples must be finite, positive and paired")
    baseline = [keys.index(m) for m in BF16 if m in keys]
    if not baseline or PT not in keys:
        raise ValueError("Missing paired BF16 or PageTurn timing")
    means = matrix.mean(axis=1)
    best = min(baseline, key=means.__getitem__)
    idx = rng.integers(matrix.shape[1], size=(draws, matrix.shape[1]))
    boot = matrix[:, idx].mean(axis=2)
    ratios = boot[keys.index(PT)] / boot[baseline].min(axis=0)
    return (
        {
            "fastest": keys[best],
            "ratio": float(means[keys.index(PT)] / means[best]),
            "mean_ms": dict(zip(keys, means.tolist(), strict=True)),
            "ci": np.quantile(ratios, [0.025, 0.975]).tolist(),
        },
        ratios,
    )


def _case(rows, cfg, meta, rng):
    n = cfg["measured_rounds"]
    b, v = meta["batch"], meta["visible"]
    modes = cfg["backends"]
    samples, missing, logical, reserved, workspace, peak, planned, fallback = ({} for _ in range(8))
    if len(rows) != (n + 1) * len(modes):
        raise ValueError(f"Incomplete measurements for {meta}")
    if not all(all(row[k] == value for k, value in meta.items()) for row in rows):
        raise ValueError(f"Mixed workload for {meta}")
    for i in range(n):
        shift = i // 2
        expected = modes[shift:] + modes[:shift]
        if [row["mode"] for row in rows if row["round"] == i] != (expected[::-1] if i % 2 else expected):
            raise ValueError(f"Invalid interleaving for {meta}")
    if meta["scope"] == "model":
        traces = {row.get("trace_hash") for row in rows}
        if len(traces) != 1 or not next(iter(traces)):
            raise ValueError("Unmatched validation tokens")
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        if [r["round"] for r in group] != list(range(-1, n)):
            raise ValueError("Incomplete warmup or duplicate round")
        if any(r["status"] != "ok" for r in group):
            missing[mode] = sorted({r["error"] for r in group if r["status"] != "ok"})
            continue
        warmup, *measured = group
        if any(
            len(r["steps_ms"]) != (cfg["model_steps"] if meta["scope"] == "model" else 0)
            or (mode == "bf16-tc-16" and r.get("fixed_split_size") != 16)
            or not 0 < r["logical_bytes"] <= r["reserved_bytes"]
            or r["workspace_bytes"] < 0
            or r["logical_bytes"] != warmup["logical_bytes"]
            for r in group
        ):
            raise ValueError(f"Invalid memory or step count for {mode} at B{b} L{v}")
        samples[mode] = [r["wall_ms"] for r in measured]
        logical[mode] = warmup["logical_bytes"]
        reserved[mode] = max(r["reserved_bytes"] for r in measured)
        workspace[mode] = max(r["workspace_bytes"] for r in measured)
        peak[mode] = max(r["allocator_peak_bytes"] for r in measured)
        planned[mode] = sum(warmup["warmup_plans_ms"])
        fallback[mode] = warmup["warmup_fallbacks"]
    result = {
        **meta,
        "logical_bytes": logical,
        "reserved_bytes": reserved,
        "workspace_bytes": workspace,
        "peak_bytes": peak,
        "unsupported": missing,
        "warmup_plan_ms": planned,
        "fallback_steps": fallback,
    }
    if PT not in samples or not set(BF16).intersection(samples):
        return {**result, "ratio": None, "mean_ms": {k: float(np.mean(v)) for k, v in samples.items()}}, None
    stats, draws = estimate(samples, cfg["bootstrap_draws"], rng)
    return {**result, **stats}, draws


def summarize(folder, cfg, *, baseline=False, original=False):
    rng = np.random.default_rng(cfg["held_out_seed"])
    meta = json.loads((folder / "provenance.json").read_text())
    if meta["matrix"] != hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest():
        raise ValueError("The matrix changed after the run")
    raw = (folder / "rounds.jsonl").read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    extended = cfg
    if original:
        rows = [r for r in rows if r["mode"] != "bf16-tc-16"]
    elif not baseline:
        # Extra BF16 control chosen on development data. Removing its samples
        # restores the original four-way rotation without reordering any row.
        extended = {**cfg, "backends": [*cfg["backends"], "bf16-tc-16"]}
    cases, suites = [], []
    count = 0
    for suite in SUITES[:1] if baseline else SUITES:
        for scope in ("cache", "model"):
            values, draws = [], []
            for b, v in cfg[suite]:
                key = {"suite": suite, "scope": scope, "batch": b, "visible": v}
                subset = [r for r in rows if all(r[k] == val for k, val in key.items())]
                key["model"] = "smollm2" if suite == "smollm2" else "qwen"
                key["seed"] = cfg["development_seed" if suite == "development" else "held_out_seed"]
                item, bootstrap = _case(subset, extended, key, rng)
                count += len(subset)
                cases.append(item)
                if bootstrap is not None:
                    values.append(item["ratio"])
                    draws.append(bootstrap)
            aggregate = {"suite": suite, "scope": scope, "paired": len(values), "total": len(cfg[suite])}
            if len(values) == len(cfg[suite]):
                boot = np.exp(np.mean(np.log(draws), axis=0))
                aggregate.update(
                    ratio=math.exp(float(np.mean(np.log(values)))),
                    ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                    wins=sum(x < 1 for x in values),
                )
            suites.append(aggregate)
    if count != len(rows):
        raise ValueError("Extraneous rows outside matrix")
    result = {
        "environment": meta["environment"],
        "commit": meta["commit"],
        "rounds_sha256": hashlib.sha256(raw).hexdigest(),
        "suites": suites,
        "cases": cases,
    }
    if not (baseline or original):
        result["preregistered"] = summarize(folder, cfg, original=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = summarize(args.folder, json.loads(Path("configs/v11.json").read_text()), baseline=args.baseline)
    text = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if args.check:
        if json.loads(args.summary.read_text()) != result:
            raise ValueError("Archived summary differs from raw measurements")
    else:
        args.summary.write_text(text)
    print(json.dumps(result["suites"], indent=2))


if __name__ == "__main__":
    main()
