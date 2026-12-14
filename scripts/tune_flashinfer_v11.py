"""Sweep BF16 FlashInfer planner and split choices on development shapes only."""

import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import compare_v11 as driver
import numpy as np
import torch

from pageturn.backends import make_backend
from pageturn.cache.reference import attention
from pageturn.geometry import QWEN
from pageturn.runs import timestamp

OPTIONS = {
    "auto": {},
    "always-plan": {"reuse_plan": False},
    "fixed-4": {"fixed_split_size": 4},
    "fixed-8": {"fixed_split_size": 8},
    "fixed-16": {"fixed_split_size": 16},
    "fixed-32": {"fixed_split_size": 32},
    "no-split": {"disable_split_kv": True},
    "core": {"tensor_cores": False},
}


def check(data, b):
    prefix, steps = data
    expected = {}
    for i in (0, 1, 63):
        values = []
        for rid in range(b):
            k, v = prefix[rid]
            q = steps[i][-1][1][rid]
            keys = torch.cat((k, torch.stack([s[-1][2][rid] for s in steps[: i + 1]])))
            vals = torch.cat((v, torch.stack([s[-1][3][rid] for s in steps[: i + 1]])))
            values.append(attention(q, keys, vals))
        expected[i] = torch.stack(values).bfloat16()
    return expected


def configure(options, expected, observed):
    def factory(*args, **kwargs):
        backend = make_backend(*args, **(kwargs | options))
        if expected:
            decode = backend.decode
            count = 0

            def validate(layer, q):
                nonlocal count
                output = decode(layer, q)
                if layer == QWEN.num_layers - 1:
                    if count in expected:
                        ref = expected[count]
                        torch.testing.assert_close(output, ref, rtol=0.02, atol=0.002)
                        observed[count] = (output.float() - ref.float()).abs().max().item()
                    count += 1
                return output

            backend.decode = validate
        return backend

    return factory


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"started": timestamp(), "environment": "ENV-01", "options": OPTIONS, "cases": []}
    seed = driver.MATRIX["development_seed"]
    torch.set_float32_matmul_precision("highest")
    for b, v in driver.MATRIX["development"]:
        case = {"model": "qwen", "batch": b, "visible": v, "scope": "cache", "seed": seed}
        data = driver.synthesize(seed, b, v, QWEN, 64)
        expected = check(data, b)
        rows = {key: {"ms": [], "error": {}} for key in OPTIONS}
        for rnd in range(-1, 6):
            keys = list(OPTIONS)
            shift = max(rnd, 0) // 2
            keys = keys[shift:] + keys[:shift]
            for name in keys[::-1] if rnd % 2 else keys:
                result = rows[name]
                options = OPTIONS[name]
                factory = configure(options, expected if rnd == -1 else None, result["error"])
                with patch.object(driver, "make_backend", factory):
                    row = driver.run_one(case, "bf16-tc", rnd, data, QWEN, None, args.output, False)
                if rnd == -1:
                    gc.collect()  # Drop the temporary validation closure's bound backend.
                    if set(result["error"]) != set(expected):
                        raise AssertionError("Missing correctness samples")
                    result["plan_ms"] = sum(row["warmup_plans_ms"])
                    result["algorithm"] = row["algorithm"]
                    result["workspace_bytes"] = row["workspace_bytes"]
                else:
                    result["ms"].append(row["wall_ms"])
        means = {k: float(np.mean(r["ms"])) for k, r in rows.items()}
        print(b, v, means, flush=True)
        report["cases"].append({**case, "samples": rows, "means_ms": means})
        args.output.write_text(json.dumps(report, indent=2))
    report["finished"] = timestamp()
    report["geomean_relative_to_auto"] = {
        k: float(np.exp(np.mean([np.log(c["means_ms"][k] / c["means_ms"]["auto"]) for c in report["cases"]])))
        for k in OPTIONS
    }
    print(report["geomean_relative_to_auto"])
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
