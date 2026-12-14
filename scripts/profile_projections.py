"""Development-only paired packed-linear ablation. Run under scripts/activate.sh."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import torch

from pageturn import cache_budget_for_pages, make_backend
from pageturn.assets import read_lock, sha256, write_json
from pageturn.kernels.dispatch import AUTO_DISPATCH
from pageturn.model._projection_experiment import PackedLayer, PackedRunner
from pageturn.model.generation import generate
from pageturn.model.loader import load_model
from pageturn.model.runner import DecoderRunner
from pageturn.runs import command_output, fingerprint, source_hashes

SHAPES = [(1, 2049), (1, 8193), (4, 8193)]
STEPS = 32
REPEATS = 6
SEED = 4105


def prompts_for(batch, length):
    rng = Random(SEED + batch + length)
    prompts = [[rng.randrange(100, 30_000) for _ in range(length)] for _ in range(batch)]
    teacher = [[rng.randrange(100, 30_000) for _ in range(STEPS)] for _ in range(batch)]
    return prompts, teacher


def check_logits(runner, prompts, teacher):
    backend = runner.backend
    ids = list(range(len(prompts)))
    try:
        for i, prompt in enumerate(prompts):
            backend.reserve(i, len(prompt), STEPS)
            runner.prefill(i, prompt[:-1])
        scores = [runner.decode(ids, [p[-1] for p in prompts])]
        for index in range(STEPS - 1):
            scores.append(runner.decode(ids, [tokens[index] for tokens in teacher]))
        return torch.stack(scores)
    finally:
        for i in ids:
            backend.release(i)


def compare(packed, original):
    diff = packed.float() - original.float()
    rel_l2 = (diff.norm(dim=-1) / original.float().norm(dim=-1)).amax().item()
    mean = diff.abs().mean(dim=-1).amax().item()
    return {
        "worst_relative_l2": rel_l2,
        "worst_mean_abs": mean,
        "max_abs": diff.abs().amax().item(),
        "identical": torch.equal(packed, original),
        "all_argmax_equal": torch.equal(packed.argmax(-1), original.argmax(-1)),
        "meets_original_logit_target": rel_l2 <= 1e-2 and mean <= 2e-2,
    }


def paired_interval(ratios):
    sample = np.random.default_rng(SEED).choice(ratios, size=(10_000, len(ratios)))
    return np.quantile(np.median(sample, axis=1), [0.025, 0.975]).tolist()


def measure(loaded, packed, name, batch, length):
    prompts, teacher = prompts_for(batch, length)
    pages = batch * ((length + STEPS + 63) // 64)
    budget = cache_budget_for_pages(name, pages, loaded.geometry)
    backend = make_backend(name, budget, geometry=loaded.geometry)
    modes = {
        "original": DecoderRunner(loaded, backend),
        "packed": PackedRunner(loaded, backend, packed),
    }
    baseline = check_logits(modes["original"], prompts, teacher)
    metrics = compare(check_logits(modes["packed"], prompts, teacher), baseline)
    del baseline
    times, ratios = [], []
    for pair in range(REPEATS):
        trials = {}
        for mode in (list(modes) if pair % 2 == 0 else reversed(modes)):
            result = generate(
                modes[mode], prompts, STEPS, stop_at_eos=False, continuations=teacher,
            )
            assert not result.final_cache_stats["live_cache_bytes"]
            trials[mode] = {
                "step_ms": result.decode_step_ms,
                "median_ms": median(result.decode_step_ms),
                "peak_allocated_bytes": result.peak_torch_allocated_bytes,
                "dispatch": result.decode_algorithms,
                "sampled_token_hash": fingerprint(result.token_ids),
            }
        ratio = trials["packed"]["median_ms"] / trials["original"]["median_ms"]
        ratios.append(ratio)
        times.append({"pair": pair, "trials": trials, "packed_over_original": ratio})
    return {
        "backend": name, "batch": batch, "prompt_tokens": length, "teacher_tokens": STEPS,
        "prompts_sha256": fingerprint(prompts), "teacher_sha256": fingerprint(teacher),
        "logit_control": metrics, "paired_median_ratio": median(ratios),
        "ratio_ci95": paired_interval(ratios), "runs": times,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/results/projections/paired.json"))
    args = parser.parse_args()
    loaded = load_model()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = perf_counter()
    packed = tuple(PackedLayer.from_layer(layer) for layer in loaded.model.model.layers)
    assert len(packed) == loaded.geometry.num_layers
    torch.cuda.synchronize()
    packed_ms = (perf_counter() - start) * 1000
    evidence = {
        "environment": "ENV-01", "model": read_lock()["model_id"],
        "model_revision": read_lock()["model_revision"],
        "git_revision": command_output("git", "rev-parse", "HEAD"),
        "source_hashes": source_hashes(),
        "script_sha256": sha256(Path(__file__)),
        "dispatch_sha256": sha256(AUTO_DISPATCH) if AUTO_DISPATCH.is_file() else None,
        "packing_ms": packed_ms,
        "packing_peak_additional_bytes": torch.cuda.max_memory_allocated() - before,
        "packing_live_delta_bytes": torch.cuda.memory_allocated() - before,
        "mode": "eager", "seed": SEED, "role": "development",
        "timed_region": "input staging through CPU argmax for 31 steps, TTFT excluded",
        "cases": [],
    }
    for batch, length in SHAPES:
        for name in ("flashinfer-bf16", "pageturn-int8"):
            case = measure(loaded, packed, name, batch, length)
            evidence["cases"].append(case)
            write_json(args.output, evidence)
            print(json.dumps({key: value for key, value in case.items() if key != "runs"}), flush=True)


if __name__ == "__main__":
    main()
