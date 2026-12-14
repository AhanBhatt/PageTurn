"""Paired eager cache and model measurements. Run from the checkout under test."""

import argparse
import gc
import hashlib
import json
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pageturn.backends import make_backend
from pageturn.bench.decode import load_traces
from pageturn.model.loader import load_model
from pageturn.runs import source_hashes, timestamp

ROOT = Path(__file__).resolve().parents[1]
MATRIX = json.loads((ROOT / "configs/v11.json").read_text())
PT = "pageturn-int8"


def order(round_id, *, baseline):
    modes = MATRIX["backends"] + ([] if baseline else ["bf16-tc-16"])
    shift = round_id // 2
    cycle = modes[shift:] + modes[:shift]
    return cycle[::-1] if round_id % 2 else cycle


def backend_for(name, pages, geometry):
    backend = {"fp8": "flashinfer-fp8", PT: PT}.get(name, "flashinfer-bf16")
    kwargs = {"tensor_cores": name != "bf16-core"}
    if geometry is None:
        from pageturn.backends.flashinfer_bf16 import BYTES_PER_PAGE, FIXED_METADATA_BYTES
        from pageturn.bench.decode import cache_bytes_for_pages

        budget = cache_bytes_for_pages(backend, pages)
        if name == "fp8":
            budget = (BYTES_PER_PAGE // 2 + 4) * pages + FIXED_METADATA_BYTES
    else:
        from pageturn.backends import cache_budget_for_pages

        budget = cache_budget_for_pages(backend, pages, geometry)
        kwargs["geometry"] = geometry
        if name == "bf16-tc-16":
            kwargs["fixed_split_size"] = 16
    return make_backend(backend, budget, **kwargs)


def validation_tokens(model, loaded):
    _, tokens = load_traces(
        "assets/prepared/perf-traces.json", "assets/prepared/wikitext/validation.tokens.npy"
    )
    if model == "smollm2":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("assets/model", local_files_only=True)
        text = tokenizer.decode(tokens.tolist(), clean_up_tokenization_spaces=False)
        return np.asarray(loaded.tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
    return tokens


def profile_steps(step, out, label, n):
    from torch.profiler import ProfilerActivity, profile

    # Warmup already ran all operations. Sample an ordinary step and the seal.
    for i in range(n - 2):
        step(i)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(n - 2, n):
            step(i)
        torch.cuda.synchronize()
    stats = prof.key_averages()
    records = [
        {
            "op": k.key,
            "count": k.count,
            "self_cpu_us": k.self_cpu_time_total,
            "device_us": k.self_device_time_total,
            "type": str(k.device_type),
        }
        for k in stats
    ]
    (out / f"{label}.json").write_text(json.dumps(records, indent=1))


def synthesize(seed, batch, visible, geometry, n):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    layers, heads, kv, dim = (
        (28, 12, 2, 128)
        if geometry is None
        else (geometry.num_layers, geometry.num_query_heads, geometry.num_kv_heads, geometry.head_dim)
    )

    def rand(*dims):
        return torch.randn(dims, generator=rng, dtype=torch.bfloat16, device="cuda")

    # Keep prefix data generation out of timings and avoid duplicating the entire pool.
    prefix = [(rand(visible - 1, kv, dim), rand(visible - 1, kv, dim)) for _ in range(batch)]
    data = []
    for _ in range(n):
        q = rand(layers, batch, heads, dim)
        k, v = rand(layers, batch, kv, dim), rand(layers, batch, kv, dim)
        data.append(list(zip(range(layers), q.unbind(), k.unbind(), v.unbind(), strict=True)))
    return prefix, data


def prime_cache(backend, prefix, layers):
    # The synthetic inputs already exist. Omit only the unused quadratic prefill
    # outputs. Exercise the backend's real prefix packing and metadata commits.
    with ExitStack() as stack:
        for module in ("flashinfer_bf16", "pageturn_int8"):
            stack.enter_context(patch(f"pageturn.backends.{module}.causal_prefill", lambda q, k, v: q))
        for req, (k, v) in enumerate(prefix):
            for layer in range(layers):
                backend.prefill(layer, req, k, k, v)
            backend.finish_prefill(req, len(k))


def run_one(case, name, rnd, data, geometry, loaded, out, profile):
    b, visible = case["batch"], case["visible"]
    n = MATRIX[case["scope"] + "_steps"]
    ids = list(range(b))
    limit = visible + n - 1  # The final predicted token is never submitted.
    backend = backend_for(name, b * ((limit + 63) // 64), geometry)
    for rid in ids:
        backend.reserve(rid, visible, n - 1)
    if loaded is None:
        prefix, steps = data
        prime_cache(backend, prefix, len(steps[0]))

        def step(i):
            backend.begin_step(ids)
            for layer, q, k, v in steps[i]:
                backend.append(layer, k, v)
                output = backend.decode(layer, q)
                backend.seal_if_full(layer)
            backend.finish_step()
            return output
    else:
        if geometry is None:
            from pageturn.model.qwen2_runner import Qwen2Runner as Runner
        else:
            from pageturn.model.runner import DecoderRunner as Runner
        runner = Runner(loaded, backend)
        for rid in ids:
            runner.prefill(rid, data[rid][: visible - 1])
        tokens = [list(t) for t in zip(*(row[visible - 1 :] for row in data), strict=True)]

        def step(i):
            return runner.decode(ids, tokens[i])

    torch.cuda.synchronize()
    if profile:
        profile_steps(step, out, f"{case['scope']}-{name}-{visible}", n)
        for rid in ids:
            backend.release(rid)
        return
    torch.cuda.reset_peak_memory_stats()
    a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    z.record()
    z.synchronize()
    sampled = []
    times = []
    plans = []
    fallbacks = []
    start = time.perf_counter()
    a.record()
    for i in range(n):
        if loaded is not None:
            now = time.perf_counter()
        result = step(i)
        if loaded is not None:
            sampled.append(result.argmax(-1).tolist())
            times.append((time.perf_counter() - now) * 1000)
        if rnd == -1:
            if not torch.isfinite(result).all().item():
                raise RuntimeError("Nonfinite warmup output")
            fallbacks.append(backend.dispatch_stats()[1])
            plans.append(backend.planning_ms())
    z.record()
    z.synchronize()
    ms = (time.perf_counter() - start) * 1000 / n
    stats = backend.memory_stats()
    end_state = [backend.request_stats(i) for i in ids]
    if any(info["sequence_length"] != limit for info in end_state):
        raise RuntimeError("Unexpected committed length")
    if name == PT and any(info["sealed_page_count"] != limit // 64 for info in end_state):
        raise RuntimeError("Missing seal")
    peak = torch.cuda.max_memory_allocated()
    for rid in ids:
        backend.release(rid)
    if backend.memory_stats()["live_cache_bytes"]:
        raise RuntimeError("Live cache leak")
    return dict(
        case,
        mode=name,
        round=rnd,
        status="ok",
        wall_ms=ms,
        event_ms=a.elapsed_time(z) / n,
        logical_bytes=stats["live_cache_bytes"],
        reserved_bytes=stats["reserved_cache_bytes"],
        workspace_bytes=stats["workspace_bytes"],
        allocator_peak_bytes=peak,
        algorithm=stats["algorithm"],
        fixed_split_size=stats.get("fixed_split_size"),
        plans=stats.get("plans"),
        plan_reuses=stats.get("plan_reuses"),
        steps_ms=times,
        prediction_hash=digest(sampled),
        warmup_plans_ms=plans,
        warmup_fallbacks=sum(fallbacks),
        utc=timestamp(),
    )


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--scope", choices=["cache", "model", "both"], default="both")
    parser.add_argument("--suite", choices=["development", "held_out", "smollm2", "all"], default="all")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {
        "environment": MATRIX["environment"],
        "commit": git,
        "matrix": digest(MATRIX),
        "sources": source_hashes(),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if args.baseline and not git.startswith(MATRIX["baseline"]):
        raise RuntimeError("Wrong pre-optimization revision")
    manifest = out / "provenance.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise RuntimeError("Refusing to mix different inputs")
    manifest.write_text(json.dumps(meta, indent=2))
    raw = out / "rounds.jsonl"
    done = {r["id"] for r in map(json.loads, raw.read_text().splitlines())} if raw.exists() else set()
    for suite in ("development", "held_out", "smollm2"):
        if args.suite not in (suite, "all") or (
            (args.baseline or args.profile_only) and suite != "development"
        ):
            continue
        seed = MATRIX["development_seed"] if suite == "development" else MATRIX["held_out_seed"]
        model = "smollm2" if suite == "smollm2" else "qwen"
        geometry = None
        if not args.baseline:
            from pageturn.geometry import QWEN, SMOLLM2

            geometry = QWEN if model == "qwen" else SMOLLM2
        for scope in ("cache", "model"):
            if args.scope not in (scope, "both"):
                continue
            loaded = None
            if scope == "model":
                loaded = load_model("assets/model") if args.baseline else load_model(model=model)
                stream = validation_tokens(model, loaded)
            for b, v in MATRIX[suite]:
                if args.profile_only and (b != 1 or v not in (8193, 16385)):
                    continue
                n = MATRIX[scope + "_steps"]
                case = {
                    "model": model,
                    "suite": suite,
                    "scope": scope,
                    "batch": b,
                    "visible": v,
                    "seed": seed,
                }
                print(timestamp(), case, flush=True)
                if loaded is None:
                    data = synthesize(seed, b, v, geometry, n)
                else:
                    starts = np.random.default_rng(seed).integers(0, len(stream) - v - n, b)
                    data = [stream[start : start + v + n - 1].tolist() for start in starts]
                    case["trace_hash"] = digest(data)
                for rnd in range(-1, MATRIX["measured_rounds"] if not args.profile_only else 1):
                    for name in order(max(0, rnd), baseline=args.baseline):
                        key = f"{scope}-{suite}-{b}-{v}-{rnd}-{name}"
                        if key in done and not args.profile_only:
                            continue
                        gc.collect()
                        torch.cuda.empty_cache()
                        try:
                            row = run_one(
                                case, name, rnd, data, geometry, loaded, out, args.profile_only and rnd == 0
                            )
                        except (RuntimeError, ValueError) as exc:
                            if name == PT or not any(
                                k in str(exc).lower()
                                for k in ("unsupported", "not supported", "out of memory", "not implemented")
                            ):
                                raise
                            row = dict(case, mode=name, round=rnd, status="unsupported", error=str(exc))
                        if not args.profile_only:
                            with raw.open("a") as stream_out:
                                print(json.dumps(dict(row, id=key), allow_nan=False), file=stream_out)
                del data
            del loaded


if __name__ == "__main__":
    main()
