"""Equal-cache-budget admission and real fixed-workload generation."""

import csv
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch

from pageturn.backends import make_backend
from pageturn.backends.base import MAX_REQUESTS, PAGE_SIZE
from pageturn.backends.flashinfer_bf16 import BYTES_PER_PAGE, FIXED_METADATA_BYTES, INDEX_BYTES
from pageturn.bench.decode import (
    BACKENDS,
    DECODE_DEFAULTS,
    LAYOUT,
    _append_record,
    _prefill_estimate,
    cache_breakdown,
    load_traces,
    trace_rows,
    workspace_estimate,
)
from pageturn.cache.page_pool import CapacityError
from pageturn.model.generation import generate
from pageturn.model.loader import load_model
from pageturn.model.qwen2_runner import Qwen2Runner
from pageturn.runs import timestamp


def _run_capacity(loaded, backend_name: str, budget_bytes: int, case: dict, trace_tokens) -> dict:
    backend = make_backend(backend_name, budget_bytes, device=loaded.device)
    admitted = []
    prompt_length = case["prompt_length"]
    continuation_length = case["continuation_length"]
    try:
        for request in range(MAX_REQUESTS):
            try:
                backend.reserve(request, prompt_length, continuation_length)
            except CapacityError:
                break
            admitted.append(backend.request_stats(request, include_page_ids=True))
    finally:
        for request in range(len(admitted)):
            backend.release(request)
    reserved_pages = sum(info["reserved_page_count"] for info in admitted)
    expected_pages = len(admitted) * ceil((prompt_length + continuation_length) / PAGE_SIZE)
    if reserved_pages != expected_pages:
        raise RuntimeError(f"Reserved {reserved_pages} physical pages, expected {expected_pages}")
    memory = backend.memory_stats()
    if backend_name == "flashinfer-bf16":
        page_capacity = min(
            (budget_bytes - FIXED_METADATA_BYTES) // (BYTES_PER_PAGE + INDEX_BYTES),
            MAX_REQUESTS * LAYOUT.max_pages,
        )
    else:
        page_capacity = LAYOUT.page_capacity(budget_bytes)
    if memory["reserved_cache_bytes"] > budget_bytes:
        raise RuntimeError("Cache reservation exceeds the requested capacity budget")
    result = {
        **memory,
        "admitted": len(admitted),
        "reserved_request_pages": reserved_pages,
        "batch": len(admitted),
        "prompt_length": prompt_length,
        "continuation_length": continuation_length,
        "maximum_requests": MAX_REQUESTS,
    }
    if not admitted:
        return {**result, "status": "no_admission", "correctness": "not_executed"}
    prompts, continuations = trace_rows(case, trace_tokens, batch=len(admitted))
    runner = Qwen2Runner(loaded, backend)
    generate(
        runner,
        prompts,
        continuation_length,
        stop_at_eos=False,
        continuations=continuations,
        check_finite=True,
    )
    measured_from_utc = timestamp()
    measured = generate(runner, prompts, continuation_length, stop_at_eos=False, continuations=continuations)
    measured_until_utc = timestamp()
    if measured.final_cache_stats["live_cache_bytes"] != 0:
        raise RuntimeError("Cache did not release all live bytes after the capacity run")
    if measured.last_in_use_cache_stats["reserved_cache_bytes"] > budget_bytes:
        raise RuntimeError("Measured BF16 allocation metadata caused a cache budget overrun")
    return {
        **result,
        **measured.last_in_use_cache_stats,
        **cache_breakdown(
            backend_name, measured.last_in_use_cache_stats["reserved_cache_bytes"], page_capacity
        ),
        "status": "ok",
        "correctness": "functional",
        "measured_from_utc": measured_from_utc,
        "measured_until_utc": measured_until_utc,
        "ttft_ms": measured.ttft_ms,
        "median_step_ms": float(np.median(measured.decode_step_ms)),
        "p95_step_ms": float(np.quantile(measured.decode_step_ms, 0.95)),
        "decode_step_ms": measured.decode_step_ms,
        "decode_seal_counts": measured.decode_seal_counts,
        "cpu_decode_planning_ms": measured.decode_planning_ms,
        "algorithm": ", ".join(measured.decode_algorithms),
        "fallback": bool(measured.dispatch_fallback_steps),
        "fallback_steps": measured.dispatch_fallback_steps,
        "tokens_per_second": 1000 * len(admitted) * continuation_length / measured.elapsed_ms,
        "peak_torch_allocated_bytes": measured.peak_torch_allocated_bytes,
        "peak_torch_reserved_bytes": measured.peak_torch_reserved_bytes,
    }


def _write_capacity_summary(run_dir: Path, rows: list[dict]) -> None:
    fields = [
        "backend",
        "status",
        "cache_budget_bytes",
        "admitted",
        "reserved_request_pages",
        "reserved_cache_bytes",
        "live_cache_bytes",
        "workspace_bytes",
        "ttft_ms",
        "median_step_ms",
        "p95_step_ms",
        "tokens_per_second",
        "peak_torch_allocated_bytes",
        "peak_torch_reserved_bytes",
    ]
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Equal-cache-budget admission",
        "",
        (
            "Requests have 8,192 prompt tokens and reserve 256 continuation tokens. The cache "
            "budget includes unused page storage, cache metadata, and allocated PageTurn tails. "
            "FlashInfer attention workspace is accounted separately. Both timed workloads replay "
            "the saved tokens from the same trace in admission order."
        ),
        "",
        "| Backend | Status | Requests | Reserved cache (MiB) | Live cache (MiB) | Decode p95 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    def mib(value):
        return "—" if value is None else f"{value / 2**20:.2f}"

    for row in rows:
        report.append(
            f"| {row['backend']} | {row['status']} | {row.get('admitted', '—')} | "
            f"{mib(row.get('reserved_cache_bytes'))} | "
            f"{mib(row.get('live_cache_bytes'))} | {row.get('p95_step_ms', '—')} |"
        )
    (run_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def bench_capacity(cache_budget_mib: int, run_dir: Path) -> None:
    if cache_budget_mib < 1:
        raise ValueError("Cache budget must be positive")
    manifest, trace_tokens = load_traces(
        DECODE_DEFAULTS["trace_manifest"], DECODE_DEFAULTS["validation_tokens"]
    )
    case = next(
        row
        for row in manifest["cases"]
        if row["batch"] == MAX_REQUESTS and row["prompt_length"] == 8192 and row["continuation_length"] == 256
    )
    loaded = load_model("assets/model")
    budget_bytes = cache_budget_mib * 2**20
    raw_path = run_dir / "raw.jsonl"
    failures_path = run_dir / "failures.jsonl"
    raw_path.touch(exist_ok=True)
    failures_path.touch(exist_ok=True)
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line]
    for backend in BACKENDS:
        if any(row["backend"] == backend for row in rows):
            continue
        base = {
            "case_id": f"capacity_{cache_budget_mib}mib",
            "backend": backend,
            "cache_budget_bytes": budget_bytes,
            "trace_token_sha256": manifest["token_sha256"],
            "trace_starts": case["starts"],
            "page_size": PAGE_SIZE,
            "layout": "HND",
            "dtype": "int8+bf16" if backend == "pageturn-int8" else "bf16",
            "scales": "FP32 K/page/head/channel and V/page/head/token"
            if backend == "pageturn-int8"
            else None,
            "warmup": 1,
            "repetitions": 1,
            "timing_mode": "synchronized model wall time, teacher-forced continuation",
        }
        try:
            torch.cuda.empty_cache()
            free_bytes, total_bytes = torch.cuda.mem_get_info(loaded.device)
            base.update(preallocation_free_device_bytes=free_bytes, device_total_bytes=total_bytes)
            required_bytes = (
                budget_bytes + workspace_estimate(backend) + _prefill_estimate(8192, 1024) + 256 * 2**20
            )
            if required_bytes > free_bytes:
                outcome = {
                    "status": "unsupported_memory",
                    "correctness": "not_executed",
                    "required_before_allocation_bytes": required_bytes,
                    "free_device_bytes": free_bytes,
                }
            else:
                outcome = _run_capacity(loaded, backend, budget_bytes, case, trace_tokens)
        except CapacityError as exc:
            outcome = {"status": "no_admission", "correctness": "not_executed", "message": str(exc)}
        except Exception as exc:
            _append_record(
                failures_path,
                {
                    **base,
                    "status": "failed",
                    "exception": type(exc).__name__,
                    "message": str(exc),
                },
            )
            raise
        row = {**base, **outcome}
        if row["status"] != "ok":
            _append_record(failures_path, row)
        _append_record(raw_path, row)
        rows.append(row)
        _write_capacity_summary(run_dir, rows)
