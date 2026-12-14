"""Same-token model latency comparisons for the two paged cache formats."""

import csv
import hashlib
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import yaml

from pageturn.backends import DEFAULT_TENSOR_CORES, make_backend
from pageturn.backends.base import MAX_REQUESTS, PAGE_SIZE
from pageturn.backends.flashinfer_bf16 import (
    BYTES_PER_PAGE,
    DEFAULT_WORKSPACE_BYTES,
    FIXED_METADATA_BYTES,
    INDEX_BYTES,
)
from pageturn.cache.page_pool import CacheLayout
from pageturn.model.generation import generate
from pageturn.model.loader import HEAD_DIM, HIDDEN_SIZE, MAX_LENGTH, NUM_KV_HEADS, NUM_LAYERS, load_model
from pageturn.model.qwen2_runner import Qwen2Runner

BACKENDS = ("flashinfer-bf16", "pageturn-int8")
DECODE_DEFAULTS = {
    "prompt_lengths": [512, 2048, 8192],
    "batches": [1, 2, 4, 8],
    "extra_cases": [{"batch": 1, "prompt_length": 16384}],
    "continuation_length": 256,
    "warmup_runs": 1,
    "measured_runs": 5,
    "extra_pages": 8,
    "headroom_mib": 256,
    "tensor_cores": DEFAULT_TENSOR_CORES,
    "mlp_chunk_size": 1024,
    "trace_manifest": "assets/prepared/perf-traces.json",
    "validation_tokens": "assets/prepared/wikitext/validation.tokens.npy",
}
LAYOUT = CacheLayout(MAX_REQUESTS, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, MAX_LENGTH)


def _settings(config: str) -> dict:
    with Path(config).open(encoding="utf-8") as file:
        sections = yaml.safe_load(file)
    section = sections.get("decode", {})
    unknown = section.keys() - DECODE_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown decode settings: {sorted(unknown)}")
    settings = {**DECODE_DEFAULTS, **section}
    for key in ("continuation_length", "warmup_runs", "measured_runs", "mlp_chunk_size"):
        if settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("headroom_mib", "extra_pages"):
        if settings[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    return settings


def load_traces(manifest_path: str | Path, token_path: str | Path) -> tuple[dict, np.ndarray]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    with Path(token_path).open("rb") as file:
        hash_hex = hashlib.file_digest(file, "sha256").hexdigest()
    if manifest["token_sha256"] != hash_hex:
        raise ValueError("Prepared validation token file differs from the locked performance manifest")
    tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1 or tokens.dtype != np.int32:
        raise ValueError("The prepared performance trace must contain one int32 token stream")
    return manifest, tokens


def trace_rows(case: dict, tokens: np.ndarray, *, batch: int | None = None):
    if batch is None:
        batch = case["batch"]
    starts = case["starts"][:batch]
    if len(starts) != batch:
        raise ValueError("Performance trace has fewer saved offsets than this batch")
    prompt_length = case["prompt_length"]
    continuation_length = case["continuation_length"]
    prompts = []
    continuations = []
    for start in starts:
        stop = start + prompt_length + continuation_length
        if start < 0 or stop > len(tokens):
            raise ValueError("A saved performance trace falls outside the token stream")
        middle = start + prompt_length
        prompts.append(tokens[start:middle].tolist())
        continuations.append(tokens[middle:stop].tolist())
    return prompts, continuations


def cache_bytes_for_pages(name: str, pages: int) -> int:
    if name == "flashinfer-bf16":
        return pages * (BYTES_PER_PAGE + INDEX_BYTES) + FIXED_METADATA_BYTES
    return pages * LAYOUT.page_bytes + LAYOUT.tail_bytes + LAYOUT.metadata_bytes


def cache_breakdown(name: str, reserved_bytes: int, pages: int) -> dict:
    if name == "flashinfer-bf16":
        payload = pages * BYTES_PER_PAGE
        scales = tails = 0
    else:
        payload = pages * LAYOUT.num_layers * LAYOUT.num_kv_heads * 2 * PAGE_SIZE * HEAD_DIM
        scales = pages * LAYOUT.page_bytes - payload
        tails = LAYOUT.tail_bytes
    return {
        "physical_page_capacity": pages,
        "reserved_cache_payload_bytes": payload,
        "reserved_cache_scales_bytes": scales,
        "reserved_cache_tails_bytes": tails,
        "reserved_cache_metadata_bytes": reserved_bytes - payload - scales - tails,
    }


def workspace_estimate(name: str) -> int:
    if name == "flashinfer-bf16":
        return DEFAULT_WORKSPACE_BYTES + 8 * 2**20
    # Keep a conservative bound for sixteen FP32 partial attention states.
    return MAX_REQUESTS * 12 * 16 * (HEAD_DIM + 2) * 4


def _prefill_estimate(length: int, mlp_chunk_size: int) -> int:
    # Bound concurrent Qwen hidden/norm and projected QKV temporaries, MLP
    # gate/up/output chunks, FlashInfer prefill scratch, and small intermediates.
    return (
        length * (16 * HIDDEN_SIZE + 8 * NUM_KV_HEADS * HEAD_DIM)
        + min(length, mlp_chunk_size) * (10 * 8960 + 4 * HIDDEN_SIZE)
        + 64 * 2**20
    )


def _append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def _quantile(values: list[float], q: float) -> float | None:
    return float(np.quantile(values, q)) if values else None


def _write_summary(run_dir: Path, rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"], row["backend"]].append(row)
    summaries = []
    for (case_id, backend), group in groups.items():
        first = group[0]
        summary = {
            "case_id": case_id,
            "backend": backend,
            "batch": first["batch"],
            "prompt_length": first["prompt_length"],
            "continuation_length": first["continuation_length"],
            "status": first["status"],
            "runs": len(group),
        }
        if first["status"] == "ok":
            steps = [ms for row in group for ms in row["decode_step_ms"]]
            sealing = [
                ms
                for row in group
                for ms, count in zip(row["decode_step_ms"], row["decode_seal_counts"][1:], strict=True)
                if count
            ]
            ordinary = [
                ms
                for row in group
                for ms, count in zip(row["decode_step_ms"], row["decode_seal_counts"][1:], strict=True)
                if not count
            ]
            summary.update(
                algorithm=first["algorithm"],
                median_ttft_ms=median(row["ttft_ms"] for row in group),
                median_tokens_per_second=median(row["tokens_per_second"] for row in group),
                median_step_ms=_quantile(steps, 0.5),
                p95_step_ms=_quantile(steps, 0.95),
                median_sealing_step_ms=_quantile(sealing, 0.5),
                median_ordinary_step_ms=_quantile(ordinary, 0.5),
                median_cpu_planning_ms=median(ms for row in group for ms in row["cpu_decode_planning_ms"]),
                cache_bytes=first["reserved_cache_bytes"],
                workspace_bytes=first["workspace_bytes"],
                live_cache_bytes=max(row["live_cache_bytes"] for row in group),
                peak_torch_allocated_bytes=max(row["peak_torch_allocated_bytes"] for row in group),
                peak_torch_reserved_bytes=max(row["peak_torch_reserved_bytes"] for row in group),
            )
        summaries.append(summary)

    fields = [
        "case_id",
        "backend",
        "batch",
        "prompt_length",
        "continuation_length",
        "status",
        "runs",
        "algorithm",
        "median_ttft_ms",
        "median_tokens_per_second",
        "median_step_ms",
        "p95_step_ms",
        "median_sealing_step_ms",
        "median_ordinary_step_ms",
        "median_cpu_planning_ms",
        "cache_bytes",
        "workspace_bytes",
        "live_cache_bytes",
        "peak_torch_allocated_bytes",
        "peak_torch_reserved_bytes",
    ]
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)

    def display(value):
        return "—" if value is None else f"{value:.2f}"

    report = [
        "# Integrated model decode",
        "",
        (
            "Runs replay identical token IDs and include FlashInfer planning, cache appends and seals. "
            "TTFT includes prefix prefill and the final prompt decode. The decode median and p95 "
            "cover later steps. Memory columns in the CSV distinguish cache reservation, live cache, "
            "attention workspace, and PyTorch peaks."
        ),
        "",
        "| Case | Backend | Status | TTFT (ms) | Decode median (ms) | Decode p95 (ms) | Outputs/s |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        report.append(
            f"| {row['case_id']} | {row['backend']} | {row['status']} | "
            f"{display(row.get('median_ttft_ms'))} | {display(row.get('median_step_ms'))} | "
            f"{display(row.get('p95_step_ms'))} | {display(row.get('median_tokens_per_second'))} |"
        )
    (run_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def bench_decode(config: str, run_dir: Path) -> None:
    settings = _settings(config)
    manifest, token_stream = load_traces(settings["trace_manifest"], settings["validation_tokens"])
    case_index = {(case["batch"], case["prompt_length"]): case for case in manifest["cases"]}
    dimensions = [
        (batch, context) for batch in settings["batches"] for context in settings["prompt_lengths"]
    ] + [(case["batch"], case["prompt_length"]) for case in settings["extra_cases"]]
    if len(set(dimensions)) != len(dimensions):
        raise ValueError("Decode config contains duplicate benchmark dimensions")
    raw_path = run_dir / "raw.jsonl"
    failures_path = run_dir / "failures.jsonl"
    raw_path.touch(exist_ok=True)
    failures_path.touch(exist_ok=True)
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line]
    finished = {(row["case_id"], row["backend"], row.get("round")) for row in rows}

    started = perf_counter()
    loaded = load_model("assets/model")
    torch.cuda.synchronize(loaded.device)
    load_ms = (perf_counter() - started) * 1000
    for batch, context in dimensions:
        case = case_index[batch, context]
        continuation_length = settings["continuation_length"]
        if case["continuation_length"] < continuation_length:
            raise ValueError(f"Trace {case['case_id']} has too few continuation IDs")
        workload = {**case, "continuation_length": continuation_length}
        prompts, continuations = trace_rows(workload, token_stream)
        pages = batch * ceil((context + continuation_length) / PAGE_SIZE) + settings["extra_pages"]
        pending = {}
        for backend in BACKENDS:
            root_record = {
                "case_id": case["case_id"],
                "backend": backend,
                "batch": batch,
                "prompt_length": context,
                "continuation_length": continuation_length,
                "page_size": PAGE_SIZE,
                "layout": "HND",
                "physical_page_capacity": pages,
                "dtype": "int8+bf16" if backend == "pageturn-int8" else "bf16",
                "scales": "FP32 K/page/head/channel and V/page/head/token"
                if backend == "pageturn-int8"
                else None,
                "trace_token_sha256": manifest["token_sha256"],
                "trace_starts": workload["starts"],
                "warmup": settings["warmup_runs"],
                "repetitions": settings["measured_runs"],
                "timing_mode": "synchronized model wall time, teacher-forced continuation",
                "model_load_ms": load_ms,
                "mlp_chunk_size": settings["mlp_chunk_size"],
            }
            if (case["case_id"], backend, None) in finished:
                continue
            if all(
                (case["case_id"], backend, number) in finished for number in range(settings["measured_runs"])
            ):
                continue
            torch.cuda.empty_cache()
            free_bytes, total_bytes = torch.cuda.mem_get_info(loaded.device)
            root_record.update(preallocation_free_device_bytes=free_bytes, device_total_bytes=total_bytes)
            cache_budget = cache_bytes_for_pages(backend, pages)
            workspace_bytes = workspace_estimate(backend)
            required = (
                cache_budget
                + workspace_bytes
                + _prefill_estimate(context, settings["mlp_chunk_size"])
                + settings["headroom_mib"] * 2**20
            )
            if required > free_bytes:
                row = {
                    **root_record,
                    "status": "unsupported_memory",
                    "correctness": "not_executed",
                    "required_before_allocation_bytes": required,
                    "free_device_bytes": free_bytes,
                }
                rows.append(row)
                _append_record(raw_path, row)
                _append_record(failures_path, row)
                continue
            pending[backend] = root_record, cache_budget

        warmups = {}
        for number in range(-settings["warmup_runs"], settings["measured_runs"]):
            order = BACKENDS if number % 2 == 0 else tuple(reversed(BACKENDS))
            for backend in order:
                if backend not in pending or (case["case_id"], backend, number) in finished:
                    continue
                base_record, cache_budget = pending[backend]
                instance = runner = None
                try:
                    setup_start = perf_counter()
                    instance = make_backend(
                        backend,
                        cache_budget,
                        device=loaded.device,
                        tensor_cores=settings["tensor_cores"],
                    )
                    runner = Qwen2Runner(loaded, instance, mlp_chunk_size=settings["mlp_chunk_size"])
                    torch.cuda.synchronize(loaded.device)
                    startup_ms = (perf_counter() - setup_start) * 1000
                    result = generate(
                        runner,
                        prompts,
                        continuation_length,
                        stop_at_eos=False,
                        continuations=continuations,
                        check_finite=number < 0,
                    )
                    if any(len(row) != continuation_length for row in result.token_ids):
                        raise RuntimeError("Measured model run produced an unexpected number of outputs")
                    expected_seals = 0
                    if backend == "pageturn-int8":
                        expected_seals = batch * (
                            (context + continuation_length - 1) // PAGE_SIZE - (context - 1) // PAGE_SIZE
                        )
                    if sum(result.decode_seal_counts) != expected_seals:
                        raise RuntimeError(f"Expected {expected_seals} decode page seals")
                    if result.final_cache_stats["live_cache_bytes"] != 0:
                        raise RuntimeError("Cache still has live bytes after the measured run")
                    if number < 0:
                        warmups.setdefault(backend, []).append((startup_ms, result.elapsed_ms))
                        continue
                    stats = result.last_in_use_cache_stats
                    row = {
                        **base_record,
                        "round": number,
                        "status": "ok",
                        "correctness": "functional",
                        "startup_ms": startup_ms,
                        "warmup_setup_elapsed_ms": warmups[backend],
                        "timestamp_seconds": perf_counter(),
                        "ttft_ms": result.ttft_ms,
                        "decode_step_ms": result.decode_step_ms,
                        "decode_seal_counts": result.decode_seal_counts,
                        "cpu_decode_planning_ms": result.decode_planning_ms,
                        "elapsed_ms": result.elapsed_ms,
                        "tokens_per_second": 1000 * batch * continuation_length / result.elapsed_ms,
                        "peak_torch_allocated_bytes": result.peak_torch_allocated_bytes,
                        "peak_torch_reserved_bytes": result.peak_torch_reserved_bytes,
                        **stats,
                        **cache_breakdown(backend, stats["reserved_cache_bytes"], pages),
                        "algorithm": ", ".join(result.decode_algorithms),
                        "fallback": bool(result.dispatch_fallback_steps),
                        "fallback_steps": result.dispatch_fallback_steps,
                    }
                    rows.append(row)
                    _append_record(raw_path, row)
                    _write_summary(run_dir, rows)
                except Exception as exc:
                    _append_record(
                        failures_path,
                        {
                            **base_record,
                            "round": number,
                            "status": "failed",
                            "exception": type(exc).__name__,
                            "message": str(exc),
                        },
                    )
                    raise
                finally:
                    del runner, instance
                    torch.cuda.empty_cache()

    _write_summary(run_dir, rows)
