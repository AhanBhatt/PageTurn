"""Isolated one-layer kernel timing, correctness gates, and dispatch tuning."""

import csv
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from pageturn.kernels.decode import SPLIT_COUNTS
from pageturn.kernels.dispatch import (
    AUTO_DISPATCH,
    DEFAULT_CHOICE,
    DEFAULT_DISPATCH,
    DecodeChoice,
    DecodeDispatch,
    hardware_fingerprint,
)

from .kernel_fixture import PAGE_BYTES_BF16, PAGE_BYTES_INT8, KernelFixture, P


@dataclass(frozen=True)
class Case:
    suite: str
    lengths: tuple[int, ...]
    seed: int
    layout: str
    mode: str = "hot"

    @property
    def id(self):
        shape = "-".join(map(str, self.lengths))
        return f"{self.suite}-b{len(self.lengths)}-{shape}-{self.seed}-{self.layout}-{self.mode}"


@dataclass(frozen=True)
class Timing:
    warmup: int
    rounds: int
    repetitions: int


@dataclass(frozen=True)
class Variant:
    run: Callable[[int], object]
    operation: str
    algorithm: str
    cache_dtype: str
    workspace: int = 0
    seal_events: int = 0
    choice: DecodeChoice | None = None
    fallback: bool = False


def _make_cases(config, tune, quick):
    if quick:
        lengths = (64, 512)
        cases = [Case("quick", (length,), config["seeds"][0], "random") for length in lengths]
        if not tune:
            cases.append(Case("quick", (512,), config["seeds"][0], "random", "rotating"))
        return cases
    cases = []
    for suite, lengths in config["lengths"].items():
        for batch, length, seed, layout in itertools.product(
            config["batches"], lengths, config["seeds"], config["layouts"],
        ):
            cases.append(Case(suite, (length,) * batch, seed, layout))
    if not tune:
        for batch, length, seed, layout in itertools.product(
            config["ragged"]["batches"], config["ragged"]["lengths"], config["seeds"], config["layouts"],
        ):
            lengths = tuple(max(1, length - request * (length // (2 * batch) + 1)) for request in range(batch))
            cases.append(Case("ragged", lengths, seed, layout))
        for row in config["rotating"]:
            cases.append(Case(
                "working-set", (row["length"],) * row["batch"], row["seed"], row["layout"], "rotating",
            ))
    return cases


def _rotation_timing(timing: Timing, copies: int) -> Timing:
    # The steady-state loop visits consecutive replicas. Allocate enough
    # timed executions to traverse all of them, including the quick run.
    repetitions = max(timing.repetitions, math.ceil(copies / timing.rounds))
    return Timing(timing.warmup, timing.rounds, repetitions)


def _cuda_times(variants, timing, copies):
    for variant in variants.values():
        for repeat in range(timing.warmup):
            variant.run(repeat % copies)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in variants]
    ends = [torch.cuda.Event(enable_timing=True) for _ in variants]
    rounds = {name: [] for name in variants}
    names = list(variants)
    offsets = {name: index * copies // len(names) for index, name in enumerate(names)}
    for round_index in range(timing.rounds):
        order = names if round_index % 2 == 0 else reversed(names)
        for start, end, name in zip(starts, ends, order):
            start.record()
            for repeat in range(timing.repetitions):
                copy = (offsets[name] + round_index * timing.repetitions + repeat) % copies
                variants[name].run(copy)
            end.record()
            end.synchronize()
            rounds[name].append(start.elapsed_time(end) * 1000 / timing.repetitions)
    return rounds


def _quantile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _paired_speedup(baseline, candidate):
    ratios = [before / after for before, after in zip(baseline, candidate, strict=True)]
    rng = random.Random(17)
    medians = [
        statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(1000)
    ]
    return [statistics.median(ratios), _quantile(medians, 0.025), _quantile(medians, 0.975)]


def _gate(actual, expected):
    if actual.dtype == torch.float32:
        torch.testing.assert_close(actual, expected.float(), rtol=1e-3, atol=1e-4)
    else:
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=2e-2, atol=2e-3)
    delta = actual.float() - expected.to(actual.dtype).float()
    relative = delta.norm() / expected.float().norm().clamp_min(1e-20)
    return {"max_absolute_error": delta.abs().max().item(), "relative_l2": relative.item()}


def _mixed_schedule(fixture, choice, *, fallback=False):
    return Variant(
        lambda copy: fixture.decode(copy, choice), "attention",
        "triton-grouped" if choice.grouped else ("triton-split+merge" if choice.splits > 1 else "triton-nonsplit"),
        "int8/bf16", fixture.partials(choice).nbytes if choice.splits > 1 else 0,
        choice=choice, fallback=fallback,
    )


def _variants(fixture, dispatch, tune, quick, tensor_cores):
    variants = {}
    if tune:
        for splits, warps, tile in itertools.product(SPLIT_COUNTS, (4, 8), (32, 64)):
            if quick and (splits not in (1, 4) or tile != 64):
                continue
            choice = DecodeChoice(splits, warps, tile)
            variants[f"pageturn-s{splits}-w{warps}-t{tile}"] = _mixed_schedule(fixture, choice)
        for use_tc in (False, True):
            run, algorithm, workspace = fixture.flashinfer(use_tc)
            name = "flashinfer-tensor-cores" if use_tc else "flashinfer-cuda-cores"
            variants[name] = Variant(run, "attention", algorithm, "bf16", workspace)
        return variants

    choice, fallback = dispatch.pick(fixture.batch, max(fixture.lengths))
    run_bf16, algorithm, workspace = fixture.flashinfer(tensor_cores)
    variants["flashinfer-bf16"] = Variant(
        run_bf16, "attention", algorithm, "bf16", workspace,
    )
    variants["pageturn-dispatch"] = _mixed_schedule(fixture, choice, fallback=fallback)
    variants["pageturn-nonsplit"] = _mixed_schedule(fixture, DEFAULT_CHOICE)
    variants["triton-bf16"] = Variant(fixture.decode_bf16, "attention", "triton-paged-bf16", "bf16")
    variants["explicit-dequantized"] = Variant(
        fixture.decode_explicit, "attention", "triton-gather+torch-fp32-bmm",
        "int8/bf16", fixture.explicit.bytes,
    )
    split_choice = choice if choice.splits > 1 else DecodeChoice(4, 4, 64)
    variants["pageturn-split"] = _mixed_schedule(fixture, split_choice)
    split_workspace = fixture.partials(split_choice).nbytes
    variants["split-partials"] = Variant(
        lambda copy: fixture.decode_partials(copy, split_choice), "split-partials",
        "triton-partials", "int8/bf16", split_workspace, choice=split_choice,
    )
    variants["split-merge"] = Variant(
        lambda _: fixture.merge(split_choice), "split-merge",
        "triton-merge", "fp32-partials", split_workspace, choice=split_choice,
    )
    variants["pageturn-append"] = Variant(fixture.append, "append", "triton-append-bf16", "int8/bf16")
    events = fixture.seal_slots.numel()
    if events:
        variants["pageturn-seal"] = Variant(
            fixture.seal, "seal", "triton-seal-int8", "int8/bf16", seal_events=events,
        )

    fused = dispatch.fuse_append(fixture.batch, max(fixture.lengths))

    def pageturn_combined(copy):
        if not fused:
            fixture.append(copy)
        result = fixture.decode(copy, choice, fused=fused)
        fixture.seal(copy)
        return result

    def bf16_combined(copy):
        fixture.append_bf16(copy)
        return run_bf16(copy)

    variants["pageturn-combined"] = Variant(
        pageturn_combined, "combined", ("fused-" if fused else "") + "append+mixed-attention+conditional-seal",
        "int8/bf16", fixture.partials(choice).nbytes if choice.splits > 1 else 0,
        events, choice, fallback,
    )
    variants["flashinfer-bf16-combined"] = Variant(
        bf16_combined, "combined", f"append+{algorithm}", "bf16", workspace,
    )
    return variants


def _case_result(case, timing, config, tune, quick, dispatch, hardware, device):
    l2 = hardware["l2_bytes"]
    minimum = (2 * l2 + 1 if l2 else 128 * 1024**2) if case.mode == "rotating" else 0
    torch.cuda.reset_peak_memory_stats(device)
    fixture = KernelFixture(case.lengths, case.seed, case.layout, minimum, device, tune=tune)
    selected_mode = dispatch.flashinfer_tensor_cores
    tensor_cores = config.get("flashinfer_tensor_cores", True if selected_mode is None else selected_mode)
    variants = _variants(fixture, dispatch, tune, quick, tensor_cores)
    errors = {}
    startup = torch.cuda.Event(enable_timing=True)
    ready = torch.cuda.Event(enable_timing=True)
    startup.record()
    check_copies = (0, fixture.copies - 1) if fixture.copies > 1 else (0,)
    for name, variant in variants.items():
        if variant.operation not in {"attention", "combined"}:
            variant.run(0)
            continue
        bf16 = variant.cache_dtype == "bf16"
        expected = fixture.expected_bf16 if bf16 else fixture.expected_mixed
        metrics = defaultdict(float)
        for copy in check_copies:
            if variant.operation == "combined":
                fixture.poison_combined_destinations(copy, bf16=bf16)
            output = variant.run(copy)
            for key, value in _gate(output, expected).items():
                metrics[key] = max(metrics[key], value)
            if variant.operation == "combined":
                fixture.check_combined_destinations(copy, bf16=bf16)
        errors[name] = dict(metrics)
    ready.record()
    ready.synchronize()
    timing = _rotation_timing(timing, fixture.copies)
    samples = _cuda_times(variants, timing, fixture.copies)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    results = []
    for name, variant in variants.items():
        rounds = samples[name]
        is_baseline = variant.cache_dtype == "bf16"
        bytes_per_copy = fixture.bf16_live_bytes if is_baseline else fixture.int8_live_bytes
        allocated_copies = fixture.copies
        if variant.operation == "split-merge":
            allocated_copies = 1
            bytes_per_copy = variant.workspace
        elif variant.operation == "append":
            bytes_per_copy = fixture.batch * PAGE_BYTES_BF16 // P
        elif variant.operation == "seal":
            bytes_per_copy = variant.seal_events * (PAGE_BYTES_BF16 + PAGE_BYTES_INT8)
        elif variant.operation == "combined":
            bytes_per_copy += variant.seal_events * PAGE_BYTES_INT8
        timed_copies = min(allocated_copies, timing.rounds * timing.repetitions)
        baseline = (
            "flashinfer-bf16-combined" if variant.operation == "combined" else "flashinfer-bf16"
        )
        speedup = None
        if (
            baseline in samples and baseline != name
            and variant.operation in {"attention", "combined"}
        ):
            speedup = _paired_speedup(samples[baseline], rounds)
        results.append({
            "case_id": case.id, "suite": case.suite, "batch": len(case.lengths),
            "lengths": list(case.lengths), "page_size": P, "layout": case.layout,
            "seed": case.seed, "timing_mode": case.mode, "warmup": timing.warmup,
            "repetitions": timing.repetitions, "round_count": timing.rounds,
            "backend": name, "actual_algorithm": variant.algorithm,
            "operation": variant.operation, "cache_dtype": variant.cache_dtype,
            "scale_dtype": "fp32" if variant.cache_dtype == "int8/bf16" else None,
            "scale_axes": "K:page/head/channel,V:page/head/token" if variant.cache_dtype == "int8/bf16" else None,
            "seal_events_per_step": variant.seal_events,
            "working_set_bytes": bytes_per_copy * timed_copies, "working_set_copies": timed_copies,
            "allocated_working_set_copies": allocated_copies,
            "cache_arena_bytes": fixture.cache_bytes(is_baseline),
            "workspace_bytes": variant.workspace, "l2_bytes": l2,
            "fixture_peak_torch_allocated_bytes": peak_allocated,
            "fixture_peak_torch_reserved_bytes": peak_reserved,
            "median_us": statistics.median(rounds), "p95_us": _quantile(rounds, 0.95),
            "iqr_us": _quantile(rounds, 0.75) - _quantile(rounds, 0.25),
            "rounds_us": rounds, "paired_speedup_ci95": speedup,
            "fallback": variant.fallback, "status": "passed",
            "correctness": errors.get(name, "covered_by_kernel_tests"),
            "append_exact": True if variant.operation == "combined" else None,
            "seal_exact": True if variant.operation == "combined" and variant.seal_events else None,
            **(variant.choice._asdict() if variant.choice else {}),
        })
    return {
        "case_id": case.id, "records": results, "verification_us": startup.elapsed_time(ready) * 1000,
    }


def _read_cases(path: Path, expected_ids: set[str], *, timing: Timing | None = None) -> dict:
    if not path.exists():
        return {}
    cases = {}
    with path.open("rb+") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            terminated = line.endswith(b"\n")
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if terminated:
                    raise ValueError(f"Malformed kernel record at byte {position}") from error
                stream.truncate(position)
                break
            case_id = row.get("case_id") if isinstance(row, dict) else None
            if not isinstance(case_id, str) or case_id not in expected_ids:
                raise ValueError(f"Unexpected kernel case in resumed run: {case_id!r}")
            if case_id in cases:
                raise ValueError(f"Duplicate kernel case in resumed run: {case_id}")
            if row.get("status") != "unsupported_memory":
                records = row.get("records")
                if not isinstance(records, list) or not records:
                    raise ValueError(f"Cannot resume an incomplete kernel case: {case_id}")
                variants = set()
                for record in records:
                    _check_resume_measurement(record, case_id, variants, timing)
            if not terminated:
                stream.write(b"\n")
            cases[case_id] = row
    return cases


def _check_resume_measurement(record, case_id, variants, timing):
    if not isinstance(record, dict):
        raise TypeError(f"Invalid kernel measurement in resumed case: {case_id}")
    name = record.get("backend")
    rounds = record.get("rounds_us")
    if (
        record.get("case_id") != case_id or record.get("status") != "passed"
        or not isinstance(name, str) or name in variants
        or not isinstance(rounds, list) or not rounds or record.get("round_count") != len(rounds)
        or not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in rounds)
    ):
        raise ValueError(f"Invalid or duplicate kernel measurement in resumed case: {case_id}/{name}")
    if timing is not None and (
        record.get("round_count") != timing.rounds or record.get("warmup") != timing.warmup
        or type(record.get("repetitions")) is not int or record["repetitions"] < timing.repetitions
    ):
        raise ValueError(f"Incompatible timing settings in resumed kernel case: {case_id}/{name}")
    variants.add(name)


def _append(path, value):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value) + "\n")


def _write_summary(run_dir, latest, hardware, planned, quick, tune):
    rows = [row for value in latest.values() for row in value.get("records", ())]
    excluded = {"rounds_us", "correctness", "paired_speedup_ci95"}
    fields = list(dict.fromkeys(key for row in rows for key in row if key not in excluded))
    fields.extend(("max_absolute_error", "relative_l2", "speedup_median", "speedup_ci_low", "speedup_ci_high"))
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        for row in rows:
            columns = {key: value for key, value in row.items() if key not in excluded}
            if isinstance(row["correctness"], dict):
                columns.update(row["correctness"])
            if row["paired_speedup_ci95"]:
                for key, value in zip(fields[-3:], row["paired_speedup_ci95"], strict=True):
                    columns[key] = value
            writer.writerow(columns)
    passed = sum("records" in entry for entry in latest.values())
    summary = {
        "planned_cases": planned, "passed_cases": passed, "recorded_cases": len(latest),
        "operation_records": len(rows), "hardware": hardware, "quick": quick, "tune": tune,
    }
    report = [
        "# Isolated kernel results", "",
        f"Recorded {len(latest)} of {planned} planned cases. {passed} passed numerical checks.",
        f"The run contains {len(rows)} operation measurements on {hardware['device']}.",
        "",
        (
            "Each timed round uses CUDA events around preallocated eager launches. FlashInfer "
            "planning and pre-timing verification are outside steady-state timing. The split attention "
            "measurement includes partials and merge. The combined PageTurn measurement includes append "
            "and every required seal."
        ),
        "",
        "Paired intervals bootstrap the median of per-round ratios with 1,000 resamples.",
        (
            "Rotating timings visit every allocated replica and report the number of regions "
            "visited during timing. The split-merge row reuses a single compact partial-state buffer."
        ),
    ]
    if not tune:
        report.extend([
            "",
            (
                "Held-out page layouts reuse identical Q, K, and V projections for the same seed and shape. "
                "Before timing each combined operation, the harness poisons its append and seal destinations, "
                "then checks the appended BF16 values and, where applicable, exact INT8 codes and FP32 scales."
            ),
        ])
    if quick:
        report.extend(["", "Quick run. Its smaller case and timing settings are recorded in the raw output."])
    (run_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def _freeze_dispatch(path, latest, hardware, run_dir):
    choices = []
    ratios = []
    for case in latest.values():
        rows = case["records"]
        best = min(
            (row for row in rows if row["backend"].startswith("pageturn-")),
            key=lambda row: row["median_us"],
        )
        choices.append({
            key: best[key] for key in ("batch", "splits", "num_warps", "tile_tokens", "median_us")
        } | {"length": max(best["lengths"])})
        timings = {row["backend"]: row["median_us"] for row in rows}
        ratios.append(timings["flashinfer-tensor-cores"] / timings["flashinfer-cuda-cores"])
    document = {
        "schema": 1, "hardware": {key: value for key, value in hardware.items() if key != "l2_bytes"},
        "length_policy": "first ceiling for the active batch; unmatched shapes use the validated non-split default",
        "development_run": run_dir.as_posix(),
        "flashinfer_tensor_cores": statistics.geometric_mean(ratios) <= 1,
        "flashinfer_tensor_over_cuda_geomean": statistics.geometric_mean(ratios),
        "choices": sorted(choices, key=lambda row: (row["batch"], row["length"])),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".json.tmp")
    staging.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


@torch.inference_mode()
def run_kernel_suite(
    config_path: Path,
    run_dir: Path,
    *,
    tune: bool = False,
    dispatch_path: Path | None = None,
    quick: bool = False,
) -> dict:
    """Benchmark the selected suite and resume completed cases in the run directory."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["kernel_suite"]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "raw.jsonl"
    failures = run_dir / "failures.jsonl"
    failures.touch(exist_ok=True)
    cases = _make_cases(config, tune, quick)
    timing = Timing(**config["timing"]) if not quick else Timing(warmup=5, rounds=3, repetitions=10)
    latest = _read_cases(path, {case.id for case in cases}, timing=timing)
    device = torch.device("cuda", torch.cuda.current_device())
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    hardware = hardware_fingerprint(device) | {
        "l2_bytes": getattr(torch.cuda.get_device_properties(device), "L2_cache_size", None)
    }
    if dispatch_path is None:
        dispatch_path = DEFAULT_DISPATCH if tune else AUTO_DISPATCH
    dispatch = DecodeDispatch(device, Path(dispatch_path))
    try:
        for position, case in enumerate(cases, start=1):
            if case.id in latest:
                continue
            print(f"Kernels {position}/{len(cases)} {case.id}", flush=True)
            try:
                row = _case_result(case, timing, config, tune, quick, dispatch, hardware, device)
            except torch.OutOfMemoryError as error:
                row = {"case_id": case.id, "status": "unsupported_memory", "detail": str(error)}
                _append(failures, row)
                torch.cuda.empty_cache()
                if tune:
                    raise
            except Exception as error:
                _append(failures, {"case_id": case.id, "status": "failed", "detail": repr(error)})
                raise
            latest[case.id] = row
            _append(path, row)
    finally:
        torch.set_float32_matmul_precision(precision)
        summary = _write_summary(run_dir, latest, hardware, len(cases), quick, tune)
    if tune and not quick:
        _freeze_dispatch(Path(dispatch_path), latest, hardware, run_dir)
    return summary
