#!/usr/bin/env python3
"""Summarize the four release Nsight Systems SQLite captures without a GPU."""

import argparse
import hashlib
import json
import math
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

CASES = {
    "batch1-short": (1, 511, 1),
    "batch1-long": (1, 8191, 16),
    "batch8-long": (8, 8191, 16),
    "sealing-boundary": (1, 64, 1),
}
OWNERS = {"FlashInfer step": "flashinfer-bf16", "PageTurn step": "pageturn-int8"}
KERNELS = """
SELECT k.start, k.end, k.deviceId, k.contextId, k.streamId,
       k.correlationId, k.globalPid, short.value AS short_name, full.value AS full_name,
       k.registersPerThread, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
       k.staticSharedMemory, k.dynamicSharedMemory, k.sharedMemoryExecuted,
       k.localMemoryPerThread, k.localMemoryTotal
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
JOIN StringIds AS short ON short.id = k.shortName
JOIN StringIds AS full ON full.id = k.demangledName
ORDER BY k.start
"""
RUNTIME = """
SELECT r.start, r.end, r.globalTid, r.correlationId, r.returnValue, s.value AS name
FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
JOIN StringIds AS s ON s.id = r.nameId
ORDER BY r.start
"""
NVTX = """
SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS label
FROM NVTX_EVENTS AS n
LEFT JOIN StringIds AS s ON s.id = n.textId
WHERE COALESCE(n.text, s.value) IN ('FlashInfer step', 'PageTurn step')
ORDER BY n.start
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stats_us(values):
    if not values:
        return None
    return {
        "count": len(values),
        "min_us": min(values) / 1000,
        "median_us": statistics.median(values) / 1000,
        "max_us": max(values) / 1000,
        "total_us": sum(values) / 1000,
    }


def union_ns(intervals):
    if not intervals:
        return 0
    ordered = sorted(intervals)
    left, right = ordered[0]
    covered = 0
    for start, end in ordered[1:]:
        if start <= right:
            right = max(right, end)
        else:
            covered += right - left
            left, right = start, end
    return covered + right - left


def timeline(launches):
    intervals = [(row["gpu_start_ns"], row["gpu_end_ns"]) for row in launches]
    start, end = min(left for left, _ in intervals), max(right for _, right in intervals)
    span = end - start
    busy = union_ns(intervals)
    return {
        "start_ns": start, "end_ns": end, "span_us": span / 1000,
        "kernel_busy_us": busy / 1000, "gaps_without_traced_kernel_us": (span - busy) / 1000,
        "traced_kernel_busy_fraction": busy / span,
    }


def geometry(row):
    grid = tuple(row[f"grid{axis}"] for axis in "XYZ")
    block = tuple(row[f"block{axis}"] for axis in "XYZ")
    return {
        "grid_xyz": grid,
        "block_xyz": block,
        "grid_blocks": math.prod(grid),
        "threads_per_block": math.prod(block),
        "registers_per_thread": row["registersPerThread"],
        "static_shared_bytes_per_block": row["staticSharedMemory"],
        "dynamic_shared_bytes_per_block": row["dynamicSharedMemory"],
        "driver_shared_memory_executed_bytes": row["sharedMemoryExecuted"],
        "local_bytes_per_thread": row["localMemoryPerThread"],
        "cupti_local_memory_total_bytes": row["localMemoryTotal"],
    }


def worker_metadata(path, case):
    batch, length, splits = CASES[case]
    fallback = {"case": case, "batch": batch, "length": length, "dispatch": {"splits": splits},
                "seal_events_per_step": int(length % 64 == 0) * batch, "profile_repetitions": 10}
    if not path.is_file():
        return fallback, "release case definition"
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith('{"case":'):
            metadata = json.loads(line)
            require((metadata["case"], metadata["batch"], metadata["length"]) == (case, batch, length),
                    "worker log does not match the release case")
            require(metadata["seal_events_per_step"] == fallback["seal_events_per_step"],
                    "worker log does not match the expected seal count")
            return metadata, path.name
    return fallback, "release case definition"


def counter_status(path):
    if not path.is_file():
        return {"status": "log_missing"}
    contents = path.read_text(encoding="utf-8", errors="replace")
    if "ERR_NVGPUCTRPERM" in contents:
        return {"status": "permission_denied", "error": "ERR_NVGPUCTRPERM", "log": path.name}
    if "==PROF== Report:" in contents and "==ERROR==" not in contents and path.with_suffix(".ncu-rep").is_file():
        return {"status": "captured", "log": path.name}
    return {"status": "not_analyzed", "log": path.name}


def index_launches(kernels, runtime, ranges):
    by_correlation = defaultdict(list)
    for row in runtime:
        by_correlation[row["correlationId"]].append(row)
    per_range = [[] for _ in ranges]
    used_calls = set()
    for kernel in kernels:
        correlation = kernel["correlationId"]
        candidates = by_correlation[correlation]
        if len(candidates) > 1 and kernel["globalPid"] is not None:
            # Nsight serializes process identity in the high bits of globalTid.
            candidates = [row for row in candidates if row["globalTid"] is not None
                          and row["globalTid"] >> 24 == kernel["globalPid"] >> 24]
        require(len(candidates) == 1, f"kernel correlation {correlation} has {len(candidates)} CUDA API matches")
        host = candidates[0]
        require(host["returnValue"] == 0 and "Launch" in host["name"] and host["end"] >= host["start"],
                f"invalid CUDA launch API for kernel correlation {correlation}")
        owners = [i for i, item in enumerate(ranges)
                  if item["globalTid"] == host["globalTid"] and item["start"] <= host["start"]
                  and host["end"] <= item["end"]]
        require(len(owners) == 1, f"kernel correlation {correlation} matches {len(owners)} NVTX ranges")
        require(kernel["end"] > kernel["start"], f"nonpositive kernel duration for {correlation}")
        launch = {
            "name": kernel["short_name"], "demangled_name": kernel["full_name"],
            "correlation_id": correlation, "cuda_api": host["name"],
            "thread": host["globalTid"], "device": kernel["deviceId"],
            "context": kernel["contextId"], "stream": kernel["streamId"],
            "host_start_ns": host["start"], "host_end_ns": host["end"],
            "gpu_start_ns": kernel["start"], "gpu_end_ns": kernel["end"],
            **geometry(kernel),
        }
        require(launch["grid_blocks"] > 0 and launch["threads_per_block"] > 0
                and min(*launch["grid_xyz"], *launch["block_xyz"]) > 0, "invalid launch dimensions")
        per_range[owners[0]].append(launch)
        used_calls.add((correlation, host["globalTid"], host["start"]))
    unpaired = [
        row["name"] for row in runtime
        if (row["correlationId"], row["globalTid"], row["start"]) not in used_calls
    ]
    require(not any("Launch" in item for item in unpaired), "CUDA launch API without a recorded kernel")
    return per_range, dict(Counter(unpaired))


def step_metrics(nvtx, launches, index, previous):
    ordered = sorted(launches, key=lambda launch: launch["host_start_ns"])
    api_intervals = [(row["host_start_ns"], row["host_end_ns"]) for row in ordered]
    api_busy = union_ns(api_intervals)
    left, right = nvtx["start"], nvtx["end"]
    return {
        "backend": OWNERS[nvtx["label"]],
        "paired_step": index // 2 + 1,
        "nvtx_start_ns": left,
        "nvtx_end_ns": right,
        "nvtx_submit_wall_us": (right - left) / 1000,
        "cuda_launch_api_union_wall_us": api_busy / 1000,
        "nvtx_wall_outside_recorded_launch_api_us": (right - left - api_busy) / 1000,
        "head_before_first_launch_api_us": (api_intervals[0][0] - left) / 1000,
        "tail_after_last_launch_api_us": (right - api_intervals[-1][1]) / 1000,
        "between_launch_api_gap_us": [
            (second[0] - first[1]) / 1000 for first, second in pairwise(api_intervals)
        ],
        "gap_from_previous_nvtx_range_us": (left - previous["end"]) / 1000 if previous else None,
        "device_timeline": timeline(launches),
        "launches": launches,
    }


def validate_steps(ranges, matched, meta):
    repetitions = meta["profile_repetitions"]
    require(repetitions > 0 and [row["label"] for row in ranges] == list(OWNERS) * repetitions,
            "unexpected NVTX count or baseline/candidate order")
    require(all(row["end"] is not None and row["end"] > row["start"] for row in ranges), "invalid NVTX range")
    require(all(first["end"] <= second["start"] for first, second in pairwise(ranges)),
            "overlapping submission ranges")
    page_turn = [] if meta.get("fused_append") else ["_append"]
    page_turn.append("_decode_grouped" if meta["dispatch"].get("grouped") else "_decode_paged")
    splits = meta["dispatch"]["splits"]
    if splits > 1:
        page_turn.append("_merge")
    if meta["seal_events_per_step"]:
        page_turn.append("_pack")
    flashinfer = ["_append", "BatchPrefillWithPagedKVCacheKernel"]
    observed_baseline = None
    for nvtx, launches in zip(ranges, matched, strict=True):
        names = [row["name"] for row in launches]
        host_names = [row["name"] for row in sorted(launches, key=lambda row: row["host_start_ns"])]
        require(names == host_names, "device kernel order differs from host launch order")
        if nvtx["label"] == "FlashInfer step":
            require(names in (flashinfer, [*flashinfer, "PersistentVariableLengthMergeStatesKernel"]),
                    f"unexpected FlashInfer kernel sequence: {names}")
            observed_baseline = observed_baseline or names
            require(names == observed_baseline, "FlashInfer kernel sequence changed within capture")
        else:
            require(names == page_turn, f"unexpected PageTurn kernel sequence: {names}")
            decode = launches[0 if meta.get("fused_append") else 1]
            grid = (splits, 2, meta["batch"]) if meta["dispatch"].get("grouped") else (meta["batch"], 12, splits)
            require(decode["grid_xyz"] == grid, "PageTurn grid differs from the selected schedule")
            if not meta.get("fused_append"):
                require(launches[0]["grid_xyz"] == (meta["batch"], 2, 1), "unexpected BF16 append grid")
            if meta["seal_events_per_step"]:
                require(launches[-1]["grid_xyz"] == (meta["seal_events_per_step"], 2, 2),
                        "unexpected seal grid")
    return {"nvtx_ranges": len(ranges), "paired_steps": repetitions,
            "kernel_names_by_step": {"flashinfer-bf16": observed_baseline, "pageturn-int8": page_turn},
            "status": "passed"}


def kernel_summary(steps):
    grouped = defaultdict(list)
    for step in steps:
        for launch in step["launches"]:
            grouped[step["backend"], launch["name"], launch["demangled_name"],
                    launch["grid_xyz"], launch["block_xyz"]].append(launch)
    rows = []
    for (backend, name, full_name, _, _), launches in grouped.items():
        static_fields = {key: launches[0][key] for key in GEOMETRY_FIELDS}
        require(all(all(row[key] == value for key, value in static_fields.items()) for row in launches),
                f"launch resources changed for {name} in {backend}")
        rows.append({
            "backend": backend,
            "name": name,
            "demangled_name": full_name,
            **static_fields,
            "launch_count": len(launches),
            "device_time": stats_us([row["gpu_end_ns"] - row["gpu_start_ns"] for row in launches]),
            "host_launch_api_time": stats_us([row["host_end_ns"] - row["host_start_ns"] for row in launches]),
            "gpu_start_minus_api_end": stats_us([row["gpu_start_ns"] - row["host_end_ns"] for row in launches]),
        })
    return rows


GEOMETRY_FIELDS = (
    "grid_xyz", "block_xyz", "grid_blocks", "threads_per_block", "registers_per_thread",
    "static_shared_bytes_per_block", "dynamic_shared_bytes_per_block", "driver_shared_memory_executed_bytes",
    "local_bytes_per_thread", "cupti_local_memory_total_bytes",
)


def host_summary(steps):
    result = {}
    for owner in OWNERS.values():
        owned = [step for step in steps if step["backend"] == owner]
        result[owner] = {}
        for field in ("nvtx_submit_wall_us", "cuda_launch_api_union_wall_us",
                      "nvtx_wall_outside_recorded_launch_api_us", "head_before_first_launch_api_us",
                      "tail_after_last_launch_api_us", "gap_from_previous_nvtx_range_us"):
            values = [round(step[field] * 1000) for step in owned if step[field] is not None]
            result[owner][field.removesuffix("_us")] = stats_us(values)
        gaps = [round(gap * 1000) for step in owned for gap in step["between_launch_api_gap_us"]]
        result[owner]["between_launch_api_gap"] = stats_us(gaps)
    return result


def analyze(path, case):
    require(path.is_file(), f"missing capture: {path}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        kernels = list(db.execute(KERNELS))
        runtime = list(db.execute(RUNTIME))
        ranges = list(db.execute(NVTX))
        hardware = [dict(row) for row in db.execute(
            "SELECT id, name, smCount, computeMajor, computeMinor, l2CacheSize FROM TARGET_INFO_GPU"
        )]
    require(kernels and runtime and ranges, "missing CUDA kernels, runtime launches or NVTX ranges")
    meta, source = worker_metadata(path.with_suffix(".log"), case)
    matched, unpaired = index_launches(kernels, runtime, ranges)
    validation = validate_steps(ranges, matched, meta)
    launches = [row for group in matched for row in group]
    require(len({(row["device"], row["context"], row["stream"]) for row in launches}) == 1,
            "expected a single device, CUDA context and stream")
    steps = [step_metrics(nvtx, group, i, ranges[i - 1] if i else None)
             for i, (nvtx, group) in enumerate(zip(ranges, matched, strict=True))]
    return {
        "case": case, "database": path.name, "database_sha256": digest(path),
        "metadata": meta, "metadata_source": source,
        "gpu": hardware,
        "nsight_compute": counter_status(path.parent / f"{case}-ncu.log"),
        "validation": validation,
        "launch_count": len(launches),
        "cuda_apis_without_kernel": unpaired,
        "device_timeline": timeline(launches),
        "per_kernel": kernel_summary(steps),
        "host_summary_by_backend": host_summary(steps),
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/results/profiles/release"))
    parser.add_argument("--output", type=Path, help="Defaults to timeline.json in the run directory")
    args = parser.parse_args()
    output = args.output or args.run_dir / "timeline.json"
    if output.suffix.lower() != ".json":
        parser.error("--output must be a JSON file")
    try:
        profiles = []
        for case in CASES:
            try:
                profiles.append(analyze(args.run_dir / f"{case}-nsys.sqlite", case))
            except (ValueError, KeyError, sqlite3.Error, OSError) as error:
                raise ValueError(f"{case}: {error}") from error
        result = {
            "schema": 1,
            "source": "Nsight Systems SQLite, opened read-only",
            "method": {
                "correlation": "CUDA API correlation ID and same-thread NVTX containment",
                "device_timeline": (
                    "Union of traced kernel intervals divided by the span from the first kernel start "
                    "to the last kernel end. It measures the fraction of time with a traced kernel "
                    "in flight, not achieved SM occupancy, bandwidth, or GPU-wide utilization."
                ),
                "host_timeline": (
                    "NVTX ranges represent host submission. API and between-call intervals are wall "
                    "time with profiling overhead. The outside-API remainder includes Python and "
                    "other work, and does not isolate NVTX instrumentation cost."
                ),
                "queue": (
                    "The signed GPU-start minus API-end interval captures queueing or overlap with the "
                    "host call. Host launch API wall time is a separate field."
                ),
                "resources": (
                    "Registers and memory fields are CUPTI launch metadata. localMemoryTotal is kept "
                    "as reported by CUPTI. Spills and memory transactions require different metrics."
                ),
            },
            "profiles": profiles,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Profile analysis failed: {error}\n")
    print(f"Wrote {output} from {len(profiles)} validated captures.")


if __name__ == "__main__":
    main()
