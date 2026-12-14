#!/usr/bin/env python3
"""Import completed Nsight Compute reports and reconcile them with Nsight Systems."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile

CASES = ("batch1-short", "batch1-long", "batch8-long", "sealing-boundary")
NVTX_LABELS = {"flashinfer-bf16": "FlashInfer step", "pageturn-int8": "PageTurn step"}
METRICS = {
    "achieved_occupancy_pct": ("sm__warps_active.avg.pct_of_peak_sustained_active", "%"),
    "sm_throughput_pct": ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    "memory_throughput_pct": ("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    "dram_throughput_pct": ("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    "dram_bytes_per_second": ("dram__bytes.sum.per_second", "byte/s"),
    "dram_read_bytes": ("dram__bytes_op_read.sum", "byte"),
    "dram_write_bytes": ("dram__bytes_op_write.sum", "byte"),
    "registers_per_thread": ("launch__registers_per_thread", "register/thread"),
    "local_load_sectors": ("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", "sector"),
    "local_store_sectors": ("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", "sector"),
    "register_spill_instructions": ("sass__inst_executed_register_spilling", "inst"),
    "register_spill_local_read_bytes": ("sass__inst_executed_register_spilling_mem_local_op_read", "byte"),
    "register_spill_local_write_bytes": ("sass__inst_executed_register_spilling_mem_local_op_write", "byte"),
    "register_spill_shared_read_bytes": ("sass__inst_executed_register_spilling_mem_shared_op_read", "byte"),
    "register_spill_shared_write_bytes": ("sass__inst_executed_register_spilling_mem_shared_op_write", "byte"),
}
METRIC_ALIASES = {
    "dram_read_bytes": ("dram__bytes_read.sum",),
    "dram_write_bytes": ("dram__bytes_write.sum",),
}
UNAVAILABLE = {"", "-", "N/A", "n/a", "nan", "(not collected)"}
REQUIRED_METRICS = {
    "achieved_occupancy_pct", "sm_throughput_pct", "memory_throughput_pct", "registers_per_thread",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_raw(ncu, report):
    process = subprocess.run(
        [
            ncu, "--import", str(report), "--page", "raw", "--csv", "--print-units", "base",
            "--print-kernel-base", "function",
        ],
        check=False, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "LC_ALL": "C"},
    )
    if process.returncode:
        detail = (process.stderr or process.stdout).strip()
        raise ValueError(f"Nsight Compute import exited {process.returncode}: {detail}")
    rows = [row for row in csv.reader(io.StringIO(process.stdout)) if row]
    header_at = next(
        (i for i, row in enumerate(rows) if row[0] == "ID" and "Kernel Name" in row), None,
    )
    require(header_at is not None and len(rows) > header_at + 2, "import contains no raw kernel rows")
    header, raw_units = rows[header_at : header_at + 2]
    require(len(set(header)) == len(header), "duplicate raw CSV metric columns")
    require(len(header) == len(raw_units) and not raw_units[0], "raw CSV unit row is missing")
    units = dict(zip(header, raw_units, strict=True))
    kernels = [dict(zip(header, row, strict=True)) for row in rows[header_at + 2 :]]
    return units, kernels


def numeric_metric(row, raw_units, key):
    primary, unit = METRICS[key]
    names = (primary, *METRIC_ALIASES.get(key, ()))
    source = next((name for name in names if row.get(name, "").strip() not in UNAVAILABLE), None)
    if source is None:
        return None
    raw_value = row[source].strip()
    require(raw_units[source] == unit, f"unexpected raw unit for {source}: {raw_units[source]!r}")
    try:
        value = Decimal(raw_value.replace(",", ""))
    except InvalidOperation as error:
        raise ValueError(f"invalid raw value for {source}: {raw_value!r}") from error
    require(value.is_finite() and value >= 0, f"non-finite or negative raw value for {source}")
    if unit in ("%", "byte/s"):
        return float(value)
    require(value == value.to_integral_value(), f"fractional count for {source}")
    return int(value)


def dimensions(value):
    match = re.fullmatch(r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", value)
    require(match is not None, f"invalid launch dimensions: {value!r}")
    axes = [int(size) for size in match.groups()]
    require(min(axes) > 0, f"nonpositive launch dimensions: {value!r}")
    return axes


def expected_launches(trace):
    require(trace["validation"]["status"] == "passed", "Nsight Systems timeline failed validation")
    pair = [step for step in trace["steps"] if step["paired_step"] == 1]
    require([step["backend"] for step in pair] == list(NVTX_LABELS), "no ordered baseline/candidate pair in timeline")
    return [(step["backend"], launch) for step in pair for launch in step["launches"]]


def analyze_case(run_dir, case, trace, ncu):
    report = run_dir / f"{case}-ncu.ncu-rep"
    log = run_dir / f"{case}-ncu.log"
    if log.is_file() and "ERR_NVGPUCTRPERM" in log.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("ERR_NVGPUCTRPERM in Nsight Compute log")
    require(report.is_file() and report.stat().st_size > 0, f"missing counter report {report.name}")
    raw_units, rows = import_raw(ncu, report)
    expected = expected_launches(trace)
    require(len(rows) == len(expected) > 0, f"expected {len(expected)} profiled kernels, imported {len(rows)}")
    nvtx_columns = [name for name in raw_units if "Push/Pop_Range" in name]
    require(len(nvtx_columns) == 1, "raw CSV does not identify NVTX push/pop attribution")
    nvtx_column = nvtx_columns[0]
    cc = ".".join(map(str, trace["metadata"]["hardware"]["compute_capability"]))
    kernels = []
    contexts = set()
    for launch_id, (row, (backend, launch)) in enumerate(zip(rows, expected, strict=True)):
        name = row["Kernel Name"]
        grid, block = dimensions(row["Grid Size"]), dimensions(row["Block Size"])
        require(int(row["ID"]) == launch_id, f"unexpected raw launch ID {row['ID']!r}")
        require(
            (name, grid, block) == (launch["name"], launch["grid_xyz"], launch["block_xyz"]),
            f"launch {launch_id} differs from Nsight Systems: {name} {grid} {block}",
        )
        nvtx = row[nvtx_column]
        require(f":{NVTX_LABELS[backend]}:" in nvtx, f"launch {launch_id} has wrong or missing NVTX attribution")
        require(row["CC"] == cc and int(row["Device"]) == launch["device"], "counter and timeline devices differ")
        contexts.add((row["Device"], row["Context"], row["Stream"], row["Process ID"]))
        metrics = {key: numeric_metric(row, raw_units, key) for key in METRICS}
        missing = sorted(key for key in REQUIRED_METRICS if metrics[key] is None)
        require(not missing, f"launch {launch_id} lacks required counters: {', '.join(missing)}")
        require(metrics["registers_per_thread"] == launch["registers_per_thread"],
                f"launch {launch_id} register count differs from Nsight Systems")
        kernels.append({
            "launch_id": launch_id,
            "backend": backend,
            "name": name,
            "grid_xyz": grid,
            "block_xyz": block,
            "metrics": metrics,
        })
    require(len(contexts) == 1, "counter capture contains multiple CUDA contexts or streams")
    return {
        "case": case,
        "batch": trace["metadata"]["batch"],
        "visible_length": trace["metadata"]["length"],
        "report": report.name,
        "report_sha256": digest(report),
        "launch_count": len(kernels),
        "validation": {"status": "passed", "timeline_pair": 1, "nvtx_match": True, "geometry_match": True},
        "available_metric_columns": {
            key: [name for name in (primary, *METRIC_ALIASES.get(key, ())) if name in raw_units]
            for key, (primary, _) in METRICS.items()
        },
        "missing_optional_metrics": [
            key for key in METRICS if key not in REQUIRED_METRICS and any(row["metrics"][key] is None for row in kernels)
        ],
        "kernels": kernels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, help="Defaults to timeline.json in the run directory")
    args = parser.parse_args()
    run_dir = args.run_dir
    timeline = args.timeline or run_dir / "timeline.json"
    try:
        ncu = shutil.which("ncu")
        if ncu is None:
            ncu = "/usr/local/cuda/bin/ncu"
        traces = json.loads(timeline.read_text(encoding="utf-8"))["profiles"]
        by_case = {trace["case"]: trace for trace in traces}
        require(len(by_case) == len(traces) and set(by_case) == set(CASES),
                "timeline must contain the four unique release captures")
        profiles = []
        for case in CASES:
            try:
                profiles.append(analyze_case(run_dir, case, by_case[case], ncu))
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{case}: {error}") from error
        summary = {
            "schema": 1,
            "source": "Nsight Compute imported raw CSV in base units",
            "timeline_sha256": digest(timeline),
            "metric_definitions": {
                key: {
                    "ncu_name": source, "aliases": METRIC_ALIASES.get(key, ()),
                    "unit": unit, "required": key in REQUIRED_METRICS,
                }
                for key, (source, unit) in METRICS.items()
            },
            "profiles": profiles,
        }
        output = run_dir / "counters.json"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Counter analysis failed: {error}\n")
    print(f"Wrote {output} from {len(profiles)} validated Nsight Compute captures.")


if __name__ == "__main__":
    main()
