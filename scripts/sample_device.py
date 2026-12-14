#!/usr/bin/env python3
"""Run a PageTurn command and sample device-wide NVIDIA telemetry beside its results."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from threading import Thread
from time import monotonic
from uuid import uuid4

RUN_DIRECTORY_PREFIX = "Run directory "
FIELDS = (
    ("timestamp", "gpu_timestamp", str),
    ("index", "gpu_index", int),
    ("memory.used", "memory_used_mib", float),
    ("memory.total", "memory_total_mib", float),
    ("power.draw", "power_draw_w", float),
    ("clocks.current.graphics", "graphics_clock_mhz", float),
    ("clocks.current.sm", "sm_clock_mhz", float),
    ("clocks.current.memory", "memory_clock_mhz", float),
    ("utilization.gpu", "gpu_utilization_percent", float),
    ("temperature.gpu", "gpu_temperature_c", float),
)


def _sample(line: str) -> dict:
    values = next(csv.reader([line], skipinitialspace=True))
    if len(values) != len(FIELDS):
        return {"event": "sampler_diagnostic", "message": line}
    result = {"event": "sample"}
    for column, (_, name, cast) in zip(values, FIELDS, strict=True):
        value = column.strip()
        try:
            missing = value.startswith("[") or value.lower() in {"", "n/a", "not supported", "not available"}
            result[name] = None if missing else cast(value)
        except ValueError:
            return {"event": "sampler_diagnostic", "message": line}
    return result


def _emit(stream, series: str, **fields) -> None:
    print(
        json.dumps(
            {
                "series_id": series,
                "sampled_at_utc": datetime.now(UTC).isoformat(),
                "monotonic_seconds": monotonic(),
                **fields,
            }
        ),
        file=stream,
        flush=True,
    )


def _start_sampler(path: Path, gpu: str, interval_ms: int) -> tuple[subprocess.Popen, Thread] | None:
    output = path / "device-telemetry.jsonl"
    try:
        stream = output.open("a", encoding="utf-8")
    except OSError as exc:
        print(f"Could not write device telemetry to {output}: {exc}", file=sys.stderr)
        return None
    series = uuid4().hex
    _emit(stream, series, event="sampler_started", gpu=gpu, interval_ms=interval_ms)
    command = [
        "nvidia-smi",
        f"--id={gpu}",
        "--query-gpu=" + ",".join(field for field, _, _ in FIELDS),
        "--format=csv,noheader,nounits",
        f"--loop-ms={interval_ms}",
    ]
    if line_buffer := shutil.which("stdbuf"):
        command[:0] = [line_buffer, "-oL"]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except OSError as exc:
        _emit(stream, series, event="sampler_error", message=str(exc))
        stream.close()
        return None

    def record_samples() -> None:
        with stream:
            for raw in process.stdout:
                if line := raw.strip():
                    _emit(stream, series, **_sample(line))
            _emit(stream, series, event="sampler_stopped", sampler_return_code=process.wait())

    thread = Thread(target=record_samples, name="nvidia-smi", daemon=True)
    thread.start()
    return process, thread


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0", help="NVIDIA GPU index or UUID (default 0)")
    parser.add_argument("--interval-ms", default=1000, type=int, help="Polling interval (default 1000)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to run, usually after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.interval_ms < 1:
        parser.error("Provide a command and a positive sampling interval")

    sampler = None
    saw_run_dir = False
    try:
        command_process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, bufsize=1)
    except OSError as exc:
        print(f"Could not start {command[0]}: {exc}", file=sys.stderr)
        return 127
    with command_process:
        try:
            for line in command_process.stdout:
                print(line, end="", flush=True)
                if not saw_run_dir and line.startswith(RUN_DIRECTORY_PREFIX):
                    saw_run_dir = True
                    run_dir = Path(line.rstrip("\r\n").removeprefix(RUN_DIRECTORY_PREFIX))
                    sampler = _start_sampler(run_dir, args.gpu, args.interval_ms)
            result = command_process.wait()
        except KeyboardInterrupt:
            if command_process.poll() is None:
                command_process.terminate()
            result = 130
        finally:
            if sampler is not None:
                process, thread = sampler
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                thread.join()
    if not saw_run_dir:
        print("PageTurn did not report a run directory. No telemetry sidecar was created.", file=sys.stderr)
    return 128 - result if result < 0 else result


if __name__ == "__main__":
    raise SystemExit(main())
