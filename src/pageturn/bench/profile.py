"""Collect isolated cache-step Nsight profiles on four fixed workloads."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from pageturn.kernels.dispatch import DecodeDispatch, hardware_fingerprint

from .kernel_fixture import KernelFixture

PROFILES = {
    "batch1-short": (1, 511),
    "batch1-long": (1, 8191),
    "batch8-long": (8, 8191),
    "sealing-boundary": (1, 64),
}
SECTIONS = ("LaunchStats", "Occupancy", "SpeedOfLight", "MemoryWorkloadAnalysis", "SourceCounters")


@torch.inference_mode()
def worker(name: str, repetitions: int) -> None:
    batch, length = PROFILES[name]
    device = torch.device("cuda", torch.cuda.current_device())
    fixture = KernelFixture((length,) * batch, 17, "random", 0, device, tune=True)
    dispatch = DecodeDispatch(device)
    choice, fallback = dispatch.pick(batch, length)
    fused = dispatch.fuse_append(batch, length)
    tensor_cores = True if dispatch.flashinfer_tensor_cores is None else dispatch.flashinfer_tensor_cores
    baseline, baseline_algorithm, baseline_workspace = fixture.flashinfer(tensor_cores)

    def baseline_step():
        fixture.append_bf16(0)
        return baseline(0)

    def candidate_step():
        if not fused:
            fixture.append(0)
        output = fixture.decode(0, choice, fused=fused)
        fixture.seal(0)
        return output

    torch.testing.assert_close(
        candidate_step(),
        fixture.expected_mixed,
        rtol=2e-2,
        atol=2e-3,
    )
    torch.testing.assert_close(
        baseline_step(),
        fixture.expected_bf16.bfloat16(),
        rtol=2e-2,
        atol=2e-3,
    )
    for _ in range(20):
        baseline_step()
        candidate_step()
    torch.cuda.synchronize()

    print(
        json.dumps(
            {
                "case": name,
                "batch": batch,
                "length": length,
                "seed": 17,
                "layout": "random",
                "hardware": hardware_fingerprint(device),
                "dispatch": choice._asdict(),
                "fused_append": fused,
                "dispatch_fallback": fallback,
                "flashinfer_algorithm": baseline_algorithm,
                "flashinfer_tensor_cores": tensor_cores,
                "flashinfer_workspace_bytes": baseline_workspace,
                "seal_events_per_step": fixture.seal_slots.numel(),
                "warmup": 20,
                "profile_repetitions": repetitions,
            }
        ),
        flush=True,
    )

    torch.cuda.profiler.start()
    try:
        for _ in range(repetitions):
            with torch.cuda.nvtx.range("FlashInfer step"):
                baseline_step()
            with torch.cuda.nvtx.range("PageTurn step"):
                candidate_step()
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


def _binary(name):
    from_path = shutil.which(name)
    if from_path:
        return from_path
    toolkit = Path("/usr/local/cuda/bin") / name
    if toolkit.is_file():
        return str(toolkit)
    raise FileNotFoundError(f"{name} is unavailable on PATH or under /usr/local/cuda/bin")


def _command(tool, case, output):
    binary = _binary(tool)
    worker_args = [
        sys.executable,
        "-m",
        "pageturn.bench.profile",
        "_worker",
        "--case",
        case,
        "--repetitions",
        "10" if tool == "nsys" else "1",
    ]
    if tool == "nsys":
        return [
            binary,
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "--discard-environment=true",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--output",
            str(output),
            *worker_args,
        ]
    sections = [item for section in SECTIONS for item in ("--section", section)]
    return [
        binary,
        "--profile-from-start",
        "off",
        "--nvtx",
        "--nvtx-include",
        "PageTurn step/",
        "--nvtx-include",
        "FlashInfer step/",
        "--export",
        str(output),
        "--metrics",
        (
            "dram__bytes_op_read.sum,dram__bytes_op_write.sum,"
            "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"
        ),
        *sections,
        *worker_args,
    ]


def _capture_status(tool, binary, report, log, stats, case):
    if not report.is_file() or not report.stat().st_size:
        return "No nonempty report"
    if not log.is_file():
        return "Capture log is missing"
    output = log.read_text(encoding="utf-8", errors="replace")
    if tool == "ncu":
        for error in ("ERR_NVGPUCTRPERM", "No kernels were profiled", "==ERROR=="):
            if error in output:
                return error
        command = [binary, "--import", str(report), "--page", "details", "--csv"]
    else:
        command = [
            binary,
            "stats",
            "--report",
            "cuda_api_sum,cuda_gpu_kern_sum,nvtx_sum",
            "--format",
            "csv",
            str(report),
        ]
    with stats.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        return f"Profiler import failed with exit code {result.returncode}"
    table = stats.read_text(encoding="utf-8", errors="replace")
    # FlashInfer still launches a separate append when PageTurn forwards the new row.
    metadata = next((json.loads(line) for line in output.splitlines() if line.startswith('{"case":')), {})
    grouped = metadata.get("dispatch", {}).get("grouped", False)
    required = ["_decode_grouped" if grouped else "_decode_paged", "_append"]
    if case == "sealing-boundary":
        required.append("_pack")
    if tool == "nsys":
        required.extend(["FlashInfer step", "PageTurn step"])
    else:
        required.extend(["Occupancy", "Launch Statistics"])
    missing = [name for name in required if name not in table]
    if missing:
        return f"Missing captured kernels or sections: {missing}"
    return None


def collect(tools, cases, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = run_dir / "profile.json"
    previous = json.loads(meta.read_text()) if meta.is_file() else []
    results = {(r["case"], r["tool"]): r for r in previous}
    for name in cases:
        for tool in tools:
            prefix = run_dir / f"{name}-{tool}"
            extension = ".nsys-rep" if tool == "nsys" else ".ncu-rep"
            report = prefix.with_suffix(extension)
            log = prefix.with_suffix(".log")
            stats = prefix.with_suffix(".stats.csv")
            record = {
                "tool": tool,
                "case": name,
                "report": str(report),
                "log": str(log),
                "stats": str(stats),
                "status": "failed",
            }
            results[name, tool] = record
            try:
                command = _command(tool, name, prefix)
                record["command"] = command
                reuse = report.exists()
                if not reuse:
                    print(f"Profiling {name} with {tool} in {run_dir}", flush=True)
                    with log.open("w", encoding="utf-8") as output:
                        process = subprocess.run(
                            command, stdout=output, stderr=subprocess.STDOUT, check=False
                        )
                    record["exit_code"] = process.returncode
                    if process.returncode:
                        record["detail"] = f"Profiler exited with {process.returncode}. See {log}."
                        continue
                problem = _capture_status(tool, command[0], report, log, stats, name)
                if problem:
                    record["detail"] = problem
                else:
                    record["status"] = "existing" if reuse else "passed"
            except OSError as error:
                record["detail"] = str(error)
            finally:
                print(f"{tool} {name} {record['status']} {record.get('detail', '')}", flush=True)
                meta.write_text(json.dumps(list(results.values()), indent=2) + "\n", encoding="utf-8")
    return int(any(row["status"] == "failed" for row in results.values()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    profile = commands.add_parser("collect")
    profile.add_argument("--tool", choices=("nsys", "ncu", "both"), default="both")
    profile.add_argument("--case", action="append", choices=PROFILES)
    profile.add_argument("--run-dir", type=Path, required=True)
    target = commands.add_parser("_worker")
    target.add_argument("--case", choices=PROFILES, required=True)
    target.add_argument("--repetitions", type=int, required=True)
    args = parser.parse_args()
    if args.action == "_worker":
        worker(args.case, args.repetitions)
        return 0
    return collect(
        ("nsys", "ncu") if args.tool == "both" else (args.tool,),
        args.case or tuple(PROFILES),
        args.run_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
