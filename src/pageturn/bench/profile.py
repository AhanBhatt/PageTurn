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
    tensor_cores = True if dispatch.flashinfer_tensor_cores is None else dispatch.flashinfer_tensor_cores
    baseline, baseline_algorithm, baseline_workspace = fixture.flashinfer(tensor_cores)

    def baseline_step():
        fixture.append_bf16(0)
        return baseline(0)

    def candidate_step():
        fixture.append(0)
        output = fixture.decode(0, choice)
        fixture.seal(0)
        return output

    torch.testing.assert_close(
        candidate_step(), fixture.expected_mixed, rtol=2e-2, atol=2e-3,
    )
    torch.testing.assert_close(
        baseline_step(), fixture.expected_bf16.bfloat16(), rtol=2e-2, atol=2e-3,
    )
    for _ in range(20):
        baseline_step()
        candidate_step()
    torch.cuda.synchronize()

    print(json.dumps({
        "case": name,
        "batch": batch,
        "length": length,
        "seed": 17,
        "layout": "random",
        "hardware": hardware_fingerprint(device),
        "dispatch": choice._asdict(),
        "dispatch_fallback": fallback,
        "flashinfer_algorithm": baseline_algorithm,
        "flashinfer_tensor_cores": tensor_cores,
        "flashinfer_workspace_bytes": baseline_workspace,
        "seal_events_per_step": fixture.seal_slots.numel(),
        "warmup": 20,
        "profile_repetitions": repetitions,
    }), flush=True)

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
        sys.executable, "-m", "pageturn.bench.profile", "_worker",
        "--case", case, "--repetitions", "10" if tool == "nsys" else "1",
    ]
    if tool == "nsys":
        return [
            binary, "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--output", str(output),
            *worker_args,
        ]
    sections = [item for section in SECTIONS for item in ("--section", section)]
    return [
        binary, "--profile-from-start", "off", "--nvtx",
        "--nvtx-include", "PageTurn step/", "--nvtx-include", "FlashInfer step/",
        "--export", str(output), *sections, *worker_args,
    ]


def collect(tools, cases, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name in cases:
        for tool in tools:
            prefix = run_dir / f"{name}-{tool}"
            extension = ".nsys-rep" if tool == "nsys" else ".ncu-rep"
            report = prefix.with_suffix(extension)
            record = {"tool": tool, "case": name, "report": str(report)}
            if report.exists() and report.stat().st_size:
                results.append(record | {"status": "existing"})
                continue
            try:
                command = _command(tool, name, prefix)
            except FileNotFoundError as error:
                results.append(record | {"status": "failed", "detail": str(error)})
                continue
            log = prefix.with_suffix(".log")
            print(f"Profiling {name} with {tool} in {run_dir}", flush=True)
            with log.open("w", encoding="utf-8") as output:
                process = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=False)
            if process.returncode == 0 and report.exists() and report.stat().st_size:
                if tool == "nsys":
                    stats = prefix.with_suffix(".stats.txt")
                    with stats.open("w", encoding="utf-8") as output:
                        subprocess.run(
                            [command[0], "stats", "--report", "cuda_api_sum,cuda_gpu_kern_sum", str(report)],
                            stdout=output, stderr=subprocess.STDOUT, check=False,
                        )
                results.append(record | {"status": "passed", "log": str(log)})
            else:
                results.append(record | {"status": "failed", "log": str(log), "exit_code": process.returncode})
    (run_dir / "profile.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return int(any(row["status"] == "failed" for row in results))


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
        args.case or tuple(PROFILES), args.run_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
