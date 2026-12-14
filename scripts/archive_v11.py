"""Publish portable evidence for a verified v1.1 checkout. Leave host-specific logs local."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from pageturn.assets import sha256
from pageturn.comparison import summarize
from pageturn.verify_release import audit

ENV_ID = "ENV-01"
PUBLIC = Path("artifacts/v1.1")
HARDWARE = {
    "hardware",
    "device_total_bytes",
    "total_bytes",
    "memory_total_mib",
    "l2_bytes",
    "gpu",
    "sm",
    "system",
    "driver",
    "kernel_version",
    "power_plan",
    "compute_capability",
    "os",
    "gpu_name",
    "streaming_multiprocessors",
    "maximum_threads_per_sm",
    "l2_cache_size_bytes",
}


def portable(value):
    """Keeps all measured time, traffic, memory usage, quality and numerical samples."""
    if isinstance(value, list):
        return [portable(item) for item in value]
    if isinstance(value, dict):
        obj = {k: portable(v) for k, v in value.items() if k not in HARDWARE}
        if "environment" in obj or HARDWARE.intersection(value):
            obj["environment"] = ENV_ID
        return obj
    if isinstance(value, str):
        return re.sub(r"/home/[^/]+/\.venvs/[^/]+/", "$VIRTUAL_ENV/", value)
    return value


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(portable(data), indent=2, allow_nan=False) + "\n")


def save_file(path, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if path.suffix == ".jsonl":
        with dest.open("w") as output:
            for line in path.read_text().splitlines():
                print(json.dumps(portable(json.loads(line)), allow_nan=False), file=output)
    elif path.suffix == ".json":
        write(dest, json.loads(path.read_text()))
    elif path.name == "pytest.xml":
        dest.write_text(re.sub('hostname="[^"]+"', 'hostname="ENV-01"', path.read_text()))
    else:
        shutil.copyfile(path, dest)


def stage_ui(root):
    for category in ("eval-conditional-ppl", "eval-retrieval", "bench-capacity", "bench-decode"):
        matches = list((root / category).glob("*/run.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one fresh {category} run")
        folder = matches[0].parent
        run = json.loads(matches[0].read_text())
        if run["status"] != "completed" or run["git_sha"] != (root / "commit.txt").read_text().strip():
            raise ValueError(f"Incomplete or mismatched {category} run")
        for filename in ("summary.csv", "fp8-summary.csv", "run.json"):
            if filename.startswith("fp8") and not category.startswith("eval-"):
                continue
            save_file(folder / filename, PUBLIC / "results" / category / filename)


def archive(root):
    audit_result = audit(root)
    if audit_result["status"] != "verified":
        raise ValueError(audit_result["diagnostics"])
    if (root / "initial-status.txt").read_text().strip():
        raise ValueError("Dirty checkout at start")
    commit = (root / "commit.txt").read_text().strip()
    steps = (root / "reproduction-steps.tsv").read_text().splitlines()[1:]
    if not steps or not all(step.endswith("\tpassed\t0") for step in steps):
        raise ValueError("Attempt did not finish successfully")
    cfg = json.loads(Path("configs/v11.json").read_text())
    paired = summarize(root / "comparison", cfg)
    if paired != json.loads((root / "summary.json").read_text()) or paired["commit"] != commit:
        raise ValueError("Mismatched comparison")
    dest = PUBLIC / "results"
    if dest.exists() and any(
        p.name not in ("run.json", "summary.csv", "fp8-summary.csv") for p in dest.rglob("*") if p.is_file()
    ):
        raise ValueError("Archive to a fresh target")
    inputs = {}
    for name, item in audit_result["runs"].items():
        if name in ("tune", "profiles"):
            continue
        folder = Path(item["path"])
        run = json.loads((folder / "run.json").read_text())
        if run["git_sha"] != commit:
            raise ValueError(f"Different revision for {name}")
        for path in folder.glob("*"):
            if not path.is_file() or path.suffix not in (".csv", ".json", ".jsonl", ".xml"):
                continue
            if path.name == "summary.csv" and name == "bench-kernels":
                continue  # Redundant L2 capacity column. The complete per-round data are in raw.jsonl.
            if name == "doctor" and path.name == "raw.jsonl":
                report = json.loads(path.read_text())
                for field in ("kernel", "packages", "nvcc"):
                    report.pop(field, None)
                write(dest / name / "checks.json", report)
            else:
                save_file(path, dest / name / path.name)
            inputs[f"{name}/{path.name}"] = sha256(path)
        if name == "test-gpu":
            for path in folder.rglob("*.json"):
                if path.name.startswith(("model_", "adapter-", "cross-kernel-", "fp8-projections-")):
                    save_file(path, dest / name / path.name)
    for source in (root / "generate").glob("*/run.json"):
        run = json.loads(source.read_text())
        model = run["configuration"]["model"]
        if model not in ("qwen", "smollm2") or run["git_sha"] != commit or run["status"] != "completed":
            raise ValueError("Unexpected generation receipt")
        target = dest / "generate" / model
        target.mkdir(parents=True)
        for name in ("run.json", "generation.json", "summary.csv", "raw.jsonl", "failures.jsonl"):
            path = source.with_name(name)
            inputs[f"generate/{model}/{name}"] = sha256(path)
            save_file(path, target / name)
    for path in (root / "profiles/release").glob("*"):
        if path.suffix in (".ncu-rep", ".nsys-rep", ".sqlite", ".json"):
            inputs[f"profiles/{path.name}"] = sha256(path)
        if path.suffix == ".json":
            save_file(path, dest / "profiles" / path.name)
    for path in (root / "comparison").glob("*.json*"):
        if path.suffix in (".json", ".jsonl"):
            # No device information in paired measurements. Keep original bytes for hash verification.
            (dest / "comparison").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest / "comparison" / path.name)
    for path in (root / "environment").glob("sanitizer-*.txt"):
        if "ERROR SUMMARY: 0 errors" not in path.read_text():
            raise ValueError("Missing zero-error sanitizer check")
        save_file(path, dest / path.name)
    for name in (
        "model-logit-gates.json",
        "graphs.json",
        "live-worker.json",
        "commit.txt",
        "reproduction-steps.tsv",
        "initial-status.txt",
    ):
        save_file(root / name, dest / name)
    write(dest / "audit.json", audit_result)
    write(dest / "local-input-sha256.json", inputs)
    write(PUBLIC / "summary.json", paired)
    manifest = {
        p.relative_to(dest).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(dest.rglob("*"))
        if p.is_file()
    }
    write(PUBLIC / "checksums.json", {"environment": ENV_ID, "commit": commit, "files": manifest})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--stage-ui", action="store_true")
    parser.add_argument("--destination", type=Path, default=PUBLIC, help="Fresh archive directory")
    args = parser.parse_args()
    PUBLIC = args.destination
    (stage_ui if args.stage_ui else archive)(args.attempt)
