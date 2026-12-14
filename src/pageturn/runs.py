"""Capture inputs, environment, and failure records for every CLI run."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pageturn.assets import read_lock, sha256, write_json

RESULTS = Path("artifacts/results")


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def fingerprint(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def command_output(*args: str) -> str | None:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def record(path: Path, data: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(data, allow_nan=False), file=stream)


def write_summary(path: Path, data: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data))
        writer.writeheader()
        writer.writerow(data)


def environment() -> dict:
    return {
        "system": platform.platform(),
        "python": platform.python_version(),
        "gpu": command_output(
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,power.limit",
            "--format=csv,noheader",
        ),
        "power_plan": command_output("powercfg.exe", "/GETACTIVESCHEME"),
        "ac_online": [p.read_text().strip() for p in Path("/sys/class/power_supply").glob("*/online")],
        "packages": {d.name: d.version for d in importlib.metadata.distributions() if d.name},
    }


@contextmanager
def run_directory(category: str, params: dict, resume: Path | None = None):
    started = datetime.now(UTC)
    path = resume or RESULTS / category / started.strftime("%Y%m%dT%H%M%S.%fZ")
    if resume and not (path / "run.json").is_file():
        raise ValueError("Resume requires a previous run directory")
    path.mkdir(parents=True, exist_ok=bool(resume))
    print(f"Run directory {path}", flush=True)
    env = environment()
    config = dict(params)
    if config.get("config"):
        config["config_text"] = Path(config["config"]).read_text()
    manifest = {
        "command": sys.argv,
        "category": category,
        "configuration": config,
        "config_hash": fingerprint(config),
        "timestamp": started.isoformat(),
        "git_sha": command_output("git", "rev-parse", "HEAD"),
        "dirty": bool(command_output("git", "status", "--porcelain")),
        "environment": env,
        "environment_fingerprint": fingerprint(env),
        "assets": read_lock(),
        "status": "running",
        "input_hashes": {
            str(p): sha256(p) for p in map(Path, ("configs/dispatch.json", "requirements.lock")) if p.exists()
        },
    }
    if resume:
        previous = json.loads((path / "run.json").read_text())
        for key in ("config_hash", "git_sha", "environment_fingerprint", "assets", "input_hashes"):
            if previous[key] != manifest[key]:
                raise ValueError(f"Cannot mix results with a different {key}")
        manifest["prior_attempts"] = previous.get("prior_attempts", []) + [previous["timestamp"]]
    write_json(path / "run.json", manifest)
    for name in ("raw.jsonl", "failures.jsonl"):
        (path / name).touch()
    try:
        yield path, manifest
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "failed"
        record(path / "failures.jsonl", {"exception": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        manifest["finished"] = timestamp()
        write_json(path / "run.json", manifest)
        if not (path / "summary.csv").exists():
            write_summary(path / "summary.csv", {"category": category, "status": manifest["status"]})
        if not (path / "report.md").exists():
            (path / "report.md").write_text(
                f"# {category}\n\nRun {manifest['status']}. See [records](raw.jsonl) and "
                "[failures](failures.jsonl).\n"
            )
