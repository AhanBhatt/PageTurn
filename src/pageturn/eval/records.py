"""Case records and reports shared by paired quality evaluations."""

import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from pageturn.assets import write_json

BACKENDS = ("flashinfer-bf16", "pageturn-int8")
FP8_BACKEND = "flashinfer-fp8"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def resume_records(run_dir: Path, inputs: dict) -> dict[tuple[str, str], dict]:
    path = run_dir / "quality-input.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != inputs:
            raise ValueError("quality run's pinned input fingerprint differs from this invocation")
    else:
        write_json(path, inputs)
    raw = run_dir / "raw.jsonl"
    if not raw.exists():
        raw.touch()
    # A process interrupt can leave an incomplete final JSON record.
    with raw.open("rb+") as stream:
        records = {}
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            record = json.loads(line)
            key = (record["backend"], record["case_id"])
            if key in records:
                raise ValueError(f"duplicate quality record {key!r}")
            records[key] = record
    return records


def paired_ci(differences: list[float], *, log_ratio: bool = False) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("bootstrap requires paired case differences")
    rng = np.random.default_rng(2027)
    draws = rng.integers(values.size, size=(10_000, values.size))
    means = values[draws].mean(axis=1)
    if log_ratio:
        means = np.expm1(means)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def finish_report(run_dir: Path, rows: list[dict], title: str, description: str, *, prefix: str = "") -> None:
    if not rows:
        raise ValueError("cannot write an empty quality summary")
    columns = list(rows[0])
    with (run_dir / f"{prefix}summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    def format_cell(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(columns) + " |\n"
    divider = "| " + " | ".join("---" for _ in columns) + " |\n"
    body = "".join("| " + " | ".join(format_cell(row[key]) for key in columns) + " |\n" for row in rows)
    (run_dir / f"{prefix}report.md").write_text(
        f"# {title}\n\n{description}\n\n{header}{divider}{body}", encoding="utf-8"
    )
    (run_dir / "failures.jsonl").touch(exist_ok=True)
