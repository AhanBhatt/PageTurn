"""Report provenance and incomplete-run handling use CPU-only fixtures."""

import json
from pathlib import Path

import pytest

from pageturn.report import _select, _telemetry, build_report


def test_partial_report_records_sources(tmp_path):
    out = tmp_path / "paper.md"
    root = tmp_path / "source"
    folder = root / "bench-capacity"
    folder.mkdir(parents=True)
    archive = Path("artifacts/evidence/bench-capacity")
    for name in ("run.json", "summary.csv", "raw.jsonl", "failures.jsonl"):
        (folder / name).write_bytes((archive / name).read_bytes())
    build_report(root, tmp_path, out)
    md = out.read_text()
    assert "Partial report" in md
    assert "[CSV](source/bench-capacity/summary.csv)" in md
    assert "| flashinfer-bf16 | 2 | 264 |" in md and "| pageturn-int8 | 4 | 528 |" in md
    record = json.loads((tmp_path / "raw.jsonl").read_text())
    assert len(record["sha256"]["summary.csv"]) == 64


def test_report_rejects_incomplete_or_unrelated_runs(tmp_path):
    category = "eval-retrieval"
    for index, (status, split) in enumerate(
        [
            ("completed", "validation"),
            ("failed", "test"),
            ("running", "test"),
            ("completed", "test"),
            ("completed", "test"),
        ]
    ):
        folder = tmp_path / category / str(index)
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(
            json.dumps(
                {
                    "category": category,
                    "status": status,
                    "timestamp": str(index),
                    "configuration": {"split": split},
                }
            )
        )
        if index < 3:
            assert _select(tmp_path, category) is None
        else:
            assert _select(tmp_path, category)[0] == folder
    with pytest.raises(ValueError, match="No completed"):
        build_report(tmp_path / "absent", tmp_path, tmp_path / "empty.md")


def test_capacity_telemetry_attributes_samples_to_timed_backend(tmp_path):
    def sample(second, memory):
        return {
            "event": "sample",
            "sampled_at_utc": f"2026-12-13T00:00:{second:02d}+00:00",
            "memory_used_mib": memory,
        }

    (tmp_path / "device-telemetry.jsonl").write_text(
        "\n".join(json.dumps(sample(i, size)) for i, size in enumerate((24, 18, 11, 17, 14, 32)))
    )
    (tmp_path / "raw.jsonl").write_text(
        "\n".join([
            json.dumps({
                "backend": "flashinfer-bf16",
                "measured_from_utc": sample(1, 0)["sampled_at_utc"],
                "measured_until_utc": sample(2, 0)["sampled_at_utc"],
            }),
            json.dumps({
                "backend": "pageturn-int8",
                "measured_from_utc": sample(3, 0)["sampled_at_utc"],
                "measured_until_utc": sample(4, 0)["sampled_at_utc"],
            }),
        ])
    )
    table = _telemetry({"bench-capacity": (tmp_path, {})})[-1]
    assert "| bench-capacity | 6 | 32.0 |" in table
    assert "| bench-capacity / flashinfer-bf16 | 2 | 18.0 |" in table
    assert "| bench-capacity / pageturn-int8 | 2 | 17.0 |" in table
