"""Audit the published calibration and selection data without CUDA."""

import hashlib
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pageturn.kernels import dispatch

ROOT = Path(__file__).resolve().parents[2]
TUNING = ROOT / "artifacts" / "v1.1" / "tuning"
GEOMETRIES = {"qwen": (12, 2, 128, 32768), "smollm2": (15, 5, 64, 8192)}
CASES = {
    (geometry, batch, length)
    for geometry in GEOMETRIES.values()
    for batch in (1, 2, 4, 8, 16)
    for length in (512, 1024, 2048, 4096, 8192, 16384, 24576, 32768) if length <= geometry[3]
}


def _choice_key(row):
    return tuple(row["geometry"]), row["batch"], row["length"]


def _winner(measurements):
    unfused = [r for r in measurements if not r["fused_append"]]
    fused, = [r for r in measurements if r["fused_append"]]
    best = min(unfused, key=lambda r: r["median_us"])
    if fused["median_us"] < 0.98 * best["median_us"]:
        best = fused
    control = measurements[0]
    return best if best["median_us"] < 0.98 * control["median_us"] else control


def test_tuning_evidence_and_selection():
    method = json.loads((TUNING / "method.json").read_text())
    matrix = json.loads((ROOT / "configs" / "v11.json").read_text())
    profile = json.loads(dispatch.AUTO_DISPATCH.read_text())
    assert method["environment"] == profile["environment"] == matrix["environment"]
    assert method["seed"] == matrix["development_seed"] != matrix["held_out_seed"]
    assert method["profile_key"] == profile["profile_key"]
    assert method["rounds"] >= 5
    frozen = {_choice_key(row): row for row in profile["choices"]}
    assert set(frozen) == CASES and len(frozen) == len(profile["choices"])
    for phase in ("split", "tile", "fusion"):
        raw = (TUNING / f"{phase}.jsonl").read_text()
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == len(CASES) and {_choice_key(row) for row in rows} == CASES
        if phase == "fusion":
            assert hashlib.sha256(raw.encode()).hexdigest() == profile["selection_sha256"]
        for row in rows:
            assert row["phase"] == phase and row["profile_key"] == method["profile_key"]
            assert tuple(row["geometry"]) == GEOMETRIES[row["model"]]
            assert row["records"] and not row["records"][0]["fused_append"]
            for sample in row["records"]:
                assert sample["correctness"] == "passed" and math.isfinite(sample["max_abs_fp32"])
                assert len(sample["round_us"]) == method["rounds"]
                assert all(math.isfinite(t) and t > 0 for t in sample["round_us"])
                assert statistics.median(sample["round_us"]) == sample["median_us"]
                assert sample["kernel"]["registers_per_thread"] > 0
            if phase == "fusion":
                selected = frozen[_choice_key(row)]
                winner = _winner(row["records"])
                assert winner["median_us"] == selected["median_us"]
                assert winner["fused_append"] == selected["fused_append"]
                assert winner["choice"].items() <= selected.items()
            else:
                assert {r["choice"]["grouped"] for r in row["records"]} == {True, False}


def test_release_dispatch_covers_all_positions(monkeypatch):
    document = json.loads(dispatch.AUTO_DISPATCH.read_text())
    monkeypatch.setattr(dispatch, "profile_key", lambda _: document["profile_key"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    properties = SimpleNamespace(multi_processor_count=64)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    for hq, hkv, dim, limit in GEOMETRIES.values():
        selection = dispatch.DecodeDispatch(
            "cuda", query_heads=hq, kv_heads=hkv, head_dim=dim, max_length=limit,
        )
        for batch in (1, 2, 4, 8, 16):
            for length in range(1, limit + 1):
                choice, fallback = selection.pick(batch, length)
                assert not fallback
                if batch == 1 and length > 16384:
                    assert choice.splits > 1
                if choice.blocked:
                    assert choice.grouped and dim == 128
        with pytest.raises(ValueError, match="context"):
            selection.pick(1, limit + 1)


def test_static_graph_ablation_pairs():
    report = json.loads((TUNING / "graph.json").read_text())
    profile = json.loads(dispatch.AUTO_DISPATCH.read_text())
    assert report["profile_key"] == profile["profile_key"]
    assert report["environment"] == profile["environment"]
    assert report["rounds"] >= 5
    modes = {"eager", "graph"}
    baselines = ("bf16-tc", "bf16-core", "bf16-tc-16")
    expected = {(mode, backend) for mode in modes for backend in ("pageturn-int8", *baselines)}
    assert {(row["batch"], row["length"]) for row in report["cases"]} == {
        (1, 8192), (1, 8193), (4, 8193), (1, 16384), (1, 16385), (1, 24577), (1, 32768),
    }
    for case in report["cases"]:
        rows = {(r["mode"], r["backend"]): r for r in case["records"]}
        assert set(rows) == expected and len(rows) == len(case["records"])
        for row in rows.values():
            assert row["correctness"] == "passed"
            assert len(row["wall_us"]) == len(row["events_us"]) == report["rounds"]
            assert row["mean_us"] == pytest.approx(statistics.mean(row["wall_us"]))
        assert {r["mode"] for r in case["ratios"]} == modes
        for comparison in case["ratios"]:
            mode = comparison["mode"]
            pt = rows[mode, "pageturn-int8"]["mean_us"]
            baseline = min(rows[mode, name]["mean_us"] for name in baselines)
            assert comparison["pt_over_fastest_bf16"] == pytest.approx(pt / baseline)
            low, high = comparison["paired_95pct"]
            assert 0 < low <= high
