import csv
import json
import math
from copy import deepcopy

import pytest

from pageturn.verify_release import (
    BACKENDS,
    REVISIONS,
    WINDOWS,
    _expected_kernels,
    _fingerprint,
    _verify_timing_steps,
    audit,
)

DIGEST = "a" * 64
ASSETS = {
    **REVISIONS,
    "model_sha256": {"model.safetensors": DIGEST},
    "ruler_sha256": {"scripts/eval/synthetic/constants.py": DIGEST},
}


def _json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run(path, configuration, *, status="completed", date="2026-12-14T00:00:00Z"):
    path.mkdir(parents=True)
    environment = {"gpu": "NVIDIA GeForce RTX 5070 Laptop GPU"}
    _json(path / "run.json", {
        "status": status,
        "configuration": configuration,
        "config_hash": _fingerprint(configuration),
        "environment": environment,
        "environment_fingerprint": _fingerprint(environment),
        "input_hashes": {"requirements.lock": DIGEST},
        "assets": ASSETS,
        "timestamp": date,
        "finished": date if status == "completed" else None,
        "git_sha": "d" * 40,
        "dirty": False,
    })
    (path / "summary.csv").write_text("status\nok\n", encoding="utf-8")
    (path / "report.md").write_text("# Test fixture\n", encoding="utf-8")
    _jsonl(path / "failures.jsonl", [])


def _timing(backend, batch, context):
    return {
        "backend": backend,
        "batch": batch,
        "case_id": "capacity_512mib",
        "prompt_length": context,
        "continuation_length": 256,
        "page_size": 64,
        "decode_seal_counts": [
            batch if backend == "pageturn-int8" and (context + step) % 64 == 0 else 0
            for step in range(256)
        ],
        "decode_step_ms": [12.0] * 255,
        "ttft_ms": 210.0,
        "tokens_per_second": 77.0,
        "live_cache_bytes": 700,
        "reserved_cache_bytes": 800,
        "workspace_bytes": 20,
        "peak_torch_allocated_bytes": 1000,
        "peak_torch_reserved_bytes": 1100,
    }


@pytest.mark.parametrize("laid_out", ["timestamped", "direct"])
def test_capacity_audit_finds_current_complete_run(tmp_path, laid_out):
    root = tmp_path / "artifacts/results"
    category = root / "bench-capacity"
    path = category / "old" if laid_out == "timestamped" else category
    cfg = {"cache_budget_mib": 512}
    _run(path, cfg)
    _run(category / "new", cfg, status="running", date="2026-12-14T01:00:00Z")
    rows = [
        {
            **_timing(backend, batch, 8192),
            "status": "ok",
            "admitted": batch,
            "reserved_request_pages": batch * 132,
            "warmup": 1,
            "repetitions": 1,
            "trace_token_sha256": DIGEST,
            "trace_starts": list(range(8)),
            "cache_budget_bytes": 512 * 2**20,
        }
        for backend, batch in zip(BACKENDS, (2, 4), strict=True)
    ]
    _jsonl(path / "raw.jsonl", rows)
    report = audit(root)
    assert report["runs"]["bench-capacity"]["admitted"] == dict(zip(BACKENDS, (2, 4), strict=True))
    assert report["runs"]["bench-capacity"]["path"] == str(path)
    assert any("a newer run is running" in item for item in report["diagnostics"])
    assert "bench-kernels" in report["missing_checks"]


def test_audit_excludes_quick_runs_and_surfaces_ncu_error(tmp_path):
    root = tmp_path / "artifacts/results"
    _run(root / "bench-kernels" / "quick", {"quick": True})
    profile = root / "profiles" / "run"
    profile.mkdir(parents=True)
    (profile / "ncu.log").write_text("==ERROR== ERR_NVGPUCTRPERM: GPU counter permissions\n")
    _json(profile / "profile.json", [{
        "case": "batch1-short", "tool": "ncu", "status": "failed",
        "log": "profiles/run/ncu.log", "exit_code": 1,
    }])
    report = audit(root)
    assert report["runs"]["bench-kernels"]["status"] == "missing"
    assert "profiles.ncu/batch1-short" in report["missing_checks"]
    assert any("ERR_NVGPUCTRPERM" in item for item in report["diagnostics"])
    assert len(_expected_kernels(tune=False)) == 466
    assert len(_expected_kernels(tune=True)) == 16


def test_model_audit_requires_exact_first_and_later_seals():
    expected = _timing("pageturn-int8", 4, 8192)
    _verify_timing_steps(expected, 4, 8192)
    broken = deepcopy(expected)
    broken["decode_seal_counts"][0] = 0
    broken["decode_seal_counts"][1] = 4
    with pytest.raises(ValueError, match="per-step seals"):
        _verify_timing_steps(broken, 4, 8192)
    broken = deepcopy(expected)
    broken["decode_step_ms"].append(12.0)
    with pytest.raises(ValueError, match="continuation timing"):
        _verify_timing_steps(broken, 4, 8192)


def test_ppl_audit_keeps_failed_quality_target_separate_from_invalid_data(tmp_path):
    root = tmp_path / "artifacts/results"
    path = root / "eval-conditional-ppl" / "run"
    _run(path, {"split": "test"})
    _json(path / "quality-input.json", {
        "task": "conditional-ppl", "split": "test", "backends": BACKENDS,
        "asset_lock": DIGEST, "model_sha256": ASSETS["model_sha256"],
        "manifest": DIGEST, "tokens": DIGEST, "implementation": {"runner.py": DIGEST},
    })
    rows, paired, summaries = [], [], []
    for context, count in WINDOWS.items():
        for index in range(count):
            case = {"case_id": f"c{context}_w{index:02d}", "context": context, "start": index * 17}
            for backend, nll in zip(BACKENDS, (512, 524.8), strict=True):
                rows.append({
                    **case, "backend": backend, "nll": nll, "scored_tokens": 256,
                    "before_final_prompt_replay": {
                        "sequence_length": context - 1, "sealed_page_count": (context - 1) // 64,
                    },
                })
            paired.append({
                **case, "bf16_nll": 512, "pageturn_nll": 524.8,
                "paired_nll_difference": 524.8 - 512,
            })
        summaries.append({
            "context_tokens": context, "windows": count, "scored_tokens_per_backend": count * 256,
            "bf16_ppl": math.exp(2), "pageturn_ppl": math.exp(2.05), "relative_ppl_change": math.expm1(0.05),
            "paired_ci_low": math.expm1(0.05), "paired_ci_high": math.expm1(0.05), "meets_2pct_target": False,
        })
    _jsonl(path / "raw.jsonl", rows)
    _jsonl(path / "paired-windows.jsonl", paired)
    _csv(path / "summary.csv", summaries)
    report = audit(root)
    task = "eval-conditional-ppl"
    assert report["runs"][task]["status"] == "verified"
    assert report["runs"][task]["windows"] == 56
    assert report["quality_targets"][task]["pageturn/2048"]["meets_2pct_target"] is False

    rows[0]["scored_tokens"] = 255
    _jsonl(path / "raw.jsonl", rows)
    report = audit(root)
    assert task in report["invalid_checks"]
    assert any("scored-token denominator" in item for item in report["diagnostics"])


def test_ruler_audit_recomputes_floor_and_rejects_unpaired_prompts(tmp_path):
    root = tmp_path / "artifacts/results"
    path = root / "eval-retrieval" / "run"
    _run(path, {"split": "test"})
    rows, summaries, sources = [], [], {}
    for task in ("niah_single_1", "niah_multikey_2"):
        for budget in (2048, 8192, 16384):
            prompt = budget - 40
            sources[f"{task}-{budget}"] = {"manifest": DIGEST, "data": DIGEST}
            summaries.append({
                "task": task, "budget": budget, "examples": 64,
                "min_prompt_tokens": prompt, "max_prompt_tokens": prompt,
                "bf16_accuracy": 0.0, "pageturn_accuracy": 0.0, "accuracy_change": 0.0,
                "both_correct": 0, "both_wrong": 64, "bf16_only": 0, "pageturn_only": 0,
                "paired_ci_low": 0.0, "paired_ci_high": 0.0, "baseline_meets_70pct_floor": False,
            })
            rows.extend({
                "backend": backend, "case_id": f"{task}_b{budget}_e{index:02d}",
                "task": task, "budget": budget, "index": index, "prompt_length": prompt,
                "references": ["needle"], "generated_token_ids": [42], "cleaned_prediction": "unknown",
                "success": False,
                "before_final_prompt_replay": {
                    "sequence_length": prompt - 1, "sealed_page_count": (prompt - 1) // 64,
                },
            } for index in range(64) for backend in BACKENDS)
    _json(path / "quality-input.json", {
        "task": "retrieval", "split": "test", "backends": BACKENDS,
        "asset_lock": DIGEST, "model_sha256": ASSETS["model_sha256"],
        "sources": sources, "metric": DIGEST, "implementation": {"runner.py": DIGEST},
    })
    _jsonl(path / "raw.jsonl", rows)
    _csv(path / "summary.csv", summaries)
    report = audit(root)
    assert report["runs"]["eval-retrieval"]["examples"] == 384
    target = report["quality_targets"]["eval-retrieval"]["pageturn/niah_single_1/2048"]
    assert target["baseline_meets_70pct_floor"] is False

    rows[1]["prompt_length"] -= 1
    _jsonl(path / "raw.jsonl", rows)
    report = audit(root)
    assert "eval-retrieval" in report["invalid_checks"]
    assert any("unpaired RULER input" in item for item in report["diagnostics"])
