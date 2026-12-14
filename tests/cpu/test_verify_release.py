import csv
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path

import pytest

from pageturn.verify_release import (
    BACKENDS,
    MODEL_PROMPT_LENGTHS,
    REVISIONS,
    WINDOWS,
    _digest,
    _expected_kernels,
    _fingerprint,
    _verify_launch_resources,
    _verify_timing_steps,
    audit,
)

DIGEST = "a" * 64
ASSETS = {
    **REVISIONS,
    "model_sha256": {"model.safetensors": DIGEST, "tokenizer.json": DIGEST},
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
    inputs = tmp_path / "artifacts/inputs"
    inputs.mkdir()
    _json(inputs / "perf-traces.json", {
        "token_sha256": DIGEST,
        "cases": [{"batch": 8, "prompt_length": 8192, "starts": list(range(8))}],
    })
    report = audit(root)
    assert report["runs"]["bench-capacity"]["admitted"] == dict(zip(BACKENDS, (2, 4), strict=True))
    assert report["runs"]["bench-capacity"]["path"] == str(path)
    assert any("a newer run is running" in item for item in report["diagnostics"])
    assert "bench-kernels" in report["missing_checks"]

    for row in rows:
        row["trace_starts"] = list(range(1, 9))
    _jsonl(path / "raw.jsonl", rows)
    report = audit(root)
    assert "bench-capacity" in report["invalid_checks"]
    assert any("trace input does not match" in item for item in report["diagnostics"])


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
    bundled = tmp_path / "artifacts/inputs/test.json"
    bundled.parent.mkdir()
    _json(bundled, {
        "split": "test", "dataset_revision": REVISIONS["dataset_revision"],
        "tokenizer_revision": REVISIONS["model_revision"],
        "tokenizer_file_sha256": DIGEST, "token_sha256": DIGEST,
        "windows": [{"context": c, "starts": [i * 17 for i in range(n)]} for c, n in WINDOWS.items()],
    })
    _json(path / "quality-input.json", {
        "task": "conditional-ppl", "split": "test", "backends": BACKENDS,
        "asset_lock": DIGEST, "model_sha256": ASSETS["model_sha256"],
        "manifest": _digest(bundled), "tokens": DIGEST, "implementation": {"runner.py": DIGEST},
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

    rows[0]["scored_tokens"] = 256
    for row in rows[:2]:
        row["start"] = 1
    _jsonl(path / "raw.jsonl", rows)
    report = audit(root)
    assert any("unexpected WikiText start" in item for item in report["diagnostics"])


def test_ruler_audit_recomputes_floor_and_rejects_unpaired_prompts(tmp_path):
    root = tmp_path / "artifacts/results"
    path = root / "eval-retrieval" / "run"
    _run(path, {"split": "test"})
    rows, summaries, sources, receipts = [], [], {}, []
    bundled = tmp_path / "artifacts/inputs/release.jsonl"
    bundled.parent.mkdir()
    for task in ("niah_single_1", "niah_multikey_2"):
        for budget in (2048, 8192, 16384):
            prompt = budget - 40
            receipt = {
                "task": task, "budget": budget, "split": "test", "prepared_sha256": DIGEST,
                "ruler_revision": REVISIONS["ruler_revision"], "tokenizer_revision": REVISIONS["model_revision"],
                "example_ids": list(range(64)),
            }
            receipts.append(receipt)
            formatted = bundled.with_suffix(".json")
            formatted.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            sources[f"{task}-{budget}"] = {"manifest": _digest(formatted), "data": DIGEST}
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
    _jsonl(bundled, receipts)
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

    rows[1]["prompt_length"] += 1
    _jsonl(path / "raw.jsonl", rows)
    receipts[0]["example_ids"][0] = 64
    _jsonl(bundled, receipts)
    report = audit(root)
    assert any("prepared RULER receipt differs" in item for item in report["diagnostics"])


@pytest.mark.parametrize("layout", ("pytest", "flat"))
def test_audit_requires_all_model_controls_and_keeps_cross_kernel_failure(tmp_path, layout):
    root = tmp_path / "artifacts/evidence"
    gpu = root / "test-gpu"
    _run(gpu, {"suite": "gpu"})
    _jsonl(gpu / "raw.jsonl", [{"exit_code": 0}])
    test_ids = (
        "test_exact_seal_and_prefill_packing",
        "test_many_gpu_request_reuse_cycles_at_sealing_boundary",
        "test_pageturn_first_token_after_prefill_reads_existing_sealed_page",
        "test_maximum_length_fixed_trace_and_memory_accounting",
        "test_dense_native_sdpa_teacher_forcing_all_fixed_prompts",
        "test_native_sdpa_through_real_bf16_pages",
        "test_full_teacher_forced_model_verification",
    )
    (gpu / "pytest.xml").write_text(
        '<testsuite tests="7">' + "".join(f'<testcase name="{name}"/>' for name in test_ids) + "</testsuite>",
        encoding="utf-8",
    )
    evidence = gpu if layout == "flat" else gpu / "pytest-work/test_active0"
    evidence.mkdir(parents=True, exist_ok=True)
    exact = {"relative_l2": 0.0, "mean_abs": 0.0, "max_abs": 0.0}
    cross = {"relative_l2": 0.04, "mean_abs": 0.12, "max_abs": 0.56}
    cases = [{"prompt_length": length, "teacher_forced_steps": 64} for length in MODEL_PROMPT_LENGTHS]
    _json(evidence / "model_dense_sdpa_integration.json", {
        "cases": [{**case, "metrics": exact} for case in cases], "worst": exact,
    })
    paged = {
        "cases": [
            {
                **case,
                "metrics": exact,
                "layers": {step: {layer: exact for layer in ("0", "13", "26")} for step in ("0", "64")},
            }
            for case in cases
        ],
        "worst": exact,
    }
    _json(evidence / "model_paged_sdpa_integration.json", paged)
    _json(evidence / "model_integration.json", {
        "cases": [{
            **case, "same_attention_worst": exact, "native_sdpa_same_split_worst": cross,
            "native_sdpa_full_prompt": cross,
        } for case in cases],
        "same_attention_worst": exact, "native_sdpa_same_split_worst": cross, "native_sdpa_full_prompt_worst": cross,
    })
    report = audit(root)
    result = report["runs"]["test-gpu"]
    assert result["status"] == "verified"
    assert result["model_logit_comparisons"]["actual_bf16_pages_sdpa_vs_native_sdpa"]["status"] == "passed"
    diagnostic = result["model_logit_comparisons"]["paged_flashinfer_vs_native_sdpa_same_split"]
    assert diagnostic["status"] == "failed" and diagnostic["required"] is False

    paged["cases"][0]["metrics"] = paged["worst"] = cross
    _json(evidence / "model_paged_sdpa_integration.json", paged)
    report = audit(root)
    assert "test-gpu" in report["invalid_checks"]
    assert any("actual_bf16_pages_sdpa_vs_native_sdpa" in item for item in report["diagnostics"])


def test_verify_launch_distinguishes_stack_from_static_local_storage():
    launch = {"grid_blocks": 256, "local_bytes_per_thread": 0, "registers_per_thread": 255,
              "dynamic_shared_bytes_per_block": 22528, "threads_per_block": 64}
    compiled = dict(launch, blocks=256, kernel="_decode_grouped", triton_local_words=60,
                    local_bytes_per_thread=240,
                    cubin_resource_usage="Function _decode_grouped:\n  REG:255 STACK:240 SHARED:1024 LOCAL:0")
    _verify_launch_resources(launch, compiled, "batch8-long")
    for key in ("local_bytes_per_thread", "registers_per_thread", "triton_local_words", "blocks"):
        with pytest.raises(ValueError):
            _verify_launch_resources(launch, dict(compiled, **{key: compiled[key] + 1}), "bad")
    with pytest.raises(ValueError):
        _verify_launch_resources(dict(launch, local_bytes_per_thread=240), compiled, "bad")
    with pytest.raises(ValueError):
        _verify_launch_resources(launch, dict(compiled, cubin_resource_usage=""), "bad")
    del compiled["cubin_resource_usage"]
    with pytest.raises(ValueError):
        _verify_launch_resources(launch, compiled, "historical")


def test_counter_exception_needs_all_paired_traces_and_matching_resources(tmp_path):
    root = tmp_path / "evidence"
    folder = root / "profiles"
    archived = Path(__file__).resolve().parents[2] / "artifacts/evidence/profiles"
    folder.mkdir(parents=True)
    shutil.copyfile(archived / "kernel-resources.json", folder / "kernel-resources.json")
    timeline = json.loads((archived / "timeline.json").read_text(encoding="utf-8"))
    profile = []
    for capture in timeline["profiles"]:
        case = capture["case"]
        database = Path(capture["database"]).name
        nsys_report = f"{case}-nsys.nsys-rep"
        ncu_log = f"{case}-ncu.log"
        shutil.copyfile(archived / database, folder / database)
        shutil.copyfile(archived / nsys_report, folder / nsys_report)
        (folder / ncu_log).write_text("==ERROR== ERR_NVGPUCTRPERM: GPU counter permissions\n", encoding="utf-8")
        capture["nsight_compute"] = {"status": "permission_denied", "error": "ERR_NVGPUCTRPERM", "log": ncu_log}
        profile.extend([
            {"case": case, "tool": "nsys", "status": "passed", "report": nsys_report, "exit_code": 0},
            {"case": case, "tool": "ncu", "status": "failed", "log": ncu_log, "exit_code": 1},
        ])
    _json(folder / "profile.json", profile)
    _json(folder / "timeline.json", timeline)

    strict = audit(root)
    assert strict["runs"]["profiles"]["status"] == "incomplete"
    assert sum(item.startswith("profiles.ncu/") for item in strict["missing_checks"]) == 4
    limited = audit(root, allow_counter_denial=True)
    assert limited["runs"]["profiles"]["status"] == "hardware_counters_denied"
    assert limited["status"] == "incomplete"  # Other release artifacts are still required.

    resources = folder / "kernel-resources.json"
    original = resources.read_bytes()
    data = json.loads(original)
    data["cases"]["batch1-long"]["launches"][0]["registers_per_thread"] += 1
    _json(resources, data)
    assert "profiles" in audit(root, allow_counter_denial=True)["invalid_checks"]
    resources.write_bytes(original)

    database = folder / "batch8-long-nsys.sqlite"
    with database.open("ab") as stream:
        stream.write(b"changed")
    assert "profiles" in audit(root, allow_counter_denial=True)["invalid_checks"]
    shutil.copyfile(archived / database.name, database)

    (folder / "batch1-long-ncu.log").write_text("==ERROR== profiler crashed", encoding="utf-8")
    other = audit(root, allow_counter_denial=True)
    assert "profiles.ncu/batch1-long" in other["missing_checks"]


def test_profile_audit_requires_measured_spills_and_original_captures(tmp_path):
    folder = tmp_path / "profiles"
    archived = Path(__file__).resolve().parents[2] / "artifacts/evidence/profiles"
    shutil.copytree(archived, folder)
    verified = audit(tmp_path)["runs"]["profiles"]
    assert verified["status"] == "verified"
    assert verified["timeline_launches"] == 220 and verified["counter_launches"] == 22
    path = folder / "counters.json"
    counters = json.loads(path.read_text())
    counters["profiles"][0]["kernels"][0]["metrics"]["register_spill_instructions"] = None
    _json(path, counters)
    assert "profiles" in audit(tmp_path, allow_counter_denial=True)["invalid_checks"]
    shutil.copyfile(archived / "counters.json", path)
    (folder / "batch1-short-ncu.ncu-rep").write_bytes(b"truncated")
    assert "profiles" in audit(tmp_path)["invalid_checks"]
