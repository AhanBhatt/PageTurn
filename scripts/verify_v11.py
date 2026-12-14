"""Recheck the portable release evidence on a CPU-only checkout."""

import csv
import json
from pathlib import Path

import numpy as np

from pageturn import verify_release as checks
from pageturn.assets import sha256
from pageturn.comparison import summarize

ROOT = Path("artifacts/v1.1")
RESULTS = ROOT / "results"


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def verify_summary(path, baseline=False, *, results=RESULTS):
    source = ROOT / "baseline" if baseline else results / "comparison"
    result = summarize(source, read(Path("configs/v11.json")), baseline=baseline)
    expected = read(path)
    compare_section(result, expected)
    if not baseline:
        compare_section(result["preregistered"], expected["preregistered"])


def compare_section(result, expected):
    require(result["rounds_sha256"] == expected["rounds_sha256"], "Paired timings changed")
    require(result["commit"] == expected["commit"], "Paired provenance mismatch")
    for section in ("suites", "cases"):
        for item, archived in zip(result[section], expected[section], strict=True):
            for key in ("ratio", "ci"):
                if item.get(key) is not None:
                    np.testing.assert_allclose(item.pop(key), archived.pop(key), rtol=1e-12, atol=0)
            require(item == archived, f"Paired {section} mismatch")


def verify_initial():
    folder = ROOT / "initial"
    files = read(folder / "checksums.json")["files"]
    require(all(sha256(folder / name) == digest for name, digest in files.items()), "Initial evidence changed")
    verify_summary(folder / "summary.json", results=folder)
    require(read(folder / "original-audit.json")["invalid_checks"] == ["profiles"], "Missing initial audit")
    require(read(folder / "corrected-audit.json")["status"] == "verified", "Initial recheck failed")
    profiles = folder / "profiles"
    old = read(profiles / "kernel-resources.json")["cases"]
    new = read(profiles / "checked-usage.json")["cases"]
    verify_resources(profiles, new)
    for case in new.values():
        for launch in case["launches"]:
            del launch["cubin_resource_usage"]
    require(old == new, "Initial cubin or resource mismatch")


def verify_resources(profiles, resources):
    traces = read(profiles / "timeline.json")["profiles"]
    require(set(resources) == {r["case"] for r in traces} == checks.PROFILE_CASES, "Missing profiles")
    for trace in traces:
        case = trace["case"]
        recorded = resources[case]["launches"]
        steps = [step for step in trace["steps"] if step["backend"] == "pageturn-int8"]
        require(len(steps) == 10, f"Incomplete trace for {case}")
        for step in steps:
            for actual, compiled in zip(step["launches"], recorded, strict=True):
                require("cubin_resource_usage" in compiled, "Missing static resources")
                require(actual["name"] == compiled["kernel"], f"Wrong kernel in {case}")
                checks._verify_launch_resources(actual, compiled, case)


def verify_inputs():
    manifest = read(ROOT / "checksums.json")
    recorded = manifest["files"]
    files = {p.relative_to(RESULTS).as_posix(): sha256(p) for p in RESULTS.rglob("*") if p.is_file()}
    require(files == recorded, "Portable evidence has changed or is incomplete")
    revision = (RESULTS / "commit.txt").read_text().strip()
    require(revision == manifest["commit"] == read(ROOT / "summary.json")["commit"], "Mismatched revision")
    require(not (RESULTS / "initial-status.txt").read_text(), "Release did not start clean")
    with (RESULTS / "reproduction-steps.tsv").open() as src:
        ledger = list(csv.DictReader(src, delimiter="\t"))
    expected = {
        "assets",
        "assets-smollm2",
        "doctor",
        "release-data",
        "cpu-tests",
        "gpu-tests",
        "model-logit-gates",
        "cuda-sanitizer",
        "mixed-generation",
        "smollm2-generation",
        "check-v11-profile",
        "profile-eager",
        "comparison",
        "paired-statistics",
        "graphs",
        "kernels",
        "decode",
        "capacity",
        "conditional-ppl",
        "retrieval",
        "profiling",
        "profile-timeline",
        "profile-counters",
        "kernel-resources",
        "worker-check",
        "demo-traces",
        "browser-check",
        "video",
        "verify-release",
    }
    require(expected <= {step["step"] for step in ledger}, "Missing release steps")
    require(all(s["status"] == "passed" and s["exit_code"] == "0" for s in ledger), "Non-passing steps")
    require(read(RESULTS / "audit.json")["status"] == "verified", "Missing local audit")
    for tool in ("memcheck", "synccheck"):
        require("ERROR SUMMARY: 0 errors" in (RESULTS / f"sanitizer-{tool}.txt").read_text(), tool)
    for model in ("qwen", "smollm2"):
        folder = RESULTS / "generate" / model
        run = read(folder / "run.json")
        expected = read(Path("artifacts/assets.json"))
        if model == "smollm2":
            expected.update(read(Path("artifacts/assets-smollm2.json")))
        require(run["assets"] == expected, f"Wrong generation checkpoint for {model}")
        require(run["git_sha"] == revision and run["status"] == "completed", "Wrong generation receipt")
        require(run["environment"] == manifest["environment"], "Generation environment mismatch")
        generation = read(folder / "generation.json")
        require(generation["model"] == model and generation["backend"] == "pageturn-int8", "Wrong runner")
        require(len(generation["token_ids"][0]) == 128 and not generation["cancelled"], "Generation short")
        require(generation["last_in_use_cache_stats"]["live_sealed_pages"] > 0, "Missing page seal")
        require(not checks._jsonl(folder / "failures.jsonl"), "Generation failure")
        final = checks._jsonl(folder / "raw.jsonl")[-1]
        require(final["event_type"] == "pages_released" and final["live_cache_bytes"] == 0, "Live pages")
    for path in RESULTS.glob("*/run.json"):
        run = read(path)
        require(run["git_sha"] == revision and run["status"] == "completed", f"Wrong run {path}")
        require(run["environment"] == manifest["environment"], "Missing environment identifier")
        require(run["assets"] == read(Path("artifacts/assets.json")), "Wrong evaluation model")
        for key, expected_hash in run["input_hashes"].items():
            require(sha256(Path(key)) == expected_hash, f"Changed input {key}")
    print(revision, len(ledger), "steps,", len(files), "archived files")


def verify_benchmarks():
    receipt = checks._trace_receipt(Path("."))
    for name in (
        "bench-kernels",
        "bench-decode",
        "bench-capacity",
        "test-gpu",
        "test-cpu",
        "eval-conditional-ppl",
        "eval-retrieval",
    ):
        folder = RESULTS / name
        rows, errors = [checks._jsonl(folder / key) for key in ("raw.jsonl", "failures.jsonl")]
        if name == "bench-kernels":
            l2 = read(Path("artifacts/environment/doctor.json"))["l2_bytes"]
            for case in rows:
                for record in case.get("records", []):
                    record["l2_bytes"] = l2
            checks._verify_kernels(rows, errors, tune=False)
        elif name == "bench-decode":
            checks._verify_decode(rows, errors, receipt)
        elif name == "bench-capacity":
            checks._verify_capacity(rows, errors, receipt)
        elif name.startswith("test"):
            checks._verify_tests(folder, rows, gpu=name.endswith("gpu"))
        else:
            fn = checks._verify_ppl if name.endswith("ppl") else checks._verify_retrieval
            fn(folder, read(folder / "run.json"), Path("."), rows)
        print(name, "verified")
    for family in ("qwen2", "llama"):
        folder = RESULTS / "test-gpu"
        stats = read(folder / f"adapter-{family}.json")
        for path in ("paged_flashinfer", "dense_sdpa"):
            require(
                stats[path]["relative_l2"] <= 1e-2 and stats[path]["mean_abs"] <= 2e-2,
                f"{family} failed same-arithmetic logit checks",
            )
        isolation = read(folder / f"cross-kernel-{family}.json")
        require(isolation["cases"]["sdpa/sdpa"]["meets_logit_target"], "Native control failed")
        require(read(folder / f"fp8-projections-{family}.json"), "Missing FP8 projection checks")
    for row in read(RESULTS / "graphs.json")["cases"]:
        require(
            len(row["records"]) == 8 and all(r["correctness"] == "passed" for r in row["records"]),
            "Unpaired graph ablation",
        )
    counters = read(RESULTS / "profiles/counters.json")["profiles"]
    require(
        len(counters) == 4 and all(p["validation"]["status"] == "passed" for p in counters),
        "Missing or invalid counter results",
    )


if __name__ == "__main__":
    verify_inputs()
    verify_initial()
    profiles = RESULTS / "profiles"
    verify_resources(profiles, read(profiles / "kernel-resources.json")["cases"])
    verify_summary(ROOT / "baseline/summary.json", baseline=True)
    verify_summary(ROOT / "summary.json")
    verify_benchmarks()
