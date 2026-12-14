"""Audit completed PageTurn evidence without importing PyTorch or running the GPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

BACKENDS = ("flashinfer-bf16", "pageturn-int8")
FP8 = "flashinfer-fp8"
PAGESIZE = 64
CONTINUATION = 256
CONTEXTS = (2048, 8192, 16384)
WINDOWS = dict(zip(CONTEXTS, (32, 16, 8), strict=True))
TASKS = ("niah_single_1", "niah_multikey_2")
RETRIEVAL_COUNT = 64
RETRIEVAL_LIMIT = 32
MODEL_PROMPT_LENGTHS = (1, 2, 7, 17, 31, 63, 64, 65, 95, 127, 128, 129, 179, 257, 383, 512)
MODEL_LOGIT_LIMITS = {"relative_l2": 0.01, "mean_abs": 0.02}
REVISIONS = {
    "model_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "dataset_revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "ruler_revision": "db43f92ff634bbce1c33d1fb15858aec4bba509a",
}


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _index(rows, key):
    result = {}
    for row in rows:
        index = key(row)
        _check(index not in result, f"duplicate record {index}")
        result[index] = row
    return result


def _coverage(got, expected, label):
    got, expected = set(got), set(expected)
    if got != expected:
        missing = sorted(map(str, expected - got))
        extra = sorted(map(str, got - expected))
        raise ValueError(
            f"{label} coverage differs: {len(missing)} missing {missing[:3]}, "
            f"{len(extra)} unexpected {extra[:3]}"
        )


def _find_runs(directory, predicate):
    candidates = []
    for path in [directory / "run.json", *directory.glob("*/run.json")]:
        if path.is_file():
            try:
                manifest = _json(path)
            except (OSError, ValueError):
                continue
            if predicate(manifest.get("configuration", {})):
                candidates.append((path.parent, manifest))
    return sorted(candidates, key=lambda item: item[1].get("timestamp", ""), reverse=True)


def _verify_manifest(run, project):
    _check(run.get("status") == "completed" and run.get("finished"), "run lacks completion metadata")
    _check(re.fullmatch("[a-f0-9]{40}", run.get("git_sha", "")), "missing Git SHA")
    for key, field in (("configuration", "config_hash"), ("environment", "environment_fingerprint")):
        _check(_fingerprint(run[key]) == run[field], f"{field} differs from its saved contents")
    for key, expected in REVISIONS.items():
        _check(run["assets"][key] == expected, f"{key} differs from the release pin")
    for key in ("model_sha256", "ruler_sha256"):
        hashes = run["assets"][key]
        _check(hashes and all(map(_hash, hashes.values())), f"invalid {key} evidence")
    lock = project / "artifacts/assets.json"
    if lock.is_file():
        _check(_json(lock) == run["assets"], "recorded asset lock differs from the checkout's lock")
    hashes = run["input_hashes"]
    _check(_hash(hashes.get("requirements.lock")) and all(map(_hash, hashes.values())),
           "invalid environment or dispatch input hashes")
    changed = [
        name for name in ("requirements.lock", "configs/dispatch.json", "configs/dispatch_v11.json")
        if name in hashes and (project / name).is_file() and hashes[name] != _digest(project / name)
    ]
    return changed


def _files(path):
    for filename in ("summary.csv", "report.md"):
        _check((path / filename).stat().st_size > 0, f"{filename} is empty")
    raw, failures = _jsonl(path / "raw.jsonl"), _jsonl(path / "failures.jsonl")
    _check(raw, "no raw measurements")
    _check(all(row.get("status", "").startswith("unsupported") or row.get("status") == "no_admission"
               for row in failures), "recorded unexpected failures in a completed run")
    return raw, failures


def _case_id(suite, lengths, seed, layout, mode="hot"):
    return f"{suite}-b{len(lengths)}-{'-'.join(map(str, lengths))}-{seed}-{layout}-{mode}"


def _expected_kernels(tune):
    if tune:
        return {
            _case_id("development", (length,) * batch, 17, "random"):
            ("development", (length,) * batch, 17, "random", "hot")
            for batch, length in itertools.product((1, 2, 4, 8), (512, 2048, 8192, 16384))
        }
    seeds = (101, 2027, 9001)
    layouts = ("contiguous", "random")
    lengths = {
        "main": (512, 2048, 8192, 16384),
        "held_out": (3073, 6145, 12289),
        "boundary": (63, 64, 65, 8191, 8192, 8193),
    }
    matrix = [
        (suite, (length,) * batch, seed, layout, "hot")
        for suite, sizes in lengths.items()
        for batch, length, seed, layout in itertools.product((1, 2, 4, 8, 16), sizes, seeds, layouts)
    ]
    matrix.extend(
        ("ragged", tuple(max(1, length - i * (length // (2 * batch) + 1)) for i in range(batch)),
         seed, layout, "hot")
        for batch, length, seed, layout in itertools.product((2, 4, 8, 16), (65, 8193, 12289), seeds, layouts)
    )
    matrix.extend(
        ("working-set", (length,) * batch, 101, "random", "rotating")
        for batch, length in ((1, 64), (1, 512), (1, 8192), (8, 8192))
    )
    return {_case_id(*entry): entry for entry in matrix}


KERNEL_VARIANTS = {
    "flashinfer-bf16", "pageturn-dispatch", "pageturn-nonsplit", "triton-bf16",
    "explicit-dequantized", "pageturn-split", "split-partials", "split-merge",
    "pageturn-append", "pageturn-combined", "flashinfer-bf16-combined",
}
TUNE_VARIANTS = {
    f"pageturn-s{splits}-w{warps}-t{tile}"
    for splits, warps, tile in itertools.product((1, 2, 4, 8, 16), (4, 8), (32, 64))
} | {"flashinfer-tensor-cores", "flashinfer-cuda-cores"}


def _verify_kernels(rows, failures, *, tune):
    expected = _expected_kernels(tune)
    indexed = _index(rows, lambda row: row["case_id"])
    _coverage(indexed, expected, "kernel matrix")
    failed = {row.get("case_id"): row.get("status") for row in failures}
    unsupported = []
    measurements = 0
    for case_id, case in indexed.items():
        suite, lengths, seed, layout, mode = expected[case_id]
        if case.get("status") == "unsupported_memory" and not tune:
            _check(failed.get(case_id) == "unsupported_memory", f"{case_id}: missing unsupported receipt")
            unsupported.append(case_id)
            continue
        seals = sum(length % PAGESIZE == 0 for length in lengths)
        variants = TUNE_VARIANTS if tune else KERNEL_VARIANTS | ({"pageturn-seal"} if seals else set())
        records = _index(case["records"], lambda row: row["backend"])
        _coverage(records, variants, f"{case_id} operation")
        measurements += len(records)
        for name, row in records.items():
            _check(
                (row["suite"], tuple(row["lengths"]), row["seed"], row["layout"], row["timing_mode"])
                == (suite, lengths, seed, layout, mode)
                and row["batch"] == len(lengths) and row["page_size"] == PAGESIZE,
                f"{case_id}/{name}: incorrect tensor workload",
            )
            rounds, minimum_repetitions = (7, 30) if tune else (30, 100)
            _check(
                row["warmup"] >= 50 and row["round_count"] == rounds
                and len(row["rounds_us"]) == rounds and all(map(_positive, row["rounds_us"]))
                and row["repetitions"] >= minimum_repetitions and row["status"] == "passed",
                f"{case_id}/{name}: invalid timing rounds or status",
            )
            _float_equal(row["median_us"], statistics.median(row["rounds_us"]), f"{case_id}/{name}: median")
            expected_seals = seals if name in {"pageturn-seal", "pageturn-combined"} else 0
            _check(row["seal_events_per_step"] == expected_seals, f"{case_id}/{name}: wrong seal count")
            if mode == "rotating" and row["operation"] == "attention":
                minimum = 2 * row["l2_bytes"] + 1 if row["l2_bytes"] else 128 * 2**20
                _check(row["working_set_bytes"] >= minimum, f"{case_id}/{name}: working set below threshold")
            if row["operation"] in {"attention", "combined"}:
                error = row["correctness"]
                _check(
                    isinstance(error, dict) and all(
                        math.isfinite(error[key]) and error[key] >= 0
                        for key in ("max_absolute_error", "relative_l2")
                    ),
                    f"{case_id}/{name}: missing numerical comparison",
                )
    _check(measurements > 0, "kernel matrix has no successful measurements")
    return {"cases": len(indexed), "measurements": measurements, "unsupported_cases": unsupported}


def _local_or_bundled(path, bundled):
    return path if path.is_file() else bundled


def _trace_receipt(project):
    path = _local_or_bundled(
        project / "assets/prepared/perf-traces.json", project / "artifacts/inputs/perf-traces.json"
    )
    if not path.is_file():
        return None
    receipt = _json(path)
    tokens = project / "assets/prepared/wikitext/validation.tokens.npy"
    if tokens.is_file():
        _check(_digest(tokens) == receipt["token_sha256"], "prepared validation token digest differs")
    wiki = _local_or_bundled(
        project / "assets/prepared/wikitext/validation.json", project / "artifacts/inputs/validation.json"
    )
    if wiki.is_file():
        source = _json(wiki)
        _check(
            source["token_sha256"] == receipt["token_sha256"] and source["split"] == "validation"
            and source["dataset_revision"] == REVISIONS["dataset_revision"]
            and source["tokenizer_revision"] == REVISIONS["model_revision"],
            "performance trace differs from the pinned validation receipt",
        )
    return receipt


def _verify_timing_steps(row, batch, context):
    label = f"{row['case_id']}/{row['backend']}"
    _check(row["page_size"] == PAGESIZE and row["prompt_length"] == context
           and row["continuation_length"] == CONTINUATION and row["batch"] == batch,
           f"{label}: wrong batch or token dimensions")
    expected_seals = [
        batch if row["backend"] == "pageturn-int8" and (context + i) % PAGESIZE == 0 else 0
        for i in range(CONTINUATION)
    ]
    _check(row["decode_seal_counts"] == expected_seals, f"{label}: wrong per-step seals")
    _check(len(row["decode_step_ms"]) == CONTINUATION - 1 and all(map(_positive, row["decode_step_ms"]))
           and _positive(row["ttft_ms"]) and _positive(row["tokens_per_second"]),
           f"{label}: invalid first-token or continuation timing")
    _check(row["reserved_cache_bytes"] >= row["live_cache_bytes"] > 0
           and row["workspace_bytes"] >= 0
           and row["peak_torch_reserved_bytes"] >= row["peak_torch_allocated_bytes"] > 0,
           f"{label}: invalid cache/workspace accounting")


def _verify_trace(row, receipt, batch, context):
    signature = (row["trace_token_sha256"], tuple(row["trace_starts"]))
    _check(_hash(signature[0]) and len(signature[1]) == batch
           and all(type(start) is int and start >= 0 for start in signature[1]),
           f"{row['case_id']}: invalid trace hash or offsets")
    if receipt is not None:
        expected = next(
            entry for entry in receipt["cases"]
            if (entry["batch"], entry["prompt_length"]) == (batch, context)
        )
        _check(signature == (receipt["token_sha256"], tuple(expected["starts"])),
               f"{row['case_id']}: trace input does not match the prepared receipt")
    return signature


def _verify_decode(rows, failures, receipt):
    dimensions = {(batch, context) for batch in (1, 2, 4, 8) for context in (512, 2048, 8192)}
    dimensions.add((1, 16384))
    groups = defaultdict(list)
    failed = {(row.get("case_id"), row.get("backend")) for row in failures}
    signatures = defaultdict(set)
    for row in rows:
        batch, context = row["batch"], row["prompt_length"]
        case_id = f"b{batch}_p{context}"
        _check(row["case_id"] == case_id and row["continuation_length"] == CONTINUATION,
               "wrong decode case ID or continuation limit")
        signatures[case_id].add(_verify_trace(row, receipt, batch, context))
        groups[batch, context, row["backend"]].append(row)
    _coverage(groups, {(*shape, backend) for shape in dimensions for backend in BACKENDS}, "model matrix")
    _check(all(len(values) == 1 for values in signatures.values()), "model runs mix trace inputs")
    _check(len({row["trace_token_sha256"] for row in rows}) == 1,
           "model matrix mixes validation token files")
    unsupported = []
    rounds = 0
    for (batch, context, backend), records in groups.items():
        first = records[0]
        if len(records) == 1 and first["status"] == "unsupported_memory":
            _check((first["case_id"], backend) in failed, "memory rejection is missing its failure record")
            unsupported.append(f"{first['case_id']}/{backend}")
            continue
        by_round = _index(records, lambda row: row["round"])
        _coverage(by_round, range(5), f"{first['case_id']}/{backend} timing rounds")
        rounds += len(records)
        for row in records:
            _check(row["status"] == "ok" and row["warmup"] >= 1 and row["repetitions"] == 5
                   and row["physical_page_capacity"] == batch * math.ceil((context + CONTINUATION) / 64) + 8,
                   "wrong model benchmark status, timing protocol, or physical page budget")
            _verify_timing_steps(row, batch, context)
    _check(rounds > 0, "no successful integrated measurements")
    return {"workloads": len(dimensions), "measured_rounds": rounds, "unsupported_cases": unsupported}


def _verify_capacity(rows, failures, receipt):
    indexed = _index(rows, lambda row: row["backend"])
    _coverage(indexed, BACKENDS, "capacity backends")
    unsupported = []
    signatures = set()
    admitted = {}
    failed = {(row.get("case_id"), row.get("backend")) for row in failures}
    for backend, row in indexed.items():
        _check(row["cache_budget_bytes"] == 512 * 2**20 and row["case_id"] == "capacity_512mib",
               "capacity result uses a different budget")
        signatures.add(_verify_trace(row, receipt, 8, 8192))
        if row["status"] in {"no_admission", "unsupported_memory"}:
            _check((row["case_id"], backend) in failed, "capacity rejection is missing its failure record")
            unsupported.append(backend)
            continue
        batch = row["admitted"]
        _check(
            row["status"] == "ok" and 0 < batch <= 8 and row["warmup"] >= 1 and row["repetitions"] == 1
            and row["reserved_request_pages"] == batch * 132
            and row["reserved_cache_bytes"] <= row["cache_budget_bytes"],
            f"{backend}: invalid capacity admission or measurements",
        )
        _verify_timing_steps(row, batch, 8192)
        admitted[backend] = batch
    _check(len(signatures) == 1, "capacity backends use different input traces")
    _check(admitted, "no successful capacity workload")
    return {"admitted": admitted, "unsupported_cases": unsupported}


def _verify_inputs(path, run, project, task):
    inputs = _json(path / "quality-input.json")
    cfg = run["configuration"]
    backends = (*BACKENDS, FP8) if cfg.get("include_fp8") else BACKENDS
    _check(inputs["task"] == task and inputs["split"] == "test"
           and tuple(inputs["backends"]) == backends, "wrong evaluation split, task, or backend set")
    _check(_hash(inputs["asset_lock"]) and inputs["model_sha256"] == run["assets"]["model_sha256"],
           "quality evidence uses a different model or unverified asset hash")
    lock = project / "artifacts/assets.json"
    if lock.is_file():
        _check(inputs["asset_lock"] == _digest(lock), "quality evidence uses a different asset lock")
    _check(inputs["implementation"] and all(map(_hash, inputs["implementation"].values())),
           "quality implementation hashes are missing")
    hashes = run["input_hashes"]
    dispatch = "configs/dispatch_v11.json" if "configs/dispatch_v11.json" in hashes else "configs/dispatch.json"
    if dispatch in hashes:
        _check(inputs["dispatch"] == hashes[dispatch],
               "quality dispatch fingerprint differs from the run manifest")
    return inputs, backends


def _verify_replay(row, prompt):
    replay = row["before_final_prompt_replay"]
    _check(replay["sequence_length"] == prompt - 1, f"{row['case_id']}: final prompt replay position")
    if row["backend"] == "pageturn-int8":
        _check(replay["sealed_page_count"] == (prompt - 1) // PAGESIZE,
               f"{row['case_id']}: incomplete sealed prefix")


def _float_equal(value, expected, label):
    _check(math.isclose(float(value), expected, rel_tol=1e-9, abs_tol=1e-10),
           f"{label}: summary differs from raw inputs")


def _verify_ci(summary, differences, *, log_ratio=False):
    from pageturn.eval.records import paired_ci

    expected = paired_ci(differences, log_ratio=log_ratio)
    _float_equal(summary["paired_ci_low"], expected[0], "paired confidence lower bound")
    _float_equal(summary["paired_ci_high"], expected[1], "paired confidence upper bound")
    return list(expected)


def _verify_ppl(path, run, project, rows):
    inputs, backends = _verify_inputs(path, run, project, "conditional-ppl")
    _check(_hash(inputs["manifest"]) and _hash(inputs["tokens"]), "invalid WikiText input hashes")
    manifest = _local_or_bundled(
        project / "assets/prepared/wikitext/test.json", project / "artifacts/inputs/test.json"
    )
    tokens = project / "assets/prepared/wikitext/test.tokens.npy"
    starts = None
    if manifest.is_file():
        document = _json(manifest)
        _check(
            inputs["manifest"] == _digest(manifest) and inputs["tokens"] == document["token_sha256"]
            and document["split"] == "test" and document["dataset_revision"] == REVISIONS["dataset_revision"]
            and document["tokenizer_revision"] == REVISIONS["model_revision"]
            and document["tokenizer_file_sha256"] == run["assets"]["model_sha256"]["tokenizer.json"],
            "conditional PPL uses a different prepared WikiText receipt",
        )
        starts = {entry["context"]: entry["starts"] for entry in document["windows"]}
    if tokens.is_file():
        _check(_digest(tokens) == inputs["tokens"], "WikiText scored tokens differ from recorded hash")
    case_ids = {
        f"c{context}_w{index:02d}": (context, index)
        for context, count in WINDOWS.items() for index in range(count)
    }
    indexed = _index(rows, lambda row: (row["backend"], row["case_id"]))
    _coverage(indexed, itertools.product(backends, case_ids), "conditional PPL pair")
    for case_id, (context, index) in case_ids.items():
        pair = [indexed[backend, case_id] for backend in backends]
        positions = {row["start"] for row in pair}
        _check(len(positions) == 1 and all(type(start) is int and start >= 0 for start in positions),
               f"{case_id}: unpaired WikiText starts")
        if starts is not None:
            _check(positions == {starts[context][index]}, f"{case_id}: unexpected WikiText start")
        for row in pair:
            _check(row["context"] == context and row["scored_tokens"] == CONTINUATION
                   and math.isfinite(row["nll"]) and row["nll"] >= 0, f"{case_id}: bad scored-token denominator")
            _verify_replay(row, context)

    targets = {}
    for backend, label in zip(backends[1:], ("pageturn", "fp8"), strict=False):
        prefix = "fp8-" if label == "fp8" else ""
        pairs = _index(_jsonl(path / f"{prefix}paired-windows.jsonl"), lambda row: row["case_id"])
        _coverage(pairs, case_ids, "WikiText paired-window summary")
        for case_id, pair in pairs.items():
            baseline = indexed[BACKENDS[0], case_id]
            candidate = indexed[backend, case_id]
            _check((pair["context"], pair["start"]) == (baseline["context"], baseline["start"]),
                   f"{case_id}: wrong paired WikiText coordinates")
            _float_equal(pair["bf16_nll"], baseline["nll"], f"{case_id}: paired baseline NLL")
            _float_equal(pair[f"{label}_nll"], candidate["nll"], f"{case_id}: paired candidate NLL")
            _float_equal(pair["paired_nll_difference"], candidate["nll"] - baseline["nll"],
                         f"{case_id}: paired NLL difference")
        summaries = _index(_csv(path / f"{prefix}summary.csv"), lambda row: int(row["context_tokens"]))
        _coverage(summaries, CONTEXTS, "WikiText context results")
        for context, count in WINDOWS.items():
            row = summaries[context]
            denomin = count * CONTINUATION
            _check(int(row["windows"]) == count and int(row["scored_tokens_per_backend"]) == denomin,
                   f"{context}: wrong conditional PPL denominator")
            expected = []
            for name in (BACKENDS[0], backend):
                nll = sum(indexed[name, f"c{context}_w{i:02d}"]["nll"] for i in range(count))
                expected.append(math.exp(nll / denomin))
            baseline, candidate = expected
            change = candidate / baseline - 1
            _float_equal(row["bf16_ppl"], baseline, f"{context}: BF16 PPL")
            _float_equal(row[f"{label}_ppl"], candidate, f"{context}: {label} PPL")
            _float_equal(row["relative_ppl_change"], change, f"{context}: relative PPL")
            _check(row["meets_2pct_target"] == str(change <= 0.02), f"{context}: misstated PPL target")
            differences = [
                pairs[f"c{context}_w{i:02d}"]["paired_nll_difference"] / CONTINUATION
                for i in range(count)
            ]
            targets[f"{label}/{context}"] = {
                "relative_ppl_change": change, "paired_ci95": _verify_ci(row, differences, log_ratio=True),
                "meets_2pct_target": change <= 0.02, "scored_tokens": denomin,
            }
    return {"windows": len(case_ids), "paired_records": len(indexed), "quality_targets": targets}


def _verify_retrieval(path, run, project, rows):
    inputs, backends = _verify_inputs(path, run, project, "retrieval")
    cells = tuple(itertools.product(TASKS, CONTEXTS))
    sources = inputs["sources"]
    _coverage(sources, {f"{task}-{budget}" for task, budget in cells}, "RULER inputs")
    metric = "scripts/eval/synthetic/constants.py"
    _check(inputs["metric"] == run["assets"]["ruler_sha256"][metric], "RULER metric hash differs from lock")
    archive = project / "artifacts/inputs/release.jsonl"
    archived = _index(
        (row for row in _jsonl(archive) if row.get("split") == "test" and "task" in row),
        lambda row: (row["task"], row["budget"]),
    ) if archive.is_file() else {}
    if archive.is_file():
        _coverage(archived, cells, "bundled RULER receipt")
    expected = {}
    for task, budget in cells:
        source = sources[f"{task}-{budget}"]
        _check(_hash(source["manifest"]) and _hash(source["data"]), "invalid RULER source hashes")
        root = project / "assets/prepared/ruler/test" / task
        receipt, data = root / f"{budget}.json", root / f"{budget}.jsonl"
        examples = range(RETRIEVAL_COUNT)
        manifest = _json(receipt) if receipt.is_file() else archived.get((task, budget))
        if manifest is not None:
            # The JSONL archive stores the same receipt object in key order.
            # Recreate the byte formatting used by assets.write_json.
            digest = _digest(receipt) if receipt.is_file() else hashlib.sha256(
                (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            ).hexdigest()
            _check(
                digest == source["manifest"] and source["data"] == manifest["prepared_sha256"]
                and (manifest["split"], manifest["task"], manifest["budget"]) == ("test", task, budget)
                and manifest["ruler_revision"] == REVISIONS["ruler_revision"]
                and manifest["tokenizer_revision"] == REVISIONS["model_revision"],
                f"{task}/{budget}: prepared RULER receipt differs",
            )
            examples = manifest["example_ids"]
        if data.is_file():
            _check(_digest(data) == source["data"], f"{task}/{budget}: prepared RULER data differ")
        _check(len(set(examples)) == RETRIEVAL_COUNT, f"{task}/{budget}: inexact example denominator")
        for index in examples:
            expected[f"{task}_b{budget}_e{index:02d}"] = (task, budget, index)

    indexed = _index(rows, lambda row: (row["backend"], row["case_id"]))
    _coverage(indexed, itertools.product(backends, expected), "RULER paired examples")
    for case_id, (task, budget, index) in expected.items():
        pair = [indexed[backend, case_id] for backend in backends]
        prompt = pair[0]["prompt_length"]
        refs = pair[0]["references"]
        _check(0 < prompt <= budget - RETRIEVAL_LIMIT and len(refs) == 1 and isinstance(refs[0], str),
               f"{case_id}: incorrect prompt length or answer denominator")
        for row in pair:
            _check((row["task"], row["budget"], row["index"]) == (task, budget, index)
                   and row["prompt_length"] == prompt and row["references"] == refs
                   and 0 < len(row["generated_token_ids"]) <= RETRIEVAL_LIMIT,
                   f"{case_id}: unpaired RULER input or invalid generation lengths")
            _check(row["success"] is (refs[0].lower() in row["cleaned_prediction"].lower()),
                   f"{case_id}: success does not agree with pinned single-answer metric")
            _verify_replay(row, prompt)

    targets = {}
    for backend, label in zip(backends[1:], ("pageturn", "fp8"), strict=False):
        prefix = "fp8-" if label == "fp8" else ""
        summaries = _index(_csv(path / f"{prefix}summary.csv"), lambda row: (row["task"], int(row["budget"])))
        _coverage(summaries, cells, "RULER result cell")
        for task, budget in cells:
            row = summaries[task, budget]
            ids = [case_id for case_id, values in expected.items() if values[:2] == (task, budget)]
            pairs = [(indexed[BACKENDS[0], case_id]["success"], indexed[backend, case_id]["success"])
                     for case_id in ids]
            counts = {
                "both_correct": pairs.count((True, True)), "both_wrong": pairs.count((False, False)),
                "bf16_only": pairs.count((True, False)), f"{label}_only": pairs.count((False, True)),
            }
            n = RETRIEVAL_COUNT
            prompts = [indexed[BACKENDS[0], case_id]["prompt_length"] for case_id in ids]
            _check(int(row["examples"]) == n and all(int(row[key]) == value for key, value in counts.items()),
                   f"{task}/{budget}: incorrect paired retrieval counts")
            _check(int(row["min_prompt_tokens"]) == min(prompts) and int(row["max_prompt_tokens"]) == max(prompts),
                   f"{task}/{budget}: wrong prompt-length range")
            baseline = (counts["both_correct"] + counts["bf16_only"]) / n
            candidate = (counts["both_correct"] + counts[f"{label}_only"]) / n
            _float_equal(row["bf16_accuracy"], baseline, f"{task}/{budget}: BF16 accuracy")
            _float_equal(row[f"{label}_accuracy"], candidate, f"{task}/{budget}: {label} accuracy")
            _float_equal(row["accuracy_change"], candidate - baseline, f"{task}/{budget}: paired accuracy change")
            _check(row["baseline_meets_70pct_floor"] == str(baseline >= 0.7),
                   f"{task}/{budget}: baseline floor misstated")
            differences = [int(candidate_ok) - int(bf16_ok) for bf16_ok, candidate_ok in pairs]
            targets[f"{label}/{task}/{budget}"] = {
                "examples": n, "bf16_accuracy": baseline, "candidate_accuracy": candidate,
                "accuracy_change": candidate - baseline, "paired_ci95": _verify_ci(row, differences),
                "baseline_meets_70pct_floor": baseline >= 0.7,
            }
    return {"examples": len(expected), "paired_records": len(indexed), "quality_targets": targets}


def _model_evidence(path, filename):
    candidates = (path / filename, *path.glob(f"pytest-work/*/{filename}"))
    matches = sorted({candidate.resolve() for candidate in candidates if candidate.is_file()})
    _check(matches, f"missing GPU model evidence {filename}")
    _check(len({_digest(match) for match in matches}) == 1, f"conflicting GPU model evidence {filename}")
    evidence = _json(matches[0])
    cases = evidence["cases"]
    _coverage(_index(cases, lambda row: row["prompt_length"]), MODEL_PROMPT_LENGTHS, filename)
    _check(all(row["teacher_forced_steps"] == 64 for row in cases), f"wrong teacher-forced steps in {filename}")
    return evidence


def _model_comparison(evidence, field, *, required, saved_worst=None):
    observed = {}
    for metric in (*MODEL_LOGIT_LIMITS, "max_abs"):
        values = [row[field][metric] for row in evidence["cases"]]
        _check(all(math.isfinite(value) and value >= 0 for value in values), f"invalid {field} {metric}")
        observed[metric] = max(values)
    if saved_worst is not None:
        _check(observed == evidence[saved_worst], f"saved {field} maxima differ from per-prompt evidence")
    failed = [metric for metric, limit in MODEL_LOGIT_LIMITS.items() if observed[metric] > limit]
    return {
        "status": "failed" if failed else "passed",
        "required": required,
        "thresholds": MODEL_LOGIT_LIMITS,
        "max_observed": observed,
        "failed_targets": failed,
    }


def model_logit_comparisons(path: Path, *, strict_cross_kernel: bool = False) -> dict:
    """Read active pytest output or a flat archive of the same model evidence."""
    dense = _model_evidence(path, "model_dense_sdpa_integration.json")
    pages = _model_evidence(path, "model_paged_sdpa_integration.json")
    flashinfer = _model_evidence(path, "model_integration.json")
    for row in pages["cases"]:
        checkpoints = row["layers"]
        _coverage(checkpoints, ("0", "64"), "paged SDPA layer steps")
        for layers in checkpoints.values():
            _coverage(layers, ("0", "13", "26"), "paged SDPA layer checkpoints")
            _check(
                all(0 <= layer["relative_l2"] <= MODEL_LOGIT_LIMITS["relative_l2"] for layer in layers.values()),
                "paged SDPA layer relative L2 exceeds the integration gate",
            )
    return {
        "explicit_dense_sdpa_vs_native_sdpa": _model_comparison(
            dense, "metrics", required=True, saved_worst="worst"
        ),
        "actual_bf16_pages_sdpa_vs_native_sdpa": _model_comparison(
            pages, "metrics", required=True, saved_worst="worst"
        ),
        "paged_flashinfer_vs_native_qwen_same_flashinfer": _model_comparison(
            flashinfer, "same_attention_worst", required=True, saved_worst="same_attention_worst"
        ),
        "paged_flashinfer_vs_native_sdpa_same_split": _model_comparison(
            flashinfer, "native_sdpa_same_split_worst", required=strict_cross_kernel,
            saved_worst="native_sdpa_same_split_worst",
        ),
        "paged_flashinfer_vs_native_sdpa_full_prompt": _model_comparison(
            flashinfer, "native_sdpa_full_prompt", required=False, saved_worst="native_sdpa_full_prompt_worst"
        ),
    }


def _verify_tests(path, rows, *, gpu=False):
    _check(len(rows) == 1 and rows[0]["exit_code"] == 0, "test process did not succeed")
    root = ElementTree.parse(path / "pytest.xml").getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    counts = {key: sum(int(suite.get(key, 0)) for suite in suites)
              for key in ("tests", "errors", "failures", "skipped")}
    _check(counts["tests"] > counts["skipped"] and counts["errors"] == counts["failures"] == 0,
           "test XML does not show passing tests")
    if gpu:
        required = {
            "test_exact_seal_and_prefill_packing",
            "test_many_gpu_request_reuse_cycles_at_sealing_boundary",
            "test_pageturn_first_token_after_prefill_reads_existing_sealed_page",
            "test_maximum_length_fixed_trace_and_memory_accounting",
            "test_dense_native_sdpa_teacher_forcing_all_fixed_prompts",
            "test_native_sdpa_through_real_bf16_pages",
            "test_full_teacher_forced_model_verification",
        }
        passed = {
            case.get("name") for case in root.iter("testcase")
            if all(case.find(tag) is None for tag in ("skipped", "error", "failure"))
        }
        _check(required <= passed, f"required GPU cases absent or skipped: {sorted(required - passed)}")
        comparisons = model_logit_comparisons(path)
        failing = [name for name, row in comparisons.items() if row["required"] and row["status"] != "passed"]
        _check(not failing, f"required model logit comparisons failed: {failing}")
        return {**counts, "model_logit_comparisons": comparisons}
    return counts


def _verify_doctor(rows):
    _check(len(rows) == 1, "doctor must produce exactly one result")
    report = rows[0]
    model = report.get("hf_generation", {})
    _check(
        report["status"] == "pass" and str(report["sm"]) == "120"
        and "RTX 5070 Laptop" in report["gpu"] and report["triton_double"] == "pass"
        and report.get("bf16_prefill") and report.get("bf16_matmul")
        and all(report[f"torch.bfloat16_decode_tc_{mode}"]["status"] == "pass" for mode in (True, False))
        and model.get("token_ids") and model["device"].startswith("cuda") and model["dtype"] == "torch.bfloat16",
        "doctor did not report SM120 BF16 kernel checks and model generation",
    )
    return {"environment_check": "pass", "model_check": "verified"}


def _profile_checks(root):
    folder = root / "profiles"
    paths = [path for path in (folder / "profile.json", *folder.glob("*/profile.json")) if path.is_file()]
    if not paths:
        return {"status": "missing"}, [], ["profiles.nsys", "profiles.ncu"]
    chosen = max(paths, key=lambda path: path.stat().st_mtime)
    rows = _json(chosen)
    expected = set(itertools.product(
        ("batch1-short", "batch1-long", "batch8-long", "sealing-boundary"), ("nsys", "ncu")
    ))
    profiles = _index(rows, lambda row: (row["case"], row["tool"]))
    diagnostics, missing, details = [], [], {}
    for case, tool in sorted(expected):
        name = f"{tool}/{case}"
        row = profiles.get((case, tool), {})
        log = chosen.parent / Path(row.get("log", "missing.log")).name
        output = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        ncu_error = tool == "ncu" and re.search(
            r"ERR_NVGPUCTRPERM|No kernels were profiled|==ERROR==", output, re.IGNORECASE,
        )
        if row.get("status") in {"passed", "existing"} and not ncu_error:
            report = chosen.parent / Path(row["report"]).name
            if report.is_file() and report.stat().st_size:
                details[name] = "verified"
                continue
        details[name] = "failed" if ncu_error else row.get("status", "missing")
        missing.append(f"profiles.{name}")
        if details[name] == "failed":
            lines = [line.strip() for line in output.splitlines()
                     if re.search(r"error|permission|no kernels", line, re.IGNORECASE)]
            reason = row.get("detail") or " | ".join(lines[-3:]) or f"exit {row.get('exit_code')}"
            if "ERR_NVGPUCTRPERM" in output:
                reason = f"ERR_NVGPUCTRPERM in {log.name}"
            diagnostics.append(f"{name}: {reason}")
    return {"status": "incomplete" if missing else "verified", "path": str(chosen), "cases": details}, diagnostics, missing


PROFILE_CASES = {"batch1-short", "batch1-long", "batch8-long", "sealing-boundary"}


def _validate_counter_limit(profile_report, missing):
    """Allow only the specific WSL host denial with complete substitute launch evidence."""
    cases = PROFILE_CASES
    if set(missing) != {f"profiles.ncu/{case}" for case in cases}:
        return False
    folder = Path(profile_report["path"]).parent
    if not all(
        (folder / f"{case}-ncu.log").is_file()
        and "ERR_NVGPUCTRPERM" in (folder / f"{case}-ncu.log").read_text(errors="replace")
        for case in cases
    ):
        return False
    _verify_timelines(folder, denied=True)
    return True


def _verify_launch_resources(actual, compiled, case):
    """Cross-check the CUDA driver, cubin and trace without conflating stack and LOCAL."""
    local = compiled["local_bytes_per_thread"]
    if "cubin_resource_usage" in compiled:
        usage = compiled["cubin_resource_usage"]
        name = re.escape(compiled["kernel"])
        match = re.search(rf"Function\s+{name}:\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)\b", usage)
        _check(match is not None, f"missing cubin resource fields in {case}")
        registers, stack, static_local = map(int, match.groups())
        _check(registers == compiled["registers_per_thread"], f"cubin registers differ in {case}")
        _check(local == stack + static_local == 4 * compiled["triton_local_words"],
               f"driver and cubin local storage differ in {case}")
        local = static_local
    # Historical captures have no cubin dump. Keep the original strict comparison for those rows.
    _check(actual["grid_blocks"] == compiled["blocks"] and actual["local_bytes_per_thread"] == local
           and all(actual[field] == compiled[field] for field in (
               "threads_per_block", "registers_per_thread", "dynamic_shared_bytes_per_block",
           )), f"launch resources differ in {case}")


def _verify_timelines(folder, *, denied):
    cases = PROFILE_CASES
    resources = _json(folder / "kernel-resources.json")["cases"]
    profiles = _index(_json(folder / "timeline.json")["profiles"], lambda row: row["case"])
    _coverage(resources, cases, "compiled resource evidence")
    _coverage(profiles, cases, "Nsight Systems timeline evidence")
    for case in cases:
        timeline = profiles[case]
        checks = timeline["validation"]
        rows = resources[case]["launches"]
        _check(checks["status"] == "passed" and checks["paired_steps"] == 10, f"bad NVTX steps for {case}")
        _check((timeline["nsight_compute"].get("error") == "ERR_NVGPUCTRPERM") == denied,
               f"inconsistent counter diagnostic for {case}")
        _check(timeline["launch_count"] == sum(len(step["launches"]) for step in timeline["steps"]),
               f"incorrect launch count for {case}")
        _check(checks["kernel_names_by_step"]["pageturn-int8"] == [row["kernel"] for row in rows],
               f"compiled and traced kernels disagree for {case}")
        _check(all(_hash(row["cubin_sha256"]) and _positive(row["registers_per_thread"])
                   and 0 < row["theoretical_occupancy"] <= 1 and row["local_bytes_per_thread"] >= 0
                   for row in rows), f"bad compiled resources for {case}")
        steps = _index(timeline["steps"], lambda step: (step["backend"], step["paired_step"]))
        _coverage(steps, itertools.product(BACKENDS, range(1, 11)), f"paired launch ranges for {case}")
        for (backend, _), step in steps.items():
            _check([launch["name"] for launch in step["launches"]] == checks["kernel_names_by_step"][backend],
                   f"unexpected kernel order in {case}")
            if backend == "pageturn-int8":
                for actual, compiled in zip(step["launches"], rows, strict=True):
                    _verify_launch_resources(actual, compiled, case)
        database = folder / Path(timeline["database"]).name
        _check(_digest(database) == timeline["database_sha256"], f"bad timeline input for {case}")
    return profiles


def _verify_hardware_profiles(profile_report):
    folder = Path(profile_report["path"]).parent
    traces = _verify_timelines(folder, denied=False)
    source = _json(folder / "counters.json")
    _check(source["timeline_sha256"] == _digest(folder / "timeline.json"), "mismatched timeline digest")
    profiles = _index(source["profiles"], lambda row: row["case"])
    _coverage(profiles, PROFILE_CASES, "Nsight Compute counters")
    for case, profile in profiles.items():
        path = folder / f"{case}-ncu.ncu-rep"
        _check(profile["validation"]["status"] == "passed" and profile["report_sha256"] == _digest(path),
               f"invalid counter capture for {case}")
        expected = [
            (step["backend"], launch) for step in traces[case]["steps"] if step["paired_step"] == 1
            for launch in step["launches"]
        ]
        _check(profile["launch_count"] == len(profile["kernels"]) == len(expected),
               f"incomplete counter launches for {case}")
        for row, (backend, launch) in zip(profile["kernels"], expected, strict=True):
            metrics = row["metrics"]
            _check(row["backend"] == backend and row["name"] == launch["name"]
                   and row["grid_xyz"] == launch["grid_xyz"] and row["block_xyz"] == launch["block_xyz"]
                   and metrics["registers_per_thread"] == launch["registers_per_thread"],
                   f"inconsistent Nsight Compute launch for {case}")
            for key in ("achieved_occupancy_pct", "sm_throughput_pct", "memory_throughput_pct",
                        "dram_bytes_per_second", "dram_read_bytes", "dram_write_bytes",
                        "register_spill_instructions", "local_load_sectors", "local_store_sectors"):
                value = metrics[key]
                _check(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                       f"missing or invalid {key} for {case}")
    profile_report["timeline_launches"] = sum(t["launch_count"] for t in traces.values())
    profile_report["counter_launches"] = sum(p["launch_count"] for p in profiles.values())


def audit(root: Path, *, allow_counter_denial: bool = False) -> dict:
    """Reconcile saved benchmarks, evaluation inputs, and quality totals on the CPU."""
    root = Path(root)
    project = root.resolve().parent.parent
    results = {}
    diagnostics, limitations, missing, invalid = [], [], [], []
    quality = {}
    asset_fingerprints = set()
    specs = (
        ("doctor", "doctor", lambda cfg: not cfg.get("kernels_only")),
        ("test-cpu", "test", lambda cfg: cfg.get("suite") == "cpu"),
        ("test-gpu", "test", lambda cfg: cfg.get("suite") == "gpu"),
        ("tune", "tune", lambda cfg: not cfg.get("quick")),
        ("bench-kernels", "bench-kernels", lambda cfg: not cfg.get("quick")),
        ("bench-decode", "bench-decode", lambda cfg: not cfg.get("quick")),
        ("bench-capacity", "bench-capacity", lambda cfg: cfg.get("cache_budget_mib") == 512),
        ("eval-conditional-ppl", "eval-conditional-ppl", lambda cfg: cfg.get("split") == "test"),
        ("eval-retrieval", "eval-retrieval", lambda cfg: cfg.get("split") == "test"),
    )
    validation_errors = (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration,
                         OverflowError, ElementTree.ParseError)
    for name, directory, predicate in specs:
        candidates = _find_runs(root / directory, predicate)
        if not candidates and name != directory:
            candidates = _find_runs(root / name, predicate)
        complete = next((candidate for candidate in candidates if candidate[1].get("status") == "completed"), None)
        if complete is None:
            state = candidates[0][1].get("status", "unknown") if candidates else "missing"
            results[name] = {"status": state}
            if candidates:
                results[name]["path"] = str(candidates[0][0])
            missing.append(name)
            continue
        path, run = complete
        if candidates[0][0] != path:
            diagnostics.append(f"{name}: a newer run is {candidates[0][1]['status']}; audited {path}")
        try:
            changed = _verify_manifest(run, project)
            asset_fingerprints.add(_fingerprint(run["assets"]))
            if changed:
                diagnostics.append(f"{name}: checkout versions differ for {', '.join(changed)}")
            if run["dirty"]:
                limitations.append(f"{name}: the run manifest records a dirty checkout")
            rows, failures = _files(path)
            if name in ("tune", "bench-kernels"):
                detail = _verify_kernels(rows, failures, tune=name == "tune")
            elif name == "bench-decode":
                detail = _verify_decode(rows, failures, _trace_receipt(project))
            elif name == "bench-capacity":
                detail = _verify_capacity(rows, failures, _trace_receipt(project))
            elif name == "eval-conditional-ppl":
                detail = _verify_ppl(path, run, project, rows)
            elif name == "eval-retrieval":
                detail = _verify_retrieval(path, run, project, rows)
            elif name == "doctor":
                detail = _verify_doctor(rows)
            else:
                detail = _verify_tests(path, rows, gpu=name == "test-gpu")
            if detail.get("unsupported_cases"):
                limitations.append(f"{name}: {len(detail['unsupported_cases'])} recorded unsupported cases")
            if "quality_targets" in detail:
                quality[name] = detail.pop("quality_targets")
            results[name] = {"status": "verified", "path": str(path), **detail}
        except validation_errors as error:
            results[name] = {"status": "invalid", "path": str(path)}
            invalid.append(name)
            diagnostics.append(f"{name}: {error}")

    restricted = False
    try:
        results["profiles"], messages, absent = _profile_checks(root)
        diagnostics.extend(messages)
        if not absent:
            _verify_hardware_profiles(results["profiles"])
        elif allow_counter_denial and _validate_counter_limit(results["profiles"], absent):
            restricted = True
            results["profiles"]["status"] = "hardware_counters_denied"
            results["profiles"]["unavailable"] = absent
            limitations.append(
                "Nsight Compute hardware counters are unavailable (ERR_NVGPUCTRPERM). "
                "Verified Nsight Systems launches and compiled resources only."
            )
        else:
            missing.extend(absent)
    except validation_errors as error:
        results["profiles"] = {"status": "invalid"}
        diagnostics.append(f"profiles: {error}")
        invalid.append("profiles")

    if len(asset_fingerprints) > 1:
        invalid.append("asset-input-consistency")
        diagnostics.append("Completed runs disagree on the locked file digests.")
    if not (project / "assets/prepared").is_dir():
        limitations.append("Prepared assets unavailable. Audit checked recorded pins, hashes, and paired inputs.")
    return {
        "root": str(root),
        "status": ("invalid" if invalid else "incomplete" if missing else
                   "verified_with_limitations" if restricted else "verified"),
        "runs": results,
        "diagnostics": diagnostics,
        "limitations": limitations,
        "missing_checks": missing,
        "invalid_checks": invalid,
        "quality_targets": quality,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/results"))
    parser.add_argument(
        "--allow-counter-denial", action="store_true",
        help="Accept only explicit ERR_NVGPUCTRPERM with four verified timelines and CUDA resource reports",
    )
    args = parser.parse_args()
    report = audit(args.results, allow_counter_denial=args.allow_counter_denial)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] not in ("verified", "verified_with_limitations"))


if __name__ == "__main__":
    raise SystemExit(main())
