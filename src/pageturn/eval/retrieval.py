"""Score the locked RULER retrieval subset with Qwen chat formatting."""

import importlib.util
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from pageturn.assets import read_lock, sha256

from .data import CONTEXTS, DEVELOPMENT_SEED, FINAL_SEED, PREPARED, RULER_OUTPUT, RULER_ROOT, RULER_TASKS
from .records import BACKENDS, FP8_BACKEND, finish_report, paired_ci, read_jsonl
from .runner import evaluate_pairs, verify_final_replay

if TYPE_CHECKING:
    from pageturn.model.qwen2_runner import Qwen2Runner

CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f]")
METRIC_SOURCE = "scripts/eval/synthetic/constants.py"


def clean_prediction(prediction: str) -> str:
    return CONTROL_CHARACTERS.sub("\n", prediction.strip()).strip()


def load_ruler_metric(path: Path):
    spec = importlib.util.spec_from_file_location("pageturn_ruler_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the pinned RULER evaluator at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TASKS["niah"]["metric_fn"]


def evaluate_retrieval(split: str, run_dir: Path, *, include_fp8: bool = False) -> Path:
    from pageturn.model.generation import generate

    if split not in {"validation", "test"}:
        raise ValueError("RULER split must be validation or test")
    lock = read_lock()
    metric_path = RULER_ROOT / METRIC_SOURCE
    metric_hash = sha256(metric_path)
    if metric_hash != lock["ruler_sha256"][METRIC_SOURCE]:
        raise ValueError("RULER metric does not match the pinned source hash")
    metric = load_ruler_metric(metric_path)
    expected_count, seed = (8, DEVELOPMENT_SEED) if split == "validation" else (64, FINAL_SEED)

    cases = []
    source_hashes = {}
    for task in RULER_TASKS:
        for budget in CONTEXTS:
            root = PREPARED / "ruler" / split / task
            manifest_path = root / f"{budget}.json"
            prepared_path = root / f"{budget}.jsonl"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            prepared_sha = sha256(prepared_path)
            if (
                manifest["ruler_revision"] != lock["ruler_revision"]
                or manifest["ruler_task_sha256"] != lock["ruler_sha256"]["scripts/synthetic.yaml"]
                or manifest["tokenizer_revision"] != lock["model_revision"]
                or manifest["prepared_sha256"] != prepared_sha
                or manifest["split"] != split
                or manifest["count"] != expected_count
                or manifest["seed"] != seed
                or manifest["python_hash_seed"] != seed
                or manifest["chat_protocol"] != "qwen-user-message-v1"
                or manifest["task"] != task
                or manifest["budget"] != budget
                or manifest["max_output_tokens"] != RULER_OUTPUT
            ):
                raise ValueError(f"prepared RULER inputs differ from the lock for {task} at {budget}")
            source_hashes[f"{task}-{budget}"] = {"manifest": sha256(manifest_path), "data": prepared_sha}
            rows = read_jsonl(prepared_path)
            if len(rows) != expected_count or [row["index"] for row in rows] != manifest["example_ids"]:
                raise ValueError(f"RULER example IDs differ from the manifest for {task} at {budget}")
            for row in rows:
                if (
                    not 0 < len(row["token_ids"]) == row["prompt_length"] <= budget - RULER_OUTPUT
                    or len(row["outputs"]) != 1
                ):
                    raise ValueError(f"invalid prompt length or reference count for {task} at {budget}")
                cases.append(
                    {
                        **row,
                        "task": task,
                        "budget": budget,
                        "case_id": f"{task}_b{budget}_e{row['index']:02d}",
                    }
                )

    def evaluate_case(runner: "Qwen2Runner", case: dict) -> dict:
        output = generate(runner, [case["token_ids"]], RULER_OUTPUT, check_finite=True)
        prefix_cache = output.first_step_cache["before_decode"][0]
        verify_final_replay(runner.backend.name, case["prompt_length"], prefix_cache)
        cleaned = clean_prediction(output.texts[0])
        return {
            "task": case["task"],
            "budget": case["budget"],
            "index": case["index"],
            "prompt_length": case["prompt_length"],
            "references": case["outputs"],
            "answer_prefix": case.get("answer_prefix"),
            "generated_token_ids": output.token_ids[0],
            "prediction": output.texts[0],
            "cleaned_prediction": cleaned,
            "success": metric([cleaned], [case["outputs"]]) == 100.0,
            "before_final_prompt_replay": prefix_cache,
            "decode_algorithms": output.decode_algorithms,
            "dispatch_fallback_steps": output.dispatch_fallback_steps,
            "cache_memory_at_first_prediction": output.first_step_cache["memory"],
        }

    records = evaluate_pairs(
        run_dir,
        {"task": "retrieval", "split": split, "sources": source_hashes, "metric": metric_hash},
        cases,
        evaluate_case,
        backends=(*BACKENDS, FP8_BACKEND) if include_fp8 else BACKENDS,
    )
    summarize_retrieval(run_dir, split, cases, records, "pageturn-int8", "pageturn")
    if include_fp8:
        summarize_retrieval(run_dir, split, cases, records, FP8_BACKEND, "fp8", prefix="fp8-")
    return run_dir


def summarize_retrieval(
    run_dir: Path,
    split: str,
    cases: list[dict],
    records: dict,
    backend: str,
    label: str,
    *,
    prefix: str = "",
) -> None:
    summary = []
    for task in RULER_TASKS:
        for budget in CONTEXTS:
            cell = [case for case in cases if case["task"] == task and case["budget"] == budget]
            paired = [
                (
                    records["flashinfer-bf16", case["case_id"]]["success"],
                    records[backend, case["case_id"]]["success"],
                )
                for case in cell
            ]
            both_correct, both_wrong = paired.count((True, True)), paired.count((False, False))
            bf16_only, candidate_only = paired.count((True, False)), paired.count((False, True))
            n = len(paired)
            bf16_accuracy = (both_correct + bf16_only) / n
            candidate_accuracy = (both_correct + candidate_only) / n
            low, high = paired_ci([int(candidate) - int(bf16) for bf16, candidate in paired])
            memory = [records[backend, case["case_id"]]["cache_memory_at_first_prediction"] for case in cell]
            summary.append(
                {
                    "task": task,
                    "budget": budget,
                    "examples": n,
                    "min_prompt_tokens": min(case["prompt_length"] for case in cell),
                    "max_prompt_tokens": max(case["prompt_length"] for case in cell),
                    "bf16_accuracy": bf16_accuracy,
                    f"{label}_accuracy": candidate_accuracy,
                    "accuracy_change": candidate_accuracy - bf16_accuracy,
                    "both_correct": both_correct,
                    "both_wrong": both_wrong,
                    "bf16_only": bf16_only,
                    f"{label}_only": candidate_only,
                    "paired_ci_low": low,
                    "paired_ci_high": high,
                    f"{label}_max_reserved_cache_bytes": max(
                        sample["reserved_cache_bytes"] for sample in memory
                    ),
                    f"{label}_max_live_cache_bytes": max(sample["live_cache_bytes"] for sample in memory),
                    "baseline_meets_70pct_floor": bf16_accuracy >= 0.7,
                }
            )
    finish_report(
        run_dir,
        summary,
        "RULER retrieval subset with Qwen chat formatting",
        f"Paired {split} examples use the pinned NIAH case-insensitive substring metric. "
        "The 95% intervals use 10,000 paired example resamples with seed 2027. "
        "Cells below the 70% BF16 floor have limited value for quality-preservation claims.",
        prefix=prefix,
    )
