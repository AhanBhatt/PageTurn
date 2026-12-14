"""Paired teacher-forced WikiText conditional continuation perplexity."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from pageturn.assets import read_lock, sha256

from .data import CONTEXTS, CONTINUATION, PREPARED, WINDOW_COUNTS, window_starts
from .records import BACKENDS, finish_report, paired_ci
from .runner import evaluate_pairs

if TYPE_CHECKING:
    from pageturn.model.qwen2_runner import Qwen2Runner


@torch.inference_mode()
def score_window(runner: "Qwen2Runner", prompt: Sequence[int], suffix: Sequence[int]) -> dict:
    """Score the first suffix token from replay, then feed previous ground truth."""
    if not prompt or not suffix:
        raise ValueError("the prompt and scored suffix must be nonempty")
    request = 0
    runner.backend.reserve(request, len(prompt), len(suffix))
    try:
        runner.prefill(request, prompt[:-1])
        before_replay = runner.backend.request_stats(request)
        scores = torch.empty(len(suffix), dtype=torch.float32, device=runner.loaded.device)
        previous = prompt[-1]
        for index, target in enumerate(suffix):
            logits = runner.decode([request], [previous])
            scores[index] = -logits[0].float().log_softmax(dim=-1)[target]
            previous = target
        nll = float(scores.sum(dtype=torch.float64))
        if not math.isfinite(nll):
            raise RuntimeError("non-finite continuation negative log likelihood")
        return {
            "nll": nll, "scored_tokens": len(suffix),
            "before_final_prompt_replay": before_replay,
            "final_cache": runner.backend.request_stats(request),
        }
    finally:
        runner.backend.release(request)


def evaluate_conditional_ppl(split: str, run_dir: Path) -> Path:
    if split not in WINDOW_COUNTS:
        raise ValueError("WikiText split must be validation or test")
    lock = read_lock()
    root = PREPARED / "wikitext"
    receipt_path = root / f"{split}.json"
    token_path = root / f"{split}.tokens.npy"
    metadata = json.loads(receipt_path.read_text(encoding="utf-8"))
    token_sha = sha256(token_path)
    if (
        metadata["dataset_revision"] != lock["dataset_revision"] or metadata["split"] != split
        or metadata["tokenizer_revision"] != lock["model_revision"]
        or metadata["token_sha256"] != token_sha or metadata["continuation_length"] != CONTINUATION
    ):
        raise ValueError("prepared WikiText data does not match the immutable input lock")
    tokens = np.load(token_path, allow_pickle=False, mmap_mode="r")
    if tokens.dtype != np.int32 or tokens.shape != (metadata["token_count"],):
        raise ValueError("invalid prepared WikiText token shape or dtype")

    cases = []
    for length, count in zip(CONTEXTS, WINDOW_COUNTS[split], strict=True):
        starts = window_starts(len(tokens), length, CONTINUATION, count)
        cases.extend({
            "case_id": f"c{length}_w{index:02d}", "context": length, "start": start,
        } for index, start in enumerate(starts))
    expected_windows = [
        {"context": length, "starts": [case["start"] for case in cases if case["context"] == length]}
        for length in CONTEXTS
    ]
    if expected_windows != metadata["windows"]:
        raise ValueError("WikiText offset manifest differs from the required selection rule")

    def evaluate_case(runner: "Qwen2Runner", case: dict) -> dict:
        start, context = case["start"], case["context"]
        boundary = start + context
        prompt = tokens[start:boundary].tolist()
        suffix = tokens[boundary:boundary + CONTINUATION].tolist()
        return {**case, **score_window(runner, prompt, suffix)}

    records = evaluate_pairs(
        run_dir, {"task": "conditional-ppl", "split": split, "manifest": sha256(receipt_path),
                  "tokens": token_sha},
        cases, evaluate_case,
    )
    rows = []
    for length in CONTEXTS:
        ids = [case["case_id"] for case in cases if case["context"] == length]
        bf16, int8 = [[records[backend, case_id]["nll"] for case_id in ids] for backend in BACKENDS]
        totals = len(ids) * CONTINUATION
        baseline_ppl, int8_ppl = math.exp(sum(bf16) / totals), math.exp(sum(int8) / totals)
        differences = [(candidate - baseline) / CONTINUATION for baseline, candidate in zip(bf16, int8, strict=True)]
        low, high = paired_ci(differences, log_ratio=True)
        delta = int8_ppl / baseline_ppl - 1.0
        rows.append({
            "context_tokens": length, "windows": len(ids), "scored_tokens_per_backend": totals,
            "bf16_ppl": baseline_ppl, "pageturn_ppl": int8_ppl, "relative_ppl_change": delta,
            "paired_ci_low": low, "paired_ci_high": high, "meets_2pct_target": delta <= 0.02,
        })
    pair_rows = [{
        **case,
        "bf16_nll": records["flashinfer-bf16", case["case_id"]]["nll"],
        "pageturn_nll": records["pageturn-int8", case["case_id"]]["nll"],
        "paired_nll_difference": (
            records["pageturn-int8", case["case_id"]]["nll"]
            - records["flashinfer-bf16", case["case_id"]]["nll"]
        ),
    } for case in cases]
    from .records import write_jsonl

    write_jsonl(run_dir / "paired-windows.jsonl", pair_rows)
    finish_report(
        run_dir, rows, "WikiText conditional continuation perplexity",
        f"Paired {split} windows score 256 ground-truth continuation tokens each. "
        "The 95% intervals use 10,000 paired window resamples with seed 2027. "
        "Per-window NLL differences are in paired-windows.jsonl.",
    )
    return run_dir
