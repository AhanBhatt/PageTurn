"""Prepare immutable WikiText token windows and the RULER retrieval subset."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from pageturn.assets import DATASET_PATH, MODEL_PATH, read_lock, sha256, verify_hashes, write_json

from .records import finish_report, read_jsonl, write_jsonl

PREPARED = Path("assets/prepared")
RULER_ROOT = Path("third_party/RULER")
CONTEXTS = (2048, 8192, 16384)
RULER_TASKS = ("niah_single_1", "niah_multikey_2")
CONTINUATION = 256
RULER_OUTPUT = 32
DEVELOPMENT_SEED = 17
FINAL_SEED = 2027
WINDOW_COUNTS = {"validation": (4, 4, 4), "test": (32, 16, 8)}


def window_starts(total: int, context: int, continuation: int, count: int) -> list[int]:
    limit = total - context - continuation
    if min(context, continuation, count) <= 0 or limit < 0:
        raise ValueError("the split does not have enough tokens for the requested windows")
    if count == 1:
        return [0]
    if limit < count - 1:
        raise ValueError("the split does not have enough distinct window starts")
    return [index * limit // (count - 1) for index in range(count)]


def performance_traces(total: int) -> list[dict]:
    rng = np.random.default_rng(DEVELOPMENT_SEED)
    shapes = [(batch, prompt) for batch in (1, 2, 4, 8) for prompt in (512, 2048, 8192)]
    shapes.extend(((1, 16384), (1, 32512)))
    traces = []
    for batch, prompt in shapes:
        possible_starts = total - prompt - CONTINUATION + 1
        if possible_starts < batch:
            raise ValueError(f"validation split cannot provide the {batch} x {prompt} trace")
        traces.append(
            {
                "case_id": f"b{batch}_p{prompt}",
                "batch": batch,
                "prompt_length": prompt,
                "continuation_length": CONTINUATION,
                "starts": rng.choice(possible_starts, size=batch, replace=False).tolist(),
            }
        )
    return traces


def prepare_wikitext(split: str, tokenizer: Any, lock: dict) -> dict:
    from datasets import load_from_disk

    source = json.loads((DATASET_PATH / "pageturn-source.json").read_text(encoding="utf-8"))
    expected = {key: lock[key] for key in ("dataset_id", "dataset_revision", "dataset_config")}
    if source != expected:
        raise ValueError("local WikiText dataset does not match the locked source")
    rows = load_from_disk(str(DATASET_PATH))[split]
    text = "\n\n".join(rows["text"])
    tokens = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
    path = PREPARED / "wikitext" / f"{split}.tokens.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stage the complete NPY before replacing a previous successful preparation.
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        np.save(staged, tokens, allow_pickle=False)
        staged.replace(path)
    receipt = {
        **expected,
        "tokenizer_revision": lock["model_revision"],
        "tokenizer_file_sha256": lock["model_sha256"]["tokenizer.json"],
        "split": split,
        "normalization": "join rows in order with two newline characters",
        "add_special_tokens": False,
        "token_file": path.as_posix(),
        "token_sha256": sha256(path),
        "dtype": tokens.dtype.name,
        "token_count": len(tokens),
        "continuation_length": CONTINUATION,
        "windows": [
            {
                "context": context,
                "starts": window_starts(len(tokens), context, CONTINUATION, count),
            }
            for context, count in zip(CONTEXTS, WINDOW_COUNTS[split], strict=True)
        ],
    }
    write_json(path.with_name(f"{split}.json"), receipt)
    if split == "validation":
        write_json(
            PREPARED / "perf-traces.json",
            {
                "seed": DEVELOPMENT_SEED,
                "split": split,
                "token_file": path.as_posix(),
                "token_sha256": receipt["token_sha256"],
                "cases": performance_traces(len(tokens)),
            },
        )
    return receipt


def wrap_ruler_rows(rows: list[dict], tokenizer: Any) -> list[dict]:
    wrapped = []
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["input"]}],
            tokenize=True,
            add_generation_prompt=True,
        )
        wrapped.append({**row, "token_ids": ids, "prompt_length": len(ids)})
    return wrapped


def prepare_ruler_cell(split: str, task: str, budget: int, tokenizer: Any, lock: dict) -> dict:
    target = PREPARED / "ruler" / split / task
    target.mkdir(parents=True, exist_ok=True)
    count, seed = (8, DEVELOPMENT_SEED) if split == "validation" else (64, FINAL_SEED)
    stamp = {
        "split": split,
        "task": task,
        "budget": budget,
        "count": count,
        "seed": seed,
        "python_hash_seed": seed,
        "max_output_tokens": RULER_OUTPUT,
        "ruler_revision": lock["ruler_revision"],
        "ruler_task_sha256": lock["ruler_sha256"]["scripts/synthetic.yaml"],
        "tokenizer_revision": lock["model_revision"],
        "chat_protocol": "qwen-user-message-v1",
    }
    receipt_path = target / f"{budget}.json"
    raw_path = target / f"{budget}.raw.jsonl"
    prepared_path = target / f"{budget}.jsonl"
    if all(path.exists() for path in (receipt_path, raw_path, prepared_path)):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            all(receipt.get(key) == value for key, value in stamp.items())
            and receipt["raw_sha256"] == sha256(raw_path)
            and receipt["prepared_sha256"] == sha256(prepared_path)
        ):
            return receipt

    max_sequence = budget - 64
    attempts = []
    env = dict(
        os.environ,
        PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        PYTHONHASHSEED=str(seed),
    )
    with TemporaryDirectory(dir=target) as staging:
        for attempt in range(1, 9):
            new_dir = Path(staging) / f"attempt-{attempt}"
            generator = [
                (RULER_ROOT / "scripts/data/prepare.py").as_posix(),
                "--benchmark",
                "synthetic",
                "--task",
                task,
                "--tokenizer_path",
                MODEL_PATH.as_posix(),
                "--tokenizer_type",
                "hf",
                "--max_seq_length",
                str(max_sequence),
                "--model_template_type",
                "base",
                "--num_samples",
                str(count),
                "--random_seed",
                str(seed),
                "--subset",
                split,
            ]
            process = subprocess.run(
                [sys.executable, *generator, "--save_dir", new_dir.as_posix()],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            raw = new_dir / task / f"{split}.jsonl"
            if not raw.is_file():
                raise RuntimeError(f"RULER did not produce {raw}\n{process.stdout}\n{process.stderr}")
            rows = read_jsonl(raw)
            if len(rows) != count or len({row["index"] for row in rows}) != count:
                raise RuntimeError(f"RULER did not produce {count} unique examples for {task} at {budget}")
            wrapped = wrap_ruler_rows(rows, tokenizer)
            max_overflow = max(row["prompt_length"] + RULER_OUTPUT - budget for row in wrapped)
            attempts.append({"args": generator, "max_overflow": max(0, max_overflow)})
            if max_overflow <= 0:
                raw.replace(raw_path)
                staged = Path(staging) / prepared_path.name
                write_jsonl(staged, wrapped)
                staged.replace(prepared_path)
                break
            max_sequence -= max_overflow + 8
            if max_sequence < 1:
                raise RuntimeError(f"chat overhead prevents preparing {task} within budget {budget}")
        else:
            raise RuntimeError(f"{task} still exceeds budget {budget} after eight attempts")

    lengths = [row["prompt_length"] for row in wrapped]
    receipt = {
        **stamp,
        "attempts": attempts,
        "raw_file": raw_path.as_posix(),
        "raw_sha256": sha256(raw_path),
        "prepared_file": prepared_path.as_posix(),
        "prepared_sha256": sha256(prepared_path),
        "min_prompt_tokens": min(lengths),
        "max_prompt_tokens": max(lengths),
        "example_ids": [row["index"] for row in wrapped],
    }
    write_json(receipt_path, receipt)
    return receipt


def prepare(suite: str, run_dir: Path) -> Path:
    from transformers import AutoTokenizer

    if suite not in {"development", "release"}:
        raise ValueError("data suite must be development or release")
    lock = read_lock()
    verify_hashes(
        MODEL_PATH, {key: value for key, value in lock["model_sha256"].items() if key != "model.safetensors"}
    )
    local_revision = subprocess.check_output(
        ["git", "-C", str(RULER_ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if local_revision != lock["ruler_revision"]:
        raise ValueError("RULER checkout does not match the asset lock")
    verify_hashes(RULER_ROOT, lock["ruler_sha256"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    split = "validation" if suite == "development" else "test"
    records = [prepare_wikitext(split, tokenizer, lock)]
    if split != "validation":
        records.append(prepare_wikitext("validation", tokenizer, lock))
    for task in RULER_TASKS:
        for budget in CONTEXTS:
            print(f"Preparing RULER {split} {task} at {budget}", flush=True)
            records.append(prepare_ruler_cell(split, task, budget, tokenizer, lock))

    summaries = [
        {
            "case_id": f"wikitext-{record['split']}"
            if "windows" in record
            else f"{record['task']}-{record['budget']}",
            "items": record["token_count"] if "windows" in record else record["count"],
            "status": "ok",
        }
        for record in records
    ]
    write_jsonl(run_dir / "raw.jsonl", records)
    finish_report(
        run_dir,
        summaries,
        "Prepared inputs",
        "Raw records contain token counts, checksums, input revisions, and selected example identifiers.",
    )
    return run_dir
