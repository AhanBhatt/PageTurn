"""Immutable inputs and local asset provenance."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

ASSET_LOCK = Path("artifacts/assets.json")
MODEL_PATH = Path("assets/model")
MODEL_PATHS = {"qwen": MODEL_PATH, "smollm2": Path("assets/smollm2")}
DATASET_PATH = Path("assets/wikitext2")
# Inputs to the historical Qwen lock refresh script.
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "LICENSE",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_lock(model: str = "qwen") -> dict:
    if model not in MODEL_PATHS:
        raise ValueError(f"Unknown model {model!r}. Choose from {tuple(MODEL_PATHS)}")
    lock = json.loads(ASSET_LOCK.read_text(encoding="utf-8"))
    if model != "qwen":
        override = json.loads(ASSET_LOCK.with_name(f"assets-{model}.json").read_text(encoding="utf-8"))
        if set(override) != {"model_id", "model_revision", "model_sha256"}:
            raise ValueError(f"Invalid model lock for {model}")
        lock.update(override)
    for key in ("model_revision", "dataset_revision", "ruler_revision"):
        revision = lock[key]
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"{key} must be a full immutable commit SHA")
    return lock


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, indent=2)
        stream.write("\n")
    temporary.replace(path)


def verify_hashes(root: Path, expected: dict[str, str]) -> dict[str, str]:
    measured = {}
    for relative, expected_hash in expected.items():
        actual_hash = sha256(root / relative)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA256 mismatch for {root / relative}")
        measured[relative] = actual_hash
    return measured


def download_assets(*, model_only: bool = False, model: str = "qwen") -> dict:
    from huggingface_hub import snapshot_download

    lock = read_lock(model)
    model_path = MODEL_PATHS[model]
    snapshot_download(
        lock["model_id"],
        revision=lock["model_revision"],
        local_dir=model_path,
        allow_patterns=list(lock["model_sha256"]),
    )
    model_hashes = verify_hashes(model_path, lock["model_sha256"])
    if "model.safetensors" not in model_hashes:
        raise ValueError("The lock must include model.safetensors")
    receipt = {"lock": lock, "model_sha256": model_hashes}
    if not model_only:
        from datasets import load_dataset, load_from_disk

        if not DATASET_PATH.exists():
            dataset = load_dataset(
                lock["dataset_id"], lock["dataset_config"], revision=lock["dataset_revision"]
            )
            with tempfile.TemporaryDirectory(dir=DATASET_PATH.parent) as staging:
                staged = Path(staging) / "wikitext2"
                dataset.save_to_disk(str(staged))
                write_json(
                    staged / "pageturn-source.json",
                    {key: lock[key] for key in ("dataset_id", "dataset_revision", "dataset_config")},
                )
                staged.rename(DATASET_PATH)
        dataset_source = json.loads((DATASET_PATH / "pageturn-source.json").read_text(encoding="utf-8"))
        if any(lock[key] != value for key, value in dataset_source.items()) or len(dataset_source) != 3:
            raise ValueError(f"Dataset in {DATASET_PATH} does not match the asset lock")
        receipt["wikitext_rows"] = {
            split: len(rows) for split, rows in load_from_disk(str(DATASET_PATH)).items()
        }
        ruler = Path("third_party/RULER")
        revision = subprocess.check_output(["git", "-C", str(ruler), "rev-parse", "HEAD"], text=True).strip()
        if revision != lock["ruler_revision"]:
            raise ValueError("RULER revision does not match the asset lock")
        receipt["ruler_sha256"] = verify_hashes(ruler, lock["ruler_sha256"])
    suffix = "" if model == "qwen" else f"-{model}"
    write_json(Path(f"assets/download-receipt{suffix}.json"), receipt)
    return receipt
