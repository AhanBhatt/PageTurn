#!/usr/bin/env python3
"""Resolve explicit immutable revisions and write a candidate PageTurn asset lock."""

import argparse
import hashlib
import os
import re
import subprocess
from pathlib import Path


def _full_sha(revision: str | None) -> str:
    if revision is None or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError(f"Expected a full upstream Git SHA, found {revision!r}")
    return revision


def _model_lock(api, lock: dict, revision: str) -> dict:
    from huggingface_hub import hf_hub_download

    from pageturn.assets import MODEL_FILES, sha256

    model_id = lock["model_id"]
    metadata = api.model_info(model_id, revision=revision, files_metadata=True)
    full_sha = _full_sha(metadata.sha)
    metadata_files = {entry.rfilename: entry for entry in metadata.siblings or ()}
    required = (*MODEL_FILES, "model.safetensors")
    if missing := sorted(set(required) - metadata_files.keys()):
        raise ValueError(
            f"Checkpoint revision {full_sha} does not contain the supported single-shard layout: {missing}"
        )
    hashes = {}
    for name in required:
        lfs = metadata_files[name].lfs
        if name == "model.safetensors" and lfs is not None:
            digest = lfs.sha256
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("Invalid SHA256 in the pinned model Git LFS metadata")
        else:
            path = hf_hub_download(model_id, name, revision=full_sha)
            digest = sha256(Path(path))
        hashes[name] = digest
    return {"model_revision": full_sha, "model_sha256": hashes}


def _ruler_lock(lock: dict) -> dict:
    ruler = "third_party/RULER"
    index = subprocess.check_output(["git", "ls-files", "--stage", "--", ruler], text=True).split()
    if len(index) != 4 or index[0] != "160000" or index[2:] != ["0", ruler]:
        raise ValueError("Expected a single staged RULER gitlink")
    revision = _full_sha(index[1])
    hashes = {}
    for filename in lock["ruler_sha256"]:
        data = subprocess.check_output(["git", "-C", ruler, "show", f"{revision}:{filename}"])
        hashes[filename] = hashlib.sha256(data).hexdigest()
    return {"ruler_revision": revision, "ruler_sha256": hashes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-revision", help="Explicit revision of the currently pinned Qwen model")
    parser.add_argument(
        "--dataset-revision", help="Explicit revision of the currently pinned WikiText dataset"
    )
    parser.add_argument("--ruler-from-gitlink", action="store_true", help="Read the staged RULER gitlink")
    parser.add_argument("--output", type=Path, required=True, help="Path for a new candidate JSON file")
    args = parser.parse_args()
    if not (args.model_revision or args.dataset_revision or args.ruler_from_gitlink):
        parser.error("Supply at least one explicit revision or --ruler-from-gitlink")

    from pageturn.assets import ASSET_LOCK, read_lock, write_json

    output = args.output.resolve()
    os.chdir(Path(__file__).resolve().parents[1])
    if output == ASSET_LOCK.resolve() or output.exists():
        parser.error("Choose a new output path outside the checked-in asset lock")
    lock = read_lock()
    if args.model_revision or args.dataset_revision:
        from huggingface_hub import HfApi

        api = HfApi()
        if args.model_revision:
            lock.update(_model_lock(api, lock, args.model_revision))
        if args.dataset_revision:
            dataset_info = api.dataset_info(lock["dataset_id"], revision=args.dataset_revision)
            lock["dataset_revision"] = _full_sha(dataset_info.sha)
    if args.ruler_from_gitlink:
        lock.update(_ruler_lock(lock))
    write_json(output, lock)
    print(f"Candidate asset lock written to {output}")


if __name__ == "__main__":
    main()
