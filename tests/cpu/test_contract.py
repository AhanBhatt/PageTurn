"""Reconcile the declarative single-model contract and checkpointed runs."""

from pathlib import Path

import pytest
import yaml

from pageturn.assets import read_lock
from pageturn.backends.base import MAX_REQUESTS, PAGE_SIZE
from pageturn.cache.page_pool import CacheLayout
from pageturn.model.loader import HEAD_DIM, HIDDEN_SIZE, MAX_LENGTH, NUM_KV_HEADS, NUM_LAYERS, NUM_QUERY_HEADS
from pageturn.runs import source_hashes, validate_resume


def test_model_contract_matches_implementation_and_asset_lock():
    cfg = yaml.safe_load(Path("configs/model.yaml").read_text())
    model, cache, assets = cfg["model"], cfg["cache"], read_lock()
    assert model["id"] == assets["model_id"]
    assert model["revision"] == assets["model_revision"]
    assert model["layers"] == NUM_LAYERS
    assert model["hidden_size"] == HIDDEN_SIZE
    assert model["query_heads"] == NUM_QUERY_HEADS
    assert model["kv_heads"] == NUM_KV_HEADS
    assert model["head_dim"] == HEAD_DIM
    assert model["maximum_tokens"] == MAX_LENGTH
    assert cache["max_requests"] == MAX_REQUESTS
    assert cache["page_size"] == PAGE_SIZE
    layout = CacheLayout(MAX_REQUESTS, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, MAX_LENGTH)
    assert layout.page_bytes == 960_512
    assert layout.tail_bytes == 14 * 2**20
    assert layout.metadata_bytes == 16_612


def test_resume_permits_only_unrelated_commits():
    snapshot = source_hashes()
    assert "kernels/decode.py" in snapshot and "bench/decode.py" in snapshot
    previous = {
        "category": "bench-decode",
        "input_hashes": {"dispatch": "fixed"},
        "assets": {"model": "fixed"},
        "config_hash": "parameters",
        "environment_fingerprint": "same",
        "source_hashes": snapshot,
        "git_sha": "earlier",
    }
    current = previous | {"git_sha": "later"}
    validate_resume(previous, current)
    for key in (
        "source_hashes",
        "assets",
        "category",
        "input_hashes",
        "environment_fingerprint",
        "config_hash",
    ):
        with pytest.raises(ValueError):
            validate_resume(previous, current | {key: "changed"})
    del previous["source_hashes"]
    with pytest.raises(ValueError, match="git_sha"):
        validate_resume(previous, current)
