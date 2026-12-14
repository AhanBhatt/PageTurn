"""Checkpoint contracts are testable without CUDA, model downloads or FlashInfer."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, Qwen2Config

from pageturn import cache_budget_for_pages
from pageturn.assets import read_lock
from pageturn.backends import FIXED_METADATA_BYTES, INDEX_BYTES
from pageturn.cache.page_pool import CacheLayout
from pageturn.cli import parser
from pageturn.geometry import QWEN, SMOLLM2
from pageturn.model._projection_experiment import PackedLayer
from pageturn.model.adapters import ADAPTERS
from pageturn.model.generation import generate
from pageturn.model.loader import load_model
from pageturn.model.runner import DecoderRunner


def config(name):
    adapter = ADAPTERS[name]
    geometry = adapter.expected
    factory = Qwen2Config if name == "qwen" else LlamaConfig
    return factory(
        architectures=[adapter.architecture],
        num_hidden_layers=geometry.num_layers,
        max_position_embeddings=geometry.max_length,
        num_attention_heads=geometry.num_query_heads,
        num_key_value_heads=geometry.num_kv_heads,
        hidden_size=geometry.hidden_size,
        intermediate_size=adapter.intermediate_size,
        vocab_size=adapter.vocab_size,
        rope_theta=geometry.rope_theta,
        tie_word_embeddings=True,
        dtype=torch.bfloat16,
    )


@pytest.mark.parametrize("name", ["qwen", "smollm2"])
def test_pinned_adapter_contract(name):
    adapter = ADAPTERS[name]
    checkpoint = config(name)
    geometry = adapter.validate(checkpoint)
    assert geometry == adapter.expected and geometry is not adapter.expected
    assert read_lock(name)["model_sha256"]["model.safetensors"]
    assert read_lock(name)["dataset_revision"] == read_lock()["dataset_revision"]
    assert parser().parse_args(["generate", "--model", name, "--prompt", "x"]).model == name
    assert parser().parse_args(["assets", "download", "--model", name]).model == name
    loaded = SimpleNamespace(geometry=geometry, model=SimpleNamespace(config=checkpoint), device="cuda")
    with pytest.raises(ValueError, match="model limit"):
        generate(SimpleNamespace(loaded=loaded), [[1] * geometry.max_length], 1)
    with pytest.raises(ValueError, match="matching geometry"):
        DecoderRunner(loaded, SimpleNamespace(device="cuda", geometry=replace(geometry, max_length=64)))


@pytest.mark.parametrize("name", ["qwen", "smollm2"])
@pytest.mark.parametrize("field,value", [
    ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
    ("rope_interleaved", True), ("partial_rotary_factor", 0.5), ("rope_theta", float("nan")),
    ("max_position_embeddings", 16384), ("head_dim", 96), ("num_attention_heads", 0),
    ("num_key_value_heads", 7), ("num_hidden_layers", 0), ("tie_word_embeddings", False),
    ("sliding_window", 4096), ("layer_types", ["sliding_attention"]),
    ("model_type", "unknown"), ("dtype", torch.float16), ("quantization_config", {}),
])
def test_unsupported_configuration_is_rejected(name, field, value):
    checkpoint = config(name)
    setattr(checkpoint, field, value)
    with pytest.raises(ValueError):
        ADAPTERS[name].validate(checkpoint)


def test_unknown_model_is_rejected_before_loading_weights():
    with pytest.raises(ValueError, match="Unknown model"):
        load_model(model="unknown")
    with pytest.raises(ValueError, match="Unknown model"):
        read_lock("unknown")
    with pytest.raises(ValueError, match="model_type"):
        ADAPTERS["smollm2"].validate(config("qwen"))


@pytest.mark.parametrize("geometry,token_bytes", [(QWEN, 28672), (SMOLLM2, 40960)])
def test_minimum_cache_budget(geometry, token_bytes):
    assert geometry.bf16_bytes_per_token == token_bytes
    layout = CacheLayout.from_geometry(geometry)
    for pages in (1, 2, 16):
        for name in ("pageturn-int8", "pageturn-reference"):
            budget = cache_budget_for_pages(name, pages, geometry)
            assert layout.page_capacity(budget) == pages
            assert layout.page_capacity(budget - 1) == pages - 1
        for name, size in (("flashinfer-bf16", token_bytes), ("flashinfer-fp8", token_bytes // 2)):
            budget = cache_budget_for_pages(name, pages, geometry)
            assert budget == pages * (size * 64 + INDEX_BYTES) + FIXED_METADATA_BYTES


@pytest.mark.parametrize("bias", [True, False])
@torch.inference_mode()
def test_optional_packing_preserves_values_aliases_and_native_projections(bias):
    def linear(width, *, biased=False):
        return torch.nn.Linear(128, width, bias=biased, dtype=torch.bfloat16)

    attention = SimpleNamespace(
        q_proj=linear(128, biased=bias),
        k_proj=linear(64, biased=bias),
        v_proj=linear(64, biased=bias),
    )
    mlp = SimpleNamespace(
        gate_proj=linear(128), up_proj=linear(128), down_proj=linear(128), act_fn=torch.nn.SiLU()
    )
    original_modules = (attention.q_proj, attention.k_proj, attention.v_proj, mlp.gate_proj, mlp.up_proj)
    snapshots = [module.weight.clone() for module in original_modules]
    packed = PackedLayer.from_layer(SimpleNamespace(self_attn=attention, mlp=mlp))
    for i, module in enumerate(original_modules):
        target = packed.qkv if i < 3 else packed.gate_up
        assert module.weight.untyped_storage().data_ptr() == target.untyped_storage().data_ptr()
        assert torch.equal(module.weight, snapshots[i])
    for batch in (1, 4):
        x = torch.randn(batch, 128, dtype=torch.bfloat16)
        for out, module in zip(packed.project(x, 64), original_modules[:3], strict=True):
            torch.testing.assert_close(out.flatten(1), module(x))
        expected = mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))
        torch.testing.assert_close(packed.feed_forward(mlp, x), expected)
