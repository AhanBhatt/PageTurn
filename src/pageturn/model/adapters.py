"""Validated bindings to the checkpoint families' native Transformers modules."""

from dataclasses import fields
from typing import ClassVar

import torch
from transformers import PretrainedConfig
from transformers.models.llama import modeling_llama
from transformers.models.qwen2 import modeling_qwen2

from pageturn.geometry import QWEN, SMOLLM2, Geometry


class DecoderAdapter:
    """Full causal attention, separate Q/K/V projections and standard RoPE."""

    expected: ClassVar[Geometry]
    family: ClassVar[str]
    architecture: ClassVar[str]
    vocab_size: ClassVar[int]
    intermediate_size: ClassVar[int]

    @classmethod
    def validate(cls, config: PretrainedConfig) -> Geometry:
        expected_fields = {
            "model_type": cls.family,
            "architectures": [cls.architecture],
            "hidden_act": "silu",
            "tie_word_embeddings": True,
            "vocab_size": cls.vocab_size,
            "intermediate_size": cls.intermediate_size,
            "rope_scaling": None,
            "quantization_config": None,
            "dtype": torch.bfloat16,
        }
        for key, expected in expected_fields.items():
            actual = getattr(config, key, None)
            if expected != actual:
                raise ValueError(f"Unsupported {key}={actual!r}, expected {expected!r}")
        if (
            getattr(config, "rope_interleaved", False)
            or getattr(config, "partial_rotary_factor", 1) != 1
            or getattr(config, "use_sliding_window", False)
            or getattr(config, "sliding_window", None) is not None
            or getattr(config, "pretraining_tp", 1) != 1
        ):
            raise ValueError("Only full, unscaled, non-interleaved RoPE attention is supported")
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None and layer_types != ["full_attention"] * config.num_hidden_layers:
            raise ValueError("Only full attention layers are supported")

        query_heads = config.num_attention_heads
        if type(query_heads) is not int or query_heads < 1 or type(config.hidden_size) is not int:
            raise ValueError("Invalid attention head count or hidden size")
        geometry = Geometry(
            num_layers=config.num_hidden_layers,
            num_query_heads=query_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=getattr(config, "head_dim", config.hidden_size // query_heads),
            hidden_size=config.hidden_size,
            max_length=config.max_position_embeddings,
            rope_theta=config.rope_theta,
        )
        for field in fields(geometry):
            actual = getattr(geometry, field.name)
            if actual != getattr(cls.expected, field.name):
                raise ValueError(f"Unsupported {cls.family} {field.name}={actual!r}")
        return geometry


class QwenAdapter(DecoderAdapter):
    expected = QWEN
    family = "qwen2"
    architecture = "Qwen2ForCausalLM"
    vocab_size = 151936
    intermediate_size = 8960
    rotate = staticmethod(modeling_qwen2.apply_rotary_pos_emb)

    @classmethod
    def validate(cls, config: PretrainedConfig) -> Geometry:
        if not getattr(config, "attention_bias", True):
            raise ValueError("Qwen2 requires biased Q/K/V projections")
        return super().validate(config)


class LlamaAdapter(DecoderAdapter):
    expected = SMOLLM2
    family = "llama"
    architecture = "LlamaForCausalLM"
    vocab_size = 49152
    intermediate_size = 2560
    rotate = staticmethod(modeling_llama.apply_rotary_pos_emb)

    @classmethod
    def validate(cls, config: PretrainedConfig) -> Geometry:
        if getattr(config, "attention_bias", False) or getattr(config, "mlp_bias", False):
            raise ValueError("SmolLM2 requires bias-free attention and MLP projections")
        return super().validate(config)


ADAPTERS = {"qwen": QwenAdapter, "smollm2": LlamaAdapter}
