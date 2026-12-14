"""Tensor dimensions shared by attention, paging and model adapters."""

import math
from dataclasses import dataclass

MAX_CONTEXT = 32_768


@dataclass(frozen=True, slots=True)
class Geometry:
    num_layers: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    max_length: int
    hidden_size: int
    rope_theta: float

    def __post_init__(self) -> None:
        for name in (
            "num_layers", "num_query_heads", "num_kv_heads", "head_dim", "max_length", "hidden_size"
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.head_dim not in (64, 128) or self.hidden_size != self.head_dim * self.num_query_heads:
            raise ValueError("Expected head_dim 64 or 128 and hidden_size = query heads x head_dim")
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("Query heads must be divisible by KV heads")
        if self.max_length > MAX_CONTEXT:
            raise ValueError(f"Context exceeds {MAX_CONTEXT} tokens")
        if type(self.rope_theta) not in (int, float) or not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("Expected a finite, positive rope_theta")

    @property
    def bf16_bytes_per_token(self) -> int:
        return self.num_layers * 2 * self.num_kv_heads * self.head_dim * 2


# Pinned checkpoint contracts and defaults for existing single-model callers.
# The loader constructs the runtime geometry from the local configuration.
QWEN = Geometry(28, 12, 2, 128, 32_768, 1536, 1_000_000.0)
SMOLLM2 = Geometry(32, 15, 5, 64, 8192, 960, 100_000.0)
