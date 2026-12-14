"""Backwards-compatible import for v1 experiments."""

from .runner import DecoderRunner as Qwen2Runner

__all__ = ["Qwen2Runner"]
