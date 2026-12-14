"""Compressed KV caching and GPU paged attention for LLM inference."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .backends import cache_budget_for_pages, make_backend
from .geometry import Geometry

if TYPE_CHECKING:
    from .model.generation import GenerationResult
    from .model.runner import DecoderRunner

__all__ = ["Geometry", "PageTurn", "cache_budget_for_pages", "make_backend"]


class PageTurn:
    """Single-stream chat inference. Reuse one instance for successive batches."""

    def __init__(self, runner: "DecoderRunner"):
        self.runner = runner

    @classmethod
    def from_pretrained(
        cls,
        model: str = "qwen",
        *,
        backend: str = "pageturn-int8",
        cache_budget_mib: int = 1024,
        asset_dir: str | Path | None = None,
        device: str = "cuda",
    ) -> "PageTurn":
        """Load locally downloaded BF16 weights and allocate the cache once."""
        from .model.loader import load_model
        from .model.runner import DecoderRunner

        if type(cache_budget_mib) is not int or cache_budget_mib <= 0:
            raise ValueError("cache_budget_mib must be a positive integer")
        loaded = load_model(asset_dir, device=device, model=model)
        cache = make_backend(
            backend, cache_budget_mib * 2**20, device=loaded.device, geometry=loaded.geometry
        )
        return cls(DecoderRunner(loaded, cache))

    def generate(
        self, prompts: str | Sequence[str], max_new_tokens: int = 128, *, stop_at_eos: bool = True
    ) -> "GenerationResult":
        """Greedy chat completion. Results contain one text and token list per input."""
        from .model.generation import generate

        if isinstance(prompts, str):
            prompts = [prompts]
        if not 1 <= len(prompts) <= 8 or not all(isinstance(prompt, str) for prompt in prompts):
            raise ValueError("Supply one to eight prompt strings")
        ids = [self.runner.loaded.encode_prompt(prompt) for prompt in prompts]
        return generate(self.runner, ids, max_new_tokens, stop_at_eos=stop_at_eos)
