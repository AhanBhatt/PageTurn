"""Supported single-GPU attention backends."""

DEFAULT_CACHE_BYTES = 1024 * 2**20
DEFAULT_TENSOR_CORES = True


def make_backend(
    name: str,
    cache_budget_bytes: int = DEFAULT_CACHE_BYTES,
    *,
    device="cuda",
    tensor_cores: bool = DEFAULT_TENSOR_CORES,
):
    if name == "flashinfer-bf16":
        from pageturn.backends.flashinfer_bf16 import FlashInferBF16Backend

        return FlashInferBF16Backend(cache_budget_bytes, device=device, tensor_cores=tensor_cores)
    if name == "flashinfer-fp8":
        from pageturn.backends.flashinfer_fp8 import FlashInferFP8Backend

        return FlashInferFP8Backend(cache_budget_bytes, device=device)
    if name in ("pageturn-int8", "pageturn-reference"):
        from pageturn.backends.pageturn_int8 import PageTurnBackend

        return PageTurnBackend(
            cache_budget_bytes, device=device, reference=(name == "pageturn-reference")
        )
    raise ValueError(f"Unsupported attention backend {name!r}")
