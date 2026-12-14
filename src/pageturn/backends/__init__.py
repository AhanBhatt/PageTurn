"""Supported single-GPU attention backends."""

from pageturn.cache.request_state import MAX_SLOTS, PAGE_SIZE
from pageturn.geometry import QWEN, Geometry

DEFAULT_CACHE_BYTES = 1024 * 2**20
DEFAULT_TENSOR_CORES = True
INDEX_BYTES = 4
# FlashInfer's two indptr vectors, last-page lengths and two append vectors.
FIXED_METADATA_BYTES = INDEX_BYTES * (5 * MAX_SLOTS + 2)


def cache_budget_for_pages(name: str, pages: int, geometry: Geometry = QWEN) -> int:
    """Minimum arena bytes, excluding decode workspace. Count physical pages across requests."""
    if type(pages) is not int or pages < 0:
        raise ValueError("Expected a non-negative integer number of pages")
    if name in ("pageturn-int8", "pageturn-reference"):
        from pageturn.cache.page_pool import CacheLayout

        layout = CacheLayout.from_geometry(geometry)
        return layout.tail_bytes + layout.metadata_bytes + pages * layout.page_bytes
    if name in ("flashinfer-bf16", "flashinfer-fp8"):
        if not 1 <= pages <= MAX_SLOTS * ((geometry.max_length + PAGE_SIZE - 1) // PAGE_SIZE):
            raise ValueError("FlashInfer page count outside the supported range")
        payload = PAGE_SIZE * geometry.bf16_bytes_per_token
        if name == "flashinfer-fp8":
            payload //= 2
        return FIXED_METADATA_BYTES + pages * (payload + INDEX_BYTES)
    raise ValueError(f"Unsupported attention backend {name!r}")


def make_backend(
    name: str,
    cache_budget_bytes: int = DEFAULT_CACHE_BYTES,
    *,
    device="cuda",
    tensor_cores: bool = DEFAULT_TENSOR_CORES,
    geometry: Geometry = QWEN,
    reuse_plan: bool = True,
    fixed_split_size: int | None = None,
    disable_split_kv: bool = False,
):
    plan_options = {
        "reuse_plan": reuse_plan,
        "fixed_split_size": fixed_split_size,
        "disable_split_kv": disable_split_kv,
    }
    if name == "flashinfer-bf16":
        from pageturn.backends.flashinfer_bf16 import FlashInferBF16Backend

        return FlashInferBF16Backend(
            cache_budget_bytes, device=device, tensor_cores=tensor_cores, geometry=geometry, **plan_options
        )
    if name == "flashinfer-fp8":
        from pageturn.backends.flashinfer_fp8 import FlashInferFP8Backend

        if not tensor_cores:
            raise ValueError("The FP8 backend requires tensor cores")
        return FlashInferFP8Backend(cache_budget_bytes, device=device, geometry=geometry, **plan_options)
    if name in ("pageturn-int8", "pageturn-reference"):
        if fixed_split_size is not None or disable_split_kv:
            raise ValueError("FlashInfer split settings require a FlashInfer backend")
        from pageturn.backends.pageturn_int8 import PageTurnBackend

        return PageTurnBackend(
            cache_budget_bytes, device=device, reference=(name == "pageturn-reference"), geometry=geometry
        )
    raise ValueError(f"Unsupported attention backend {name!r}")
