"""Shared token-major attention interface."""

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence

import torch

from pageturn.cache.request_state import MAX_SLOTS, PAGE_SIZE
from pageturn.geometry import Geometry

MAX_REQUESTS = MAX_SLOTS
RequestId = Hashable
__all__ = [
    "MAX_REQUESTS",
    "PAGE_SIZE",
    "AttentionBackend",
    "RequestId",
    "causal_prefill",
    "check_capacity",
    "cuda_device",
]


class AttentionBackend(ABC):
    """A single worker on one CUDA stream owns each backend instance.

    K is post-RoPE, and V is unrotated. Q, K, V, and attention outputs use
    [tokens or active requests, heads, head_dim] contiguous BF16 tensors.
    """

    device: torch.device
    name: str
    geometry: Geometry

    def _validate_kv(self, k: torch.Tensor, v: torch.Tensor, rows: int) -> None:
        # Kernels index contiguous storage directly. A shape mismatch can
        # otherwise redirect writes to the next physical page.
        shape = (rows, self.geometry.num_kv_heads, self.geometry.head_dim)
        if (
            k.shape != shape or v.shape != shape or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16
            or k.device != self.device or v.device != self.device
            or not k.is_contiguous() or not v.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous BF16 K/V {shape} on {self.device}")

    def _validate_query(self, q: torch.Tensor, rows: int) -> None:
        shape = (rows, self.geometry.num_query_heads, self.geometry.head_dim)
        if (
            q.shape != shape or q.dtype != torch.bfloat16 or q.device != self.device or not q.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous BF16 queries {shape} on {self.device}")

    @abstractmethod
    def reserve(self, request_id: RequestId, prompt_length: int, max_new_tokens: int) -> None: ...

    @abstractmethod
    def prefill(
        self, layer: int, request_id: RequestId, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor: ...

    @abstractmethod
    def finish_prefill(self, request_id: RequestId, prefix_length: int) -> None: ...

    @abstractmethod
    def begin_step(self, request_ids: Sequence[RequestId]) -> tuple[int, ...]: ...

    @abstractmethod
    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None: ...

    @abstractmethod
    def decode(self, layer: int, q: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def seal_if_full(self, layer: int) -> None: ...

    @abstractmethod
    def finish_step(self) -> None: ...

    @abstractmethod
    def abort_step(self) -> None: ...

    @abstractmethod
    def release(self, request_id: RequestId) -> None: ...

    def dispatch_stats(self) -> tuple[str, bool]:
        return self.name, False

    def planning_ms(self) -> float:
        return 0.0

    @abstractmethod
    def memory_stats(self) -> dict: ...

    @abstractmethod
    def request_stats(self, request_id: RequestId, *, include_page_ids: bool = False) -> dict: ...


def cuda_device(device: str | torch.device) -> torch.device:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Attention backends require CUDA")
    return torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)


def check_capacity(device: torch.device, required_bytes: int) -> None:
    available, _ = torch.cuda.mem_get_info(device)
    if required_bytes > available:
        from pageturn.cache.page_pool import CapacityError

        raise CapacityError(f"Requested {required_bytes} cache/workspace bytes with {available} free")


def causal_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    from flashinfer import single_prefill_with_kv_cache

    return single_prefill_with_kv_cache(
        q,
        k,
        v,
        causal=True,
        kv_layout="NHD",
        pos_encoding_mode="NONE",
        sm_scale=q.shape[-1] ** -0.5,
        backend="fa2",
    )
