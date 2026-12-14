"""Shared token-major attention interface for the Qwen2 runner."""

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence

import torch

PAGE_SIZE = 64
MAX_REQUESTS = 8
RequestId = Hashable


class AttentionBackend(ABC):
    """A single worker on one CUDA stream owns each backend instance.

    K is post-RoPE, and V is unrotated. Q, K, V, and attention outputs use
    [tokens or active requests, heads, head_dim] contiguous BF16 tensors.
    """

    device: torch.device
    name: str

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
