"""FlashInfer HND BF16 pages, with in-place writes into the current page."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from time import perf_counter

import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper

from pageturn.backends import FIXED_METADATA_BYTES, INDEX_BYTES
from pageturn.backends.base import (
    MAX_REQUESTS,
    PAGE_SIZE,
    AttentionBackend,
    RequestId,
    causal_prefill,
    check_capacity,
    cuda_device,
)
from pageturn.cache.page_pool import CapacityError, PageAllocator
from pageturn.geometry import QWEN, Geometry
from pageturn.kernels.append import append_tail, copy_prefill_pages

DEFAULT_WORKSPACE_BYTES = 128 * 2**20
BYTES_PER_TOKEN = QWEN.bf16_bytes_per_token
BYTES_PER_PAGE = PAGE_SIZE * BYTES_PER_TOKEN


@dataclass
class _Request:
    pages: tuple[int, ...]
    prompt_length: int
    token_limit: int
    length: int = 0
    prefilled: bool = False


@dataclass(frozen=True)
class _Step:
    request_ids: tuple[RequestId, ...]
    pages: torch.Tensor
    offsets: torch.Tensor


class FlashInferBF16Backend(AttentionBackend):
    name = "flashinfer-bf16"
    kv_dtype = torch.bfloat16
    wrapper_backend = "auto"
    k_scale: float | None = None
    v_scale: float | None = None

    def __init__(
        self,
        cache_budget_bytes: int,
        *,
        device: str | torch.device = "cuda",
        tensor_cores: bool = True,
        workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
        geometry: Geometry = QWEN,
        reuse_plan: bool = True,
        fixed_split_size: int | None = None,
        disable_split_kv: bool = False,
    ):
        if (fixed_split_size is not None or disable_split_kv) and not tensor_cores:
            raise ValueError("FlashInfer split controls require tensor cores")
        if fixed_split_size is not None and (fixed_split_size <= 0 or disable_split_kv):
            raise ValueError("fixed_split_size requires positive pages and enabled KV splitting")
        self.device = cuda_device(device)
        self.geometry = geometry
        self.tensor_cores = tensor_cores
        self.reuse_plan = reuse_plan
        self.fixed_split_size = fixed_split_size
        self.disable_split_kv = disable_split_kv
        self._plan_key = None
        self._plans = 0
        self._plan_hits = 0
        self._k_inv_scale = 1.0 if self.k_scale is None else 1.0 / self.k_scale
        self._v_inv_scale = 1.0 if self.v_scale is None else 1.0 / self.v_scale
        self._stream = torch.cuda.current_stream(self.device)
        self._plan_source_consumed = torch.cuda.Event()
        self._bytes_per_token = geometry.bf16_bytes_per_token * self.kv_dtype.itemsize // 2
        self._bytes_per_page = PAGE_SIZE * self._bytes_per_token
        self._page_capacity = min(
            (cache_budget_bytes - FIXED_METADATA_BYTES) // (self._bytes_per_page + INDEX_BYTES),
            MAX_REQUESTS * ceil(geometry.max_length / PAGE_SIZE),
        )
        if self._page_capacity < 1:
            raise CapacityError(f"The {self.name} cache budget cannot fit even one page")
        self._allocator = PageAllocator(self._page_capacity)
        self._prefill_pages: dict[RequestId, torch.Tensor] = {}
        self._requests: dict[RequestId, _Request] = {}
        self._pending: _Step | None = None
        self._metadata_bytes = 0
        self._algorithm = "unplanned"
        self._last_plan_ms = 0.0
        # FlashInfer 0.7.7 adds an 8 MiB internal integer device workspace.
        check_capacity(
            self.device,
            self._page_capacity * (self._bytes_per_page + INDEX_BYTES)
            + FIXED_METADATA_BYTES
            + workspace_bytes
            + 8 * 2**20,
        )
        shape = (
            geometry.num_layers, self._page_capacity, geometry.num_kv_heads, PAGE_SIZE, geometry.head_dim
        )
        self._k_pages = torch.empty(shape, dtype=self.kv_dtype, device=self.device)
        self._v_pages = torch.empty_like(self._k_pages)
        self._layers = tuple(zip(self._k_pages.unbind(), self._v_pages.unbind(), strict=True))
        workspace = torch.zeros(workspace_bytes, dtype=torch.uint8, device=self.device)
        self._wrapper = BatchDecodeWithPagedKVCacheWrapper(
            workspace, kv_layout="HND", use_tensor_cores=tensor_cores, backend=self.wrapper_backend
        )
        self._workspace_bytes = workspace.nbytes + self._wrapper._int_workspace_buffer.nbytes

    def _check_boundary(self) -> None:
        self._check_stream()
        if self._pending is not None:
            raise RuntimeError("Finish or abort the pending BF16 step first")

    def _check_stream(self) -> None:
        if torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("FlashInfer BF16 cache used outside its owning CUDA stream")

    def reserve(self, request_id: RequestId, prompt_length: int, max_new_tokens: int) -> None:
        self._check_boundary()
        length_limit = prompt_length + max_new_tokens
        if not 1 <= prompt_length <= length_limit <= self.geometry.max_length:
            raise ValueError(f"Request lengths must fit the {self.geometry.max_length}-token model limit")
        if len(self._requests) >= MAX_REQUESTS:
            raise CapacityError(f"The BF16 cache supports at most {MAX_REQUESTS} requests")
        pages = self._allocator.reserve(request_id, ceil(length_limit / PAGE_SIZE))
        self._requests[request_id] = _Request(pages, prompt_length, length_limit)

    def prefill(
        self, layer: int, request_id: RequestId, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        self._check_boundary()
        request = self._requests[request_id]
        if len(k) != request.prompt_length - 1 or request.prefilled:
            raise ValueError("Prefill requires exactly the prompt prefix and a fresh request")
        self._validate_kv(k, v, len(q))
        output = causal_prefill(q, k, v)
        if request_id not in self._prefill_pages:
            pages = request.pages[: ceil(len(k) / PAGE_SIZE)]
            self._prefill_pages[request_id] = torch.tensor(pages, dtype=torch.int32, device=self.device)
        copy_prefill_pages(
            k,
            v,
            self._k_pages[layer],
            self._v_pages[layer],
            self._prefill_pages[request_id],
            k_inv_scale=self._k_inv_scale,
            v_inv_scale=self._v_inv_scale,
        )
        return output

    def finish_prefill(self, request_id: RequestId, prefix_length: int) -> None:
        self._check_boundary()
        request = self._requests[request_id]
        if prefix_length != request.prompt_length - 1 or request.prefilled:
            raise ValueError("Unexpected BF16 prefix length or duplicate prefill commit")
        self._prefill_pages.pop(request_id, None)
        request.length = prefix_length
        request.prefilled = True

    def begin_step(self, request_ids: Sequence[RequestId]) -> tuple[int, ...]:
        self._check_boundary()
        plan_start = perf_counter()
        request_ids = tuple(request_ids)
        if not request_ids or len(set(request_ids)) != len(request_ids):
            raise ValueError("A BF16 step needs unique active requests")
        requests = [self._requests[request_id] for request_id in request_ids]
        page_counts = []
        current_pages = []
        offsets = []
        positions = []
        for request in requests:
            if not request.prefilled or request.length >= request.token_limit:
                raise ValueError("BF16 request is not ready or has reached its reserved token limit")
            page, offset = divmod(request.length, PAGE_SIZE)
            page_counts.append(page + 1)
            current_pages.append(request.pages[page])
            offsets.append(offset)
            positions.append(request.length)

        # FlashInfer 0.7.7 FA2 plans use the page counts (indptr), not partial
        # page occupancy. Its run() reads the last-page lengths on the device.
        # Releasing any request invalidates the physical-page mapping.
        key = (request_ids, tuple(page_counts))
        host = torch.tensor(
            (current_pages, offsets, [offset + 1 for offset in offsets]),
            dtype=torch.int32, device="cpu", pin_memory=True,
        )
        if self.reuse_plan and self._plan_key == key:
            self._wrapper._paged_kv_last_page_len_buf.copy_(host[2], non_blocking=True)
            self._plan_hits += 1
        else:
            self._plan_key = None
            self._plan(requests, page_counts, host[2])
            if self._algorithm == "fa2":
                self._plan_key = key
        append_indices = host[:2].to(self.device, non_blocking=True)
        self._pending = _Step(request_ids, *append_indices.unbind())
        self._last_plan_ms = (perf_counter() - plan_start) * 1000
        return tuple(positions)

    def _plan(self, requests: list[_Request], page_counts: list[int], last_page_len: torch.Tensor):
        indptr = [0]
        page_ids = []
        for request, count in zip(requests, page_counts, strict=True):
            page_ids.extend(request.pages[:count])
            indptr.append(len(page_ids))

        def host_metadata(values):
            return torch.tensor(values, dtype=torch.int32, device="cpu")

        # The wrapper writes a persistent pinned workspace, then enqueues an
        # H2D copy from it. Wait only for the previous plan copy before the
        # next CPU plan can reuse the workspace.
        if not self._plan_source_consumed.query():
            self._plan_source_consumed.synchronize()
        try:
            self._wrapper.plan(
                host_metadata(indptr),
                host_metadata(page_ids),
                last_page_len,
                self.geometry.num_query_heads,
                self.geometry.num_kv_heads,
                self.geometry.head_dim,
                PAGE_SIZE,
                pos_encoding_mode="NONE",
                sm_scale=self.geometry.head_dim**-0.5,
                q_data_type=torch.bfloat16,
                kv_data_type=self.kv_dtype,
                fixed_split_size=self.fixed_split_size,
                disable_split_kv=self.disable_split_kv,
            )
        finally:
            self._plan_source_consumed.record(self._stream)
        self._plans += 1
        self._algorithm = self._wrapper.resolved_backend
        self._metadata_bytes = INDEX_BYTES * (len(page_ids) + 2 * len(indptr) + len(last_page_len))

    def _step(self) -> _Step:
        self._check_stream()
        if self._pending is None:
            raise RuntimeError("A BF16 step has not started")
        return self._pending

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        step = self._step()
        self._validate_kv(k, v, len(step.request_ids))
        append_tail(
            *self._layers[layer],
            k,
            v,
            step.pages,
            step.offsets,
            k_inv_scale=self._k_inv_scale,
            v_inv_scale=self._v_inv_scale,
        )

    def decode(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        self._validate_query(q, len(self._step().request_ids))
        return self._wrapper.run(
            q,
            self._layers[layer],
            k_scale=self.k_scale,
            v_scale=self.v_scale,
        )

    def seal_if_full(self, layer: int) -> None:
        # The BF16 current page already occupies its final location.
        self._step()

    def finish_step(self) -> None:
        for request_id in self._step().request_ids:
            self._requests[request_id].length += 1
        self._pending = None

    def abort_step(self) -> None:
        self._check_stream()
        self._pending = None

    def release(self, request_id: RequestId) -> None:
        self._check_boundary()
        self._plan_key = None
        self._allocator.release(request_id)
        del self._requests[request_id]
        self._prefill_pages.pop(request_id, None)

    def planning_ms(self) -> float:
        return self._last_plan_ms

    def dispatch_stats(self) -> tuple[str, bool]:
        return self._algorithm, False

    def memory_stats(self) -> dict:
        metadata_bytes = self._metadata_bytes + sum(t.nbytes for t in self._prefill_pages.values())
        if self._pending is not None:
            metadata_bytes += self._pending.pages.nbytes + self._pending.offsets.nbytes
        return {
            "live_cache_bytes": sum(req.length for req in self._requests.values()) * self._bytes_per_token,
            "reserved_cache_bytes": self._page_capacity * self._bytes_per_page + metadata_bytes,
            "workspace_bytes": self._workspace_bytes,
            "torch_allocated_bytes": torch.cuda.memory_allocated(self.device),
            "torch_reserved_bytes": torch.cuda.memory_reserved(self.device),
            "algorithm": self._algorithm,
            "tensor_cores": self.tensor_cores,
            "plans": self._plans,
            "plan_reuses": self._plan_hits,
            "fixed_split_size": self.fixed_split_size,
            "disable_split_kv": self.disable_split_kv,
        }

    def request_stats(self, request_id: RequestId, *, include_page_ids: bool = False) -> dict:
        request = self._requests[request_id]
        length = request.length
        page_count = ceil(length / PAGE_SIZE)
        stats = {
            "sequence_length": length,
            "sealed_page_count": 0,
            "tail_length": (length - 1) % PAGE_SIZE + 1 if length else 0,
            "page_count": page_count,
            "reserved_page_count": len(request.pages),
        }
        if include_page_ids:
            stats["physical_page_ids"] = list(request.pages[:page_count])
        return stats
