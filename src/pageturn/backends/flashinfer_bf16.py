"""FlashInfer HND BF16 pages, with in-place writes into the current page."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from time import perf_counter

import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper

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
from pageturn.kernels.append import append_tail, copy_prefill_pages
from pageturn.model.loader import HEAD_DIM, MAX_LENGTH, NUM_KV_HEADS, NUM_LAYERS, NUM_QUERY_HEADS

DEFAULT_WORKSPACE_BYTES = 128 * 2**20
INDEX_BYTES = 4
BYTES_PER_TOKEN = NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * 2
BYTES_PER_PAGE = PAGE_SIZE * BYTES_PER_TOKEN

# Upper bound for the current plan's qo/kv indptr, last-page lengths, and BF16
# append indices/offsets, excluding one page index per in-use page.
FIXED_METADATA_BYTES = INDEX_BYTES * (5 * MAX_REQUESTS + 2)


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
    ):
        self.device = cuda_device(device)
        self.tensor_cores = tensor_cores
        self._k_inv_scale = 1.0 if self.k_scale is None else 1.0 / self.k_scale
        self._v_inv_scale = 1.0 if self.v_scale is None else 1.0 / self.v_scale
        self._stream = torch.cuda.current_stream(self.device)
        self._plan_source_consumed = torch.cuda.Event()
        self._bytes_per_token = NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * self.kv_dtype.itemsize
        self._bytes_per_page = PAGE_SIZE * self._bytes_per_token
        self._page_capacity = min(
            (cache_budget_bytes - FIXED_METADATA_BYTES) // (self._bytes_per_page + INDEX_BYTES),
            MAX_REQUESTS * (MAX_LENGTH // PAGE_SIZE),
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
        shape = (NUM_LAYERS, self._page_capacity, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM)
        self._k_pages = torch.empty(shape, dtype=self.kv_dtype, device=self.device)
        self._v_pages = torch.empty_like(self._k_pages)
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
        if not 1 <= prompt_length <= length_limit <= MAX_LENGTH:
            raise ValueError(f"Request lengths must fit the {MAX_LENGTH}-token model limit")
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
        request_ids = tuple(request_ids)
        if not request_ids or len(set(request_ids)) != len(request_ids):
            raise ValueError("A BF16 step needs unique active requests")
        requests = [self._requests[request_id] for request_id in request_ids]
        indptr = [0]
        last_page_len = []
        page_ids = []
        current_pages = []
        offsets = []
        positions = []
        for request in requests:
            if not request.prefilled or request.length >= request.token_limit:
                raise ValueError("BF16 request is not ready or has reached its reserved token limit")
            page, offset = divmod(request.length, PAGE_SIZE)
            page_ids.extend(request.pages[: page + 1])
            indptr.append(len(page_ids))
            last_page_len.append(offset + 1)
            current_pages.append(request.pages[page])
            offsets.append(offset)
            positions.append(request.length)

        # FlashInfer uses the CPU length metadata for planning, and owns the
        # device copies. Fresh pageable tensors avoid reusing async staging.
        def host_metadata(values):
            return torch.tensor(values, dtype=torch.int32, device="cpu")

        plan_start = perf_counter()
        # The wrapper writes a persistent pinned workspace, then enqueues an
        # H2D copy from it. Wait only for the previous plan copy before the
        # next CPU plan can reuse the workspace.
        if not self._plan_source_consumed.query():
            self._plan_source_consumed.synchronize()
        try:
            self._wrapper.plan(
                host_metadata(indptr),
                host_metadata(page_ids),
                host_metadata(last_page_len),
                NUM_QUERY_HEADS,
                NUM_KV_HEADS,
                HEAD_DIM,
                PAGE_SIZE,
                pos_encoding_mode="NONE",
                sm_scale=HEAD_DIM**-0.5,
                q_data_type=torch.bfloat16,
                kv_data_type=self.kv_dtype,
            )
        finally:
            self._plan_source_consumed.record(self._stream)
        self._last_plan_ms = (perf_counter() - plan_start) * 1000
        self._algorithm = self._wrapper.resolved_backend
        self._metadata_bytes = INDEX_BYTES * (len(page_ids) + 2 * len(indptr) + len(last_page_len))
        self._pending = _Step(
            request_ids,
            host_metadata(current_pages).to(self.device, non_blocking=True),
            host_metadata(offsets).to(self.device, non_blocking=True),
        )
        return tuple(positions)

    def _step(self) -> _Step:
        self._check_stream()
        if self._pending is None:
            raise RuntimeError("A BF16 step has not started")
        return self._pending

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        step = self._step()
        append_tail(
            self._k_pages[layer],
            self._v_pages[layer],
            k,
            v,
            step.pages,
            step.offsets,
            k_inv_scale=self._k_inv_scale,
            v_inv_scale=self._v_inv_scale,
        )

    def decode(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        self._step()
        return self._wrapper.run(
            q,
            (self._k_pages[layer], self._v_pages[layer]),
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
