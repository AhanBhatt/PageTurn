"""PageTurn's mixed INT8/BF16 backend for the Qwen2 runner."""

from collections.abc import Sequence

import torch

from pageturn.cache.page_pool import CacheLayout, PagePool, Step
from pageturn.cache.reference import attention, gather_history
from pageturn.cache.request_state import MAX_LENGTH
from pageturn.kernels.append import append_tail, copy_prefill_tail
from pageturn.kernels.decode import decode as decode_mixed
from pageturn.kernels.seal import pack_pages, seal_pages

from .base import MAX_REQUESTS, AttentionBackend, RequestId, causal_prefill, check_capacity, cuda_device


class PageTurnBackend(AttentionBackend):
    """Stream-ordered INT8 page publication with a BF16 mutable tail."""

    def __init__(
        self, cache_budget_bytes: int, *, device: torch.device | str = "cuda",
        reference: bool = False,
    ) -> None:
        self.device = cuda_device(device)
        layout = CacheLayout(MAX_REQUESTS, 28, 2, 128, MAX_LENGTH)
        num_pages = layout.page_capacity(cache_budget_bytes)
        pool_bytes = num_pages * layout.page_bytes + layout.tail_bytes + layout.metadata_bytes
        check_capacity(self.device, pool_bytes)
        self.pool = PagePool(num_pages, device=self.device)
        self.name = "pageturn-reference" if reference else "pageturn-int8"
        self.algorithm = "torch-dense-fp32-oracle" if reference else "triton-nonsplit-online-softmax"
        self._reference = reference
        self._prefix_layers: dict[RequestId, int] = {}
        self._step: Step | None = None
        self._layer = 0
        self._phase = "append"

    def reserve(self, request_id: RequestId, prompt_length: int, max_new_tokens: int) -> None:
        self.pool.reserve(request_id, prompt_length, max_new_tokens)

    def prefill(
        self, layer: int, request_id: RequestId, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        if layer != self._prefix_layers.get(request_id, 0) or layer >= self.pool.num_layers:
            raise RuntimeError("prefill layers must run in order")
        plan = self.pool.prefill_plan(request_id, q.shape[0])
        output = causal_prefill(q, k, v)
        pool = self.pool
        pack_pages(
            k, v, pool.k_pages[layer], pool.v_pages[layer], pool.k_scales[layer],
            pool.v_scales[layer], plan.page_ids,
        )
        copy_prefill_tail(
            k, v, pool.k_tail[layer], pool.v_tail[layer], plan.slot, plan.tail_start,
        )
        self._prefix_layers[request_id] = layer + 1
        return output

    def finish_prefill(self, request_id: RequestId, prefix_length: int) -> None:
        if prefix_length == 0 and self.pool.requests[request_id].prompt_length == 1:
            return
        if self._prefix_layers.get(request_id) != self.pool.num_layers:
            raise RuntimeError("prefill must initialize every layer before publishing pages")
        self.pool.commit_prefill(request_id, prefix_length)
        del self._prefix_layers[request_id]

    def begin_step(self, request_ids: Sequence[RequestId]) -> tuple[int, ...]:
        self._step = self.pool.step(request_ids)
        self._layer = 0
        self._phase = "append"
        return self._step.positions

    def _expect(self, layer: int, phase: str) -> Step:
        self.pool.check_stream()
        if self._step is None:
            raise RuntimeError("begin a decode step before submitting layer work")
        if layer != self._layer or layer >= self.pool.num_layers or self._phase != phase:
            raise RuntimeError(f"expected layer {self._layer} {self._phase}, got layer {layer} {phase}")
        return self._step

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        step = self._expect(layer, "append")
        append_tail(
            self.pool.k_tail[layer], self.pool.v_tail[layer], k, v, step.slot_ids, step.tail_offsets,
        )
        self._phase = "decode"

    def decode(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        step = self._expect(layer, "decode")
        pool = self.pool
        if self._reference:
            outputs = []
            for query, slot in zip(q, step.slots, strict=True):
                keys, values = gather_history(pool, layer, slot)
                outputs.append(attention(query, keys, values))
            output = torch.stack(outputs).to(torch.bfloat16)
        else:
            output = decode_mixed(
                q, pool.k_pages[layer], pool.v_pages[layer], pool.k_scales[layer],
                pool.v_scales[layer], pool.k_tail[layer], pool.v_tail[layer], pool.page_table,
                pool.sealed_page_count, pool.tail_length, step.slot_ids,
            )
        self._phase = "seal"
        return output

    def seal_if_full(self, layer: int) -> None:
        step = self._expect(layer, "seal")
        pool = self.pool
        seal_pages(
            pool.k_tail[layer], pool.v_tail[layer], pool.k_pages[layer], pool.v_pages[layer],
            pool.k_scales[layer], pool.v_scales[layer], step.full_slot_ids, step.full_page_ids,
        )
        self._layer += 1
        self._phase = "append"

    def finish_step(self) -> None:
        if self._step is None or self._layer != self.pool.num_layers:
            raise RuntimeError("complete every layer before committing a decode step")
        self.pool.finish_step(self._step)
        self._step = None

    def abort_step(self) -> None:
        if self._step is not None:
            self.pool.abort_step(self._step)
            self._step = None

    def release(self, request_id: RequestId) -> None:
        self.pool.release(request_id)
        self._prefix_layers.pop(request_id, None)

    def memory_stats(self) -> dict:
        return {**self.pool.memory_stats(), "algorithm": self.algorithm}

    def request_stats(self, request_id: RequestId) -> dict:
        state = self.pool.requests[request_id]
        return {
            "sequence_length": state.sequence_length,
            "sealed_page_count": state.sealed_page_count,
            "tail_length": state.tail_length,
        }
