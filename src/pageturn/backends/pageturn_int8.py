"""PageTurn's mixed INT8/BF16 backend."""

from collections.abc import Sequence

import torch

from pageturn.cache.page_pool import CacheLayout, PagePool, Step
from pageturn.cache.reference import attention, gather_history
from pageturn.geometry import QWEN, Geometry
from pageturn.kernels.append import append_tail, copy_prefill_tail
from pageturn.kernels.decode import decode as decode_mixed
from pageturn.kernels.dispatch import DEFAULT_CHOICE, DecodeDispatch
from pageturn.kernels.seal import pack_pages, seal_pages

from .base import AttentionBackend, RequestId, causal_prefill, check_capacity, cuda_device


class PageTurnBackend(AttentionBackend):
    """Stream-ordered INT8 page publication with a BF16 mutable tail."""

    def __init__(
        self, cache_budget_bytes: int, *, device: torch.device | str = "cuda",
        reference: bool = False,
        geometry: Geometry = QWEN,
    ) -> None:
        self.device = cuda_device(device)
        self.geometry = geometry
        layout = CacheLayout.from_geometry(geometry)
        num_pages = layout.page_capacity(cache_budget_bytes)
        pool_bytes = num_pages * layout.page_bytes + layout.tail_bytes + layout.metadata_bytes
        check_capacity(self.device, pool_bytes)
        self.pool = PagePool(
            num_pages, device=self.device, num_layers=geometry.num_layers,
            num_kv_heads=geometry.num_kv_heads, head_dim=geometry.head_dim,
            max_length=geometry.max_length,
        )
        # Storage is stable for the arena lifetime. Keep layer views off the
        # hot path and use the same ordering as the seal / attention kernels.
        self._tails = tuple(zip(self.pool.k_tail.unbind(), self.pool.v_tail.unbind(), strict=True))
        self._pages = tuple(zip(
            self.pool.k_pages.unbind(), self.pool.v_pages.unbind(), self.pool.k_scales.unbind(),
            self.pool.v_scales.unbind(), strict=True,
        ))
        self.name = "pageturn-reference" if reference else "pageturn-int8"
        self._reference = reference
        self.dispatch = None if reference else DecodeDispatch(
            self.device, query_heads=geometry.num_query_heads, kv_heads=geometry.num_kv_heads,
            head_dim=geometry.head_dim, max_length=geometry.max_length,
        )
        self.choice = DEFAULT_CHOICE
        self.dispatch_fallback = not reference
        self._scratch: torch.Tensor | None = None
        self._step_scratch: torch.Tensor | None = None
        self._fused_append = False
        self._append_k: torch.Tensor | None = None
        self._append_v: torch.Tensor | None = None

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
        self._validate_kv(k, v, len(q))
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
        if self.dispatch is not None:
            batch = len(self._step.positions)
            visible = max(self._step.positions) + 1
            self.choice, self.dispatch_fallback = self.dispatch.pick(batch, visible)
            self._fused_append = self.dispatch.fuse_append(batch, visible)
            self._step_scratch = None
            if self.choice.splits > 1:
                shape = (batch, self.geometry.num_query_heads, self.choice.splits, self.pool.head_dim + 2)
                elements = shape[0] * shape[1] * shape[2] * shape[3]
                if self._scratch is None or self._scratch.numel() < elements:
                    self._scratch = torch.empty(elements, device=self.device, dtype=torch.float32)
                self._step_scratch = self._scratch[:elements].view(shape)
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
        self._validate_kv(k, v, len(step.request_ids))
        if self._fused_append:
            # The combined kernel writes the mutable row and reads its K/V
            # directly from these inputs before the stream can enqueue sealing.
            self._append_k, self._append_v = k, v
        else:
            append_tail(*self._tails[layer], k, v, step.slot_ids, step.tail_offsets)
        self._phase = "decode"

    def decode(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        step = self._expect(layer, "decode")
        self._validate_query(q, len(step.request_ids))
        pool = self.pool
        if self._reference:
            outputs = []
            for query, slot in zip(q, step.slots, strict=True):
                keys, values = gather_history(pool, layer, slot)
                outputs.append(attention(query, keys, values))
            output = torch.stack(outputs).to(torch.bfloat16)
        else:
            output = decode_mixed(
                q, *self._pages[layer], *self._tails[layer], pool.page_table,
                pool.sealed_page_count, pool.tail_length, step.slot_ids,
                splits=self.choice.splits, num_warps=self.choice.num_warps,
                tile_tokens=self.choice.tile_tokens, scratch=self._step_scratch,
                grouped=self.choice.grouped, blocked=self.choice.blocked,
                append_k=self._append_k, append_v=self._append_v,
                validate_metadata=False,
            )
            self._append_k = self._append_v = None
        self._phase = "seal"
        return output

    def seal_if_full(self, layer: int) -> None:
        step = self._expect(layer, "seal")
        if step.seal_slots:
            seal_pages(
                *self._tails[layer], *self._pages[layer], step.full_slot_ids, step.full_page_ids,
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
            self._append_k = self._append_v = None

    def release(self, request_id: RequestId) -> None:
        self.pool.release(request_id)
        self._prefix_layers.pop(request_id, None)

    @property
    def algorithm(self) -> str:
        if self._reference:
            return "torch-dense-fp32-oracle"
        if self.choice.splits > 1:
            return "triton-split-online-softmax"
        return "triton-nonsplit-online-softmax"

    def dispatch_stats(self) -> tuple[str, bool]:
        return self.algorithm, self.dispatch_fallback

    def memory_stats(self) -> dict:
        workspace = 0 if self._scratch is None else self._scratch.nbytes
        return {
            **self.pool.memory_stats(),
            "workspace_bytes": workspace,
            "algorithm": self.algorithm,
            "last_split_count": self.choice.splits,
            "grouped": self.choice.grouped,
            "fused_append": self._fused_append,
            "dispatch_fallback": self.dispatch_fallback,
        }

    def request_stats(self, request_id: RequestId, *, include_page_ids: bool = False) -> dict:
        state = self.pool.requests[request_id]
        stats = {
            "sequence_length": state.sequence_length,
            "sealed_page_count": state.sealed_page_count,
            "tail_length": state.tail_length,
            "reserved_page_count": len(state.reserved_pages),
            "active_split_count": min(
                self.choice.splits, state.sealed_page_count + int(state.tail_length > 0)
            ),
        }
        if include_page_ids:
            stats["physical_page_ids"] = list(state.reserved_pages[:state.sealed_page_count])
        return stats
