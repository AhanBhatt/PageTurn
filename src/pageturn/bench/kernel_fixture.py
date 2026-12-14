"""Prepared one-layer workloads and preallocated operation buffers."""

import math

import torch

from pageturn.cache.quantization import quantize_page
from pageturn.cache.reference import attention
from pageturn.kernels.append import append_tail, copy_prefill_pages, copy_prefill_tail
from pageturn.kernels.decode import SUPPORTED_SPLITS, decode, decode_bf16, launch_decode_partials
from pageturn.kernels.merge import merge_partials
from pageturn.kernels.seal import pack_pages, seal_pages

from .kernel_ablation import ExplicitDequantAttention

H_Q, H_KV, D, P = 12, 2, 128, 64
PAGE_BYTES_INT8 = H_KV * (2 * P * D + 4 * (D + P))
PAGE_BYTES_BF16 = 4 * H_KV * P * D
FLASHINFER_WORKSPACE_BYTES = 128 * 1024**2


def cuda_metadata(values, device):
    return torch.tensor(values, device=device, dtype=torch.int32)


def _duplicate_arena(arena):
    if arena.shape[0] > 1:
        arena[1:].copy_(arena[:1].expand_as(arena[1:]))


class KernelFixture:
    """One set of K/V contents with selectable independent physical replicas."""

    def __init__(self, lengths, seed, layout, working_set_floor, device, *, tune=False):
        self.lengths = lengths
        self.device = device
        self.batch = batch = len(lengths)
        rng = torch.Generator(device=device).manual_seed(seed)
        mixed_counts = [(length - 1) // P for length in lengths]
        tail_lengths = [(length - 1) % P for length in lengths]
        bf16_counts = [(length + P - 1) // P for length in lengths]
        self.int8_live_bytes = sum(mixed_counts) * PAGE_BYTES_INT8 + (
            sum(tail_lengths) + batch
        ) * PAGE_BYTES_BF16 // P
        self.bf16_live_bytes = sum(lengths) * PAGE_BYTES_BF16 // P
        min_working_bytes = min(self.int8_live_bytes, self.bf16_live_bytes)
        self.copies = copies = max(1, math.ceil(working_set_floor / min_working_bytes))
        capacity = sum(bf16_counts)
        # The development sweep used the input generator for its permutation.
        # Held-out layouts must differ only in physical placement.
        layout_rng = rng if tune else torch.Generator(device=device).manual_seed(seed + 1)
        physical = (
            torch.randperm(capacity, generator=layout_rng, device=device).int()
            if layout == "random" else torch.arange(capacity, device=device, dtype=torch.int32)
        )
        page_shape = (copies, capacity, H_KV, P, D)
        metadata_shape = (batch, max(bf16_counts))
        tail_shape = (copies, batch, H_KV, P, D)
        self.k_pages = torch.empty(page_shape, dtype=torch.int8, device=device)
        self.v_pages = torch.empty_like(self.k_pages)
        self.k_scales = torch.empty((copies, capacity, H_KV, D), device=device)
        self.v_scales = torch.empty((copies, capacity, H_KV, P), device=device)
        # Zero invalid tail tokens so the explicit gather ablation can mask
        # them after its logits matmul without propagating uninitialized NaNs.
        self.k_tail = torch.zeros(tail_shape, dtype=torch.bfloat16, device=device)
        self.v_tail = torch.zeros_like(self.k_tail)
        self.bf16_k = torch.empty(page_shape, dtype=torch.bfloat16, device=device)
        self.bf16_v = torch.empty_like(self.bf16_k)
        self.page_table = torch.full(metadata_shape, -1, dtype=torch.int32, device=device)
        self.slots = cuda_metadata(range(batch), device)
        self.mixed_counts = cuda_metadata(mixed_counts, device)
        self.tail_lengths = cuda_metadata(tail_lengths, device)
        self.bf16_counts = cuda_metadata(bf16_counts, device)
        self.bf16_tail_lengths = self.tail_lengths + 1
        self.k_current = torch.empty((batch, H_KV, D), dtype=torch.bfloat16, device=device)
        self.v_current = torch.empty_like(self.k_current)
        self.query = torch.randn((batch, H_Q, D), device=device, generator=rng).bfloat16()
        self.output = torch.empty_like(self.query)
        self.output_fp32 = torch.empty_like(self.query, dtype=torch.float32)
        self.scratch = torch.empty((batch, H_Q, max(SUPPORTED_SPLITS) * (D + 2)), device=device)
        packed = []
        original = []
        last_pages = []
        seal_slots = []
        seal_destinations = []
        bounds = [0]
        self.arenas = [
            (
                self.k_pages[i], self.v_pages[i], self.k_scales[i],
                self.v_scales[i], self.k_tail[i], self.v_tail[i],
            )
            for i in range(copies)
        ]
        self.bf16_cache = [(self.bf16_k[i], self.bf16_v[i]) for i in range(copies)]
        for slot, (length, n_mixed, tail, n_bf16) in enumerate(
            zip(lengths, mixed_counts, tail_lengths, bf16_counts, strict=True)
        ):
            keys = torch.randn((length, H_KV, D), generator=rng, device=device).bfloat16()
            values = torch.randn(keys.shape, generator=rng, device=device).bfloat16()
            ids = physical[bounds[-1] : bounds[-1] + n_bf16]
            bounds.append(bounds[-1] + n_bf16)
            self.page_table[slot, :n_bf16].copy_(ids)
            last_pages.append(ids[-1:])
            mixed_ids = ids[:n_mixed]
            k, v, ks, vs, kt, vt = self.arenas[0]
            pack_pages(keys[:-1], values[:-1], k, v, ks, vs, mixed_ids)
            copy_prefill_tail(keys[:-1], values[:-1], kt, vt, slot, n_mixed * P)
            copy_prefill_pages(keys, values, *self.bf16_cache[0], ids)
            self.k_current[slot].copy_(keys[-1])
            self.v_current[slot].copy_(values[-1])
            if tail == P - 1:
                seal_slots.append(slot)
                seal_destinations.append(ids[n_mixed : n_mixed + 1])

            packed_keys = (k[mixed_ids].float() * ks[mixed_ids].unsqueeze(-2)).transpose(1, 2)
            packed_values = (v[mixed_ids].float() * vs[mixed_ids].unsqueeze(-1)).transpose(1, 2)
            expected_k = torch.cat((packed_keys.reshape(-1, H_KV, D), keys[n_mixed * P :].float()))
            expected_v = torch.cat((packed_values.reshape(-1, H_KV, D), values[n_mixed * P :].float()))
            packed.append(attention(self.query[slot], expected_k, expected_v))
            original.append(attention(self.query[slot], keys, values))

        self.indptr = cuda_metadata(bounds, device)
        self.flashinfer_ids = physical
        self.last_page_ids = torch.cat(last_pages)
        self.seal_slots = cuda_metadata(seal_slots, device)
        self.seal_destinations = (
            torch.cat(seal_destinations) if seal_destinations else self.seal_slots
        )
        self.expected_mixed = torch.stack(packed).bfloat16()
        self.expected_bf16 = torch.stack(original)
        self.append(0)
        for arena in (
            self.k_pages, self.v_pages, self.k_scales, self.v_scales,
            self.k_tail, self.v_tail, self.bf16_k, self.bf16_v,
        ):
            _duplicate_arena(arena)
        self.explicit = None if tune else ExplicitDequantAttention(self.query, lengths, H_KV)
        self.flashinfer_workspace = torch.empty(
            FLASHINFER_WORKSPACE_BYTES, device=device, dtype=torch.uint8,
        )

    def cache_bytes(self, bf16):
        arenas = (self.bf16_k, self.bf16_v) if bf16 else (
            self.k_pages, self.v_pages, self.k_scales, self.v_scales, self.k_tail, self.v_tail,
        )
        return sum(arena.nbytes for arena in arenas) + self.page_table.nbytes

    def _args(self, copy):
        return (
            self.query, *self.arenas[copy], self.page_table, self.mixed_counts,
            self.tail_lengths, self.slots,
        )

    def append(self, copy):
        *_, kt, vt = self.arenas[copy]
        append_tail(kt, vt, self.k_current, self.v_current, self.slots, self.tail_lengths)

    def append_bf16(self, copy):
        append_tail(
            *self.bf16_cache[copy], self.k_current, self.v_current,
            self.last_page_ids, self.tail_lengths,
        )

    def seal(self, copy):
        k, v, ks, vs, kt, vt = self.arenas[copy]
        seal_pages(kt, vt, k, v, ks, vs, self.seal_slots, self.seal_destinations)

    def _append_destinations(self, copy, bf16):
        if bf16:
            keys, values = self.bf16_cache[copy]
            return keys, values, self.last_page_ids
        *_, keys, values = self.arenas[copy]
        return keys, values, self.slots

    def poison_combined_destinations(self, copy, *, bf16):
        """Make a skipped append or seal observable in the untimed check."""
        keys, values, rows = self._append_destinations(copy, bf16)
        keys[rows, :, self.tail_lengths, :] = torch.nan
        values[rows, :, self.tail_lengths, :] = torch.nan
        if not bf16 and self.seal_destinations.numel():
            k, v, ks, vs, *_ = self.arenas[copy]
            k[self.seal_destinations] = -128
            v[self.seal_destinations] = -128
            ks[self.seal_destinations] = torch.nan
            vs[self.seal_destinations] = torch.nan

    def check_combined_destinations(self, copy, *, bf16):
        """Check append locations and exact sealed codes and FP32 scales."""
        keys, values, rows = self._append_destinations(copy, bf16)
        torch.testing.assert_close(
            keys[rows, :, self.tail_lengths, :], self.k_current, rtol=0, atol=0,
        )
        torch.testing.assert_close(
            values[rows, :, self.tail_lengths, :], self.v_current, rtol=0, atol=0,
        )
        if not bf16 and self.seal_destinations.numel():
            k, v, ks, vs, kt, vt = self.arenas[copy]
            expected = quantize_page(kt[self.seal_slots].cpu(), vt[self.seal_slots].cpu())
            for storage, reference in zip((k, v, ks, vs), expected, strict=True):
                actual = storage[self.seal_destinations].cpu()
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def partials(self, choice):
        return self.scratch.view(-1)[: self.batch * H_Q * choice.splits * (D + 2)].view(
            self.batch, H_Q, choice.splits, D + 2,
        )

    def decode(self, copy, choice, *, fused=False):
        scratch = self.partials(choice) if choice.splits > 1 else None
        return decode(
            *self._args(copy), **choice._asdict(), output=self.output, scratch=scratch,
            append_k=self.k_current if fused else None, append_v=self.v_current if fused else None,
            validate_metadata=False,
        )

    def decode_partials(self, copy, choice):
        launch_decode_partials(
            *self._args(copy), self.partials(choice),
            num_warps=choice.num_warps, tile_tokens=choice.tile_tokens, grouped=choice.grouped,
            blocked=choice.blocked,
            validate_metadata=False,
        )

    def merge(self, choice):
        merge_partials(self.partials(choice), self.output)

    def decode_bf16(self, copy):
        return decode_bf16(
            self.query, *self.bf16_cache[copy], self.page_table, self.bf16_counts,
            self.bf16_tail_lengths, self.slots, output=self.output_fp32, validate_metadata=False,
        )

    def decode_explicit(self, copy):
        self.explicit.run(
            *self.arenas[copy], self.page_table, self.mixed_counts, self.output,
        )
        return self.output

    def flashinfer(self, use_tensor_cores, *, fixed_split_size=None):
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        wrapper = BatchDecodeWithPagedKVCacheWrapper(
            self.flashinfer_workspace, kv_layout="HND", use_tensor_cores=use_tensor_cores,
        )
        wrapper.plan(
            self.indptr, self.flashinfer_ids, self.bf16_tail_lengths, H_Q, H_KV, D, P,
            q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
            pos_encoding_mode="NONE", sm_scale=1 / math.sqrt(D),
            fixed_split_size=fixed_split_size,
        )

        def run(copy):
            return wrapper.run(self.query, self.bf16_cache[copy], out=self.output)

        workspace = self.flashinfer_workspace.nbytes + wrapper._int_workspace_buffer.nbytes
        return run, wrapper.resolved_backend, workspace
