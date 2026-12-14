"""Fused grouped-query paged attention with FP32 online softmax."""

import math

import torch
import triton
import triton.language as tl

from .merge import merge_partials

SPLIT_COUNTS = (1, 2, 4, 8, 16)


@triton.jit
def _accumulate(q, keys, values, valid, maximum, normalizer, numerator, SCALE: tl.constexpr):
    logits = tl.sum(keys * q[None, :], axis=1) * SCALE
    logits = tl.where(valid, logits, float("-inf"))
    next_maximum = tl.maximum(maximum, tl.max(logits, axis=0))
    previous_weight = tl.exp(maximum - next_maximum)
    probabilities = tl.exp(logits - next_maximum)
    next_normalizer = normalizer * previous_weight + tl.sum(probabilities, axis=0)
    next_numerator = numerator * previous_weight + tl.sum(probabilities[:, None] * values, axis=0)
    return next_maximum, next_normalizer, next_numerator


@triton.jit
def _decode_paged(
    Q, KPages, VPages, KScales, VScales, KTail, VTail,
    PageTable, PageCount, Lengths, ActiveSlots, Output,
    H_Q: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr,
    P: tl.constexpr, TILE: tl.constexpr, M: tl.constexpr, SCALE: tl.constexpr,
    INT8_PAGES: tl.constexpr, INCLUDE_APPEND: tl.constexpr, SPLITS: tl.constexpr,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // (H_Q // H_KV)
    slot = tl.load(ActiveSlots + batch)
    page_count = tl.load(PageCount + slot)
    length = tl.load(Lengths + slot) + INCLUDE_APPEND
    total_tiles = page_count
    if INT8_PAGES:
        total_tiles += (length > 0).to(tl.int32)

    lower = 0
    upper = total_tiles
    if SPLITS > 1:
        split = tl.program_id(2)
        effective = tl.maximum(tl.minimum(SPLITS, total_tiles), 1)
        lower = tl.minimum(split, effective) * total_tiles // effective
        upper = tl.minimum(split + 1, effective) * total_tiles // effective

    channel = tl.arange(0, D)
    row = batch * H_Q + head
    query_offset = row * D + channel
    query = tl.load(Q + query_offset).to(tl.float32)
    maximum = tl.full((), float("-inf"), tl.float32)
    normalizer = tl.full((), 0, tl.float32)
    numerator = tl.full((D,), 0, tl.float32)

    for logical_page in range(lower, tl.minimum(upper, page_count)):
        page = tl.load(PageTable + slot * M + logical_page)
        page_head = page * H_KV + kv_head
        if INT8_PAGES:
            k_scale = tl.load(KScales + page_head * D + channel)
        for tile in tl.static_range(P // TILE):
            token = tile * TILE + tl.arange(0, TILE)
            offset = (page_head * P + token[:, None]) * D + channel[None, :]
            if INT8_PAGES:
                keys = tl.load(KPages + offset).to(tl.float32)
                values = tl.load(VPages + offset).to(tl.float32)
                v_scale = tl.load(VScales + page_head * P + token)
                keys = keys * k_scale[None, :]
                values = values * v_scale[:, None]
                valid = tl.full((TILE,), True, tl.int1)
            else:
                valid = (logical_page + 1 < page_count) | (token < length)
                keys = tl.load(KPages + offset, valid[:, None], other=0).to(tl.float32)
                values = tl.load(VPages + offset, valid[:, None], other=0).to(tl.float32)
            maximum, normalizer, numerator = _accumulate(
                query, keys, values, valid, maximum, normalizer, numerator, SCALE,
            )

    if INT8_PAGES:  # noqa: SIM102 - eliminate the tail branch for the BF16 specialization
        if (lower <= page_count) & (page_count < upper):
            tail_head = slot * H_KV + kv_head
            for tile in tl.static_range(P // TILE):
                token = tile * TILE + tl.arange(0, TILE)
                offset = (tail_head * P + token[:, None]) * D + channel[None, :]
                valid = token < length
                keys = tl.load(KTail + offset, valid[:, None], other=0).to(tl.float32)
                values = tl.load(VTail + offset, valid[:, None], other=0).to(tl.float32)
                maximum, normalizer, numerator = _accumulate(
                    query, keys, values, valid, maximum, normalizer, numerator, SCALE,
                )

    if SPLITS > 1:
        state = Output + (row * SPLITS + split) * (D + 2)
        tl.store(state + channel, numerator)
        tl.store(state + D, maximum)
        tl.store(state + D + 1, normalizer)
    else:
        tl.store(Output + query_offset, numerator / normalizer)


def _validate_geometry(q, active_slots, num_warps, tile_tokens):
    batch = q.shape[0]
    if batch == 0 or active_slots.shape != (batch,):
        raise ValueError("decode requires at least one active slot and a query for each slot")
    if num_warps not in (4, 8) or tile_tokens not in (32, 64):
        raise ValueError("supported choices are 4/8 warps and a 32/64-token tile")


def _launch_mixed(
    q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail, page_table,
    sealed_page_count, tail_length, active_slots, output,
    *, include_append, splits, num_warps, tile_tokens, validate_metadata,
):
    _validate_geometry(q, active_slots, num_warps, tile_tokens)
    batch, query_heads, dim = q.shape
    _, kv_heads, page_size, _ = k_tail.shape
    if not include_append and validate_metadata:
        lengths = sealed_page_count[active_slots] * page_size + tail_length[active_slots]
        if (lengths <= 0).any().item():
            raise ValueError("decode cannot attend to an empty history")
    _decode_paged[(batch, query_heads, splits)](
        q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail,
        page_table, sealed_page_count, tail_length, active_slots, output,
        query_heads, kv_heads, dim, page_size, tile_tokens, page_table.shape[1], 1 / math.sqrt(dim),
        INT8_PAGES=True, INCLUDE_APPEND=include_append, SPLITS=splits, num_warps=num_warps,
    )


def launch_decode_partials(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    page_table: torch.Tensor,
    sealed_page_count: torch.Tensor,
    tail_length: torch.Tensor,
    active_slots: torch.Tensor,
    scratch: torch.Tensor,
    *,
    include_append: bool = True,
    num_warps: int = 4,
    tile_tokens: int = 64,
    validate_metadata: bool = True,
) -> None:
    """Compute independent FP32 partial states into preallocated scratch."""
    batch, heads, dim = q.shape
    splits = scratch.shape[2]
    if (
        splits not in SPLIT_COUNTS[1:]
        or scratch.shape != (batch, heads, splits, dim + 2)
        or scratch.dtype != torch.float32 or not scratch.is_contiguous()
    ):
        raise ValueError("split scratch must be contiguous FP32 [batch, heads, splits, dim + 2]")
    _launch_mixed(
        q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail, page_table,
        sealed_page_count, tail_length, active_slots, scratch, include_append=include_append,
        splits=splits, num_warps=num_warps, tile_tokens=tile_tokens,
        validate_metadata=validate_metadata,
    )


def decode(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    page_table: torch.Tensor,
    sealed_page_count: torch.Tensor,
    tail_length: torch.Tensor,
    active_slots: torch.Tensor,
    *,
    output_fp32: bool = False,
    include_append: bool = True,
    splits: int = 1,
    num_warps: int = 4,
    tile_tokens: int = 64,
    output: torch.Tensor | None = None,
    scratch: torch.Tensor | None = None,
    validate_metadata: bool = True,
) -> torch.Tensor:
    """Attend to sealed INT8 pages and the BF16 tail, including the pending append.

    Inputs are contiguous per-layer cache tensors and contiguous NHD queries.
    Committed metadata still describes the state before the pending token. The
    caller must append each active token before running with include_append=True.
    The diagnostic no-append mode validates that every selected history is nonempty.
    """
    if splits not in SPLIT_COUNTS:
        raise ValueError(f"split count must be one of {SPLIT_COUNTS}")
    dtype = torch.float32 if output_fp32 else torch.bfloat16
    if output is None:
        output = torch.empty_like(q, dtype=dtype)
    elif output.shape != q.shape or output.dtype != dtype or not output.is_contiguous():
        raise ValueError("decode output must match the query shape and requested output dtype")
    args = (
        q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail,
        page_table, sealed_page_count, tail_length, active_slots,
    )
    if splits == 1:
        _launch_mixed(
            *args, output, include_append=include_append, splits=splits, num_warps=num_warps,
            tile_tokens=tile_tokens, validate_metadata=validate_metadata,
        )
    else:
        if scratch is None:
            batch, heads, dim = q.shape
            scratch = torch.empty((batch, heads, splits, dim + 2), dtype=torch.float32, device=q.device)
        if scratch.shape[2] != splits:
            raise ValueError("scratch shape must match split count")
        launch_decode_partials(
            *args, scratch, include_append=include_append, num_warps=num_warps,
            tile_tokens=tile_tokens, validate_metadata=validate_metadata,
        )
        merge_partials(scratch, output)
    return output


def decode_bf16(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    page_table: torch.Tensor,
    page_count: torch.Tensor,
    last_page_length: torch.Tensor,
    active_slots: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    validate_metadata: bool = True,
) -> torch.Tensor:
    """Diagnostic BF16 paged decode using the same logical page indexing."""
    _validate_geometry(q, active_slots, 4, 64)
    batch, query_heads, dim = q.shape
    _, kv_heads, page_size, _ = k_pages.shape
    if validate_metadata:
        counts = page_count[active_slots]
        lengths = last_page_length[active_slots]
        if ((counts <= 0) | (lengths <= 0) | (lengths > page_size)).any().item():
            raise ValueError("every BF16 history needs a nonempty final page")
    if output is None:
        output = torch.empty_like(q, dtype=torch.float32)
    _decode_paged[(batch, query_heads)](
        q, k_pages, v_pages, k_pages, v_pages, k_pages, v_pages,
        page_table, page_count, last_page_length, active_slots, output,
        query_heads, kv_heads, dim, page_size, page_size, page_table.shape[1], 1 / math.sqrt(dim),
        INT8_PAGES=False, INCLUDE_APPEND=False, SPLITS=1, num_warps=4,
    )
    return output
