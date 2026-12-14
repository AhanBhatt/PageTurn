"""Fused grouped-query paged attention with FP32 online softmax."""

import math

import torch
import triton
import triton.language as tl

from .grouped import _decode_grouped, _tail_tile
from .merge import merge_partials

SPLIT_COUNTS = (1, 2, 4, 8, 16)  # v1 development sweep
SUPPORTED_SPLITS = (*SPLIT_COUNTS, 32, 64, 128)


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
    PageTable, PageCount, Lengths, ActiveSlots, Output, NewK, NewV,
    H_Q: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr,
    P: tl.constexpr, TILE: tl.constexpr, M: tl.constexpr, SCALE: tl.constexpr,
    INT8_PAGES: tl.constexpr, INCLUDE_APPEND: tl.constexpr, SPLITS: tl.constexpr, FUSED: tl.constexpr,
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
                keys, values = _tail_tile(
                    KTail, VTail, NewK, NewV, tail_head, batch * H_KV + kv_head,
                    head % (H_Q // H_KV) == 0, length, token, channel, P, D, FUSED, tile == 0,
                )
                maximum, normalizer, numerator = _accumulate(
                    query, keys.to(tl.float32), values.to(tl.float32),
                    token < length, maximum, normalizer, numerator, SCALE,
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
    if num_warps not in (2, 4, 8) or tile_tokens not in (32, 64):
        raise ValueError("supported choices are 2/4/8 warps and a 32/64-token tile")


def _validate_storage(
    q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail, page_table,
    sealed_page_count, tail_length, active_slots, output,
):
    """Check caller-owned storage without a GPU→CPU metadata copy."""
    slots, heads, tokens, channels = k_tail.shape
    pages = k_pages.shape[0]
    page_shape = (pages, heads, tokens, channels)
    expected = (
        (k_pages, page_shape, torch.int8),
        (v_pages, page_shape, torch.int8),
        (k_scales, (pages, heads, channels), torch.float32),
        (v_scales, (pages, heads, tokens), torch.float32),
        (k_tail, k_tail.shape, torch.bfloat16),
        (v_tail, k_tail.shape, torch.bfloat16),
        (page_table, (slots, page_table.shape[-1]), torch.int32),
        (sealed_page_count, (slots,), torch.int32),
        (tail_length, (slots,), torch.int32),
        (active_slots, (q.shape[0],), torch.int32),
    )
    if output.device != q.device or any(
        data.shape != shape or data.dtype != dtype or data.device != q.device or not data.is_contiguous()
        for data, shape, dtype in expected
    ):
        raise ValueError("inconsistent mixed-cache geometry, dtype, device or strides")


def _launch_mixed(
    q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail, page_table,
    sealed_page_count, tail_length, active_slots, output,
    *, include_append, splits, num_warps, tile_tokens, validate_metadata, grouped, blocked, append_k, append_v,
):
    _validate_geometry(q, active_slots, num_warps, tile_tokens)
    batch, query_heads, dim = q.shape
    _, kv_heads, page_size, _ = k_tail.shape
    if (
        dim not in (64, 128) or not query_heads or not kv_heads or query_heads % kv_heads
        or page_size != 64 or k_tail.shape[-1] != dim or not q.is_contiguous()
    ):
        raise ValueError("expected contiguous MHA/GQA queries with D=64/128 and matching 64-token pages")
    if grouped and (query_heads // kv_heads > 16 or q.dtype != torch.bfloat16):
        raise ValueError("grouped decode requires BF16 queries and at most 16 queries per KV head")
    if blocked and (not grouped or dim != 128):
        raise ValueError("channel blocking applies only to grouped D=128 decode")
    if validate_metadata:
        _validate_storage(
            q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail, page_table,
            sealed_page_count, tail_length, active_slots, output,
        )
    fused = append_k is not None or append_v is not None
    if fused and (
        not include_append or any(
            x is None or x.shape != (batch, kv_heads, dim) or x.dtype != torch.bfloat16
            or x.device != q.device or not x.is_contiguous() for x in (append_k, append_v)
        )
    ):
        raise ValueError("fused append requires include_append and matching BF16 K and V projections")
    if not include_append and validate_metadata:
        lengths = sealed_page_count[active_slots] * page_size + tail_length[active_slots]
        if (lengths <= 0).any().item():
            raise ValueError("decode cannot attend to an empty history")
    args = (
        q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail,
        page_table, sealed_page_count, tail_length, active_slots, output, append_k, append_v,
        query_heads, kv_heads, dim, page_size, tile_tokens, page_table.shape[1], 1 / math.sqrt(dim),
    )
    if grouped:
        return _decode_grouped[(splits, kv_heads, batch)](
            *args, INCLUDE_APPEND=include_append, SPLITS=splits, FUSED=fused,
            BLOCKED=blocked, num_warps=num_warps, num_stages=1,
        )
    return _decode_paged[(batch, query_heads, splits)](
        *args, INT8_PAGES=True, INCLUDE_APPEND=include_append, SPLITS=splits, FUSED=fused,
        num_warps=num_warps,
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
    grouped: bool = False,
    blocked: bool = False,
    append_k: torch.Tensor | None = None,
    append_v: torch.Tensor | None = None,
) -> None:
    """Compute independent FP32 partial states into preallocated scratch."""
    batch, heads, dim = q.shape
    splits = scratch.shape[2]
    if (
        splits not in SUPPORTED_SPLITS[1:]
        or scratch.shape != (batch, heads, splits, dim + 2)
        or scratch.dtype != torch.float32 or not scratch.is_contiguous()
    ):
        raise ValueError("split scratch must be contiguous FP32 [batch, heads, splits, dim + 2]")
    _launch_mixed(
        q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail, page_table,
        sealed_page_count, tail_length, active_slots, scratch, include_append=include_append,
        splits=splits, num_warps=num_warps, tile_tokens=tile_tokens,
        validate_metadata=validate_metadata, grouped=grouped, blocked=blocked,
        append_k=append_k, append_v=append_v,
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
    grouped: bool = False,
    blocked: bool = False,
    append_k: torch.Tensor | None = None,
    append_v: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend to sealed INT8 pages and the BF16 tail, including the pending append.

    Inputs are contiguous per-layer cache tensors and contiguous NHD queries.
    Committed metadata still describes the state before the pending token. The
    caller either appends each active token first, or passes both append_k and
    append_v for a fused append. Active slots must be unique.
    The diagnostic no-append mode validates that every selected history is nonempty.
    """
    if splits not in SUPPORTED_SPLITS:
        raise ValueError(f"split count must be one of {SUPPORTED_SPLITS}")
    dtype = torch.float32 if output_fp32 else torch.bfloat16
    if output is None:
        output = torch.empty_like(q, dtype=dtype)
    elif (
        output.shape != q.shape or output.dtype != dtype or output.device != q.device
        or not output.is_contiguous()
    ):
        raise ValueError("decode output must match the query shape and requested output dtype")
    args = (
        q, k_pages, v_pages, k_scales, v_scales, k_tail, v_tail,
        page_table, sealed_page_count, tail_length, active_slots,
    )
    if splits == 1:
        _launch_mixed(
            *args, output, include_append=include_append, splits=splits, num_warps=num_warps,
            tile_tokens=tile_tokens, validate_metadata=validate_metadata,
            grouped=grouped, blocked=blocked, append_k=append_k, append_v=append_v,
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
            grouped=grouped, blocked=blocked, append_k=append_k, append_v=append_v,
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
        page_table, page_count, last_page_length, active_slots, output, None, None,
        query_heads, kv_heads, dim, page_size, page_size, page_table.shape[1], 1 / math.sqrt(dim),
        INT8_PAGES=False, INCLUDE_APPEND=False, SPLITS=1, FUSED=False, num_warps=4,
    )
    return output
