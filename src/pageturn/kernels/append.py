"""Copies BF16 projected K/V into per-layer HND cache storage."""

import torch
import triton
import triton.language as tl

_PAGE_SIZE = 64


@triton.jit
def _scale_for_fp8(x, inverse_scale: tl.constexpr):
    # E4M3FN represents finite magnitudes through 448. FP8 casts round to nearest.
    return tl.clamp(x.to(tl.float32) * inverse_scale, -448.0, 448.0)


@triton.jit
def _append(
    K, V, KCache, VCache, Destinations, Offsets,
    H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
    K_INV_SCALE: tl.constexpr, V_INV_SCALE: tl.constexpr,
):
    request = tl.program_id(0)
    head = tl.program_id(1)
    channel = tl.arange(0, D)
    destination = tl.load(Destinations + request)
    offset = tl.load(Offsets + request)
    source = (request * H + head) * D + channel
    target = ((destination * H + head) * P + offset) * D + channel
    key = tl.load(K + source)
    value = tl.load(V + source)
    if KCache.dtype.element_ty == tl.float8e4nv:
        key = _scale_for_fp8(key, K_INV_SCALE)
        value = _scale_for_fp8(value, V_INV_SCALE)
    tl.store(KCache + target, key)
    tl.store(VCache + target, value)


@triton.jit
def _copy_prefill(
    K, V, KCache, VCache, Destinations,
    T: tl.constexpr, H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    TAIL_ONLY: tl.constexpr = False, SLOT: tl.constexpr = 0, START: tl.constexpr = 0,
    K_INV_SCALE: tl.constexpr = 1.0, V_INV_SCALE: tl.constexpr = 1.0,
):
    page = tl.program_id(0)
    head = tl.program_id(1)
    token = tl.program_id(2) * BLOCK_T + tl.arange(0, BLOCK_T)
    channel = tl.arange(0, D)
    if TAIL_ONLY:
        destination = SLOT
        source_token = START + token
    else:
        destination = tl.load(Destinations + page)
        source_token = page * P + token

    source = (source_token[:, None] * H + head) * D + channel[None, :]
    target = ((destination * H + head) * P + token[:, None]) * D + channel[None, :]
    valid = source_token[:, None] < T
    key = tl.load(K + source, valid, other=0)
    value = tl.load(V + source, valid, other=0)
    if KCache.dtype.element_ty == tl.float8e4nv:
        key = _scale_for_fp8(key, K_INV_SCALE)
        value = _scale_for_fp8(value, V_INV_SCALE)
    tl.store(KCache + target, key, valid)
    tl.store(VCache + target, value, valid)


def append_tail(
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
    *,
    k_inv_scale: float = 1.0,
    v_inv_scale: float = 1.0,
) -> None:
    """Append each NHD row to its selected HND page and zero-based offset."""
    batch, heads, dim = k.shape
    if slots.shape != (batch,) or offsets.shape != (batch,):
        raise ValueError("append requires one destination and offset per K/V row")
    if batch:
        _append[(batch, heads)](
            k, v, k_tail, v_tail, slots, offsets, heads, _PAGE_SIZE, dim,
            k_inv_scale, v_inv_scale, num_warps=4,
        )


def copy_prefill_tail(
    k: torch.Tensor,
    v: torch.Tensor,
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    slot: int,
    start: int,
) -> None:
    """Copy the dense NHD suffix after the last full page to a BF16 tail."""
    tokens, heads, dim = k.shape
    length = tokens - start
    if not 0 <= length < _PAGE_SIZE:
        raise ValueError("prefill tail must contain fewer than 64 tokens")
    if length:
        tile = 16
        _copy_prefill[(1, heads, triton.cdiv(length, tile))](
            k, v, k_tail, v_tail, k, tokens, heads, _PAGE_SIZE, dim, tile,
            TAIL_ONLY=True, SLOT=slot, START=start, num_warps=4,
        )


def copy_prefill_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    page_ids: torch.Tensor,
    *,
    k_inv_scale: float = 1.0,
    v_inv_scale: float = 1.0,
) -> None:
    """Copy dense NHD K/V to the baseline's unified HND pages."""
    tokens, heads, dim = k.shape
    pages = triton.cdiv(tokens, _PAGE_SIZE)
    if page_ids.shape != (pages,):
        raise ValueError("prefill copy requires one destination per complete or partial page")
    if pages:
        tile = 16
        _copy_prefill[(pages, heads, _PAGE_SIZE // tile)](
            k, v, k_pages, v_pages, page_ids, tokens, heads, _PAGE_SIZE, dim, tile,
            K_INV_SCALE=k_inv_scale, V_INV_SCALE=v_inv_scale, num_warps=4,
        )
