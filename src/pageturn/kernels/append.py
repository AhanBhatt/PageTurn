"""Copies BF16 projected K/V into per-layer HND cache storage."""

import torch
import triton
import triton.language as tl

_PAGE_SIZE = 64


@triton.jit
def _append(
    K, V, KCache, VCache, Destinations, Offsets,
    H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
):
    request = tl.program_id(0)
    head = tl.program_id(1)
    channel = tl.arange(0, D)
    destination = tl.load(Destinations + request)
    offset = tl.load(Offsets + request)
    source = (request * H + head) * D + channel
    target = ((destination * H + head) * P + offset) * D + channel
    tl.store(KCache + target, tl.load(K + source))
    tl.store(VCache + target, tl.load(V + source))


@triton.jit
def _copy_prefill(
    K, V, KCache, VCache, Destinations,
    T: tl.constexpr, H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    TAIL_ONLY: tl.constexpr = False, SLOT: tl.constexpr = 0, START: tl.constexpr = 0,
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
    tl.store(KCache + target, tl.load(K + source, valid, other=0), valid)
    tl.store(VCache + target, tl.load(V + source, valid, other=0), valid)


def append_tail(
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
) -> None:
    """Append each NHD row to its selected HND page and zero-based offset."""
    batch, heads, dim = k.shape
    if slots.shape != (batch,) or offsets.shape != (batch,):
        raise ValueError("append requires one destination and offset per K/V row")
    if batch:
        _append[(batch, heads)](
            k, v, k_tail, v_tail, slots, offsets, heads, _PAGE_SIZE, dim, num_warps=4,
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
) -> None:
    """Copy dense NHD K/V to the baseline's unified BF16 HND pages."""
    tokens, heads, dim = k.shape
    pages = triton.cdiv(tokens, _PAGE_SIZE)
    if page_ids.shape != (pages,):
        raise ValueError("prefill copy requires one destination per complete or partial page")
    if pages:
        tile = 16
        _copy_prefill[(pages, heads, _PAGE_SIZE // tile)](
            k, v, k_pages, v_pages, page_ids, tokens, heads, _PAGE_SIZE, dim, tile,
            num_warps=4,
        )
