"""Exact symmetric INT8 page packing from BF16 dense prefill or full tails."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_PAGE_SIZE = 64


@triton.jit
def _pack_one(
    Source, Codes, Scales, source_offset, target_offset, scale_offset,
    IS_KEY: tl.constexpr,
    P: tl.constexpr, D: tl.constexpr,
):
    values = tl.load(Source + source_offset).to(tl.float32)
    if IS_KEY:
        maxima = tl.max(tl.abs(values), axis=0)
        scales = tl.maximum(tl.div_rn(maxima, 127.0), 1e-8)
        codes = tl.div_rn(values, scales[None, :])
        tl.store(Scales + scale_offset + tl.arange(0, D), scales)
    else:
        maxima = tl.max(tl.abs(values), axis=1)
        scales = tl.maximum(tl.div_rn(maxima, 127.0), 1e-8)
        codes = tl.div_rn(values, scales[:, None])
        tl.store(Scales + scale_offset + tl.arange(0, P), scales)
    rounded = libdevice.rint(codes)
    tl.store(Codes + target_offset, tl.clamp(rounded, -127.0, 127.0).to(tl.int8))


@triton.jit
def _pack(
    K, V, KPages, VPages, KScales, VScales, Destinations, Slots,
    H: tl.constexpr, P: tl.constexpr, D: tl.constexpr, FROM_TAIL: tl.constexpr,
):
    logical_page = tl.program_id(0)
    head = tl.program_id(1)
    kind = tl.program_id(2)
    token = tl.arange(0, P)
    channel = tl.arange(0, D)
    if FROM_TAIL:
        slot = tl.load(Slots + logical_page)
        source = ((slot * H + head) * P + token[:, None]) * D + channel[None, :]
    else:
        source = ((logical_page * P + token[:, None]) * H + head) * D + channel[None, :]

    physical_page = tl.load(Destinations + logical_page)
    destination_head = physical_page * H + head
    target = (destination_head * P + token[:, None]) * D + channel[None, :]
    if kind == 0:
        _pack_one(K, KPages, KScales, source, target, destination_head * D, True, P, D)
    else:
        _pack_one(V, VPages, VScales, source, target, destination_head * P, False, P, D)


def seal_pages(
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slots: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    """Write one INT8 destination for each listed full BF16 tail."""
    _, heads, _, dim = k_tail.shape
    if slots.ndim != 1 or slots.shape != page_ids.shape:
        raise ValueError("sealing requires one destination per full slot")
    if page_ids.numel():
        _pack[(page_ids.numel(), heads, 2)](
            k_tail, v_tail, k_pages, v_pages, k_scales, v_scales, page_ids, slots,
            heads, _PAGE_SIZE, dim, FROM_TAIL=True, num_warps=4,
        )


def pack_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    page_ids: torch.Tensor,
) -> None:
    """Pack only complete pages from contiguous NHD prefill projections."""
    tokens, heads, dim = k.shape
    pages = tokens // _PAGE_SIZE
    if page_ids.shape != (pages,):
        raise ValueError("prefill pack requires one destination per complete page")
    if pages:
        _pack[(pages, heads, 2)](
            k, v, k_pages, v_pages, k_scales, v_scales, page_ids, page_ids,
            heads, _PAGE_SIZE, dim, FROM_TAIL=False, num_warps=4,
        )
