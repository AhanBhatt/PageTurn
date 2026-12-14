"""Diagnostic attention oracle with dense FP32 history and reductions."""

import math

import torch

from .page_pool import PagePool
from .request_state import PAGE_SIZE


def gather_history(
    pool: PagePool, layer_id: int, slot: int, *, include_append: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the stored logical history in [tokens, KV heads, channels] order."""
    pool.check_stream()
    if not 0 <= layer_id < pool.num_layers or not 0 <= slot < pool.num_slots:
        raise ValueError("invalid layer or request slot")
    num_pages = int(pool.sealed_page_count[slot])
    tail_tokens = int(pool.tail_length[slot]) + int(include_append)
    if not 0 <= num_pages <= pool.max_pages or not 0 <= tail_tokens <= PAGE_SIZE:
        raise ValueError("invalid committed metadata")

    page_ids = pool.page_table[slot, :num_pages].long()
    if (page_ids < 0).any() or (page_ids >= pool.num_pages).any():
        raise ValueError("logical history references an unpublished physical page")
    keys = pool.k_pages[layer_id, page_ids].float()
    values = pool.v_pages[layer_id, page_ids].float()
    keys = keys * pool.k_scales[layer_id, page_ids].unsqueeze(-2)
    values = values * pool.v_scales[layer_id, page_ids].unsqueeze(-1)
    keys = keys.transpose(1, 2).reshape(-1, pool.num_kv_heads, pool.head_dim)
    values = values.transpose(1, 2).reshape(-1, pool.num_kv_heads, pool.head_dim)
    keys = torch.cat((keys, pool.k_tail[layer_id, slot, :, :tail_tokens].transpose(0, 1).float()))
    values = torch.cat(
        (values, pool.v_tail[layer_id, slot, :, :tail_tokens].transpose(0, 1).float())
    )
    return keys, values


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Compute FP32 attention for one [query heads, channels] query token."""
    if q.ndim != 2 or k.ndim != 3 or k.shape != v.shape:
        raise ValueError("expected Q [Hq,D] and matching K/V [T,Hkv,D]")
    tokens, kv_heads, head_dim = k.shape
    if tokens == 0:
        raise ValueError("attention history cannot be empty")
    query_heads = q.shape[0]
    if min(query_heads, kv_heads, head_dim) == 0 or q.shape[1] != head_dim or query_heads % kv_heads:
        raise ValueError("incompatible grouped-query heads or channels")
    heads = torch.arange(query_heads, device=q.device) // (query_heads // kv_heads)
    keys = k.index_select(1, heads).float()
    values = v.index_select(1, heads).float()
    scores = (keys * q.float()).sum(dim=-1) / math.sqrt(head_dim)
    probabilities = (scores - scores.amax(dim=0)).exp()
    return (probabilities.unsqueeze(-1) * values).sum(dim=0) / probabilities.sum(dim=0).unsqueeze(-1)
