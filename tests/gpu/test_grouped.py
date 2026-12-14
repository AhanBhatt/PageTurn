"""MHA/GQA dispatch, fused row forwarding, padded heads and empty splits."""

import pytest
import torch

from pageturn.cache.page_pool import PagePool
from pageturn.cache.quantization import quantize_page
from pageturn.cache.reference import attention, gather_history
from pageturn.kernels.append import append_tail, copy_prefill_tail
from pageturn.kernels.decode import decode
from pageturn.kernels.dispatch import DecodeDispatch
from pageturn.kernels.seal import pack_pages, seal_pages

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def _ragged(
    geometry, lengths, grouped, fused, splits, tile, distribution="normal", *, blocked=False, warps=4,
):
    hq, hkv, dim = geometry
    generator = torch.Generator(device="cuda").manual_seed(17)
    batch = len(lengths)
    slots = torch.arange(batch - 1, -1, -1, device="cuda", dtype=torch.int32)
    pages = sum((length - 1) // 64 for length in lengths)
    pool = PagePool(pages + 1, num_slots=batch, num_layers=1, num_kv_heads=hkv, head_dim=dim)
    pool.k_tail.fill_(torch.nan)
    pool.v_tail.fill_(torch.nan)
    order = torch.randperm(pages, device="cuda", generator=generator).int()
    q = torch.randn((batch, hq, dim), device="cuda", generator=generator).bfloat16()
    arena = (pool.k_pages[0], pool.v_pages[0], pool.k_scales[0], pool.v_scales[0])
    tails = (pool.k_tail[0], pool.v_tail[0])
    args = (q, *arena, *tails, pool.page_table, pool.sealed_page_count, pool.tail_length, slots)
    cursor = 0
    new_k, new_v = [], []
    for slot, length in zip(reversed(range(batch)), lengths, strict=True):
        count, offset = divmod(length - 1, 64)
        projected = torch.randn((2, length, hkv, dim), generator=generator, device="cuda").bfloat16()
        k, v = projected
        if distribution == "outliers":
            k[..., : dim // 3] *= 0.01
            k[..., 2 * dim // 3 :] *= 100
            v[0, 0, 0] = 2048
        elif distribution == "zero":
            projected.zero_()
        ids = order[cursor:cursor + count]
        pack_pages(k[:-1], v[:-1], *arena, ids)
        copy_prefill_tail(k[:-1], v[:-1], *tails, slot, 64 * count)
        if count:
            expected_page = quantize_page(
                k[:64].transpose(0, 1).contiguous().cpu(), v[:64].transpose(0, 1).contiguous().cpu(),
            )
            for storage, expected in zip(arena, expected_page, strict=True):
                torch.testing.assert_close(storage[ids[0]].cpu(), expected, rtol=0, atol=0)
        cursor += count
        pool.page_table[slot, :count] = ids
        pool.sealed_page_count[slot] = count
        pool.tail_length[slot] = offset
        new_k.append(k[-1])
        new_v.append(v[-1])
    new_k = torch.stack(new_k)
    new_v = torch.stack(new_v)
    offsets = pool.tail_length[slots]
    append_tail(*tails, new_k, new_v, slots, offsets)
    expected = torch.stack([
        attention(query, *gather_history(pool, 0, slot))
        for query, slot in zip(q, reversed(range(batch)), strict=True)
    ])
    options = {
        "splits": splits, "tile_tokens": tile, "grouped": grouped, "blocked": blocked,
        "num_warps": warps,
    }
    if fused:
        options.update(append_k=new_k, append_v=new_v)
    for fp32 in (True, False):
        if fused:
            for cache in tails:
                cache[slots, :, offsets] = torch.nan
        actual = decode(*args, **options, output_fp32=fp32)
        for cache, projection in zip(tails, (new_k, new_v), strict=True):
            torch.testing.assert_close(cache[slots, :, offsets], projection, rtol=0, atol=0)
        if fp32:
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
        else:
            torch.testing.assert_close(actual, expected.bfloat16(), rtol=2e-2, atol=2e-3)

    if 64 in lengths:
        slot = slots[lengths.index(64):lengths.index(64) + 1]
        destination = torch.full_like(slot, pages)
        seal_pages(*tails, *arena, slot, destination)
        pool.page_table[slot, 0] = pages
        pool.sealed_page_count[slot] = 1
        pool.tail_length[slot] = 0
        pool.k_tail[0, slot] = torch.nan
        pool.v_tail[0, slot] = torch.nan
        index = lengths.index(64)
        sealed = decode(
            q[index:index + 1], *args[1:-1], slot, splits=splits, grouped=grouped,
            include_append=False, output_fp32=True,
        )
        history = gather_history(pool, 0, int(slot.item()), include_append=False)
        torch.testing.assert_close(sealed[0], attention(q[index], *history), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("geometry", [(12, 2, 128), (15, 5, 64), (8, 8, 64), (4, 4, 128)])
@pytest.mark.parametrize(
    "grouped,fused,splits,tile",
    [(True, False, 1, 64), (True, True, 32, 32), (False, True, 8, 64), (True, True, 128, 64)],
)
def test_geometry_and_fused_boundaries(geometry, grouped, fused, splits, tile):
    _ragged(geometry, (1, 33, 63, 64, 65, 129, 2049), grouped, fused, splits, tile)


@pytest.mark.parametrize("distribution", ["zero", "outliers"])
def test_grouped_extremes(distribution):
    _ragged((12, 2, 128), (321, 64, 1, 2049), True, True, 8, 64, distribution)


def test_sanitizer_grouped_smoke():
    _ragged((15, 5, 64), (1, 64, 65, 128), True, True, 4, 64)
    _ragged((12, 2, 128), (1, 64, 65, 128), True, True, 4, 64, blocked=True)


@pytest.mark.parametrize(
    "geometry,limit,lengths",
    [
        ((12, 2, 128), 32768, (8192, 8193)),
        ((12, 2, 128), 32768, (16384, 16385)),
        ((12, 2, 128), 32768, (32767, 32768)),
        ((15, 5, 64), 8192, (8191, 8192)),
    ],
)
def test_selected_schedule_at_limits(geometry, limit, lengths):
    heads, kv, dim = geometry
    dispatch = DecodeDispatch(
        "cuda", query_heads=heads, kv_heads=kv, head_dim=dim, max_length=limit,
    )
    choice, _ = dispatch.pick(len(lengths), max(lengths))
    _ragged(
        geometry, lengths, choice.grouped, dispatch.fuse_append(len(lengths), max(lengths)),
        choice.splits, choice.tile_tokens, blocked=choice.blocked, warps=choice.num_warps,
    )
