import pytest
import torch

from pageturn.cache.page_pool import PagePool
from pageturn.cache.quantization import quantize_page
from pageturn.cache.reference import attention, gather_history
from pageturn.kernels.append import append_tail, copy_prefill_pages, copy_prefill_tail
from pageturn.kernels.decode import decode, decode_bf16
from pageturn.kernels.seal import pack_pages, seal_pages

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

P, H_KV, H_Q, D = 64, 2, 12, 128
DEVICE = "cuda"


def _metadata(values):
    return torch.tensor(values, device=DEVICE, dtype=torch.int32)


def _random(shape, generator):
    return torch.randn(shape, generator=generator, device=DEVICE, dtype=torch.bfloat16)


def _run_mixed(pool, query, slots, *, include_append=True, output_fp32=False, **kernel):
    return decode(
        query,
        pool.k_pages[0],
        pool.v_pages[0],
        pool.k_scales[0],
        pool.v_scales[0],
        pool.k_tail[0],
        pool.v_tail[0],
        pool.page_table,
        pool.sealed_page_count,
        pool.tail_length,
        slots,
        include_append=include_append,
        output_fp32=output_fp32,
        **kernel,
    )


def _kernel_outputs(pool):
    return tuple(getattr(pool, name)[0] for name in ("k_pages", "v_pages", "k_scales", "v_scales"))


def _assert_attention(actual, expected, *, fp32):
    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3 if fp32 else 2e-2,
        atol=1e-4 if fp32 else 2e-3,
    )
    error = actual.float() - expected.float()
    rel_l2 = error.norm() / expected.float().norm().clamp_min(1e-20)
    print(f"max_abs={error.abs().max().item():.8g} rel_l2={rel_l2.item():.8g}")


def test_exact_seal_and_prefill_packing():
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    key = _random((2, H_KV, P, D), generator)
    value = _random(key.shape, generator)
    # Zero groups, scale exactly one, and signed halfway cases.
    key[0, 0, :, 0] = 0
    value[0, 0, 0, :] = 0
    key[0, 1, :, 0] = 0
    value[0, 1, 0, :] = 0
    halfway = torch.tensor([127.0, 0.5, -0.5, 1.5, -1.5, 126.5], device=DEVICE)
    key[0, 1, :halfway.numel(), 0] = halfway
    value[0, 1, 0, :halfway.numel()] = halfway
    # Some groups are below the minimum FP32 scale.
    key[1, 0, :, 0] *= 1e-8
    value[1, 0, 0, :] *= 1e-8
    expected = quantize_page(key.cpu(), value.cpu())
    pool = PagePool(4, num_layers=1, num_slots=2)
    pool.k_tail[0].copy_(key)
    pool.v_tail[0].copy_(value)
    physical_ids = _metadata([3, 1])
    args = _kernel_outputs(pool)
    seal_pages(pool.k_tail[0], pool.v_tail[0], *args, _metadata([0, 1]), physical_ids)
    for actual, reference in zip(args, expected, strict=True):
        torch.testing.assert_close(actual[physical_ids].cpu(), reference, atol=0, rtol=0)

    token_major_key = key.transpose(1, 2).reshape(2 * P, H_KV, D)
    token_major_value = value.transpose(1, 2).reshape(2 * P, H_KV, D)
    dense_destinations = _metadata([0, 2])
    pack_pages(token_major_key, token_major_value, *args, dense_destinations)
    for actual, reference in zip(args, expected, strict=True):
        torch.testing.assert_close(actual[dense_destinations].cpu(), reference, atol=0, rtol=0)


def test_bf16_paged_copy_append_and_decode():
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    lengths = (65, 64)
    k_pages = torch.full((4, H_KV, P, D), torch.nan, device=DEVICE, dtype=torch.bfloat16)
    v_pages = torch.full_like(k_pages, torch.nan)
    query = _random((2, H_Q, D), generator)
    references = []
    for row, (length, pages) in enumerate(zip(lengths, ([2, 0], [3]), strict=True)):
        k = _random((length, H_KV, D), generator)
        v = _random(k.shape, generator)
        if row == 1:
            copy_prefill_pages(k[:-1], v[:-1], k_pages, v_pages, _metadata(pages))
            append_tail(k_pages, v_pages, k[-1:], v[-1:], _metadata([3]), _metadata([63]))
        else:
            copy_prefill_pages(k, v, k_pages, v_pages, _metadata(pages))
        references.append(attention(query[row], k, v))
    assert torch.isnan(k_pages[0, :, 1:]).all()
    assert torch.isnan(v_pages[0, :, 1:]).all()
    assert torch.isnan(k_pages[1]).all()
    assert torch.isnan(v_pages[1]).all()
    actual = decode_bf16(
        query, k_pages, v_pages,
        _metadata([[3, -1], [2, 0]]), _metadata([1, 2]), _metadata([64, 1]), _metadata([1, 0]),
    )
    _assert_attention(actual, torch.stack(references), fp32=True)


def _case_tensors(length, generator, distribution):
    key = _random((length, H_KV, D), generator)
    value = _random(key.shape, generator)
    if distribution == "zero_keys":
        key.zero_()
    elif distribution == "zero_values":
        value.zero_()
    elif distribution == "scaled_outliers":
        key[..., : D // 3] *= 0.01
        key[..., 2 * D // 3 :] *= 100.0
        value[0, 0, 0] = 2048.0
    return key, value


@pytest.mark.parametrize("seed", [101, 2027, 9001])
@pytest.mark.parametrize(
    "lengths",
    [
        (1,),
        (2, 63),
        (64, 65, 127, 128),
        (129, 127, 65, 64, 63, 2, 1, 128),
        (2047, 2048, 2049, 128),
        (8191, 8192, 8193, 16384),
        (32767, 32768),
    ],
    ids=["one", "short", "first-page", "ragged-eight", "2k", "8k-16k", "max-length"],
)
def test_mixed_decode_matrix(lengths, seed):
    _compare_mixed(lengths, seed, "normal")


@pytest.mark.parametrize("distribution", ["zero_keys", "zero_values", "scaled_outliers"])
def test_mixed_decode_distributions(distribution):
    _compare_mixed((321, 64, 1, 2049), 17, distribution)


def _compare_mixed(lengths, seed, distribution, **kernel):
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    committed_pages = [(length - 1) // P for length in lengths]
    num_pages = sum(committed_pages) + 2
    pool = PagePool(num_pages, num_layers=1, num_slots=8)
    # Map both logical pages and batch rows out of physical order.
    page_order = torch.randperm(num_pages, generator=rng, device=DEVICE).int()
    slots = tuple(range(len(lengths) - 1, -1, -1))
    query = _random((len(lengths), H_Q, D), rng)
    references = []
    offset = 0
    for row, (length, n_pages, slot) in enumerate(zip(lengths, committed_pages, slots, strict=True)):
        k, v = _case_tensors(length, rng, distribution)
        page_ids = page_order[offset : offset + n_pages]
        offset += n_pages
        pack_pages(k[:-1], v[:-1], *_kernel_outputs(pool), page_ids)
        copy_prefill_tail(k[:-1], v[:-1], pool.k_tail[0], pool.v_tail[0], slot, n_pages * P)
        tail_before_token = (length - 1) % P
        pool.page_table[slot, :n_pages].copy_(page_ids)
        pool.sealed_page_count[slot] = n_pages
        pool.tail_length[slot] = tail_before_token
        append_tail(
            pool.k_tail[0], pool.v_tail[0], k[-1:], v[-1:],
            _metadata([slot]), _metadata([tail_before_token]),
        )
        torch.testing.assert_close(pool.k_tail[0, slot, :, tail_before_token], k[-1], atol=0, rtol=0)
        torch.testing.assert_close(pool.v_tail[0, slot, :, tail_before_token], v[-1], atol=0, rtol=0)
        keys, values = gather_history(pool, 0, slot)
        references.append(attention(query[row], keys, values))

    expected = torch.stack(references)
    active = _metadata(slots)
    _assert_attention(_run_mixed(pool, query, active, output_fp32=True, **kernel), expected, fp32=True)
    _assert_attention(_run_mixed(pool, query, active, **kernel), expected.bfloat16(), fp32=False)


def test_full_tail_is_attended_before_seal_and_zero_tail_afterwards():
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    pool = PagePool(1, num_layers=1, num_slots=1)
    key = _random((P, H_KV, D), generator)
    value = _random(key.shape, generator)
    query = _random((1, H_Q, D), generator)
    pool.tail_length[0] = P - 1
    copy_prefill_tail(key[:-1], value[:-1], pool.k_tail[0], pool.v_tail[0], 0, 0)
    slot = _metadata([0])
    append_tail(pool.k_tail[0], pool.v_tail[0], key[-1:], value[-1:], slot, _metadata([P - 1]))
    expected_live = attention(query[0], key, value)
    live = _run_mixed(pool, query, slot, output_fp32=True)[0]
    _assert_attention(live, expected_live, fp32=True)

    seal_pages(pool.k_tail[0], pool.v_tail[0], *_kernel_outputs(pool), slot, slot)
    pool.page_table[0, 0] = 0
    pool.sealed_page_count[0] = 1
    pool.tail_length[0] = 0
    pool.k_tail[0].fill_(torch.nan)
    pool.v_tail[0].fill_(torch.nan)
    keys, values = gather_history(pool, 0, 0, include_append=False)
    expected_sealed = attention(query[0], keys, values)
    sealed = _run_mixed(pool, query, slot, include_append=False, output_fp32=True)[0]
    _assert_attention(sealed, expected_sealed, fp32=True)
    assert (live - sealed).abs().max().item() > 1e-4


def test_reject_empty_decode_history():
    pool = PagePool(0, num_layers=1, num_slots=1)
    query = torch.zeros((1, H_Q, D), device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="empty"):
        _run_mixed(pool, query, _metadata([0]), include_append=False)


@pytest.mark.parametrize("splits", [2, 4, 8, 16])
@pytest.mark.parametrize("tile_tokens,warps", [(32, 4), (64, 8)])
def test_mixed_split_and_merge_with_empty_splits(splits, tile_tokens, warps):
    _compare_mixed(
        (1, 64, 65, 128, 512, 513, 3073, 12289),
        2027,
        "normal",
        splits=splits,
        tile_tokens=tile_tokens,
        num_warps=warps,
    )


def test_sanitizer_ragged_smoke():
    """Keep the instrumented split case bounded on WSL."""
    _compare_mixed((1, 64, 65, 128), 17, "normal", splits=4)


def test_many_gpu_request_reuse_cycles_at_sealing_boundary():
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    pool = PagePool(1, num_layers=1, num_slots=1)
    k = _random((P, H_KV, D), generator)
    v = _random(k.shape, generator)
    q = _random((1, H_Q, D), generator)
    expected = attention(q[0], k, v).bfloat16()
    for request in range(100):
        admitted = pool.reserve(request, P, 1)
        assert admitted.slot == 0 and admitted.reserved_pages == (0,)
        plan = pool.prefill_plan(request, P - 1)
        copy_prefill_tail(k[:-1], v[:-1], pool.k_tail[0], pool.v_tail[0], plan.slot, plan.tail_start)
        pool.commit_prefill(request, P - 1)
        step = pool.step((request,))
        append_tail(pool.k_tail[0], pool.v_tail[0], k[-1:], v[-1:], step.slot_ids, step.tail_offsets)
        torch.testing.assert_close(
            _run_mixed(pool, q, step.slot_ids)[0], expected, rtol=2e-2, atol=2e-3,
        )
        seal_pages(
            pool.k_tail[0], pool.v_tail[0], *_kernel_outputs(pool),
            step.full_slot_ids, step.full_page_ids,
        )
        if request % 2:
            pool.abort_step(step)
            assert pool.requests[request].sequence_length == P - 1
        else:
            pool.finish_step(step)
            assert pool.requests[request].sequence_length == P
            assert pool.page_table[0, 0].item() == 0
        pool.release(request)
        pool.check_invariants()
        assert pool.memory_stats()["live_cache_bytes"] == 0
        assert pool.allocator.free_count == 1
        assert pool.page_table[0, 0].item() == -1
