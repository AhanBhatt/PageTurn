import math

import pytest
import torch

from pageturn.cache.page_pool import PagePool
from pageturn.cache.quantization import MIN_SCALE, quantize_page
from pageturn.cache.reference import attention, gather_history


def test_quantization_axes_ties_and_zero_groups() -> None:
    k = torch.zeros((2, 64, 8), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    rounding = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5], dtype=torch.bfloat16)
    k[0, 0, 0] = 127
    k[0, 1:7, 0] = rounding
    k[0, 0, 1] = -254
    k[0, 1:7, 1] = rounding * 2
    v[0, 0] = torch.cat((torch.tensor([127, -127], dtype=torch.bfloat16), rounding))
    v[0, 1] = v[0, 0] * 2
    quant = quantize_page(k, v)
    expected_codes = [0, 2, 2, 0, -2, -2]
    assert quant.k_codes[0, 1:7, 0].tolist() == expected_codes
    assert quant.k_codes[0, 1:7, 1].tolist() == expected_codes
    assert quant.k_codes[0, 0, :2].tolist() == [127, -127]
    assert quant.v_codes[0, 0].tolist() == [127, -127, *expected_codes]
    assert quant.v_codes[0, 1].tolist() == [127, -127, *expected_codes]
    assert quant.k_scales.dtype == quant.v_scales.dtype == torch.float32
    assert quant.k_scales.shape == (2, 8)
    assert quant.v_scales.shape == (2, 64)
    torch.testing.assert_close(quant.k_scales[0, :2], torch.tensor([1.0, 2.0]), rtol=0, atol=0)
    torch.testing.assert_close(quant.v_scales[0, :2], torch.tensor([1.0, 2.0]), rtol=0, atol=0)
    assert (quant.k_scales[1] == MIN_SCALE).all()
    assert (quant.v_scales[1] == MIN_SCALE).all()
    assert not quant.k_codes[1].any()
    assert not quant.v_codes[1].any()


def test_quantization_matches_independent_fp64_arithmetic_rounded_to_fp32() -> None:
    rng = torch.Generator().manual_seed(17)
    k = torch.randn((3, 2, 64, 128), generator=rng, dtype=torch.float32).bfloat16()
    v = torch.randn(k.shape, generator=rng, dtype=torch.float32).bfloat16()
    k[..., 0] *= 1e-9
    k[..., 1] *= 100
    v[..., 2, :] *= 0.01
    quant = quantize_page(k, v)
    k_scales = (k.double().abs().amax(dim=-2) / 127).float().clamp_min(1e-8)
    v_scales = (v.double().abs().amax(dim=-1) / 127).float().clamp_min(1e-8)
    k_codes = (k.double() / k_scales.unsqueeze(-2).double()).float().round().clamp(-127, 127)
    v_codes = (v.double() / v_scales.unsqueeze(-1).double()).float().round().clamp(-127, 127)
    assert torch.equal(quant.k_scales, k_scales)
    assert torch.equal(quant.v_scales, v_scales)
    assert torch.equal(quant.k_codes, k_codes.to(torch.int8))
    assert torch.equal(quant.v_codes, v_codes.to(torch.int8))


@pytest.mark.parametrize("bad_value", [math.inf, -math.inf, math.nan])
def test_quantization_rejects_non_finite_values(bad_value: float) -> None:
    k = torch.zeros((2, 64, 8), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    k[0, 0, 0] = bad_value
    with pytest.raises(ValueError, match="NaN or infinity"):
        quantize_page(k, v)


def test_fp32_oracle_tracks_logical_order_and_temporary_full_tail() -> None:
    pool = PagePool(3, num_slots=1, num_layers=1, num_kv_heads=2, head_dim=4, device="cpu")
    pool.page_table[0, :2] = torch.tensor([2, 0], dtype=torch.int32)
    pool.sealed_page_count[0] = 2
    pool.tail_length[0] = 63
    pool.k_pages.fill_(2)
    pool.k_pages[:, 0].fill_(-2)
    pool.k_scales.fill_(0.25)
    pool.v_pages.fill_(20)
    pool.v_pages[:, 0].fill_(-10)
    pool.v_scales.fill_(0.1)
    pool.k_tail.fill_(3)
    pool.v_tail[:, :, 0].fill_(5)
    pool.v_tail[:, :, 1].fill_(7)
    pool.v_tail[:, :, :, 63].fill_(64)

    keys, values = gather_history(pool, 0, 0)
    assert keys.shape == values.shape == (192, 2, 4)
    assert keys.dtype == values.dtype == torch.float32
    assert (keys[:64] == 0.5).all()
    assert (keys[64:128] == -0.5).all()
    assert (keys[128:] == 3).all()
    assert (values[191] == 64).all()
    assert gather_history(pool, 0, 0, include_append=False)[0].shape[0] == 191
    result = attention(torch.zeros((12, 4), dtype=torch.bfloat16), keys, values)
    assert result.dtype == torch.float32
    assert torch.equal(result[:6], values[:, 0].mean(dim=0).expand(6, 4))
    assert torch.equal(result[6:], values[:, 1].mean(dim=0).expand(6, 4))
    with pytest.raises(ValueError, match="cannot be empty"):
        attention(torch.zeros(12, 4), keys[:0], values[:0])
