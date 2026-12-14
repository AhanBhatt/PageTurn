"""FP32 arithmetic for the PageTurn signed-INT8 page format."""

from typing import NamedTuple

import torch

from .request_state import PAGE_SIZE

FORMAT_VERSION = 1
MIN_SCALE = 1e-8
MAX_CODE = 127


class QuantizedPage(NamedTuple):
    k_codes: torch.Tensor
    v_codes: torch.Tensor
    k_scales: torch.Tensor
    v_scales: torch.Tensor


def quantize_page(
    key: torch.Tensor, value: torch.Tensor, *, validate_finite: bool = True
) -> QuantizedPage:
    """Quantize a full [..., Hkv, 64, D] page with ties-to-even rounding."""
    if key.shape != value.shape or key.ndim < 3 or key.shape[-2] != PAGE_SIZE:
        raise ValueError("expected equal key/value shapes [..., Hkv, 64, D]")
    if not key.is_floating_point() or not value.is_floating_point():
        raise TypeError("key and value must be floating point")
    key_fp32, value_fp32 = key.float(), value.float()
    if validate_finite and (
        not torch.isfinite(key_fp32).all() or not torch.isfinite(value_fp32).all()
    ):
        raise ValueError("cannot quantize NaN or infinity")

    # Tensor division avoids the reciprocal rewrite used for Python scalar divisors.
    k_divisor = key_fp32.new_full((), MAX_CODE)
    v_divisor = value_fp32.new_full((), MAX_CODE)
    k_scales = torch.div(key_fp32.abs().amax(dim=-2), k_divisor).clamp_min(MIN_SCALE)
    v_scales = torch.div(value_fp32.abs().amax(dim=-1), v_divisor).clamp_min(MIN_SCALE)
    k_codes = (
        torch.div(key_fp32, k_scales.unsqueeze(-2))
        .round()
        .clamp(-MAX_CODE, MAX_CODE)
        .to(torch.int8)
    )
    v_codes = (
        torch.div(value_fp32, v_scales.unsqueeze(-1))
        .round()
        .clamp(-MAX_CODE, MAX_CODE)
        .to(torch.int8)
    )
    return QuantizedPage(k_codes, v_codes, k_scales, v_scales)
