"""Stable merge of independent FP32 online-softmax partials."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge(States, Output, SPLITS: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0)
    split = tl.arange(0, SPLITS)
    channel = tl.arange(0, DIM)
    state = States + (row * SPLITS + split) * (DIM + 2)
    maximum = tl.load(state + DIM)
    normalizer = tl.load(state + DIM + 1)
    numerator = tl.load(state[:, None] + channel[None, :])
    valid = normalizer > 0
    global_maximum = tl.max(maximum, axis=0)
    safe_maximum = tl.where(global_maximum == float("-inf"), 0, global_maximum)
    weight = tl.where(valid, tl.exp(maximum - safe_maximum), 0)
    denominator = tl.sum(normalizer * weight, axis=0)
    merged = tl.sum(numerator * weight[:, None], axis=0)
    tl.store(Output + row * DIM + channel, merged / denominator)


def merge_partials(scratch: torch.Tensor, output: torch.Tensor) -> None:
    """Merge [batch, heads, splits, dim + 2] states into BF16 or FP32 rows."""
    batch, heads, splits, channels = scratch.shape
    _merge[(batch * heads,)](scratch, output, splits, channels - 2, num_warps=4)
