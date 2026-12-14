"""Diagnostic explicit FP32 dequantization for the isolated kernel ablation."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _materialize(
    KPages, VPages, KScales, VScales, KTail, VTail, PageTable, PageCount,
    DenseK, DenseV,
    HEADS: tl.constexpr, MAX_T: tl.constexpr, MAX_P: tl.constexpr,
    D: tl.constexpr, P: tl.constexpr,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    tile = tl.program_id(2)
    token = tl.arange(0, P)
    channel = tl.arange(0, D)
    logical_token = tile * P + token
    page_count = tl.load(PageCount + batch)
    keys = tl.full((P, D), 0, tl.float32)
    values = tl.full((P, D), 0, tl.float32)
    if tile < page_count:
        page = tl.load(PageTable + batch * MAX_P + tile)
        page_head = page * HEADS + head
        source = (page_head * P + token[:, None]) * D + channel[None, :]
        keys = tl.load(KPages + source).to(tl.float32)
        values = tl.load(VPages + source).to(tl.float32)
        keys *= tl.load(KScales + page_head * D + channel)[None, :]
        values *= tl.load(VScales + page_head * P + token)[:, None]
    elif tile == page_count:
        source = ((batch * HEADS + head) * P + token[:, None]) * D + channel[None, :]
        keys = tl.load(KTail + source).to(tl.float32)
        values = tl.load(VTail + source).to(tl.float32)
    target = (
        ((batch * HEADS + head) * MAX_T + logical_token[:, None]) * D + channel[None, :]
    )
    tl.store(DenseK + target, keys, logical_token[:, None] < MAX_T)
    tl.store(DenseV + target, values, logical_token[:, None] < MAX_T)


class ExplicitDequantAttention:
    """Materialize history, then use FP32 batched matrix products and softmax."""

    def __init__(self, query: torch.Tensor, lengths: tuple[int, ...], kv_heads: int) -> None:
        self.batch, query_heads, self.dim = query.shape
        self.kv_heads = kv_heads
        self.max_length = max(lengths)
        options = {"device": query.device, "dtype": torch.float32}
        rows = self.batch * kv_heads
        group = query_heads // kv_heads
        self.query = query.float().view(rows, group, self.dim)
        self.keys = torch.empty((rows, self.max_length, self.dim), **options)
        self.values = torch.empty_like(self.keys)
        self.logits = torch.empty((rows, group, self.max_length), **options)
        self.probs = torch.empty_like(self.logits)
        self.result = torch.empty_like(self.query)
        tokens = torch.arange(self.max_length, device=query.device)
        length = torch.tensor(lengths, device=query.device).repeat_interleave(kv_heads)
        self.mask = tokens[None, None, :] >= length[:, None, None]

    @property
    def bytes(self) -> int:
        return sum(
            tensor.nbytes for tensor in (
                self.query, self.keys, self.values, self.logits, self.probs, self.result, self.mask,
            )
        )

    def run(self, k, v, ks, vs, kt, vt, page_table, page_count, output) -> None:
        _materialize[(self.batch, self.kv_heads, triton.cdiv(self.max_length, 64))](
            k, v, ks, vs, kt, vt, page_table, page_count, self.keys, self.values,
            self.kv_heads, self.max_length, page_table.shape[1], self.dim, 64, num_warps=4,
        )
        torch.bmm(self.query, self.keys.transpose(1, 2), out=self.logits)
        self.logits.mul_(1 / math.sqrt(self.dim)).masked_fill_(self.mask, float("-inf"))
        torch.softmax(self.logits, dim=-1, out=self.probs)
        torch.bmm(self.probs, self.values, out=self.result)
        output.copy_(self.result.view_as(output))
