"""One CTA per (split, KV head, request), reusing pages across Q heads."""

import triton
import triton.language as tl


@triton.jit
def _scaled_dot(lhs, rhs):
    # Only the scaled operand is FP32. Signed INT8 codes and the BF16 tail
    # are exactly representable in BF16 on the right. Keep three pieces of
    # the left operand and accumulate the corrections before the main term.
    hi = lhs.to(tl.bfloat16)
    rem = lhs - hi.to(tl.float32)
    mid = rem.to(tl.bfloat16)
    lo = (rem - mid.to(tl.float32)).to(tl.bfloat16)
    correction = tl.dot(lo, rhs, out_dtype=tl.float32)
    correction = tl.dot(mid, rhs, correction)
    return tl.dot(hi, rhs, correction)


@triton.jit
def _weights(logits, maximum, normalizer, SCALE: tl.constexpr):
    logits = logits * SCALE
    new_maximum = tl.maximum(maximum, tl.max(logits, axis=1))
    alpha = tl.exp(maximum - new_maximum)
    probabilities = tl.exp(logits - new_maximum[:, None])
    return new_maximum, normalizer * alpha + tl.sum(probabilities, axis=1), alpha, probabilities


@triton.jit
def _tail_tile(
    KTail, VTail, NewK, NewV, tail_head, source_head, writer, length, token, channel,
    P: tl.constexpr, D: tl.constexpr, FUSED: tl.constexpr, FIRST: tl.constexpr,
):
    # The new row is forwarded from the projection, never read through a
    # possibly concurrent store to the cache. Only one CTA writes each row.
    base = tail_head * P * D
    if FUSED:
        key = tl.load(NewK + source_head * D + channel)
        value = tl.load(NewV + source_head * D + channel)
        if FIRST:
            target = base + (length - 1) * D + channel
            tl.store(KTail + target, key, writer)
            tl.store(VTail + target, value, writer)
    offset = base + token[:, None] * D + channel[None, :]
    old = token < length - FUSED
    keys = tl.load(KTail + offset, old[:, None], other=0)
    values = tl.load(VTail + offset, old[:, None], other=0)
    if FUSED:
        last = token == length - 1
        keys = tl.where(last[:, None], key[None, :], keys)
        values = tl.where(last[:, None], value[None, :], values)
    return keys, values


@triton.jit
def _decode_grouped(
    Q, KPages, VPages, KScales, VScales, KTail, VTail,
    PageTable, PageCount, Lengths, ActiveSlots, Output, NewK, NewV,
    H_Q: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr,
    P: tl.constexpr, TILE: tl.constexpr, M: tl.constexpr, SCALE: tl.constexpr,
    INCLUDE_APPEND: tl.constexpr, SPLITS: tl.constexpr, FUSED: tl.constexpr, BLOCKED: tl.constexpr,
):
    split = tl.program_id(0)
    kv_head = tl.program_id(1)
    batch = tl.program_id(2)
    slot = tl.load(ActiveSlots + batch)
    count = tl.load(PageCount + slot)
    length = tl.load(Lengths + slot) + INCLUDE_APPEND
    total = count + (length > 0).to(tl.int32)
    lower = split * total // SPLITS
    upper = (split + 1) * total // SPLITS

    GROUP: tl.constexpr = H_Q // H_KV
    head = tl.arange(0, 16)
    channel = tl.arange(0, D)
    row = batch * H_Q + kv_head * GROUP + head
    valid = head < GROUP
    query_offset = row[:, None] * D + channel[None, :]
    query = tl.load(Q + query_offset, valid[:, None], other=0)
    maximum = tl.full((16,), float("-inf"), tl.float32)
    normalizer = tl.full((16,), 0, tl.float32)
    numerator = tl.full((16, D), 0, tl.float32)

    for logical_page in range(lower, tl.minimum(upper, count)):
        page = tl.load(PageTable + slot * M + logical_page)
        page_head = page * H_KV + kv_head
        # Move the per-channel and per-token factors to the small operands.
        # This avoids expanding an entire dequantized FP32 K or V page.
        if not BLOCKED:
            k_scale = tl.load(KScales + page_head * D + channel)
            scaled_query = query.to(tl.float32) * k_scale[None, :]
        for tile in tl.static_range(P // TILE):
            token = tile * TILE + tl.arange(0, TILE)
            offset = (page_head * P + token[:, None]) * D + channel[None, :]
            if BLOCKED:
                # Keep the rounded query and residuals for just 64 channels
                # live. Reloading Q costs traffic but can avoid local spills.
                scores = tl.full((16, TILE), 0, tl.float32)
                for block in tl.range(0, D, 64, loop_unroll_factor=1):
                    c = tl.arange(0, 64) + block
                    k_scale = tl.load(KScales + page_head * D + c)
                    part = tl.load(Q + row[:, None] * D + c[None, :], valid[:, None], other=0)
                    scaled_part = part.to(tl.float32) * k_scale[None, :]
                    key_offset = (page_head * P + token[:, None]) * D + c[None, :]
                    keys = tl.load(KPages + key_offset).to(tl.bfloat16)
                    scores += _scaled_dot(scaled_part, tl.trans(keys))
            else:
                keys = tl.load(KPages + offset).to(tl.bfloat16)
                scores = _scaled_dot(scaled_query, tl.trans(keys))
            values = tl.load(VPages + offset).to(tl.bfloat16)
            v_scale = tl.load(VScales + page_head * P + token)
            maximum, normalizer, alpha, probabilities = _weights(scores, maximum, normalizer, SCALE)
            update = _scaled_dot(probabilities * v_scale[None, :], values)
            numerator = numerator * alpha[:, None] + update

    if (lower <= count) & (count < upper):
        for tile in tl.static_range(P // TILE):
            token = tile * TILE + tl.arange(0, TILE)
            keys, values = _tail_tile(
                KTail, VTail, NewK, NewV, slot * H_KV + kv_head,
                batch * H_KV + kv_head, True, length, token, channel,
                P, D, FUSED, tile == 0,
            )
            scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
            scores = tl.where(token[None, :] < length, scores, float("-inf"))
            maximum, normalizer, alpha, probabilities = _weights(scores, maximum, normalizer, SCALE)
            numerator = numerator * alpha[:, None] + _scaled_dot(probabilities, values)

    if SPLITS > 1:
        state = Output + (row * SPLITS + split) * (D + 2)
        tl.store(state[:, None] + channel[None, :], numerator, valid[:, None])
        tl.store(state + D, maximum, valid)
        tl.store(state + D + 1, normalizer, valid)
    else:
        tl.store(Output + query_offset, numerator / normalizer[:, None], valid[:, None])
