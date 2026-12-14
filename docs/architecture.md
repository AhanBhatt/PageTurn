# PageTurn architecture

The Qwen2 runner reuses the pinned Qwen2.5-1.5B-Instruct BF16 model for
every backend. Embeddings, rotary frequencies, Q/K/V/O projections,
RMSNorm, the MLP, and the tied language-model head all come from the same
loaded model. The attention backend owns cache storage and attention
execution. One worker owns the cache and submits operations on one CUDA
stream.

```mermaid
flowchart LR
    A[Prompt tokens before the final token] --> B[Causal BF16 prefill]
    B --> C[Build per-layer paged cache]
    D[Final prompt token] --> E[Single-token Qwen2 decode]
    C --> E
    E --> F[Append rotated K and unrotated V]
    F --> G[Read sealed INT8 pages and the BF16 tail]
    G --> H[Seal a full tail after attention]
    H --> I[Publish committed lengths after all layers]
    I --> J[Predict the first continuation token]
```

## Mixed cache layout

A physical page ID addresses the same logical interval in every layer.
Keys contain post-RoPE vectors, values contain the original projection,
and absolute positions come from the request's committed length. Each
group of six query heads attends to one of the two stored KV heads.

| Tensor | Shape | Storage |
| --- | --- | --- |
| Sealed K and V | Each [28, physical pages, 2, 64, 128] | INT8 |
| K scales | [28, physical pages, 2, 128] | FP32 |
| V scales | [28, physical pages, 2, 64] | FP32 |
| Mutable K and V | Each [28, 8, 2, 64, 128] | BF16 |
| Logical page table | [8, 512] | INT32 |
| Committed counts | Three vectors of length 8 | INT32 |
| Launch metadata | Four vectors of length 8 and the active count | INT32 |

Channel values are contiguous. A sealed physical page costs 960,512
bytes across 28 layers, including both scales. The same page in the
FlashInfer BF16 arena costs 1,835,008 bytes. Eight allocated BF16 tails
cost 14 MiB in the mixed pool. The PageTurn metadata costs 16,612 bytes
at the default geometry. The configured cache budget covers all three
allocations. Split-attention scratch and temporary prefill indices are
reported as workspace.

## Ownership and transitions

Admission reserves enough physical IDs to cover the requested prompt and
output limit. The allocator keeps these IDs exclusive to the request.
The GPU page table exposes only committed pages. Check the request slot,
page capacity, and total sequence limit before starting model work.

At every decode iteration, snapshot the committed positions before layer
zero. Each layer appends at the old tail offset, attends to the complete
BF16 tail including the new entry, and packs the tail if its length
reaches 64. The CPU then submits metadata publication in the same stream
after all layers. Committed lengths always satisfy
`length = 64 * sealed_pages + tail_length`, with a committed tail length
between 0 and 63.

The old tail prefix remains valid until a decode iteration commits. If
an iteration aborts, any writes beyond that prefix and into an
unpublished page remain outside the committed history. Cancellation and
normal completion release the exclusive pages at an iteration boundary.
The same stream orders later reuse after preceding writes and reads.
Page-table entries and committed lengths are cleared on release. A
retained pool can still reserve the same backing allocation when its
live byte count reaches zero.

GPU metadata updates read from fresh pinned copies of host staging
data. The allocator for pinned buffers tracks the asynchronous copy
before recycling that memory.

## Qwen2 prefill and replay

Sequential prefill processes each prompt through the token immediately
before the final prompt token. Each layer computes causal BF16 attention
and builds the selected cache representation while its dense K/V
projections are live. Prefill chunks the position-independent MLP into
1,024-token pieces. The logits projection runs only for a decoded token.

Decode processes the final prompt token through the same one-token path
used by subsequent continuations. The resulting logits predict the
first continuation token. A sampled or teacher-forced token enters the
cache when it becomes the next input. A one-token prompt begins directly
with decode. The BF16, FP8, and PageTurn runners use this same split.

## Baseline storage

FlashInfer BF16 keeps every token in a unified HND page arena with
in-place writes to the current page. Each plan uses the logical page IDs
and valid final-page lengths once per iteration across all 28 layers.
The baseline uses post-RoPE keys and runs with FlashInfer position
encoding set to `NONE`. Its workspace is reported alongside cache
storage.

The optional FlashInfer FP8 baseline uses the same unified arena with
E4M3FN K/V, the FA2 tensor-core path, and independent model-wide scales
of 0.25 for keys and 0.0625 for values. Cache writes divide by the
corresponding scale and clip to the finite E4M3FN range before rounding.
FlashInfer applies the scales during attention. A physical FP8 page
costs 917,504 bytes across the model layers. FP8 has its own quality and
memory comparison.
