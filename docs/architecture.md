# Cache architecture

![PageTurn data flow](media/architecture.svg)

A decoder layer projects a token into a query, key and value. The query is needed once. The key and value may be read by every later query in that sequence. At decode time, cache traffic therefore grows with the visible prefix. The design trades work on the GPU for fewer bytes per history read and more requests per cache budget.

## Runtime boundary

A [checkpoint adapter](compatibility.md) validates the local configuration, instantiates the family's rotary transformation and supplies an immutable geometry. The runner keeps embeddings, weights, normalization, projections and the language-model head on the same device in BF16. Each attention backend owns the cache, prefill storage, planning and decode operations. The allocator and Triton kernels operate on dimensions, lengths and page IDs without consulting a model identifier.

One engine owns one stream. Each request has a slot, a reserved list of physical page IDs and a committed length. Admission covers the worst case for the requested token limit. The compressed allocator reserves a page only for each possible complete group of 64. FlashInfer reserves the final partial page too. A request can release its IDs at an iteration boundary. Reuse is ordered after earlier operations on the owning stream. Submission from another stream is rejected.

## Representation

Let L be layers, H be KV heads, D be channels per head, N be physical pages and S be request slots. A physical ID describes the same 64-token interval across all L layers. Channel elements are contiguous.

| Storage | Dimensions | Type |
| --- | --- | --- |
| K and V, separate arrays | L × N × H × 64 × D | signed INT8 |
| Key scales | L × N × H × D | FP32 |
| Value scales | L × N × H × 64 | FP32 |
| K and V tails | L × S × H × 64 × D | BF16 |
| Logical page table | S × floor(context / 64) | INT32 |
| Counts and launch vectors | 7S + 1 | INT32 |

For each complete page the compressed data and scales cost L × H × (128D + 4(D + 64)) bytes. The BF16 equivalent costs 256LHD bytes. At D=128 this gives 52.34% of the BF16 payload. At D=64 the scale fraction is larger and the ratio is 53.125%. These percentages exclude slots, tables and unused capacity. Reserving S mutable tails adds 256SLHD bytes, which can outweigh the savings for short requests. The cache budget covers the full pool, tails and metadata. Scratch for partial reductions, prefill temporaries and FlashInfer's workspaces are separate. Weights and activation memory are separate again.

## One request through the system

1. **Prefill.** Process the first P − 1 tokens with causal BF16 attention. Store post-RoPE keys and unrotated values. Quantize complete pages and keep any remainder in the slot's tail. Publish the prefix once every layer has written it. A one-token prompt has an empty prefix.
2. **First prediction.** Feed token P through the ordinary single-token path at absolute position P − 1. Its logits predict continuation token one. Synthetic and teacher-forced tests obey the same rule. The last predicted token does not need to enter the cache.
3. **Append.** Snapshot positions and page metadata in active request order. Append one K/V row per layer to the relevant tail. In a fused schedule a single writer stores each row and consumers use the projected input directly to avoid a read-after-write race between blocks.
4. **Attend.** Query the committed pages and valid BF16 rows including the new row. A per-query schedule processes heads independently. A grouped schedule loads K/V once for the queries sharing a KV head. The latter spends more registers and arithmetic. Long histories may be partitioned into splits. Their FP32 maxima, normalizers and weighted sums are rescaled to a common maximum before final division.
5. **Seal.** Only after that layer has attended to all 64 BF16 rows may a separate kernel quantize the full tail into a reserved physical page. A stream boundary between kernels orders all readers before packing. A seal inside an arbitrary attention block would need a guarantee that all other readers have completed.
6. **Commit.** Publish new lengths and any sealed page IDs after every layer finishes. Abort discards the pending iteration. Committed metadata keeps speculative rows and unpublished pages invisible. Each active sequence advances by one even when lengths differ. Completion or cancellation returns the request's slot and pages.

See [numerical rules](numerics.md) and [schedule selection](kernel_tuning_v11.md) for the precision contract and the dispatch experiments.

## FlashInfer controls

The BF16 control stores uncompressed K/V in HND page arrays. Appends land directly in the last physical page. The same plan serves every layer. When FA2 uses the same request ordering and page mapping, it can reuse that plan across steps with refreshed device last-page lengths. A page transition, a change in the active set or a release invalidates reuse. The benchmark counts plan preparation and any updates. The optional E4M3FN path uses separate fixed model-wide key and value scales and the same projection weights. Its accuracy has to be measured separately.
