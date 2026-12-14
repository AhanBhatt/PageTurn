# Cache and attention numerics

PageTurn stores post-RoPE keys and unrotated values. A page contains 64
tokens per KV head. Each group of query heads reads the same KV head.
The ratio is six for Qwen and three for SmolLM2. Position IDs come from committed request
lengths before append.

## Packing

A key group's maximum absolute value spans the token axis for one KV head
and channel. A value group's maximum spans the channels for one KV head
and token. The packer converts BF16 inputs to FP32, divides the maxima by
127 with Triton's IEEE round-to-nearest division, and clamps each scale
to a minimum of 1e-8. It divides input values by those FP32 scales with
the same division instruction, uses CUDA ties-to-even rounding, then
clips the integer codes to [-127, 127]. An all-zero group produces scale
1e-8 and zero codes. The diagnostic quantizer rejects NaN and infinity.

The GPU pack paths share the arithmetic for dense prompt prefixes and
full live tails. The CPU test checks exact codes and FP32 scales for
random BF16 pages, signed ties, zero groups, and tiny values.

## Decode and splitting

In the per-query schedule a program reads one request and one query head. In the mixed
path it expands each INT8 tile in registers by multiplying the codes and
stored scales in FP32. It reads the live BF16 tail directly and converts
each loaded value to FP32. Query-key products, token reductions, the
softmax maximum and normalizer, and the weighted-value numerator all
use FP32. The program casts the final normalized output to BF16.

The grouped schedule reuses a tile across query heads. For the key product
the scale multiplies the query per channel. For the value product it
multiplies the probability per token. In both products the kernel splits
the scaled FP32 operand into three BF16 pieces, computes dot products with
the exactly representable signed codes and accumulates into FP32. For
the tail, Q and K enter the BF16 dot product directly. The probability
operand still uses three pieces for the product with BF16 values.
The reduction order changes, while stored quantization and acceptance
tolerances stay fixed. The independent reference still expands
the codes in FP32.

The online softmax combines a tile with the running state by rescaling
both to their larger maximum. The slot has a nonempty history by the
time attention runs. Invalid tail entries contribute zero probability.
The newly appended token can make the live tail 64 entries for that
layer's attention. Dispatched pack work follows attention, and the page
table becomes visible after all layers finish.

Split decode partitions the logical page range, with the pending tail
as the last tile. The effective partition count is the smaller of the
requested splits and the number of tiles. The kernel stores a FP32
maximum, normalizer, and numerator for each split. Padded splits have
zero weight. A separate kernel rescales valid split states to the
largest maximum and merges them before the sole output conversion.
Split scratch is reported separately from cache-pool bytes.

The diagnostic FP32 oracle gathers and dequantizes the stored history
before computing dense FP32 attention. Its result isolates kernel
arithmetic from the quality effects of encoding BF16 pages as INT8.

## Archived v1.0 GPU verification

On [ENV-01](../README.md#benchmark-environment), the original release passed
37 kernel tests, including all documented boundary and long-context
lengths through 32,768, held-out seeds 101, 2027, and 9001, ragged
batches, requested split counts 2/4/8/16, and 100 allocation/release
cycles alternating commit and cancellation. The largest measured
absolute FP32 error was 1.8358231e-5 in a scaled-outlier case, and the
largest FP32 relative L2 was 6.0515623e-7. Against the BF16-rounded
oracle, the largest absolute error was 0.001953125 and the largest
relative L2 was 4.4831257e-5. These maxima are over different cases.

The kernel benchmark preallocates decode outputs and split scratch.
FlashInfer planning and first use occur outside steady-state timing.
The explicit-dequantization ablation writes a full FP32 K/V history
into buffers also allocated before timing. The rotating experiment
measures active cache bytes touched by each variant separately from
reserved backing arenas and workspace.

### Release benchmark checks

In addition to the dedicated kernel tests, all 466 release fixtures
checked attention before timing. The largest absolute error for dispatched
PageTurn attention against the BF16-rounded FP32 cache oracle was
0.001953125. The largest relative L2 error across those fixtures was
0.00021344. These are maxima over the larger timing matrix. For the
FlashInfer BF16 control against its own BF16-input oracle the corresponding
figures were 0.0078125 and 0.00367409. Each operation passed the
elementwise absolute-plus-relative threshold. The
[operation summaries](../artifacts/evidence/bench-kernels/summary.csv)
include the per-case comparisons and the actual algorithm chosen.

The combined checks overwrite the target append slot and any page to be
sealed with sentinel values before the untimed calls. They require the
new BF16 entries to match exactly and compare packed destinations against
the independent CPU quantizer, including FP32 scales. The planned release
cases cover contiguous and shuffled physical layouts, all three held-out
seeds and separate ragged and rotating workloads.
