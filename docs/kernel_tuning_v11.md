# Paged decode scheduling in v1.1

For a layer with `Hq` query heads, `Hkv` KV heads and head dimension `D`, the mixed cache stores sealed K and V in separate signed INT8 arrays shaped `[pages, Hkv, 64, D]`. Each page has FP32 K scales indexed by channel and V scales indexed by token. Each slot has one BF16 mutable tail per layer. The page table maps a slot and logical page to a physical page. Every active slot is unique. The model adapter supplies already rotated Q and K in contiguous BF16.

## Dataflow

The [single-query-head kernel](../src/pageturn/kernels/decode.py) assigns a thread block to each query head within a request and context split. It reconstructs K and V tiles in registers and applies a stable FP32 online softmax. It supports MHA and GQA. A larger ratio of query to KV heads means more blocks loading the same K and V page.

The [grouped kernel](../src/pageturn/kernels/grouped.py) assigns a thread block to a KV head. It processes up to 16 associated query heads at once, masking unused rows. The same loaded K/V tile serves every query in the group. For a channel scale vector `sK` and token scale vector `sV`, its score and value operations are

```text
scores    = (Q * sK) @ transpose(Kcodes) / sqrt(D)
increment = (softmax_weights * sV) @ Vcodes
```

Scale factors move to the smaller operand. Every signed INT8 code is exactly representable in BF16. To preserve accuracy on the other side of each dot product, the kernel rounds its FP32 operand to BF16, then rounds the residual and the residual of that residual. It accumulates the three products in FP32, corrections first. Tail scores use the original BF16 operands. Products can differ in rounding from the dense FP32 oracle, so both diagnostic and production outputs face independent error checks. For D=128, another schedule computes the score in 64-channel pieces. It shortens the lifetime of the residuals at the cost of extra query reads.

Both kernels compute a local maximum, exponential sum and unnormalized weighted value vector. For a split schedule, the [merge](../src/pageturn/kernels/merge.py) reads the FP32 states, rescales them to a common maximum and normalizes once. Empty partitions have zero weight. Required scratch is `4 × batch × Hq × splits × (D + 2)` bytes for two or more splits, and zero for one.

When append forwarding is enabled, only the split covering the tail updates the row. In the single-head schedule the first query head of the group owns the store. All readers load prior rows only and obtain the new K and V directly from the projection. A thread block never depends on a store by another block. Sealing stays a separate stream-ordered launch after attention and merge. Even at offset 63, the current attention uses the full BF16 tail. Following steps see its compressed page.

## Selection and fallback

[Dispatch](../src/pageturn/kernels/dispatch.py) requires native CUDA BF16 support. A measured [profile](../configs/dispatch_v11.json) matches the runtime by a digest of the device name, SM count, compute capability, PyTorch build, CUDA build and Triton version. Each row also specifies query heads, KV heads, head dimension, model context limit and active batch. The first length ceiling covering the longest visible request wins. The measured ceilings extend through each model limit, including tokens following 16,384 where applicable. Append forwarding is off below 512 tokens.

Missing profiles, unmatched hardware or unmeasured batches generate a conservative single-query-head schedule. The split count targets two blocks per SM, budgets four pages per split and is bounded at 32. This path reports a fallback. It is a portability mechanism and carries no performance validation for other environments. The v1.0 dispatch file remains available for historical controls.

## Development protocol

Use the [preregistered protocol](v11_protocol.md). Calibration uses seed 17, randomly permuted physical pages, batch sizes 1, 2, 4, 8 and 16, powers of two from 512 through each context limit, and 24,576 where supported. Batch 16 is an isolated kernel experiment. Model admission limits apply separately. No primary held-out trajectory is used for tuning.

1. Sweep powers of two through 32 splits for one query per block and through 128 for grouped attention. Limit splits to the number of pages. Start with four warps and a 64-token tile.
2. For each schedule family, take the fastest split from step 1. Test two, four and eight warps, smaller token tiles and D=128 channel blocking. The raw records include registers per thread, spills and shared storage for the attention kernel.
3. Retime the winner with separate and forwarded append alongside the original scheduling control. Use fusion only if its median is more than 2% lower than the fastest separate-append schedule in this round. Keep the control if the gain over it is 2% or less. Freeze the selected schedule before testing held-out shapes.

Every candidate validates the stored append and compares to independent dense attention over the same quantized inputs. The tolerances are 0.001 relative and 0.0001 absolute in FP32, and 0.02 relative and 0.002 absolute in BF16. Time static warm-cache CUDA Graph replays with events after 25 warmups, rotating and reversing candidate order over seven rounds of 25 repetitions. These measurements cover one layer of append, attention and any split merge. They omit sealing, host planning, metadata commit and the transformer. They select kernels only.

The [graph ablation](../scripts/graph_v11.py) compares PageTurn with three BF16 FlashInfer configurations (automatic CUDA cores, automatic tensor cores and tensor cores with a fixed 16-page split) using matching projections, layouts and preplanned single-layer workloads. It checks output and poisons destination rows before verifying both eager and graphed execution. It includes sealing on full tails. It excludes setup, metadata commit, planning, graph capture and transformer work. Eight alternating rounds of 50 launches follow 30 warmups. The timing includes synchronized wall time and device events. Paired bootstrap intervals use 10,000 draws, selecting the faster BF16 mean again for every draw. This is a separate static workload from both the complete cache-step and full-model experiments.

## Development observations

On [ENV-01](../README.md#benchmark-environment), all 780 candidate runs in the [first round](../artifacts/v1.1/tuning/split.jsonl) passed the numerical checks. The largest observed FP32 absolute error was 4.18 × 10⁻⁷ or less. The grouped schedule recorded the lowest median on 64 of 65 development shapes. SmolLM2 with two requests and 512 tokens favored the single-query-head kernel, 11.58 µs versus 11.87 µs for grouped.

These are round-one batch-1 medians in microseconds for static single-layer append, attention and any merge. The first column of timings uses the historical schedule on the current implementation, including its one-split fallback above 16,384. SmolLM2 has no historical profile and uses one split as its control.

| Geometry | Visible tokens | Control | Best single-query-head | Best grouped | Grouped splits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 8,192 | 48.01 | 44.58 | 19.87 | 32 |
| Qwen | 16,384 | 90.07 | 81.98 | 33.84 | 32 |
| Qwen | 24,576 | 612.65 | 120.85 | 47.53 | 64 |
| Qwen | 32,768 | 806.17 | 158.06 | 61.19 | 128 |
| SmolLM2 | 8,192 | 156.93 | 38.49 | 25.00 | 64 |

At 32,768 tokens much of the improvement came from restoring context parallelism. Sharing K/V across heads reduced the best single-query-head time further. The winning four-warp D=128 grouped kernel used 255 registers per thread with zero reported spills. The D=64 kernel used 168. Those counts motivated the channel-block and warp-count comparisons.

All 913 [tiling measurements](../artifacts/v1.1/tuning/tile.jsonl) and 195 [fusion measurements](../artifacts/v1.1/tuning/fusion.jsonl) passed the same checks. At batch 1 and 24,576 tokens, four warps took 48.18 µs. Two warps took 46.78 µs with a reported spill count of 60. Blocking the channels removed the reported spills and took 46.40 µs with two warps. The [frozen profile](../configs/dispatch_v11.json) uses grouped reuse in 61 of 65 buckets, channel blocking in 10 and append forwarding in 24. Raw records share the [timing and source manifest](../artifacts/v1.1/tuning/method.json).

### Static graph ablation

FlashInfer BF16 won all seven shapes in both launch modes. The table reports mean wall time in microseconds with the fastest of the three BF16 schedules for each mode and case. The [raw measurements](../artifacts/v1.1/tuning/graph.json) include all schedules, CUDA events and paired intervals. Each request seals one page in rows marked yes. All repetitions reuse fixed inputs, so these timings should not be extrapolated to consecutive model steps.

| Batch | Visible tokens | Seal | Eager PageTurn | Eager BF16 | Graph PageTurn | Graph BF16 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 8,192 | yes | 47.21 | 35.83 | 37.22 | 22.05 |
| 1 | 8,193 | no | 41.56 | 33.70 | 32.61 | 22.42 |
| 4 | 8,193 | no | 100.30 | 59.55 | 94.54 | 50.82 |
| 1 | 16,384 | yes | 70.35 | 39.04 | 59.35 | 29.77 |
| 1 | 16,385 | no | 39.60 | 32.29 | 32.32 | 17.85 |
| 1 | 24,577 | no | 52.18 | 37.48 | 46.00 | 22.15 |
| 1 | 32,768 | yes | 70.56 | 38.41 | 62.20 | 29.86 |

## Reproduction

From a configured WSL checkout, use a fresh directory. These commands generate and benchmark a local profile without replacing the release profile. Omit `--profile` from the graph command to benchmark the installed default profile.

```bash
source scripts/activate.sh
python scripts/tune_v11.py all --output artifacts/runs/local-tuning --profile artifacts/runs/local-tuning/profile.json
python scripts/graph_v11.py --profile artifacts/runs/local-tuning/profile.json --output artifacts/runs/local-graph.json
python -m pytest -q tests/cpu/test_dispatch.py tests/gpu/test_grouped.py tests/gpu/test_kernels.py
```

Each tuning phase can also run separately in order with the same output directory, using `split`, `tile`, `fusion` and `freeze`. The tuner resumes finished shapes in a matching directory. Use a new output directory after changes to the kernels.
