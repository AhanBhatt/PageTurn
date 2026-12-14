# PageTurn technical report

**At a 512 MiB cache budget, PageTurn admitted 4 requests and FlashInfer BF16 admitted 2.** Each request used 8,192 prompt tokens and 256 outputs. With one request on each backend, live KV at the last input went from 230.97 to 121.72 MiB. The median decode step went from 18.91 to 19.36 ms. Across all 13 matched shapes, PageTurn had a lower median step time in 4. Use the admission result to size the cache and the matched timings to compare latency.

## Question and hardware

How much memory can an eager Qwen2.5-1.5B-Instruct runner save by compressing completed KV pages, and what happens to capacity, latency and quality? The control uses the same BF16 model, projections, positions and prompts with FlashInfer BF16 HND pages. It appends directly into its final page and plans once per step across 28 layers. The development comparison selected tensor cores.

GPU, driver, device memory and power limit as recorded by NVIDIA.

- NVIDIA GeForce RTX 5070 Laptop GPU, 610.74, 8151 MiB, [N/A]

## Design and numerical contract

PageTurn combines paged KV storage with the asymmetric scale axes studied in [KIVI](https://arxiv.org/abs/2402.02750). The implementation uses 64-token pages, symmetric signed INT8 and FP32 scales. One scale per post-RoPE key channel accommodates channels with different magnitudes. Value scales follow the range of each token. Completed pages cost 960,512 bytes across all layers versus 1,835,008 in BF16. Eight mutable BF16 tails add 14 MiB. Packing only a complete page avoids recalculating the key scales after every append.

For a C-token prompt the first C−1 tokens populate the cache during causal BF16 prefill. The last prompt token enters one-token decode and predicts the first output. Each layer appends before attending, so all 64 tail entries are still BF16 on the sealing step. It packs after attention. The runner publishes the new page once all layers finish.

Triton reads the sealed pages through a page table and expands INT8 tiles in registers. For each tile, the online softmax rescales its running normalizer and weighted value sum to the larger of the old and new maxima. Split decode creates more independent GPU work at low batch sizes. Each partition writes an FP32 maximum, normalizer and weighted sum. A second kernel merges these states with the same rescaling rule. The measured split operation includes both launches. The explicit FP32 comparison materializes the history.

The correctness tests isolate runner wiring, kernel arithmetic on the same stored cache, and changes in model behavior. The optimized FlashInfer route and native SDPA differ beyond the proposed cross-kernel logit tolerances. Matched attention arithmetic is essential when interpreting the integration checks. See the companion validation notes.

## Admission under a 512 MiB cache budget

Each request reserves 8,192 prompt tokens and 256 outputs before execution. The pool includes metadata and all eight PageTurn tails. The workspace is separate. The two admitted batches run sequentially, once after warmup. Throughput here describes each admitted batch. Compare equal workloads in the next section. Memory units are MiB.

| Backend | Requests | Pages assigned | Live | Pool | Workspace | Peak allocated | Step ms | p95 ms | Outputs/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flashinfer-bf16 | 2 | 264 | 461.95 | 511.00 | 136.00 | 3,758.53 | 19.16 | 22.41 | 73.06 |
| pageturn-int8 | 4 | 528 | 486.88 | 511.41 | 0.38 | 3,623.77 | 23.25 | 26.50 | 104.94 |

## Same-token Qwen decode

Both backends predict 256 outputs from identical token IDs. Five alternating measurements follow one warmup per backend. TTFT includes admission, sequential prefix prefill and final-token decode. Step statistics pool the 255 post-TTFT steps across rounds. Planning is host time already included in the run. Throughput includes prefill and cleanup. Fallback counts are per run out of 256. The frozen table ends at 16,384 visible tokens. Longer steps use non-split attention.

| B | Prompt | Backend | Algorithm or status | TTFT ms | Step ms | p95 ms | Ordinary ms | Seal ms | Plan ms | Outputs/s | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | flashinfer-bf16 | fa2 | 66.96 | 19.16 | 21.06 | 19.16 | — | 0.32 | 51.98 | 0 |
| 1 | 512 | pageturn-int8 | triton-nonsplit-online-softmax, triton-split-online-softmax | 66.46 | 18.84 | 20.42 | 18.82 | 19.52 | 0.00 | 52.45 | 0 |
| 1 | 2048 | flashinfer-bf16 | fa2 | 199.97 | 19.14 | 20.37 | 19.14 | — | 0.32 | 50.16 | 0 |
| 1 | 2048 | pageturn-int8 | triton-split-online-softmax | 201.37 | 19.28 | 20.40 | 19.27 | 19.32 | 0.00 | 49.86 | 0 |
| 1 | 8192 | flashinfer-bf16 | fa2 | 905.66 | 18.91 | 20.51 | 18.91 | — | 0.30 | 44.45 | 0 |
| 1 | 8192 | pageturn-int8 | triton-split-online-softmax | 902.03 | 19.36 | 20.65 | 19.36 | 18.81 | 0.00 | 44.01 | 0 |
| 2 | 512 | flashinfer-bf16 | fa2 | 113.23 | 18.13 | 19.74 | 18.13 | — | 0.28 | 108.15 | 0 |
| 2 | 512 | pageturn-int8 | triton-nonsplit-online-softmax, triton-split-online-softmax | 114.04 | 18.09 | 19.52 | 18.09 | 18.71 | 0.00 | 107.76 | 0 |
| 2 | 2048 | flashinfer-bf16 | fa2 | 382.54 | 19.07 | 20.53 | 19.07 | — | 0.32 | 96.78 | 0 |
| 2 | 2048 | pageturn-int8 | triton-split-online-softmax | 383.37 | 18.96 | 20.40 | 18.96 | 19.04 | 0.00 | 97.96 | 0 |
| 2 | 8192 | flashinfer-bf16 | fa2 | 1,766.18 | 19.68 | 23.74 | 19.68 | — | 0.35 | 74.11 | 0 |
| 2 | 8192 | pageturn-int8 | triton-split-online-softmax | 1,767.93 | 20.40 | 22.90 | 20.40 | 20.44 | 0.00 | 72.51 | 0 |
| 4 | 512 | flashinfer-bf16 | fa2 | 213.21 | 17.72 | 19.50 | 17.72 | — | 0.30 | 215.16 | 0 |
| 4 | 512 | pageturn-int8 | triton-nonsplit-online-softmax, triton-split-online-softmax | 211.69 | 17.90 | 19.97 | 17.89 | 18.21 | 0.00 | 213.74 | 0 |
| 4 | 2048 | flashinfer-bf16 | fa2 | 832.43 | 19.52 | 21.95 | 19.52 | — | 0.32 | 175.16 | 0 |
| 4 | 2048 | pageturn-int8 | triton-split-online-softmax | 834.55 | 19.61 | 20.90 | 19.62 | 19.24 | 0.00 | 173.47 | 0 |
| 4 | 8192 | flashinfer-bf16 | fa2 | 3,580.84 | 20.21 | 23.25 | 20.21 | — | 0.35 | 116.30 | 0 |
| 4 | 8192 | pageturn-int8 | triton-split-online-softmax | 3,591.34 | 21.72 | 25.28 | 21.72 | 21.72 | 0.00 | 111.43 | 0 |
| 8 | 512 | flashinfer-bf16 | fa2 | 412.80 | 18.50 | 20.00 | 18.50 | — | 0.30 | 397.67 | 0 |
| 8 | 512 | pageturn-int8 | triton-nonsplit-online-softmax, triton-split-online-softmax | 408.67 | 18.40 | 20.21 | 18.41 | 17.98 | 0.00 | 396.39 | 0 |
| 8 | 2048 | flashinfer-bf16 | fa2 | 1,531.35 | 18.81 | 21.27 | 18.81 | — | 0.30 | 321.95 | 0 |
| 8 | 2048 | pageturn-int8 | triton-split-online-softmax | 1,532.27 | 19.67 | 21.41 | 19.67 | 19.42 | 0.00 | 312.14 | 0 |
| 8 | 8192 | flashinfer-bf16 | fa2 | 7,163.12 | 23.14 | 27.09 | 23.14 | — | 0.41 | 157.37 | 0 |
| 8 | 8192 | pageturn-int8 | triton-split-online-softmax | 7,206.02 | 26.92 | 30.04 | 26.92 | 26.90 | 0.00 | 144.24 | 0 |
| 1 | 16384 | flashinfer-bf16 | fa2 | 2,115.59 | 19.02 | 21.89 | 19.02 | — | 0.31 | 36.22 | 0 |
| 1 | 16384 | pageturn-int8 | triton-nonsplit-online-softmax, triton-split-online-softmax | 2,076.97 | 29.11 | 30.93 | 29.10 | 30.34 | 0.00 | 26.85 | 255 |

### Relative changes from FlashInfer BF16 to PageTurn

Higher throughput and lower step time are favorable. Only completed pairs contribute.

| B | Prompt | Outputs/s | Step ms | Live cache | Pool | Peak allocated |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | +0.9% | -1.7% | -43.7% | -7.6% | -4.4% |
| 1 | 2048 | -0.6% | +0.7% | -46.4% | -29.5% | -4.8% |
| 1 | 8192 | -1.0% | +2.4% | -47.3% | -41.9% | -6.8% |
| 2 | 512 | -0.4% | -0.2% | -43.7% | -22.6% | -4.7% |
| 2 | 2048 | +1.2% | -0.6% | -46.4% | -37.6% | -5.7% |
| 2 | 8192 | -2.2% | +3.7% | -47.3% | -44.7% | -9.3% |
| 4 | 512 | -0.7% | +1.0% | -43.7% | -33.4% | -5.3% |
| 4 | 2048 | -1.0% | +0.5% | -46.4% | -42.4% | -7.3% |
| 4 | 8192 | -4.2% | +7.5% | -47.3% | -46.2% | -13.6% |
| 8 | 512 | -0.3% | -0.5% | -43.7% | -40.0% | -6.3% |
| 8 | 2048 | -3.0% | +4.6% | -46.4% | -45.0% | -10.1% |
| 8 | 8192 | -8.3% | +16.3% | -47.3% | -46.9% | -19.7% |
| 1 | 16384 | -25.9% | +53.0% | -47.5% | -44.7% | -8.9% |

### Memory in MiB

Each pool reserves the exact page count for the workload plus eight spare pages. Live bytes measure committed data at the last input. Pool columns include capacity for unused slots. Workspace and PyTorch allocator peaks are separate. Peak allocated includes weights and intermediate buffers. Peak reserved includes allocator retention.

| B | Prompt | Backend | Live | Pool | Payload | Scales | Tails | Metadata | Workspace | Peak allocated | Peak reserved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | flashinfer-bf16 | 20.97 | 35.00 | 35.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,164.41 | 3,374.00 |
| 1 | 512 | pageturn-int8 | 11.80 | 32.34 | 17.50 | 0.82 | 14.00 | 0.02 | 0.05 | 3,024.75 | 3,230.00 |
| 1 | 2048 | flashinfer-bf16 | 62.97 | 77.00 | 77.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,233.44 | 3,490.00 |
| 1 | 2048 | pageturn-int8 | 33.78 | 54.32 | 38.50 | 1.80 | 14.00 | 0.02 | 0.10 | 3,077.30 | 3,314.00 |
| 1 | 8192 | flashinfer-bf16 | 230.97 | 245.00 | 245.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,491.53 | 3,744.00 |
| 1 | 8192 | pageturn-int8 | 121.72 | 142.26 | 122.50 | 5.74 | 14.00 | 0.02 | 0.10 | 3,254.37 | 3,512.00 |
| 2 | 512 | flashinfer-bf16 | 41.95 | 56.00 | 56.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,184.41 | 3,394.00 |
| 2 | 512 | pageturn-int8 | 23.60 | 43.33 | 28.00 | 1.31 | 14.00 | 0.02 | 0.10 | 3,035.74 | 3,238.00 |
| 2 | 2048 | flashinfer-bf16 | 125.95 | 140.00 | 140.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,296.93 | 3,550.00 |
| 2 | 2048 | pageturn-int8 | 67.57 | 87.30 | 70.00 | 3.28 | 14.00 | 0.02 | 0.19 | 3,110.39 | 3,348.00 |
| 2 | 8192 | flashinfer-bf16 | 461.95 | 476.00 | 476.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,722.53 | 3,974.00 |
| 2 | 8192 | pageturn-int8 | 243.44 | 263.17 | 238.00 | 11.16 | 14.00 | 0.02 | 0.19 | 3,376.42 | 3,630.00 |
| 4 | 512 | flashinfer-bf16 | 83.89 | 98.00 | 98.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,228.41 | 3,438.00 |
| 4 | 512 | pageturn-int8 | 47.20 | 65.31 | 49.00 | 2.30 | 14.00 | 0.02 | 0.38 | 3,057.69 | 3,262.00 |
| 4 | 2048 | flashinfer-bf16 | 251.89 | 266.00 | 266.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,424.93 | 3,678.00 |
| 4 | 2048 | pageturn-int8 | 135.13 | 153.25 | 133.00 | 6.23 | 14.00 | 0.02 | 0.38 | 3,173.69 | 3,412.00 |
| 4 | 8192 | flashinfer-bf16 | 923.89 | 938.00 | 938.00 | 0.00 | 0.00 | 0.00 | 136.00 | 4,186.53 | 4,436.00 |
| 4 | 8192 | pageturn-int8 | 486.88 | 505.00 | 469.00 | 21.98 | 14.00 | 0.02 | 0.38 | 3,616.08 | 3,876.00 |
| 8 | 512 | flashinfer-bf16 | 167.78 | 182.00 | 182.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,312.41 | 3,522.00 |
| 8 | 512 | pageturn-int8 | 94.39 | 109.28 | 91.00 | 4.27 | 14.00 | 0.02 | 0.76 | 3,103.02 | 3,302.00 |
| 8 | 2048 | flashinfer-bf16 | 503.78 | 518.00 | 518.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,676.93 | 3,930.00 |
| 8 | 2048 | pageturn-int8 | 270.27 | 285.16 | 259.00 | 12.14 | 14.00 | 0.02 | 0.76 | 3,306.59 | 3,562.00 |
| 8 | 8192 | flashinfer-bf16 | 1,847.78 | 1,862.00 | 1,862.00 | 0.00 | 0.00 | 0.00 | 136.00 | 5,110.53 | 5,360.00 |
| 8 | 8192 | pageturn-int8 | 973.77 | 988.66 | 931.00 | 43.64 | 14.00 | 0.02 | 0.76 | 4,101.97 | 4,348.00 |
| 1 | 16384 | flashinfer-bf16 | 454.97 | 469.00 | 469.00 | 0.00 | 0.00 | 0.00 | 136.00 | 3,871.65 | 4,180.00 |
| 1 | 16384 | pageturn-int8 | 238.97 | 259.51 | 234.50 | 10.99 | 14.00 | 0.02 | 0.10 | 3,528.55 | 3,836.00 |

<details><summary>Startup and warmup in milliseconds</summary>

Model loading is shared across the matrix. Warmup includes first-use costs, which can vary with the compiler cache. The harness does not attribute every millisecond to compilation.

| B | Prompt | Backend | Shared load | Initial setup | Warmup |
| --- | --- | --- | --- | --- | --- |
| 1 | 512 | flashinfer-bf16 | 19,864.85 | 36.35 | 5,261.46 |
| 1 | 512 | pageturn-int8 | 19,864.85 | 105.80 | 5,981.43 |
| 1 | 2048 | flashinfer-bf16 | 19,864.85 | 6.06 | 5,163.82 |
| 1 | 2048 | pageturn-int8 | 19,864.85 | 5.63 | 5,178.80 |
| 1 | 8192 | flashinfer-bf16 | 19,864.85 | 10.23 | 5,770.02 |
| 1 | 8192 | pageturn-int8 | 19,864.85 | 6.26 | 6,076.51 |
| 2 | 512 | flashinfer-bf16 | 19,864.85 | 5.30 | 4,846.28 |
| 2 | 512 | pageturn-int8 | 19,864.85 | 6.62 | 4,725.43 |
| 2 | 2048 | flashinfer-bf16 | 19,864.85 | 7.73 | 5,090.20 |
| 2 | 2048 | pageturn-int8 | 19,864.85 | 5.26 | 5,274.35 |
| 2 | 8192 | flashinfer-bf16 | 19,864.85 | 14.27 | 6,840.27 |
| 2 | 8192 | pageturn-int8 | 19,864.85 | 7.25 | 7,187.11 |
| 4 | 512 | flashinfer-bf16 | 19,864.85 | 6.23 | 4,688.18 |
| 4 | 512 | pageturn-int8 | 19,864.85 | 5.80 | 4,878.07 |
| 4 | 2048 | flashinfer-bf16 | 19,864.85 | 10.85 | 6,448.11 |
| 4 | 2048 | pageturn-int8 | 19,864.85 | 6.38 | 6,522.79 |
| 4 | 8192 | flashinfer-bf16 | 19,864.85 | 25.34 | 8,742.19 |
| 4 | 8192 | pageturn-int8 | 19,864.85 | 11.82 | 9,186.30 |
| 8 | 512 | flashinfer-bf16 | 19,864.85 | 8.80 | 5,164.26 |
| 8 | 512 | pageturn-int8 | 19,864.85 | 5.74 | 5,362.42 |
| 8 | 2048 | flashinfer-bf16 | 19,864.85 | 14.84 | 6,400.46 |
| 8 | 2048 | pageturn-int8 | 19,864.85 | 8.94 | 6,754.59 |
| 8 | 8192 | flashinfer-bf16 | 19,864.85 | 44.27 | 13,151.66 |
| 8 | 8192 | pageturn-int8 | 19,864.85 | 23.18 | 14,071.86 |
| 1 | 16384 | flashinfer-bf16 | 19,864.85 | 15.68 | 7,250.44 |
| 1 | 16384 | pageturn-int8 | 19,864.85 | 7.19 | 9,764.38 |

</details>

## One-layer isolated attention

The harness recorded 466 timed cases, 5,358 measured operations and 0 failure or unsupported entries. The CSV includes every shape and seed. Each ratio is FlashInfer time divided by PageTurn time. Above 1× favors PageTurn. Suite rows give the median of per-case paired ratios, with equal weight per case. The 8,192 length occurs in both the main and boundary suites. Fallback indicates the non-split default outside the tuned batch or length table.

| Suite | Cases | Attention | Wins | Combined | Wins | Fallback |
| --- | --- | --- | --- | --- | --- | --- |
| main | 120 | 0.496× | 18 | 0.534× | 0 | 24 |
| held_out | 90 | 0.505× | 0 | 0.503× | 0 | 18 |
| boundary | 180 | 0.663× | 0 | 0.601× | 0 | 36 |
| ragged | 72 | 0.596× | 0 | 0.571× | 0 | 18 |
| working-set | 4 | 0.698× | 1 | 0.613× | 0 | 0 |

PageTurn won 19 attention-only comparisons and 0 combined comparisons. The combined timing includes the append and, at boundaries, a separate packing launch. The explicit FP32 path also writes expanded K and V to global memory before attention.

### Ablations in microseconds

Random page order, seed 101, hot working set. Each row shows absolute medians. The split column includes merge. The separate merge column measures just that stage. Combined includes append, attention and any seal. FlashInfer uses a ready plan here. The paired attention ratio and 95% interval resample 30 matched rounds of 100 launches after 50 warmups. A dash means no such operation occurred.

| B | Visible | Splits | FI BF16 | Triton BF16 | Explicit FP32 | No split | Split | Merge | Dispatch | Append | Seal | Combined FI | Combined PT | Ratio [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 1 | 21.73 | 19.14 | 73.66 | 16.85 | 29.78 | 11.65 | 16.63 | 11.74 | 11.76 | 31.51 | 40.45 | 1.23× [1.18, 1.35] |
| 1 | 2048 | 8 | 20.42 | 62.30 | 87.87 | 51.98 | 30.84 | 11.87 | 31.51 | 12.08 | 12.72 | 30.75 | 57.89 | 0.68× [0.66, 0.70] |
| 1 | 8192 | 16 | 22.85 | 247.74 | 131.41 | 208.12 | 51.57 | 11.55 | 53.65 | 10.85 | 11.51 | 31.53 | 62.50 | 0.43× [0.42, 0.45] |
| 1 | 16384 | 16 | 27.74 | 488.23 | 405.39 | 405.81 | 95.65 | 11.35 | 96.64 | 11.16 | 11.32 | 35.25 | 110.99 | 0.28× [0.27, 0.30] |
| 2 | 512 | 1 | 20.26 | 18.99 | 70.03 | 16.31 | 29.23 | 11.42 | 15.96 | 11.55 | 11.73 | 29.43 | 39.23 | 1.24× [1.18, 1.31] |
| 2 | 2048 | 8 | 21.15 | 62.12 | 75.62 | 51.97 | 31.04 | 11.44 | 31.33 | 11.15 | 11.43 | 30.53 | 53.62 | 0.68× [0.65, 0.72] |
| 2 | 8192 | 16 | 26.44 | 258.37 | 320.46 | 210.66 | 88.82 | 11.20 | 86.82 | 10.80 | 11.38 | 34.92 | 103.50 | 0.31× [0.30, 0.31] |
| 2 | 16384 | 16 | 37.29 | 567.11 | 684.00 | 445.68 | 202.12 | 12.77 | 178.95 | 12.26 | 13.03 | 45.19 | 213.92 | 0.21× [0.18, 0.21] |
| 4 | 512 | 1 | 22.97 | 23.21 | 81.10 | 20.59 | 31.76 | 11.80 | 20.91 | 11.47 | 11.58 | 29.96 | 40.98 | 1.09× [1.06, 1.13] |
| 4 | 2048 | 16 | 23.85 | 78.80 | 101.14 | 71.70 | 48.50 | 11.60 | 49.12 | 11.20 | 12.16 | 31.88 | 60.44 | 0.48× [0.46, 0.52] |
| 4 | 8192 | 8 | 34.94 | 333.00 | 550.46 | 295.45 | 183.42 | 12.33 | 174.55 | 11.23 | 12.68 | 40.75 | 192.55 | 0.20× [0.19, 0.21] |
| 4 | 16384 | 16 | 209.81 | 809.74 | 1,066.30 | 579.74 | 370.27 | 17.54 | 348.98 | 16.68 | 17.60 | 214.84 | 375.19 | 0.60× [0.58, 0.60] |
| 8 | 512 | 1 | 20.18 | 27.47 | 81.45 | 26.74 | 29.71 | 10.92 | 26.45 | 10.38 | 11.18 | 30.39 | 37.65 | 0.75× [0.73, 0.79] |
| 8 | 2048 | 16 | 29.19 | 108.87 | 245.54 | 106.03 | 92.31 | 11.03 | 91.89 | 10.74 | 11.39 | 36.23 | 106.25 | 0.32× [0.31, 0.32] |
| 8 | 8192 | 16 | 209.36 | 493.69 | 996.44 | 445.88 | 372.64 | 17.06 | 352.26 | 16.20 | 17.46 | 214.61 | 372.73 | 0.59× [0.59, 0.59] |
| 8 | 16384 | 16 | 393.88 | 952.42 | 1,991.36 | 868.66 | 726.03 | 19.65 | 699.12 | 17.79 | 19.41 | 406.08 | 720.23 | 0.56× [0.56, 0.57] |
| 16 | 512 | 1 | 24.51 | 47.69 | 95.89 | 50.39 | 51.18 | 11.13 | 50.56 | 10.82 | 11.88 | 35.02 | 60.67 | 0.49× [0.46, 0.50] |
| 16 | 2048 | 1 | 38.42 | 192.64 | 504.69 | 204.04 | 180.35 | 12.45 | 203.12 | 11.11 | 12.79 | 44.43 | 209.73 | 0.19× [0.18, 0.20] |
| 16 | 8192 | 1 | 400.50 | 862.52 | 1,967.00 | 833.28 | 729.32 | 18.08 | 804.21 | 16.67 | 18.58 | 399.67 | 816.38 | 0.50× [0.49, 0.50] |
| 16 | 16384 | 1 | 767.08 | 1,808.16 | 4,000.23 | 1,688.91 | 1,468.39 | 19.98 | 1,661.08 | 18.12 | 18.98 | 797.85 | 1,703.01 | 0.46× [0.46, 0.46] |
| 1 | 63 | 1 | 11.59 | 14.15 | 66.27 | 14.76 | 26.71 | 10.96 | 14.61 | 10.54 | — | 22.92 | 26.32 | 0.79× [0.75, 0.84] |
| 1 | 64 | 1 | 12.41 | 14.40 | 65.88 | 15.42 | 29.06 | 11.68 | 15.78 | 11.34 | 11.26 | 25.46 | 39.67 | 0.76× [0.73, 0.80] |
| 1 | 65 | 1 | 12.63 | 14.59 | 68.77 | 15.67 | 28.85 | 11.50 | 15.92 | 11.18 | — | 24.33 | 28.09 | 0.79× [0.77, 0.81] |

### Working set and L2 residency

These rows rotate populated attention buffers. Sizes are logical payload in MiB. The smaller append, merge and seal operations touch different ranges. Their raw records carry operation-specific footprints.

| B | Visible | L2 MiB | Copies | FI MiB | PT MiB | PT hot µs | PT rotating µs | FI rotating µs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | 32.00 | 1025 | 64.06 | 64.06 | 15.78 | 16.79 | 12.55 |
| 1 | 512 | 32.00 | 220 | 110.00 | 64.13 | 16.63 | 18.34 | 22.10 |
| 1 | 8192 | 32.00 | 16 | 128.00 | 67.48 | 53.65 | 53.43 | 35.16 |
| 8 | 8192 | 32.00 | 2 | 128.00 | 67.48 | 352.26 | 355.25 | 200.91 |

## WikiText conditional continuation perplexity

These are test windows from WikiText-2 raw. The model scores 256 ground-truth tokens per window with FP32 log-softmax. Exponentiating total NLL divided by the token count gives conditional continuation perplexity for the specified subset. Each relative change uses FlashInfer BF16 as the denominator. The paired 95% intervals use 10,000 window resamples with seed 2027. The 2% target applies to point estimates.

### PageTurn INT8

| Context | Windows | Scored | BF16 | PageTurn INT8 | Change | 95% (%) | Live MiB | Pool MiB | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | 8192 | 7.9213 | 7.9204 | -0.01% | [-0.11, +0.08] | 33.78 | 511.41 | met |
| 8192 | 16 | 4096 | 6.6795 | 6.6714 | -0.12% | [-0.25, -0.00] | 121.72 | 511.41 | met |
| 16384 | 8 | 2048 | 8.7960 | 8.8045 | +0.10% | [-0.04, +0.24] | 238.97 | 511.41 | met |

### FlashInfer E4M3FN

| Context | Windows | Scored | BF16 | FlashInfer E4M3FN | Change | 95% (%) | Live MiB | Pool MiB | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | 8192 | 7.9213 | 10.3283 | +30.39% | [+26.17, +34.76] | 31.49 | 511.88 | **missed** |
| 8192 | 16 | 4096 | 6.6795 | 7.7759 | +16.42% | [+13.30, +20.48] | 115.49 | 511.88 | **missed** |
| 16384 | 8 | 2048 | 8.7960 | 11.5764 | +31.61% | [+22.71, +41.40] | 227.49 | 511.88 | **missed** |

PageTurn used the non-split fallback on 2,040 decode steps across 8 of 56 inputs.

## RULER retrieval subset with Qwen chat formatting

The pinned NIAH metric checks a case-insensitive substring in the cleaned greedy response. Each task and budget uses 64 paired examples with up to 32 outputs. The interval is the 95% paired change in percentage points over 10,000 example resamples with seed 2027. A loss is a BF16 success and candidate failure. A gain is the reverse. A BF16 score below 70% makes preservation claims unreliable. The target allows up to two net additional failures per cell.

### PageTurn INT8

| Task | Budget | Actual prompt | BF16 | PageTurn INT8 | Both right | Both wrong | Lost | Gained | Δ pp | 95% (pp) | Floor | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| niah_single_1 | 2048 | 1843–1851 | 100.00% | 100.00% | 64 | 0 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_single_1 | 8192 | 7411–8013 | 100.00% | 100.00% | 64 | 0 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_single_1 | 16384 | 16195–16203 | 100.00% | 100.00% | 64 | 0 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_multikey_2 | 2048 | 1742–1870 | 100.00% | 100.00% | 64 | 0 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_multikey_2 | 8192 | 7924–8010 | 95.31% | 95.31% | 61 | 3 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_multikey_2 | 16384 | 15615–16206 | 92.19% | 92.19% | 59 | 5 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |

### FlashInfer E4M3FN

| Task | Budget | Actual prompt | BF16 | FlashInfer E4M3FN | Both right | Both wrong | Lost | Gained | Δ pp | 95% (pp) | Floor | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| niah_single_1 | 2048 | 1843–1851 | 100.00% | 100.00% | 64 | 0 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_single_1 | 8192 | 7411–8013 | 100.00% | 100.00% | 64 | 0 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_single_1 | 16384 | 16195–16203 | 100.00% | 100.00% | 64 | 0 | 0 | 0 | +0.00 | [+0.00, +0.00] | met | met |
| niah_multikey_2 | 2048 | 1742–1870 | 100.00% | 98.44% | 63 | 0 | 1 | 0 | -1.56 | [-4.69, +0.00] | met | met |
| niah_multikey_2 | 8192 | 7924–8010 | 95.31% | 96.88% | 61 | 2 | 0 | 1 | +1.56 | [+0.00, +4.69] | met | met |
| niah_multikey_2 | 16384 | 15615–16206 | 92.19% | 82.81% | 52 | 4 | 7 | 1 | -9.38 | [-17.19, -1.56] | met | **missed** |

PageTurn used the non-split fallback on 0 decode steps across 0 of 384 inputs.

## What the development runs ruled out

At batch 1, splitting every short query added a second launch and a round trip through FP32 scratch. On the 512-token development case the best split took 26.86 µs versus 19.14 µs for one partition. At 8,192 tokens, keeping a single partition took 202.88 µs versus 53.19 µs for 16 partitions including merge. Batch 8 still benefited from splitting at 8K, though by a smaller margin. The frozen dispatch therefore depends on both batch and visible length. These choices come from the original seed-17 [experiment log](experiments.md). The tables above use the separate release seeds.

## GPU profiling

Nsight Systems captures warmed, isolated cache steps in a single stream. Device times are medians per kernel launch. Merge appears separately when the backend launches one. Timeline busy is the union of traced kernel intervals divided by the span from the first kernel start to the last kernel end, across both backends. Achieved SM occupancy measures resident warps and requires separate evidence.

| B | Visible | Step pairs | Launches | Timeline busy | FI attention µs | FI merge µs | PT attention µs | PT merge µs | PT seal µs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 511 | 10 | 50 | 9.7% | 3.87 | 1.23 | 11.56 | — | — |
| 1 | 8,191 | 10 | 60 | 30.6% | 8.08 | 1.51 | 39.69 | 0.88 | — |
| 8 | 8,191 | 10 | 60 | 87.6% | 187.26 | 1.80 | 269.37 | 1.41 | — |
| 1 | 64 | 10 | 50 | 6.8% | 3.20 | — | 1.97 | — | 3.29 |

### Host submission

NVTX ranges enclose host submission. API wall time combines the traced CUDA launch calls in one step. The gap column is the interval from one launch call's return to the next call's start in that step. These measurements include profiling overhead and other host work.

| B | Visible | Backend | NVTX wall µs | Launch API wall µs | Between launches µs |
| --- | --- | --- | --- | --- | --- |
| 1 | 511 | flashinfer-bf16 | 38.84 | 12.92 | 8.82 |
| 1 | 511 | pageturn-int8 | 36.64 | 8.62 | 14.64 |
| 1 | 8,191 | flashinfer-bf16 | 37.42 | 11.98 | 9.02 |
| 1 | 8,191 | pageturn-int8 | 47.18 | 12.64 | 16.31 |
| 8 | 8,191 | flashinfer-bf16 | 45.38 | 17.45 | 11.66 |
| 8 | 8,191 | pageturn-int8 | 57.25 | 15.60 | 19.92 |
| 1 | 64 | flashinfer-bf16 | 28.82 | 8.83 | 11.85 |
| 1 | 64 | pageturn-int8 | 45.29 | 13.19 | 12.54 |

### Triton launch resources

CUDA driver occupancy queries give the per-SM ceiling under the recorded block shape and compiled resources. A grid with fewer blocks than SMs also has a grid-level limit. Local bytes are compiled per-thread allocation. The JSON includes static local load/store instruction counts and cubin hashes.

| Kernel | Grid blocks observed | Threads/block | Registers/thread | Dynamic shared B/block | Local B/thread | Resident blocks/SM ceiling | Occupancy ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Append | 2, 16 | 128 | 17 | 0 | 0 | 12 | 100.0% |
| Attention | 12, 192, 1,536 | 128 | 128 | 2048 | 0 | 4 | 33.3% |
| Merge | 12, 96 | 128 | 40 | 1024 | 0 | 12 | 100.0% |
| Seal pack | 4 | 128 | 112 | 2048 | 0 | 4 | 33.3% |

The short batch-1 attention grid launches 12 blocks across 36 SMs, so it can place work on at most 12 SMs concurrently. The long batch-1 split grid launches 192 blocks, allowing work on every SM. The separate merge kernel combines the partial results.

### Measured hardware counters

Each row covers one kernel launch in a separately replayed, warmed step. FI is FlashInfer BF16 and PT is PageTurn INT8. Occupancy counts resident warps during active cycles. SM and memory throughput are percentages of peak sustained throughput over elapsed cycles. DRAM columns count physical traffic in KiB. Registers are per thread and spills are executed register spill instructions. Replay and cache flushing can affect these short kernels. Use the independent timed runs above for latency.

| B | Visible | Path | Kernel | Occupancy % | SM % | Memory % | Read KiB | Write KiB | Registers | Spills |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 511 | FI | Append | 6.71 | 0.17 | 3.11 | 11.8 | 0.0 | 17 | 0 |
| 1 | 511 | FI | Attention | 8.38 | 2.99 | 13.96 | 553.8 | 0.0 | 128 | 0 |
| 1 | 511 | FI | Merge | 8.40 | 3.21 | 2.14 | 31.5 | 0.0 | 40 | 0 |
| 1 | 511 | PT | Append | 8.93 | 0.17 | 3.13 | 3.8 | 0.0 | 17 | 0 |
| 1 | 511 | PT | Attention | 8.41 | 6.66 | 10.29 | 330.5 | 1.8 | 128 | 0 |
| 1 | 8,191 | FI | Append | 11.13 | 0.17 | 3.02 | 4.0 | 2.8 | 17 | 0 |
| 1 | 8,191 | FI | Attention | 16.80 | 16.29 | 61.28 | 8,224.8 | 1.5 | 128 | 0 |
| 1 | 8,191 | FI | Merge | 7.79 | 3.81 | 6.69 | 117.2 | 0.0 | 40 | 0 |
| 1 | 8,191 | PT | Append | 7.06 | 0.17 | 3.04 | 22.5 | 0.2 | 17 | 0 |
| 1 | 8,191 | PT | Attention | 26.14 | 37.23 | 56.40 | 4,351.2 | 113.5 | 128 | 0 |
| 1 | 8,191 | PT | Merge | 8.22 | 2.40 | 7.60 | 103.8 | 0.2 | 40 | 0 |
| 8 | 8,191 | FI | Append | 8.24 | 1.36 | 3.06 | 11.0 | 0.2 | 17 | 0 |
| 8 | 8,191 | FI | Attention | 14.07 | 24.88 | 86.75 | 65,616.0 | 7,237.0 | 128 | 0 |
| 8 | 8,191 | FI | Merge | 20.57 | 20.65 | 11.49 | 135.5 | 15.2 | 40 | 0 |
| 8 | 8,191 | PT | Append | 8.39 | 1.34 | 3.07 | 10.8 | 0.5 | 17 | 0 |
| 8 | 8,191 | PT | Attention | 32.30 | 46.48 | 70.49 | 34,628.8 | 12,097.8 | 128 | 0 |
| 8 | 8,191 | PT | Merge | 20.42 | 15.31 | 41.29 | 786.5 | 1.8 | 40 | 0 |
| 1 | 64 | FI | Append | 7.31 | 0.18 | 2.97 | 8.0 | 0.0 | 17 | 0 |
| 1 | 64 | FI | Attention | 8.39 | 0.62 | 2.94 | 97.2 | 0.0 | 128 | 0 |
| 1 | 64 | PT | Append | 8.14 | 0.18 | 10.07 | 86.5 | 0.5 | 17 | 0 |
| 1 | 64 | PT | Attention | 8.21 | 4.81 | 7.42 | 96.8 | 0.2 | 128 | 0 |
| 1 | 64 | PT | Seal | 8.31 | 1.76 | 4.12 | 133.2 | 0.0 | 112 | 0 |

| Case | Nsight Systems | Nsight Compute |
| --- | --- | --- |
| batch1-short | [Captured](../artifacts/evidence/profiles/batch1-short-nsys.stats.csv) | [Captured](../artifacts/evidence/profiles/batch1-short-ncu.stats.csv) |
| batch1-long | [Captured](../artifacts/evidence/profiles/batch1-long-nsys.stats.csv) | [Captured](../artifacts/evidence/profiles/batch1-long-ncu.stats.csv) |
| batch8-long | [Captured](../artifacts/evidence/profiles/batch8-long-nsys.stats.csv) | [Captured](../artifacts/evidence/profiles/batch8-long-ncu.stats.csv) |
| sealing-boundary | [Captured](../artifacts/evidence/profiles/sealing-boundary-nsys.stats.csv) | [Captured](../artifacts/evidence/profiles/sealing-boundary-ncu.stats.csv) |

Nsight Compute captured hardware counter reports for 4 of 4 cases. The capture links provide measured occupancy and memory metrics for those cases.

[Capture manifest](../artifacts/evidence/profiles/profile.json) · [Timeline details](../artifacts/evidence/profiles/timeline.json) · [Kernel resources](../artifacts/evidence/profiles/kernel-resources.json) · [Raw counter values and metric definitions](../artifacts/evidence/profiles/counters.json)

## Device-wide telemetry

Periodic NVIDIA samples include the desktop and other processes. Maxima are the largest samples observed during the command. Brief peaks between samples can be missed. The median clock includes setup and idle periods.

| Run | Samples | Max used MiB | Max W | Max °C | Median SM MHz |
| --- | --- | --- | --- | --- | --- |
| bench-decode | 1064 | 6,881.0 | 85.0 | 81.0 | 2,752.0 |
| bench-kernels | 3122 | 3,340.0 | 105.8 | 82.0 | 2,400.0 |

## Reproduction and scope

This is a single-device, single-stream eager implementation for fixed requests and one Qwen geometry. The 32K functional check exercises the position limit. The quality sets cover shorter contexts. The measurements cannot establish quality on arbitrary text or performance on another GPU.

Use the [release script](../scripts/reproduce_release.sh) from the repository root. The report selects the latest completed standard run per category under the requested results tree, excluding quick runs, validation splits and other budgets. The manifest column links to the recorded environment and configuration. Timestamps are UTC.

| Manifest | Started | Revision | Dirty | Summary | Raw | Failures |
| --- | --- | --- | --- | --- | --- | --- |
| [bench-capacity](../artifacts/evidence/bench-capacity/run.json) | 2026-12-14T02:22:53 | 95c51f7fa5 | True | [CSV](../artifacts/evidence/bench-capacity/summary.csv) | [JSONL](../artifacts/evidence/bench-capacity/raw.jsonl) | [Log](../artifacts/evidence/bench-capacity/failures.jsonl) |
| [bench-decode](../artifacts/evidence/bench-decode/run.json) | 2026-12-14T03:16:34 | 47fed1dade | True | [CSV](../artifacts/evidence/bench-decode/summary.csv) | [JSONL](../artifacts/evidence/bench-decode/raw.jsonl) | [Log](../artifacts/evidence/bench-decode/failures.jsonl) |
| [bench-kernels](../artifacts/evidence/bench-kernels/run.json) | 2026-12-14T03:35:52 | ca84772cfd | False | [CSV](../artifacts/evidence/bench-kernels/summary.csv) | [JSONL](../artifacts/evidence/bench-kernels/raw.jsonl) | [Log](../artifacts/evidence/bench-kernels/failures.jsonl) |
| [eval-conditional-ppl](../artifacts/evidence/eval-conditional-ppl/run.json) | 2026-12-14T02:25:40 | 04d0d63532 | True | [CSV](../artifacts/evidence/eval-conditional-ppl/summary.csv) | [JSONL](../artifacts/evidence/eval-conditional-ppl/raw.jsonl) | [Log](../artifacts/evidence/eval-conditional-ppl/failures.jsonl) |
| [eval-retrieval](../artifacts/evidence/eval-retrieval/run.json) | 2026-12-14T02:43:57 | fb22806b3e | False | [CSV](../artifacts/evidence/eval-retrieval/summary.csv) | [JSONL](../artifacts/evidence/eval-retrieval/raw.jsonl) | [Log](../artifacts/evidence/eval-retrieval/failures.jsonl) |

[Architecture](architecture.md) · [Numerics](numerics.md) · [Model validation](model_validation.md) · [Timing method](benchmark_method.md) · [Profiling and experiments](experiments.md) · [Limitations](limitations.md)
