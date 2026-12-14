# Isolated kernel results

Recorded 466 of 466 planned cases. 466 passed numerical checks.
The run contains 5358 operation measurements on NVIDIA GeForce RTX 5070 Laptop GPU.

Each timed round uses CUDA events around preallocated eager launches. FlashInfer planning and pre-timing verification are outside steady-state timing. The split attention measurement includes partials and merge. The combined PageTurn measurement includes append and every required seal.

Paired intervals bootstrap the median of per-round ratios with 1,000 resamples.
Rotating timings visit every allocated replica and report the number of regions visited during timing. The split-merge row reuses a single compact partial-state buffer.

Held-out page layouts reuse identical Q, K, and V projections for the same seed and shape. Before timing each combined operation, the harness poisons its append and seal destinations, then checks the appended BF16 values and, where applicable, exact INT8 codes and FP32 scales.
