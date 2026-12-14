# Isolated kernel results

Recorded 16 of 16 planned cases. 16 passed numerical checks.
The run contains 352 operation measurements on NVIDIA GeForce RTX 5070 Laptop GPU.

Each timed round uses CUDA events around preallocated eager launches. FlashInfer planning and pre-timing verification are outside steady-state timing. The split attention measurement includes partials and merge. The combined PageTurn measurement includes append and every required seal.

Paired intervals bootstrap the median of per-round ratios with 1,000 resamples.
The rotating mode cycles distinct device regions of populated cache payload. The split-merge row reuses the compact partial-state buffer.
