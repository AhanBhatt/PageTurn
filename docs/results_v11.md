# PageTurn v1.1 measurement tables

ENV-01 · Candidate [`ee55800`](https://github.com/AhanBhatt/PageTurn/commit/ee55800bdf2398fc00be06d82d60f9f1df28a0ca) · [Interpretation](technical_report.md) · [Ledger](../artifacts/v1.1/results/reproduction-steps.tsv)

Qwen denotes Qwen2.5-1.5B-Instruct. SmolLM2 denotes SmolLM2-360M-Instruct. Weights are BF16 throughout. The cache format varies by column.

## Paired cache and model workloads

All times are mean synchronized wall milliseconds per step, including the final prompt replay. Each case has eight matched 64-step rounds and one excluded warmup. Pairs share weights and validation tokens in the model run. Synthetic cache runs use matching inputs for every layer. Every trajectory ends with a seal. See [the protocol](v11_protocol.md) for the time boundaries.

PT uses INT8 pages and a BF16 tail. Core and TC are FlashInfer BF16 with CUDA and tensor cores. TC16 fixes the tensor-core split at 16 pages. FP8 is the E4M3FN KV control. The BF16 minimum is reselected inside each paired bootstrap draw. Negative change favors PT. The two-mode column keeps the preregistered comparison, excluding only TC16. The suite rows use equal-weight geometric mean ratios. Missing observations appear as dashes.

| Suite | Scope | Pairs | PT wins | Change | 95% interval | Two modes | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen development | cache | 5 | 3 | -1.20% | -2.88% to +0.78% | -1.20% | -3.18% to +0.61% |
| Qwen development | model | 5 | 4 | -1.27% | -1.55% to -0.80% | -1.35% | -1.72% to -0.89% |
| Qwen held-out | cache | 8 | 6 | -8.51% | -9.91% to -6.75% | -9.73% | -11.28% to -8.11% |
| Qwen held-out | model | 8 | 7 | -0.96% | -1.46% to -0.13% | -1.08% | -1.64% to -0.26% |
| SmolLM2 | cache | 3 | 2 | +1.83% | +0.01% to +4.10% | +1.83% | -0.04% to +4.09% |
| SmolLM2 | model | 3 | 0 | +0.86% | +0.33% to +1.77% | +0.86% | +0.28% to +1.77% |

### Complete cache step

| Suite | B | Visible | PT | TC | Core | TC16 | FP8 | BF16 winner | PT change | 95% interval | Two modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen development | 1 | 2,049 | 1.087 | 1.049 | 1.028 | 1.073 | 1.269 | Core | +5.70% | +2.41% to +8.88% | +5.70% |
| Qwen development | 1 | 8,193 | 1.371 | 1.300 | 1.220 | 1.245 | 1.255 | Core | +12.38% | +8.76% to +16.55% | +12.38% |
| Qwen development | 4 | 8,193 | 3.506 | 3.899 | 3.997 | 3.921 | 2.483 | TC | -10.07% | -10.86% to -9.22% | -10.07% |
| Qwen development | 1 | 16,385 | 1.845 | 2.058 | 2.119 | 2.060 | 1.448 | TC | -10.34% | -16.67% to -2.74% | -10.34% |
| Qwen development | 1 | 24,577 | 2.974 | 3.026 | 3.110 | 3.028 | 2.126 | TC | -1.72% | -2.08% to -0.78% | -1.72% |
| Qwen held-out | 1 | 6,145 | 1.114 | 1.097 | 1.079 | 1.108 | 1.262 | Core | +3.23% | +0.57% to +7.00% | +3.23% |
| Qwen held-out | 4 | 6,145 | 2.208 | 2.800 | 2.798 | 2.774 | 1.812 | TC16 | -20.40% | -23.80% to -14.13% | -21.09% |
| Qwen held-out | 1 | 12,289 | 1.764 | 1.847 | 1.973 | 1.786 | 1.472 | TC16 | -1.26% | -1.84% to -0.45% | -4.51% |
| Qwen held-out | 2 | 12,289 | 3.000 | 3.041 | 3.086 | 3.009 | 2.154 | TC16 | -0.29% | -1.13% to +0.76% | -1.36% |
| Qwen held-out | 1 | 17,409 | 2.060 | 2.181 | 2.351 | 2.141 | 1.504 | TC16 | -3.80% | -13.21% to +6.10% | -5.58% |
| Qwen held-out | 1 | 22,529 | 2.865 | 2.844 | 2.937 | 2.820 | 1.960 | TC16 | +1.59% | +0.16% to +3.15% | +0.73% |
| Qwen held-out | 1 | 28,673 | 2.259 | 2.784 | 2.978 | 2.900 | 1.812 | TC | -18.86% | -21.73% to -14.26% | -18.86% |
| Qwen held-out | 1 | 32,705 | 2.343 | 3.145 | 3.375 | 3.062 | 2.026 | TC16 | -23.48% | -26.71% to -20.01% | -25.50% |
| SmolLM2 | 1 | 2,049 | 1.561 | 1.224 | 1.169 | 1.199 | 1.454 | Core | +33.48% | +30.59% to +36.56% | +33.48% |
| SmolLM2 | 2 | 6,145 | 1.806 | 2.119 | 2.110 | 2.182 | 1.519 | Core | -14.43% | -18.41% to -8.90% | -14.43% |
| SmolLM2 | 1 | 8,129 | 1.637 | 1.809 | 1.770 | 1.838 | 1.554 | Core | -7.55% | -8.08% to -7.00% | -7.55% |

### Full-model decode

| Suite | B | Visible | PT | TC | Core | TC16 | FP8 | BF16 winner | PT change | 95% interval | Two modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen development | 1 | 2,049 | 16.978 | 16.866 | 16.976 | 16.842 | 17.024 | TC16 | +0.80% | -0.06% to +2.61% | +0.66% |
| Qwen development | 1 | 8,193 | 17.199 | 17.254 | 17.381 | 17.210 | 17.178 | TC16 | -0.06% | -0.44% to +0.36% | -0.32% |
| Qwen development | 4 | 8,193 | 18.628 | 19.176 | 19.276 | 19.229 | 17.982 | TC | -2.86% | -3.63% to -1.97% | -2.86% |
| Qwen development | 1 | 16,385 | 17.561 | 17.939 | 18.187 | 17.982 | 17.400 | TC | -2.11% | -2.46% to -1.61% | -2.11% |
| Qwen development | 1 | 24,577 | 18.242 | 18.634 | 18.828 | 18.632 | 17.831 | TC16 | -2.09% | -2.67% to -1.12% | -2.10% |
| Qwen held-out | 1 | 6,145 | 18.344 | 17.265 | 17.345 | 17.769 | 17.390 | TC | +6.25% | +1.87% to +12.62% | +6.25% |
| Qwen held-out | 4 | 6,145 | 18.239 | 18.576 | 18.577 | 18.685 | 17.695 | TC | -1.81% | -2.25% to -1.01% | -1.81% |
| Qwen held-out | 1 | 12,289 | 17.367 | 17.578 | 17.690 | 17.595 | 17.169 | TC | -1.20% | -1.68% to -0.61% | -1.20% |
| Qwen held-out | 2 | 12,289 | 18.240 | 18.619 | 18.588 | 18.596 | 17.772 | Core | -1.87% | -2.36% to -1.11% | -1.87% |
| Qwen held-out | 1 | 17,409 | 17.839 | 18.115 | 18.298 | 18.017 | 17.435 | TC16 | -0.99% | -1.38% to -0.52% | -1.52% |
| Qwen held-out | 1 | 22,529 | 18.106 | 18.466 | 18.553 | 18.501 | 17.636 | TC | -1.95% | -2.50% to -1.20% | -1.95% |
| Qwen held-out | 1 | 28,673 | 18.478 | 18.977 | 19.048 | 19.141 | 17.814 | TC | -2.63% | -3.06% to -2.08% | -2.63% |
| Qwen held-out | 1 | 32,705 | 18.556 | 19.254 | 19.355 | 19.158 | 17.984 | TC16 | -3.14% | -4.04% to -1.80% | -3.62% |
| SmolLM2 | 1 | 2,049 | 12.945 | 13.001 | 12.773 | 12.952 | 13.023 | Core | +1.34% | +0.14% to +2.67% | +1.34% |
| SmolLM2 | 2 | 6,145 | 12.754 | 12.664 | 12.658 | 12.721 | 13.315 | Core | +0.76% | -0.15% to +2.53% | +0.76% |
| SmolLM2 | 1 | 8,129 | 12.756 | 12.702 | 12.697 | 12.742 | 13.078 | Core | +0.47% | -0.39% to +1.72% | +0.47% |

### Model memory at the final position

Each pair gives PT then the fastest BF16 mode for that case, in MiB. Live storage counts valid KV, scales and live metadata. Reserved includes capacity that was never populated. The peak is the maximum PyTorch allocation during decode, after preparing the prefix.

| Suite | B | Last position¹ | Live KV | Reserved | Workspace | Peak | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen development | 1 | 2112 | 30.2 / 57.8 | 44.2 / 57.8 | 0.4 / 136.0 | 3,000.1 / 3,149.2 | 0 |
| Qwen development | 1 | 8256 | 118.2 / 225.8 | 132.2 / 225.8 | 0.2 / 136.0 | 3,088.1 / 3,317.2 | 0 |
| Qwen development | 4 | 8256 | 472.7 / 903.0 | 486.7 / 903.0 | 0.4 / 136.0 | 3,446.0 / 3,998.4 | 0 |
| Qwen development | 1 | 16448 | 235.4 / 449.8 | 249.4 / 449.8 | 0.4 / 136.0 | 3,205.3 / 3,541.2 | 0 |
| Qwen development | 1 | 24640 | 352.7 / 673.8 | 366.7 / 673.8 | 0.8 / 136.0 | 3,323.7 / 3,765.2 | 0 |
| Qwen held-out | 1 | 6208 | 88.9 / 169.8 | 102.9 / 169.8 | 0.2 / 136.0 | 3,060.5 / 3,262.7 | 0 |
| Qwen held-out | 4 | 6208 | 355.4 / 679.0 | 369.4 / 679.0 | 1.5 / 136.0 | 3,332.7 / 3,775.9 | 0 |
| Qwen held-out | 1 | 12352 | 176.8 / 337.8 | 190.8 / 337.8 | 0.2 / 136.0 | 3,148.2 / 3,430.7 | 0 |
| Qwen held-out | 2 | 12352 | 353.6 / 675.5 | 367.6 / 675.5 | 1.5 / 136.0 | 3,328.1 / 3,769.6 | 0 |
| Qwen held-out | 1 | 17472 | 250.1 / 477.8 | 264.1 / 477.8 | 0.4 / 136.0 | 3,222.6 / 3,570.7 | 0 |
| Qwen held-out | 1 | 22592 | 323.4 / 617.8 | 337.4 / 617.8 | 0.4 / 136.0 | 3,294.7 / 3,710.7 | 0 |
| Qwen held-out | 1 | 28736 | 411.3 / 785.8 | 425.3 / 785.8 | 0.8 / 136.0 | 3,383.1 / 3,878.7 | 0 |
| Qwen held-out | 1 | 32768 | 469.0 / 896.0 | 483.0 / 896.0 | 0.8 / 136.0 | 3,440.8 / 3,989.0 | 0 |
| SmolLM2 | 1 | 2112 | 43.8 / 82.5 | 63.8 / 82.5 | 0.1 / 136.0 | 772.0 / 927.9 | 0 |
| SmolLM2 | 2 | 6208 | 257.7 / 485.0 | 277.7 / 485.0 | 0.2 / 136.0 | 987.5 / 1,329.1 | 0 |
| SmolLM2 | 1 | 8192 | 170.0 / 320.0 | 190.0 / 320.0 | 0.2 / 136.0 | 899.1 / 1,163.9 | 0 |

¹ One-based position, after 64 submissions. Fallback counts come from warmup. [Raw trajectories](../artifacts/v1.1/results/comparison/rounds.jsonl) include individual model timings, planning samples, validation hashes and unsupported rows.

## Fixed Qwen generation workloads

These are a separate five-run comparison with 256 teacher-forced outputs. BF16 uses FlashInfer tensor cores. First-token time includes prefill. Decode median and p95 cover subsequent steps. Outputs/s includes prefill and cleanup. Live KV, workspace and PyTorch peak allocation are in MiB. [Raw runs](../artifacts/v1.1/results/bench-decode/raw.jsonl).

| KV | B | Prompt | Status | First ms | Median ms | p95 ms | Outputs/s | Live KV | Space¹ | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 512 | ok | 62.90 | 17.14 | 19.40 | 56.53 | 21.0 | 136.0 | 3,164.4 |
| PT | 1 | 512 | ok | 63.88 | 16.96 | 17.96 | 58.11 | 11.8 | 0.1 | 3,024.7 |
| BF16 | 1 | 2048 | ok | 202.69 | 16.85 | 17.71 | 56.77 | 63.0 | 136.0 | 3,233.4 |
| PT | 1 | 2048 | ok | 203.11 | 16.80 | 17.71 | 56.85 | 33.8 | 0.4 | 3,077.3 |
| BF16 | 1 | 8192 | ok | 914.38 | 17.17 | 18.07 | 48.24 | 231.0 | 136.0 | 3,491.5 |
| PT | 1 | 8192 | ok | 908.38 | 17.17 | 18.24 | 48.27 | 121.7 | 0.2 | 3,254.4 |
| BF16 | 2 | 512 | ok | 113.69 | 16.70 | 17.62 | 116.84 | 41.9 | 136.0 | 3,184.4 |
| PT | 2 | 512 | ok | 113.39 | 16.48 | 17.65 | 118.33 | 23.6 | 0.2 | 3,035.7 |
| BF16 | 2 | 2048 | ok | 385.99 | 16.94 | 18.17 | 108.66 | 125.9 | 136.0 | 3,296.9 |
| PT | 2 | 2048 | ok | 387.88 | 16.86 | 18.34 | 109.15 | 67.6 | 0.4 | 3,110.4 |
| BF16 | 2 | 8192 | ok | 1,785.74 | 17.75 | 18.77 | 81.05 | 461.9 | 136.0 | 3,722.5 |
| PT | 2 | 8192 | ok | 1,786.58 | 17.53 | 18.46 | 81.69 | 243.4 | 1.5 | 3,376.4 |
| BF16 | 4 | 512 | ok | 211.38 | 16.75 | 17.65 | 228.58 | 83.9 | 136.0 | 3,228.4 |
| PT | 4 | 512 | ok | 211.71 | 16.77 | 17.64 | 227.21 | 47.2 | 0.2 | 3,057.7 |
| BF16 | 4 | 2048 | ok | 771.23 | 17.12 | 18.13 | 198.82 | 251.9 | 136.0 | 3,424.9 |
| PT | 4 | 2048 | ok | 770.65 | 17.09 | 18.09 | 198.71 | 135.1 | 0.2 | 3,173.7 |
| BF16 | 4 | 8192 | ok | 3,517.04 | 19.04 | 20.04 | 121.96 | 923.9 | 136.0 | 4,186.5 |
| PT | 4 | 8192 | ok | 3,521.47 | 18.41 | 19.31 | 124.54 | 486.9 | 1.5 | 3,616.1 |
| BF16 | 8 | 512 | ok | 407.62 | 17.79 | 18.75 | 412.65 | 167.8 | 136.0 | 3,312.4 |
| PT | 8 | 512 | ok | 413.35 | 17.46 | 18.52 | 418.88 | 94.4 | 0.4 | 3,103.0 |
| BF16 | 8 | 2048 | ok | 1,519.79 | 18.12 | 19.36 | 332.41 | 503.8 | 136.0 | 3,676.9 |
| PT | 8 | 2048 | ok | 1,521.61 | 18.01 | 19.02 | 333.91 | 270.3 | 1.5 | 3,306.6 |
| BF16 | 8 | 8192 | ok | 6,892.68 | 22.06 | 23.11 | 163.31 | 1,847.8 | 136.0 | 5,110.5 |
| PT | 8 | 8192 | ok | 6,898.97 | 20.99 | 22.23 | 167.10 | 973.8 | 0.8 | 4,102.0 |
| BF16 | 1 | 16384 | ok | 2,075.85 | 17.97 | 19.23 | 38.56 | 455.0 | 136.0 | 3,871.7 |
| PT | 1 | 16384 | ok | 2,065.44 | 17.63 | 18.76 | 38.91 | 239.0 | 0.4 | 3,528.5 |

¹ Attention workspace, separate from the reserved cache.

## Admission under a 512 MiB cache budget

Each request reserves 8,192 prompt positions and 256 output positions. Different admitted batch sizes change the workload and can amortize weight reads. [Capacity records](../artifacts/v1.1/results/bench-capacity/raw.jsonl).

| KV | Admitted | Reserved MiB | Live MiB | Workspace MiB | Peak MiB | Median ms | p95 ms | Outputs/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 2 | 511.0 | 461.9 | 136.0 | 3,758.5 | 18.88 | 20.01 | 77.54 |
| PT | 4 | 511.4 | 486.9 | 1.5 | 3,625.1 | 18.48 | 19.33 | 124.28 |

### Sampled device usage

One-second device samples include other GPU clients. The largest observed value is a lower bound on the actual peak. Each row spans both backends and includes startup.

| Stage | Samples | Min MiB | Max MiB |
| --- | ---: | ---: | ---: |
| bench-kernels | 2384 | 940 | 2,572 |
| bench-decode | 958 | 940 | 6,510 |
| bench-capacity | 51 | 940 | 5,158 |

## Qwen quality on held-out test inputs

Each WikiText window scores 256 continuation tokens conditioned on the indicated context. Relative perplexity change uses the matched BF16 scores. The quality target permits a 2% increase per context. Retrieval uses 64 matched examples per task and budget. Intervals resample paired windows or prompts. Retrieval differences are percentage points and the BF16 floor is 70%.

| KV | Context | Windows | Scored tokens | BF16 PPL | PPL | Change | 95% interval | Target met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PT | 2048 | 32 | 8192 | 7.9213 | 7.9221 | +0.010% | -0.073% to +0.096% | True |
| PT | 8192 | 16 | 4096 | 6.6795 | 6.6810 | +0.023% | -0.077% to +0.124% | True |
| PT | 16384 | 8 | 2048 | 8.7960 | 8.8105 | +0.165% | -0.089% to +0.391% | True |
| FP8 | 2048 | 32 | 8192 | 7.9213 | 10.3283 | +30.386% | +26.174% to +34.764% | False |
| FP8 | 8192 | 16 | 4096 | 6.6795 | 7.7759 | +16.415% | +13.296% to +20.481% | False |
| FP8 | 16384 | 8 | 2048 | 8.7960 | 11.5764 | +31.611% | +22.706% to +41.399% | False |

| KV | RULER task | Budget | BF16 | Score | Δ pp | 95% interval | Floor met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PT | niah_single_1 | 2048 | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | True |
| PT | niah_single_1 | 8192 | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | True |
| PT | niah_single_1 | 16384 | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | True |
| PT | niah_multikey_2 | 2048 | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | True |
| PT | niah_multikey_2 | 8192 | 95.31% | 95.31% | +0.00 | +0.00 to +0.00 | True |
| PT | niah_multikey_2 | 16384 | 92.19% | 92.19% | +0.00 | +0.00 to +0.00 | True |
| FP8 | niah_single_1 | 2048 | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | True |
| FP8 | niah_single_1 | 8192 | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | True |
| FP8 | niah_single_1 | 16384 | 100.00% | 100.00% | +0.00 | +0.00 to +0.00 | True |
| FP8 | niah_multikey_2 | 2048 | 100.00% | 98.44% | -1.56 | -4.69 to +0.00 | True |
| FP8 | niah_multikey_2 | 8192 | 95.31% | 96.88% | +1.56 | +0.00 to +4.69 | True |
| FP8 | niah_multikey_2 | 16384 | 92.19% | 82.81% | -9.38 | -17.19 to -1.56 | True |

[WikiText windows](../artifacts/v1.1/results/eval-conditional-ppl/raw.jsonl) · [RULER examples](../artifacts/v1.1/results/eval-retrieval/raw.jsonl) · [Cross-kernel controls](../artifacts/v1.1/results/model-logit-gates.json)

## Static one-layer launch ablation

Wall µs per repeated fixed input. Each launch includes append, attention, merge when split, and any seal. Both modes reuse a prebuilt plan. Graph capture and replay here cannot measure dynamic metadata or full-model latency. [Round data](../artifacts/v1.1/results/graphs.json).

| Mode | B | Tokens | PT | TC | Core | TC16 | PT change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eager | 1 | 8192 | 38.79 | 27.83 | 34.66 | 32.23 | +39.39% | +32.28% to +48.04% |
| graph | 1 | 8192 | 22.59 | 13.88 | 20.42 | 16.49 | +62.80% | +49.82% to +72.08% |
| eager | 1 | 8193 | 40.25 | 26.63 | 34.00 | 33.42 | +51.18% | +39.84% to +64.29% |
| graph | 1 | 8193 | 19.56 | 13.42 | 20.89 | 17.21 | +45.74% | +41.17% to +49.93% |
| eager | 4 | 8193 | 69.83 | 39.17 | 76.07 | 38.93 | +79.39% | +75.09% to +88.60% |
| graph | 4 | 8193 | 63.54 | 31.66 | 69.32 | 34.11 | +100.72% | +94.00% to +107.88% |
| eager | 1 | 16384 | 49.67 | 34.34 | 40.59 | 32.58 | +52.46% | +48.34% to +57.73% |
| graph | 1 | 16384 | 35.34 | 17.85 | 34.66 | 18.18 | +97.97% | +93.05% to +103.65% |
| eager | 1 | 16385 | 41.47 | 34.09 | 42.75 | 33.81 | +22.66% | +17.33% to +39.91% |
| graph | 1 | 16385 | 32.90 | 18.13 | 34.91 | 18.14 | +81.44% | +76.62% to +88.84% |
| eager | 1 | 24577 | 55.62 | 36.99 | 53.52 | 35.70 | +55.81% | +47.72% to +84.48% |
| graph | 1 | 24577 | 49.04 | 23.14 | 48.38 | 27.74 | +111.98% | +105.86% to +119.65% |
| eager | 1 | 32768 | 73.13 | 38.85 | 74.02 | 37.65 | +94.23% | +89.93% to +100.99% |
| graph | 1 | 32768 | 66.65 | 30.77 | 68.99 | 32.40 | +116.62% | +108.83% to +125.57% |

## Isolated Qwen kernel suite

466 of 466 fixtures completed with 5,358 operation measurements. Each fixture includes untimed numerical checks and repeated CUDA events. For each workload, take the median time over rounds, then the median PT / preplanned FlashInfer BF16 tensor-core ratio across seeds and layouts. Combined includes append, merge and any seal. [Complete observations](../artifacts/v1.1/results/bench-kernels/raw.jsonl) include the custom BF16, explicit dequantization, split, non-split, rotation and isolated-operation controls.

| Suite | Cache | B | Max visible | Cases | Attention | Wins | Combined | Wins | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary | hot | 1 | 63 | 6 | +149.23% | 0 | +74.47% | 0 | 0 |
| boundary | hot | 1 | 64 | 6 | +152.75% | 0 | +123.99% | 0 | 0 |
| boundary | hot | 1 | 65 | 6 | +154.70% | 0 | +75.07% | 0 | 0 |
| boundary | hot | 1 | 8191 | 6 | +28.12% | 0 | +5.23% | 0 | 0 |
| boundary | hot | 1 | 8192 | 6 | +25.81% | 0 | +38.12% | 0 | 0 |
| boundary | hot | 1 | 8193 | 6 | +32.91% | 0 | +35.29% | 0 | 0 |
| boundary | hot | 2 | 63 | 6 | +156.48% | 0 | +76.39% | 0 | 0 |
| boundary | hot | 2 | 64 | 6 | +153.42% | 0 | +122.53% | 0 | 0 |
| boundary | hot | 2 | 65 | 6 | +154.90% | 0 | +74.45% | 0 | 0 |
| boundary | hot | 2 | 8191 | 6 | +33.03% | 0 | +16.26% | 0 | 0 |
| boundary | hot | 2 | 8192 | 6 | +33.71% | 0 | +45.76% | 0 | 0 |
| boundary | hot | 2 | 8193 | 6 | +46.06% | 0 | +22.74% | 0 | 0 |
| boundary | hot | 4 | 63 | 6 | +159.86% | 0 | +75.58% | 0 | 0 |
| boundary | hot | 4 | 64 | 6 | +154.84% | 0 | +126.37% | 0 | 0 |
| boundary | hot | 4 | 65 | 6 | +152.56% | 0 | +75.45% | 0 | 0 |
| boundary | hot | 4 | 8191 | 6 | +81.05% | 0 | +69.06% | 0 | 0 |
| boundary | hot | 4 | 8192 | 6 | +81.66% | 0 | +91.98% | 0 | 0 |
| boundary | hot | 4 | 8193 | 6 | +78.82% | 0 | +69.57% | 0 | 0 |
| boundary | hot | 8 | 63 | 6 | +153.75% | 0 | +77.18% | 0 | 0 |
| boundary | hot | 8 | 64 | 6 | +153.16% | 0 | +123.71% | 0 | 0 |
| boundary | hot | 8 | 65 | 6 | +150.63% | 0 | +75.41% | 0 | 0 |
| boundary | hot | 8 | 8191 | 6 | -29.61% | 6 | -27.63% | 6 | 0 |
| boundary | hot | 8 | 8192 | 6 | -29.07% | 6 | -23.31% | 6 | 0 |
| boundary | hot | 8 | 8193 | 6 | -23.93% | 6 | -23.61% | 6 | 0 |
| boundary | hot | 16 | 63 | 6 | +155.37% | 0 | +74.48% | 0 | 0 |
| boundary | hot | 16 | 64 | 6 | +152.68% | 0 | +123.09% | 0 | 0 |
| boundary | hot | 16 | 65 | 6 | +154.62% | 0 | +76.56% | 0 | 0 |
| boundary | hot | 16 | 8191 | 6 | -29.96% | 6 | -26.50% | 6 | 0 |
| boundary | hot | 16 | 8192 | 6 | -29.05% | 6 | -25.04% | 6 | 0 |
| boundary | hot | 16 | 8193 | 6 | -28.62% | 6 | -25.82% | 6 | 0 |
| held_out | hot | 1 | 3073 | 6 | +38.01% | 0 | +6.88% | 0 | 0 |
| held_out | hot | 1 | 6145 | 6 | +27.74% | 0 | +1.98% | 1 | 0 |
| held_out | hot | 1 | 12289 | 6 | +35.16% | 0 | +29.54% | 0 | 0 |
| held_out | hot | 2 | 3073 | 6 | +33.29% | 0 | +3.35% | 0 | 0 |
| held_out | hot | 2 | 6145 | 6 | +29.28% | 0 | +22.94% | 0 | 0 |
| held_out | hot | 2 | 12289 | 6 | +68.18% | 0 | +60.27% | 0 | 0 |
| held_out | hot | 4 | 3073 | 6 | +36.26% | 0 | +21.45% | 0 | 0 |
| held_out | hot | 4 | 6145 | 6 | +71.75% | 0 | +72.48% | 0 | 0 |
| held_out | hot | 4 | 12289 | 6 | -41.09% | 6 | -38.43% | 6 | 0 |
| held_out | hot | 8 | 3073 | 6 | +82.05% | 0 | +71.75% | 0 | 0 |
| held_out | hot | 8 | 6145 | 6 | -35.87% | 6 | -36.28% | 6 | 0 |
| held_out | hot | 8 | 12289 | 6 | -20.63% | 6 | -19.52% | 6 | 0 |
| held_out | hot | 16 | 3073 | 6 | -35.24% | 6 | -36.42% | 6 | 0 |
| held_out | hot | 16 | 6145 | 6 | -29.02% | 6 | -28.22% | 6 | 0 |
| held_out | hot | 16 | 12289 | 6 | -28.59% | 6 | -25.81% | 6 | 0 |
| main | hot | 1 | 512 | 6 | +51.25% | 0 | +49.56% | 0 | 0 |
| main | hot | 1 | 2048 | 6 | +40.69% | 0 | +50.71% | 0 | 0 |
| main | hot | 1 | 8192 | 6 | +27.38% | 0 | +39.31% | 0 | 0 |
| main | hot | 1 | 16384 | 6 | +40.79% | 0 | +49.00% | 0 | 0 |
| main | hot | 2 | 512 | 6 | +46.38% | 0 | +82.48% | 0 | 0 |
| main | hot | 2 | 2048 | 6 | +40.85% | 0 | +47.61% | 0 | 0 |
| main | hot | 2 | 8192 | 6 | +33.70% | 0 | +45.87% | 0 | 0 |
| main | hot | 2 | 16384 | 6 | +83.62% | 0 | +87.11% | 0 | 0 |
| main | hot | 4 | 512 | 6 | +45.40% | 0 | +49.20% | 0 | 0 |
| main | hot | 4 | 2048 | 6 | +27.48% | 0 | +38.75% | 0 | 0 |
| main | hot | 4 | 8192 | 6 | +81.29% | 0 | +88.99% | 0 | 0 |
| main | hot | 4 | 16384 | 6 | -31.88% | 6 | -24.92% | 6 | 0 |
| main | hot | 8 | 512 | 6 | +37.76% | 0 | +77.79% | 0 | 0 |
| main | hot | 8 | 2048 | 6 | +35.16% | 0 | +47.95% | 0 | 0 |
| main | hot | 8 | 8192 | 6 | -28.95% | 6 | -23.01% | 6 | 0 |
| main | hot | 8 | 16384 | 6 | -20.92% | 6 | -18.81% | 6 | 0 |
| main | hot | 16 | 512 | 6 | +28.42% | 0 | +71.71% | 0 | 0 |
| main | hot | 16 | 2048 | 6 | +72.31% | 0 | +81.41% | 0 | 0 |
| main | hot | 16 | 8192 | 6 | -29.45% | 6 | -24.05% | 6 | 0 |
| main | hot | 16 | 16384 | 6 | -29.22% | 6 | -26.20% | 6 | 0 |
| ragged | hot | 2 | 65 | 6 | +148.73% | 0 | +76.07% | 0 | 0 |
| ragged | hot | 2 | 8193 | 6 | +41.35% | 0 | +53.92% | 0 | 0 |
| ragged | hot | 2 | 12289 | 6 | +57.44% | 0 | +65.29% | 0 | 0 |
| ragged | hot | 4 | 65 | 6 | +151.17% | 0 | +74.64% | 0 | 0 |
| ragged | hot | 4 | 8193 | 6 | +74.71% | 0 | +98.16% | 0 | 0 |
| ragged | hot | 4 | 12289 | 6 | -39.82% | 6 | -33.03% | 6 | 0 |
| ragged | hot | 8 | 65 | 6 | +158.92% | 0 | +75.58% | 0 | 0 |
| ragged | hot | 8 | 8193 | 6 | -33.47% | 6 | -26.81% | 6 | 0 |
| ragged | hot | 8 | 12289 | 6 | -11.36% | 6 | -8.97% | 6 | 0 |
| ragged | hot | 16 | 65 | 6 | +151.38% | 0 | +78.16% | 0 | 0 |
| ragged | hot | 16 | 8193 | 6 | -29.91% | 6 | -24.87% | 6 | 0 |
| ragged | hot | 16 | 12289 | 6 | -32.11% | 6 | -26.56% | 6 | 0 |
| working-set | rotating | 1 | 64 | 1 | +150.63% | 0 | +123.45% | 0 | 0 |
| working-set | rotating | 1 | 512 | 1 | +47.07% | 0 | +53.85% | 0 | 0 |
| working-set | rotating | 1 | 8192 | 1 | -8.20% | 1 | +15.51% | 0 | 0 |
| working-set | rotating | 8 | 8192 | 1 | -26.62% | 1 | -22.22% | 1 | 0 |

## Isolated profiling on ENV-01

The Nsight Systems column gives median µs per launch over ten pairs. The other columns come from separate Nsight Compute counter replays of one pair. Reads and writes are physical DRAM traffic. Fused append appears inside the attention launch. Registers are per thread, occupancy and SM throughput are percentages, spills count executed spill instructions.

| Case | KV | Phase | µs | Regs | Occ. | SM | Read MiB | Write MiB | Spills |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch1-short | BF16 | Append | 0.50 | 17 | 8.23 | 0.17 | 0.0037 | 0.0000 | 0 |
| batch1-short | BF16 | Attention | 3.90 | 128 | 8.24 | 3.02 | 0.5310 | 0.0000 | 0 |
| batch1-short | BF16 | Merge | 1.23 | 40 | 8.48 | 3.15 | 0.0308 | 0.0000 | 0 |
| batch1-short | PT | Append | 0.47 | 17 | 7.25 | 0.17 | 0.0037 | 0.0000 | 0 |
| batch1-short | PT | Grouped | 3.23 | 255 | 8.60 | 9.40 | 0.3330 | 0.0000 | 0 |
| batch1-short | PT | Merge | 0.70 | 36 | 8.36 | 2.21 | 0.0525 | 0.0000 | 0 |
| batch1-long | BF16 | Append | 0.51 | 17 | 9.05 | 0.17 | 0.0037 | 0.0000 | 0 |
| batch1-long | BF16 | Attention | 7.89 | 128 | 13.41 | 18.51 | 8.0320 | 0.0000 | 0 |
| batch1-long | BF16 | Merge | 1.52 | 40 | 7.43 | 3.77 | 0.1143 | 0.0000 | 0 |
| batch1-long | PT | Grouped | 13.80 | 255 | 14.43 | 48.08 | 4.2637 | 0.0002 | 0 |
| batch1-long | PT | Merge | 1.06 | 48 | 9.02 | 3.56 | 0.1987 | 0.0000 | 0 |
| batch8-long | BF16 | Append | 0.79 | 17 | 8.11 | 1.35 | 0.0105 | 0.0000 | 0 |
| batch8-long | BF16 | Attention | 187.64 | 128 | 15.22 | 23.74 | 64.0530 | 4.3523 | 0 |
| batch8-long | BF16 | Merge | 1.72 | 40 | 22.10 | 20.91 | 0.1140 | 0.0000 | 0 |
| batch8-long | PT | Append | 0.76 | 17 | 8.85 | 1.30 | 0.0107 | 0.0000 | 0 |
| batch8-long | PT | Grouped | 113.61 | 255 | 14.76 | 63.67 | 33.8191 | 1.1216 | 260832 |
| batch8-long | PT | Merge | 1.26 | 40 | 21.24 | 14.70 | 0.7678 | 0.0000 | 0 |
| sealing-boundary | BF16 | Append | 0.48 | 17 | 8.09 | 0.17 | 0.0037 | 0.0000 | 0 |
| sealing-boundary | BF16 | Attention | 3.20 | 128 | 8.40 | 0.62 | 0.0947 | 0.0027 | 0 |
| sealing-boundary | PT | Append | 0.50 | 17 | 8.01 | 0.17 | 0.0037 | 0.0000 | 0 |
| sealing-boundary | PT | Grouped | 2.45 | 255 | 7.99 | 1.17 | 0.1047 | 0.0000 | 0 |
| sealing-boundary | PT | Merge | 0.65 | 36 | 8.34 | 2.09 | 0.0525 | 0.0000 | 0 |
| sealing-boundary | PT | Seal | 3.26 | 112 | 8.12 | 1.71 | 0.1204 | 0.0000 | 0 |

[Counter records](../artifacts/v1.1/results/profiles/counters.json) · [Timeline summaries](../artifacts/v1.1/results/profiles/timeline.json) · [Compiled resources](../artifacts/v1.1/results/profiles/kernel-resources.json)

## Profiling the complete step and the transformer

A separate PyTorch profiler pass samples two submissions, the penultimate ordinary step and the sealing step of each trajectory. The total sums CUDA operation times in the profile. It excludes host gaps and is sensitive to profiler overhead. The original column uses the pre-optimization runtime with the original schedule. GEMV includes kernels with gemv in their profiled names.

| Runtime | Scope | First visible | CUDA ops | Attention ms | Merge ms | Seal ms | GEMV ms | Sum ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | cache | 16385 | 149 | 23.214 | 0.000 | 0.096 | 0.000 | 23.370 |
| Original | cache | 8193 | 205 | 2.439 | 0.059 | 0.101 | 0.000 | 2.659 |
| Original | model | 16385 | 2263 | 23.282 | 0.000 | 0.104 | 16.842 | 42.130 |
| Original | model | 8193 | 2319 | 2.432 | 0.060 | 0.108 | 16.820 | 21.331 |
| Candidate | cache | 16385 | 205 | 1.897 | 0.095 | 0.103 | 0.000 | 2.154 |
| Candidate | cache | 8193 | 205 | 1.093 | 0.067 | 0.102 | 0.000 | 1.324 |
| Candidate | model | 16385 | 2317 | 1.868 | 0.099 | 0.110 | 16.817 | 20.798 |
| Candidate | model | 8193 | 2317 | 1.097 | 0.067 | 0.109 | 17.886 | 21.065 |
