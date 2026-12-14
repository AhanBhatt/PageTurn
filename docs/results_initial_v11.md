# PageTurn v1.1 first candidate measurements

ENV-01 · Candidate [`d865516`](https://github.com/AhanBhatt/PageTurn/commit/d8655161a50c8e595468733637b00341252c3c1f) · [Interpretation](technical_report.md) · [Ledger](../artifacts/v1.1/initial/reproduction-steps.tsv)

This run completed the benchmarks but failed the original profiler audit. See the [original audit](../artifacts/v1.1/initial/original-audit.json), [recheck](../artifacts/v1.1/initial/corrected-audit.json) and [investigation](experiments.md#checking-stack-and-local-memory).

Qwen denotes Qwen2.5-1.5B-Instruct. SmolLM2 denotes SmolLM2-360M-Instruct. Weights are BF16 throughout. The cache format varies by column.

## Paired cache and model workloads

All times are mean synchronized wall milliseconds per step, including the final prompt replay. Each case has eight matched 64-step rounds and one excluded warmup. Pairs share weights and validation tokens in the model run. Synthetic cache runs use matching inputs for every layer. Every trajectory ends with a seal. See [the protocol](v11_protocol.md) for the time boundaries.

PT uses INT8 pages and a BF16 tail. Core and TC are FlashInfer BF16 with CUDA and tensor cores. TC16 fixes the tensor-core split at 16 pages. FP8 is the E4M3FN KV control. The BF16 minimum is reselected inside each paired bootstrap draw. Negative change favors PT. The two-mode column keeps the preregistered comparison, excluding only TC16. The suite rows use equal-weight geometric mean ratios. Missing observations appear as dashes.

| Suite | Scope | Pairs | PT wins | Change | 95% interval | Two modes | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen development | cache | 5 | 3 | -2.06% | -3.45% to +0.03% | -2.74% | -4.34% to -0.61% |
| Qwen development | model | 5 | 4 | -1.16% | -1.48% to -0.66% | -1.35% | -1.72% to -0.89% |
| Qwen held-out | cache | 8 | 7 | -13.15% | -14.69% to -10.94% | -14.33% | -16.09% to -12.39% |
| Qwen held-out | model | 8 | 7 | -1.06% | -1.39% to -0.46% | -1.11% | -1.49% to -0.55% |
| SmolLM2 | cache | 3 | 2 | +1.13% | -0.33% to +3.78% | +1.13% | -0.56% to +3.78% |
| SmolLM2 | model | 3 | 1 | +0.93% | +0.20% to +2.13% | +0.48% | -0.19% to +1.87% |

### Complete cache step

| Suite | B | Visible | PT | TC | Core | TC16 | FP8 | BF16 winner | PT change | 95% interval | Two modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen development | 1 | 2,049 | 1.090 | 1.050 | 1.046 | 1.089 | 1.259 | Core | +4.18% | +3.20% to +9.02% | +4.18% |
| Qwen development | 1 | 8,193 | 1.365 | 1.245 | 1.262 | 1.257 | 1.255 | TC | +9.60% | +7.69% to +14.09% | +9.60% |
| Qwen development | 4 | 8,193 | 3.514 | 3.886 | 4.006 | 3.912 | 2.503 | TC | -9.57% | -10.06% to -8.99% | -9.57% |
| Qwen development | 1 | 16,385 | 1.762 | 2.057 | 2.165 | 1.994 | 1.427 | TC16 | -11.65% | -18.25% to -4.67% | -14.37% |
| Qwen development | 1 | 24,577 | 2.969 | 3.016 | 3.136 | 3.005 | 2.078 | TC16 | -1.22% | -1.85% to +0.13% | -1.56% |
| Qwen held-out | 1 | 6,145 | 1.094 | 1.092 | 1.085 | 1.097 | 1.284 | Core | +0.82% | -1.53% to +4.92% | +0.82% |
| Qwen held-out | 4 | 6,145 | 2.196 | 2.723 | 2.747 | 2.705 | 1.716 | TC16 | -18.83% | -22.39% to -12.26% | -19.35% |
| Qwen held-out | 1 | 12,289 | 1.753 | 1.838 | 1.963 | 1.800 | 1.471 | TC16 | -2.64% | -3.37% to -1.83% | -4.64% |
| Qwen held-out | 2 | 12,289 | 2.528 | 2.787 | 2.818 | 2.814 | 1.838 | TC | -9.29% | -18.01% to -0.94% | -9.29% |
| Qwen held-out | 1 | 17,409 | 1.643 | 2.088 | 2.110 | 1.924 | 1.367 | TC16 | -14.61% | -18.49% to -9.58% | -21.30% |
| Qwen held-out | 1 | 22,529 | 1.877 | 2.357 | 2.473 | 2.405 | 1.576 | TC | -20.40% | -22.81% to -15.29% | -20.40% |
| Qwen held-out | 1 | 28,673 | 2.345 | 2.753 | 3.115 | 2.932 | 1.871 | TC | -14.83% | -22.11% to -4.98% | -14.83% |
| Qwen held-out | 1 | 32,705 | 2.328 | 3.011 | 3.273 | 3.065 | 1.907 | TC | -22.67% | -23.94% to -20.15% | -22.67% |
| SmolLM2 | 1 | 2,049 | 1.537 | 1.198 | 1.166 | 1.206 | 1.426 | Core | +31.86% | +30.10% to +33.57% | +31.86% |
| SmolLM2 | 2 | 6,145 | 1.843 | 2.175 | 2.148 | 2.167 | 1.536 | Core | -14.16% | -17.51% to -7.41% | -14.16% |
| SmolLM2 | 1 | 8,129 | 1.632 | 1.823 | 1.786 | 1.820 | 1.548 | Core | -8.62% | -9.12% to -8.06% | -8.62% |

### Full-model decode

| Suite | B | Visible | PT | TC | Core | TC16 | FP8 | BF16 winner | PT change | 95% interval | Two modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen development | 1 | 2,049 | 16.974 | 17.083 | 16.873 | 16.805 | 17.066 | TC16 | +1.01% | +0.21% to +1.81% | +0.60% |
| Qwen development | 1 | 8,193 | 17.091 | 17.227 | 17.341 | 17.267 | 17.119 | TC | -0.79% | -1.06% to -0.32% | -0.79% |
| Qwen development | 4 | 8,193 | 18.743 | 19.225 | 19.347 | 19.215 | 18.010 | TC16 | -2.45% | -3.41% to -0.64% | -2.50% |
| Qwen development | 1 | 16,385 | 17.671 | 18.000 | 18.104 | 18.068 | 17.398 | TC | -1.83% | -2.31% to -0.98% | -1.83% |
| Qwen development | 1 | 24,577 | 18.228 | 18.634 | 19.030 | 18.540 | 17.665 | TC16 | -1.68% | -2.52% to -0.79% | -2.17% |
| Qwen held-out | 1 | 6,145 | 17.515 | 17.290 | 17.217 | 17.280 | 17.063 | Core | +1.74% | +1.17% to +2.64% | +1.74% |
| Qwen held-out | 4 | 6,145 | 18.175 | 18.619 | 18.530 | 18.603 | 17.587 | Core | -1.91% | -2.27% to -1.47% | -1.91% |
| Qwen held-out | 1 | 12,289 | 17.325 | 17.523 | 17.488 | 17.574 | 17.054 | Core | -0.93% | -1.26% to +0.15% | -0.93% |
| Qwen held-out | 2 | 12,289 | 18.507 | 18.577 | 18.561 | 18.577 | 17.603 | Core | -0.29% | -2.14% to +2.48% | -0.29% |
| Qwen held-out | 1 | 17,409 | 17.768 | 18.056 | 18.117 | 18.004 | 17.412 | TC16 | -1.31% | -1.61% to -0.94% | -1.60% |
| Qwen held-out | 1 | 22,529 | 18.050 | 18.452 | 18.683 | 18.467 | 17.642 | TC | -2.18% | -2.64% to -1.47% | -2.18% |
| Qwen held-out | 1 | 28,673 | 18.489 | 18.883 | 18.952 | 18.935 | 17.838 | TC | -2.08% | -2.75% to -1.06% | -2.08% |
| Qwen held-out | 1 | 32,705 | 18.890 | 19.193 | 19.265 | 19.174 | 17.959 | TC16 | -1.48% | -3.30% to +1.42% | -1.58% |
| SmolLM2 | 1 | 2,049 | 12.936 | 12.961 | 12.958 | 12.892 | 12.894 | TC16 | +0.34% | -0.58% to +1.86% | -0.17% |
| SmolLM2 | 2 | 6,145 | 12.440 | 12.533 | 12.534 | 12.495 | 12.959 | TC16 | -0.44% | -1.13% to +0.68% | -0.74% |
| SmolLM2 | 1 | 8,129 | 12.986 | 12.691 | 12.684 | 12.618 | 13.045 | TC16 | +2.91% | +1.09% to +5.86% | +2.38% |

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

¹ One-based position, after 64 submissions. Fallback counts come from warmup. [Raw trajectories](../artifacts/v1.1/initial/comparison/rounds.jsonl) include individual model timings, planning samples, validation hashes and unsupported rows.

## Fixed Qwen generation workloads

These are a separate five-run comparison with 256 teacher-forced outputs. BF16 uses FlashInfer tensor cores. First-token time includes prefill. Decode median and p95 cover subsequent steps. Outputs/s includes prefill and cleanup. Live KV, workspace and PyTorch peak allocation are in MiB. [Raw runs](../artifacts/v1.1/initial/bench-decode/raw.jsonl).

| KV | B | Prompt | Status | First ms | Median ms | p95 ms | Outputs/s | Live KV | Space¹ | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 512 | ok | 63.84 | 16.77 | 18.86 | 58.73 | 21.0 | 136.0 | 3,164.4 |
| PT | 1 | 512 | ok | 64.10 | 17.02 | 18.72 | 58.19 | 11.8 | 0.1 | 3,024.7 |
| BF16 | 1 | 2048 | ok | 201.27 | 16.85 | 17.72 | 56.65 | 63.0 | 136.0 | 3,233.4 |
| PT | 1 | 2048 | ok | 199.78 | 16.79 | 17.82 | 56.89 | 33.8 | 0.4 | 3,077.3 |
| BF16 | 1 | 8192 | ok | 904.68 | 17.24 | 18.42 | 47.94 | 231.0 | 136.0 | 3,491.5 |
| PT | 1 | 8192 | ok | 910.93 | 17.14 | 18.14 | 48.29 | 121.7 | 0.2 | 3,254.4 |
| BF16 | 2 | 512 | ok | 112.84 | 16.68 | 17.84 | 116.04 | 41.9 | 136.0 | 3,184.4 |
| PT | 2 | 512 | ok | 113.96 | 16.59 | 18.32 | 118.07 | 23.6 | 0.2 | 3,035.7 |
| BF16 | 2 | 2048 | ok | 383.27 | 16.81 | 17.71 | 109.23 | 125.9 | 136.0 | 3,296.9 |
| PT | 2 | 2048 | ok | 387.90 | 16.80 | 17.76 | 109.57 | 67.6 | 0.4 | 3,110.4 |
| BF16 | 2 | 8192 | ok | 1,775.39 | 17.67 | 18.64 | 81.29 | 461.9 | 136.0 | 3,722.5 |
| PT | 2 | 8192 | ok | 1,774.23 | 17.56 | 18.39 | 81.61 | 243.4 | 1.5 | 3,376.4 |
| BF16 | 4 | 512 | ok | 210.87 | 16.72 | 17.56 | 227.71 | 83.9 | 136.0 | 3,228.4 |
| PT | 4 | 512 | ok | 211.35 | 16.71 | 17.60 | 227.79 | 47.2 | 0.2 | 3,057.7 |
| BF16 | 4 | 2048 | ok | 770.03 | 17.09 | 18.31 | 199.13 | 251.9 | 136.0 | 3,424.9 |
| PT | 4 | 2048 | ok | 766.04 | 17.06 | 18.01 | 199.44 | 135.1 | 0.2 | 3,173.7 |
| BF16 | 4 | 8192 | ok | 3,506.50 | 19.02 | 20.03 | 122.25 | 923.9 | 136.0 | 4,186.5 |
| PT | 4 | 8192 | ok | 3,508.84 | 18.41 | 19.32 | 124.39 | 486.9 | 1.5 | 3,616.1 |
| BF16 | 8 | 512 | ok | 410.28 | 17.71 | 18.65 | 414.53 | 167.8 | 136.0 | 3,312.4 |
| PT | 8 | 512 | ok | 406.63 | 17.43 | 18.34 | 420.77 | 94.4 | 0.4 | 3,103.0 |
| BF16 | 8 | 2048 | ok | 1,510.51 | 18.08 | 19.20 | 333.06 | 503.8 | 136.0 | 3,676.9 |
| PT | 8 | 2048 | ok | 1,513.97 | 17.88 | 18.96 | 335.78 | 270.3 | 1.5 | 3,306.6 |
| BF16 | 8 | 8192 | ok | 6,864.64 | 21.97 | 22.93 | 163.90 | 1,847.8 | 136.0 | 5,110.5 |
| PT | 8 | 8192 | ok | 6,873.66 | 20.76 | 21.64 | 168.10 | 973.8 | 0.8 | 4,102.0 |
| BF16 | 1 | 16384 | ok | 2,058.12 | 17.77 | 18.72 | 38.73 | 455.0 | 136.0 | 3,871.7 |
| PT | 1 | 16384 | ok | 2,058.67 | 17.57 | 18.51 | 39.07 | 239.0 | 0.4 | 3,528.5 |

¹ Attention workspace, separate from the reserved cache.

## Admission under a 512 MiB cache budget

Each request reserves 8,192 prompt positions and 256 output positions. Different admitted batch sizes change the workload and can amortize weight reads. [Capacity records](../artifacts/v1.1/initial/bench-capacity/raw.jsonl).

| KV | Admitted | Reserved MiB | Live MiB | Workspace MiB | Peak MiB | Median ms | p95 ms | Outputs/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 2 | 511.0 | 461.9 | 136.0 | 3,758.5 | 17.87 | 18.65 | 81.00 |
| PT | 4 | 511.4 | 486.9 | 1.5 | 3,625.1 | 18.60 | 19.47 | 124.07 |

### Sampled device usage

One-second device samples include other GPU clients. The largest observed value is a lower bound on the actual peak. Each row spans both backends and includes startup.

| Stage | Samples | Min MiB | Max MiB |
| --- | ---: | ---: | ---: |
| bench-kernels | 2402 | 898 | 2,576 |
| bench-decode | 958 | 938 | 6,519 |
| bench-capacity | 49 | 938 | 5,157 |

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

[WikiText windows](../artifacts/v1.1/initial/eval-conditional-ppl/raw.jsonl) · [RULER examples](../artifacts/v1.1/initial/eval-retrieval/raw.jsonl) · [Cross-kernel controls](../artifacts/v1.1/initial/model-logit-gates.json)

## Static one-layer launch ablation

Wall µs per repeated fixed input. Each launch includes append, attention, merge when split, and any seal. Both modes reuse a prebuilt plan. Graph capture and replay here cannot measure dynamic metadata or full-model latency. [Round data](../artifacts/v1.1/initial/graphs.json).

| Mode | B | Tokens | PT | TC | Core | TC16 | PT change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eager | 1 | 8192 | 38.02 | 27.28 | 33.40 | 34.83 | +39.35% | +33.71% to +46.01% |
| graph | 1 | 8192 | 24.47 | 13.55 | 19.94 | 17.84 | +80.60% | +72.28% to +91.15% |
| eager | 1 | 8193 | 37.45 | 29.65 | 32.40 | 31.74 | +26.32% | +17.74% to +37.30% |
| graph | 1 | 8193 | 19.93 | 14.59 | 21.09 | 17.33 | +36.58% | +26.57% to +46.60% |
| eager | 4 | 8193 | 69.75 | 39.91 | 73.94 | 38.40 | +81.63% | +77.13% to +86.81% |
| graph | 4 | 8193 | 64.41 | 32.29 | 67.75 | 34.38 | +99.48% | +93.31% to +106.70% |
| eager | 1 | 16384 | 48.64 | 35.00 | 39.65 | 34.19 | +42.24% | +35.64% to +53.04% |
| graph | 1 | 16384 | 34.75 | 18.17 | 34.65 | 18.33 | +91.22% | +88.99% to +95.62% |
| eager | 1 | 16385 | 40.92 | 33.29 | 40.35 | 33.49 | +22.92% | +15.48% to +34.28% |
| graph | 1 | 16385 | 32.34 | 18.04 | 34.78 | 18.50 | +79.28% | +76.26% to +82.01% |
| eager | 1 | 24577 | 53.05 | 34.85 | 53.15 | 32.74 | +62.00% | +58.47% to +65.73% |
| graph | 1 | 24577 | 49.13 | 23.84 | 47.72 | 27.24 | +106.10% | +91.74% to +117.10% |
| eager | 1 | 32768 | 73.44 | 39.71 | 76.03 | 40.22 | +84.96% | +76.72% to +95.15% |
| graph | 1 | 32768 | 64.57 | 31.50 | 67.29 | 31.68 | +104.98% | +101.88% to +114.82% |

## Isolated Qwen kernel suite

466 of 466 fixtures completed with 5,358 operation measurements. Each fixture includes untimed numerical checks and repeated CUDA events. For each workload, take the median time over rounds, then the median PT / preplanned FlashInfer BF16 tensor-core ratio across seeds and layouts. Combined includes append, merge and any seal. [Complete observations](../artifacts/v1.1/initial/bench-kernels/raw.jsonl) include the custom BF16, explicit dequantization, split, non-split, rotation and isolated-operation controls.

| Suite | Cache | B | Max visible | Cases | Attention | Wins | Combined | Wins | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary | hot | 1 | 63 | 6 | +157.57% | 0 | +74.27% | 0 | 0 |
| boundary | hot | 1 | 64 | 6 | +151.28% | 0 | +127.86% | 0 | 0 |
| boundary | hot | 1 | 65 | 6 | +156.21% | 0 | +75.76% | 0 | 0 |
| boundary | hot | 1 | 8191 | 6 | +29.78% | 0 | +5.01% | 0 | 0 |
| boundary | hot | 1 | 8192 | 6 | +29.76% | 0 | +38.18% | 0 | 0 |
| boundary | hot | 1 | 8193 | 6 | +33.07% | 0 | +36.75% | 0 | 0 |
| boundary | hot | 2 | 63 | 6 | +153.75% | 0 | +72.86% | 0 | 0 |
| boundary | hot | 2 | 64 | 6 | +152.56% | 0 | +124.53% | 0 | 0 |
| boundary | hot | 2 | 65 | 6 | +151.91% | 0 | +75.59% | 0 | 0 |
| boundary | hot | 2 | 8191 | 6 | +35.18% | 0 | +17.93% | 0 | 0 |
| boundary | hot | 2 | 8192 | 6 | +34.08% | 0 | +48.64% | 0 | 0 |
| boundary | hot | 2 | 8193 | 6 | +46.33% | 0 | +21.88% | 0 | 0 |
| boundary | hot | 4 | 63 | 6 | +151.33% | 0 | +75.64% | 0 | 0 |
| boundary | hot | 4 | 64 | 6 | +154.47% | 0 | +125.31% | 0 | 0 |
| boundary | hot | 4 | 65 | 6 | +155.15% | 0 | +77.47% | 0 | 0 |
| boundary | hot | 4 | 8191 | 6 | +81.50% | 0 | +70.26% | 0 | 0 |
| boundary | hot | 4 | 8192 | 6 | +80.79% | 0 | +89.48% | 0 | 0 |
| boundary | hot | 4 | 8193 | 6 | +78.14% | 0 | +70.18% | 0 | 0 |
| boundary | hot | 8 | 63 | 6 | +149.13% | 0 | +77.43% | 0 | 0 |
| boundary | hot | 8 | 64 | 6 | +153.47% | 0 | +125.94% | 0 | 0 |
| boundary | hot | 8 | 65 | 6 | +150.00% | 0 | +77.12% | 0 | 0 |
| boundary | hot | 8 | 8191 | 6 | -29.84% | 6 | -26.98% | 6 | 0 |
| boundary | hot | 8 | 8192 | 6 | -29.02% | 6 | -23.75% | 6 | 0 |
| boundary | hot | 8 | 8193 | 6 | -24.14% | 6 | -24.01% | 6 | 0 |
| boundary | hot | 16 | 63 | 6 | +152.48% | 0 | +77.20% | 0 | 0 |
| boundary | hot | 16 | 64 | 6 | +152.50% | 0 | +120.63% | 0 | 0 |
| boundary | hot | 16 | 65 | 6 | +152.41% | 0 | +76.57% | 0 | 0 |
| boundary | hot | 16 | 8191 | 6 | -29.99% | 6 | -26.41% | 6 | 0 |
| boundary | hot | 16 | 8192 | 6 | -29.86% | 6 | -24.31% | 6 | 0 |
| boundary | hot | 16 | 8193 | 6 | -28.99% | 6 | -25.40% | 6 | 0 |
| held_out | hot | 1 | 3073 | 6 | +38.57% | 0 | +7.28% | 0 | 0 |
| held_out | hot | 1 | 6145 | 6 | +32.20% | 0 | +7.29% | 0 | 0 |
| held_out | hot | 1 | 12289 | 6 | +35.03% | 0 | +28.86% | 0 | 0 |
| held_out | hot | 2 | 3073 | 6 | +26.65% | 0 | +5.19% | 0 | 0 |
| held_out | hot | 2 | 6145 | 6 | +28.91% | 0 | +23.70% | 0 | 0 |
| held_out | hot | 2 | 12289 | 6 | +66.63% | 0 | +58.23% | 0 | 0 |
| held_out | hot | 4 | 3073 | 6 | +33.96% | 0 | +18.91% | 0 | 0 |
| held_out | hot | 4 | 6145 | 6 | +76.83% | 0 | +67.32% | 0 | 0 |
| held_out | hot | 4 | 12289 | 6 | -41.75% | 6 | -38.83% | 6 | 0 |
| held_out | hot | 8 | 3073 | 6 | +83.22% | 0 | +72.54% | 0 | 0 |
| held_out | hot | 8 | 6145 | 6 | -36.04% | 6 | -36.01% | 6 | 0 |
| held_out | hot | 8 | 12289 | 6 | -20.71% | 6 | -19.73% | 6 | 0 |
| held_out | hot | 16 | 3073 | 6 | -35.19% | 6 | -35.85% | 6 | 0 |
| held_out | hot | 16 | 6145 | 6 | -28.53% | 6 | -28.52% | 6 | 0 |
| held_out | hot | 16 | 12289 | 6 | -28.95% | 6 | -27.09% | 6 | 0 |
| main | hot | 1 | 512 | 6 | +44.64% | 0 | +51.73% | 0 | 0 |
| main | hot | 1 | 2048 | 6 | +41.17% | 0 | +44.62% | 0 | 0 |
| main | hot | 1 | 8192 | 6 | +32.95% | 0 | +41.54% | 0 | 0 |
| main | hot | 1 | 16384 | 6 | +40.03% | 0 | +45.15% | 0 | 0 |
| main | hot | 2 | 512 | 6 | +46.96% | 0 | +84.35% | 0 | 0 |
| main | hot | 2 | 2048 | 6 | +37.49% | 0 | +46.31% | 0 | 0 |
| main | hot | 2 | 8192 | 6 | +34.10% | 0 | +46.05% | 0 | 0 |
| main | hot | 2 | 16384 | 6 | +85.18% | 0 | +87.39% | 0 | 0 |
| main | hot | 4 | 512 | 6 | +41.74% | 0 | +43.24% | 0 | 0 |
| main | hot | 4 | 2048 | 6 | +26.44% | 0 | +39.25% | 0 | 0 |
| main | hot | 4 | 8192 | 6 | +83.66% | 0 | +90.30% | 0 | 0 |
| main | hot | 4 | 16384 | 6 | -32.01% | 6 | -24.26% | 6 | 0 |
| main | hot | 8 | 512 | 6 | +45.99% | 0 | +84.43% | 0 | 0 |
| main | hot | 8 | 2048 | 6 | +36.98% | 0 | +50.49% | 0 | 0 |
| main | hot | 8 | 8192 | 6 | -29.07% | 6 | -23.54% | 6 | 0 |
| main | hot | 8 | 16384 | 6 | -20.89% | 6 | -17.78% | 6 | 0 |
| main | hot | 16 | 512 | 6 | +30.10% | 0 | +74.03% | 0 | 0 |
| main | hot | 16 | 2048 | 6 | +72.94% | 0 | +80.22% | 0 | 0 |
| main | hot | 16 | 8192 | 6 | -29.83% | 6 | -23.94% | 6 | 0 |
| main | hot | 16 | 16384 | 6 | -29.66% | 6 | -26.94% | 6 | 0 |
| ragged | hot | 2 | 65 | 6 | +151.72% | 0 | +77.78% | 0 | 0 |
| ragged | hot | 2 | 8193 | 6 | +42.64% | 0 | +60.86% | 0 | 0 |
| ragged | hot | 2 | 12289 | 6 | +57.25% | 0 | +66.26% | 0 | 0 |
| ragged | hot | 4 | 65 | 6 | +154.29% | 0 | +77.45% | 0 | 0 |
| ragged | hot | 4 | 8193 | 6 | +73.56% | 0 | +97.28% | 0 | 0 |
| ragged | hot | 4 | 12289 | 6 | -39.68% | 6 | -33.13% | 6 | 0 |
| ragged | hot | 8 | 65 | 6 | +153.82% | 0 | +77.27% | 0 | 0 |
| ragged | hot | 8 | 8193 | 6 | -33.03% | 6 | -26.85% | 6 | 0 |
| ragged | hot | 8 | 12289 | 6 | -11.20% | 6 | -8.92% | 6 | 0 |
| ragged | hot | 16 | 65 | 6 | +151.06% | 0 | +74.15% | 0 | 0 |
| ragged | hot | 16 | 8193 | 6 | -30.05% | 6 | -25.25% | 6 | 0 |
| ragged | hot | 16 | 12289 | 6 | -32.27% | 6 | -25.98% | 6 | 0 |
| working-set | rotating | 1 | 64 | 1 | +157.54% | 0 | +123.73% | 0 | 0 |
| working-set | rotating | 1 | 512 | 1 | +52.75% | 0 | +48.28% | 0 | 0 |
| working-set | rotating | 1 | 8192 | 1 | -3.44% | 1 | +11.89% | 0 | 0 |
| working-set | rotating | 8 | 8192 | 1 | -26.11% | 1 | -20.87% | 1 | 0 |

## Isolated profiling on ENV-01

The Nsight Systems column gives median µs per launch over ten pairs. The other columns come from separate Nsight Compute counter replays of one pair. Reads and writes are physical DRAM traffic. Fused append appears inside the attention launch. Registers are per thread, occupancy and SM throughput are percentages, spills count executed spill instructions.

| Case | KV | Phase | µs | Regs | Occ. | SM | Read MiB | Write MiB | Spills |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch1-short | BF16 | Append | 0.50 | 17 | 8.40 | 0.17 | 0.0037 | 0.0000 | 0 |
| batch1-short | BF16 | Attention | 3.90 | 128 | 8.39 | 2.90 | 0.5312 | 0.0000 | 0 |
| batch1-short | BF16 | Merge | 1.23 | 40 | 8.58 | 3.18 | 0.0308 | 0.0000 | 0 |
| batch1-short | PT | Append | 0.47 | 17 | 8.14 | 0.17 | 0.0037 | 0.0000 | 0 |
| batch1-short | PT | Grouped | 3.23 | 255 | 8.50 | 9.49 | 0.3330 | 0.0000 | 0 |
| batch1-short | PT | Merge | 0.70 | 36 | 8.10 | 2.25 | 0.0525 | 0.0000 | 0 |
| batch1-long | BF16 | Append | 0.50 | 17 | 8.13 | 0.17 | 0.0039 | 0.0000 | 0 |
| batch1-long | BF16 | Attention | 7.86 | 128 | 15.58 | 17.79 | 8.0320 | 0.0000 | 0 |
| batch1-long | BF16 | Merge | 1.52 | 40 | 7.46 | 3.80 | 0.1140 | 0.0000 | 0 |
| batch1-long | PT | Grouped | 13.77 | 255 | 14.11 | 47.57 | 4.2632 | 0.0198 | 0 |
| batch1-long | PT | Merge | 1.07 | 48 | 8.20 | 3.46 | 0.1987 | 0.0000 | 0 |
| batch8-long | BF16 | Append | 0.78 | 17 | 7.61 | 1.32 | 0.0105 | 0.0000 | 0 |
| batch8-long | BF16 | Attention | 187.99 | 128 | 14.98 | 24.29 | 64.0520 | 4.9331 | 0 |
| batch8-long | BF16 | Merge | 1.82 | 40 | 21.80 | 20.55 | 0.1140 | 0.0000 | 0 |
| batch8-long | PT | Append | 0.76 | 17 | 7.79 | 1.30 | 0.0107 | 0.0034 | 0 |
| batch8-long | PT | Grouped | 113.44 | 255 | 14.44 | 62.82 | 33.8247 | 9.5684 | 260832 |
| batch8-long | PT | Merge | 1.36 | 40 | 21.17 | 14.97 | 0.7737 | 0.0000 | 0 |
| sealing-boundary | BF16 | Append | 0.47 | 17 | 8.35 | 0.16 | 0.0076 | 0.0000 | 0 |
| sealing-boundary | BF16 | Attention | 3.17 | 128 | 8.23 | 0.61 | 0.0950 | 0.0000 | 0 |
| sealing-boundary | PT | Append | 0.47 | 17 | 8.42 | 0.17 | 0.0037 | 0.0000 | 0 |
| sealing-boundary | PT | Grouped | 2.43 | 255 | 8.19 | 1.16 | 0.1047 | 0.0000 | 0 |
| sealing-boundary | PT | Merge | 0.65 | 36 | 7.15 | 2.18 | 0.0525 | 0.0000 | 0 |
| sealing-boundary | PT | Seal | 3.26 | 112 | 8.29 | 1.67 | 0.1204 | 0.0330 | 0 |

[Counter records](../artifacts/v1.1/initial/profiles/counters.json) · [Timeline summaries](../artifacts/v1.1/initial/profiles/timeline.json) · [Compiled resources](../artifacts/v1.1/initial/profiles/kernel-resources.json)

## Profiling the complete step and the transformer

A separate PyTorch profiler pass samples two submissions, the penultimate ordinary step and the sealing step of each trajectory. The total sums CUDA operation times in the profile. It excludes host gaps and is sensitive to profiler overhead. The original column uses the pre-optimization runtime with the original schedule. GEMV includes kernels with gemv in their profiled names.

| Runtime | Scope | First visible | CUDA ops | Attention ms | Merge ms | Seal ms | GEMV ms | Sum ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | cache | 16385 | 149 | 23.214 | 0.000 | 0.096 | 0.000 | 23.370 |
| Original | cache | 8193 | 205 | 2.439 | 0.059 | 0.101 | 0.000 | 2.659 |
| Original | model | 16385 | 2263 | 23.282 | 0.000 | 0.104 | 16.842 | 42.130 |
| Original | model | 8193 | 2319 | 2.432 | 0.060 | 0.108 | 16.820 | 21.331 |
| Candidate | cache | 16385 | 205 | 2.112 | 0.093 | 0.101 | 0.000 | 2.369 |
| Candidate | cache | 8193 | 205 | 1.147 | 0.067 | 0.102 | 0.000 | 1.378 |
| Candidate | model | 16385 | 2317 | 1.880 | 0.100 | 0.112 | 16.842 | 20.874 |
| Candidate | model | 8193 | 2317 | 1.113 | 0.070 | 0.110 | 16.877 | 20.142 |
