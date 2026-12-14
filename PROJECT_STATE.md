# PageTurn v1.1 release candidate

December 14, 2026. The new runtime and presentation candidate is [d865516](https://github.com/AhanBhatt/PageTurn/commit/d8655161a50c8e595468733637b00341252c3c1f). The first reproduction finished with one audit failure. A second clean run at [ee55800](https://github.com/AhanBhatt/PageTurn/commit/ee55800bdf2398fc00be06d82d60f9f1df28a0ca) is underway. The [v1.0.1 state](https://github.com/AhanBhatt/PageTurn/blob/v1.0.1/PROJECT_STATE.md), [original specification](docs/build_spec.md) and [published v1.0 measurements](artifacts/evidence) remain available. ENV-01 identifies the benchmark environment.

## Verified before the clean run

- The [protocol and matrix](docs/v11_protocol.md) landed at cfb2f31. The [old runtime comparison](artifacts/v1.1/baseline/summary.json) ran at 3ac4bbc in an isolated clone. It includes 360 observations and 16 profiler tables. The old schedule lost all five development cases in both scopes. At 16,385 tokens the complete cache step took 12.36 ms compared with 1.97 ms for the faster FlashInfer BF16 mode.
- Both checkpoint downloads matched their locked hashes. [18 adapter tests](artifacts/v1.1/adapters/run.json) passed. The native SDPA versus FlashInfer logit exception remains open on both checkpoints. Fixed-scale FP8 clipped some Qwen keys. See [the isolation study](docs/model_validation.md).
- [1,888 calibration measurements](docs/kernel_tuning_v11.md) covered 65 buckets. All 61 kernel tests and two ragged integration tests passed on the selected schedules. FlashInfer won all seven static one-layer cases under both matched execution modes. The full-context dispatch check and sealing-boundary Nsight and counter imports passed.
- The [FlashInfer development sweep](artifacts/v1.1/tuning/flashinfer.json) selected an additional fixed split of 16 pages. The final comparison includes that control as well as the original two modes. [Packed projections](artifacts/v1.1/projections/paired.json) missed the batch-one logit thresholds and are excluded from production.
- 99 CPU tests passed locally. Desktop and narrow Chromium interaction checks passed with archival source events.

## First verification

The clean checkout is under `artifacts/results/v11-clean`. The receipt records an empty initial Git status and the full candidate SHA. Existing model and dataset downloads were copied, checked against their locks and reused offline. The command is `bash scripts/reproduce_release.sh --v11 --reuse-env`. The attempt ledger is under `assets/reproduction-20261214T153123.914860191Z` in that checkout. The outer log is `assets/rc-run.log`.

The clean run has passed all 99 CPU and 92 GPU tests, both sanitizer tools, both CLI generation checks, maximum-context dispatch reconstruction, profiler sampling, the paired matrix, bootstrap statistics and the graph ablation. The [1,440 paired observations](artifacts/v1.1/initial/comparison/rounds.jsonl) and [summary](artifacts/v1.1/initial/summary.json) cover all configurations without unsupported rows. Across the eight held-out Qwen workloads, mean latency by geometric ratio fell 13.15% for the cache and 1.06% for the model relative to the fastest of three BF16 modes. SmolLM2 full-model latency rose 0.93%. All seven warmed one-layer workloads favored FlashInfer in both launch modes. [Measured ratios and confidence intervals](artifacts/v1.1/initial/latency.svg).

All 466 isolated fixtures passed with 5,358 operation measurements. In 462 hot fixtures, PageTurn won 132 median comparisons against the preplanned BF16 tensor-core control for combined append, attention and any seal. Both backends completed all 13 fixed 256-output generation workloads. The 512 MiB capacity run admitted four requests at 124.07 outputs/s against two at 81.00 outputs/s with BF16. [Measured memory by prompt](docs/media/memory.svg) distinguishes live cache and peak PyTorch allocation.

## Remaining gates

The first run completed all quality, profiler, browser and video steps. The audit reported an invalid launch in batch8-long. The exact grouped kernel binary has STACK 240 and LOCAL 0. The previous check compared the driver's 240 local bytes per thread directly to the trace's zero static local bytes. A new capture of all 12 launch definitions matched their original binary digests and resource records. The updated audit verifies the separate binary fields, registers and Triton word counts. Rechecking the first captures with these dumps passed. The original ledger stays unchanged.

A released page count in the movie was also mislabelled. Regression checks after release and cancellation now pass. The [first evidence](docs/results_initial_v11.md) preserves the original ledger. No kernels, execution methods, benchmarks or thresholds changed between runs.

## Final candidate

The same workflow started in `artifacts/results/v11-final` with a clean initial receipt at `assets/reproduction-20261214T183326.009818745Z`. All 100 CPU and 92 GPU tests, both sanitizers, generation checks, dispatch verification, profiler sampling and paired measurements have passed. The [repeat](artifacts/v1.1/summary.json) measured 8.51% lower Qwen cache latency and 0.96% lower model latency. The 10% cache target did not reproduce. SmolLM2 was 0.86% slower on the full model. [Both runs](docs/experiments.md) are retained.

Finish the component matrices, quality, profiles and recording, then verify the complete ledger and portable evidence, media, examples, CI and release assets before publishing.
