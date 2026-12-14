# PageTurn v1.1

December 14, 2026 · [Public repository](https://github.com/AhanBhatt/PageTurn) · [Benchmark environment ENV-01](README.md#benchmark-environment)

The complete GPU workflow ran from [ee55800](https://github.com/AhanBhatt/PageTurn/commit/ee55800bdf2398fc00be06d82d60f9f1df28a0ca) with an [empty initial status](artifacts/v1.1/results/initial-status.txt). All [39 steps](artifacts/v1.1/results/reproduction-steps.tsv) passed. The publication commits add evidence, documentation, reporting, CPU checks and release media. The measured runtime, viewer sources and workload definitions are unchanged.

## What ships

Two [model adapters](docs/compatibility.md) validate Qwen2 and Llama-family configurations, retain BF16 weights and supply geometry and rotary positions to the shared runner. The [cache](docs/architecture.md) owns page reservations, slot lifetimes and 64-token BF16 tails. Layers append before attention and seal after attention. The prefill path leaves the final prompt token for the first decode. [Grouped attention](docs/kernel_tuning_v11.md) shares KV loads, with optional append forwarding and split softmax reduction. The capability check selects a measured schedule or a conservative fallback.

The [viewer](docs/atlas.md) includes Explore, Compare and Evidence, a single live worker and bundled replays. Desktop and narrow Chromium checks covered playback, boundary jumps, request release, keyboard interaction, cancellation, reduced motion and error states. [Live tests](artifacts/v1.1/results/live-worker.json) exercised both adapters and backends, overlap rejection and cancellation. The [recording](artifacts/demo/PageTurn-v1.1-demo.mp4) runs for 105.8 seconds. Its [manifest](artifacts/demo/PageTurn-v1.1-demo.sources.json) identifies the source events and rendered files.

## Verification

The authoritative working directory is `/mnt/d/Projects/PageTurn`. The clean clone is under `artifacts/results/v11-final`. The attempt directory there is `assets/reproduction-20261214T183326.009818745Z`. Both model and dataset downloads were reused offline after checking their pinned revisions and hashes. The [reproduction guide](scripts/reproduction.md) covers a fresh installation, capture dependencies and a CPU-only audit.

```bash
source scripts/activate.sh
bash scripts/reproduce_release.sh --v11 --reuse-env
```

The [audit](artifacts/v1.1/results/audit.json) verified 100 CPU and 92 GPU tests, zero errors in targeted [memcheck](artifacts/v1.1/results/sanitizer-memcheck.txt) and [synccheck](artifacts/v1.1/results/sanitizer-synccheck.txt), 466 kernel fixtures, 26 fixed model/backend workloads and both quality tasks. Four Nsight Systems and four Nsight Compute captures covered 230 timeline launches and 23 counter launches. The older tuning run linked for the historical verifier carries its original dirty-checkout warning. The v1.1 profile was independently reconstructed from 1,888 calibration measurements.

The [Qwen](artifacts/v1.1/results/generate/qwen/generation.json) and [SmolLM2](artifacts/v1.1/results/generate/smollm2/generation.json) CLI checks each produced 128 tokens through PageTurn, sealed pages and released all live bytes. The [maximum-length test](artifacts/v1.1/results/test-gpu/model_maximum_length.json) ran a 32,512-token Qwen prompt and 256 predictions with zero fallback steps. The last prediction left 511 sealed pages and 63 BF16 rows before release. The paired cache suite separately exercised the 32,768th submission. The README batch example, low-level runner example, 24-token CLI examples and loopback viewer were checked locally.

[GitHub CPU validation](https://github.com/AhanBhatt/PageTurn/actions/runs/49398070237) passed on a fresh checkout of the evidence and documentation. It verified both v1.1 runs, regenerated the report and plots, checked the media and audited historical results. Run these checks from the published checkout in the activated environment.

```bash
python -m ruff check src scripts tests
python -m pytest -q tests/cpu
python -m pageturn.verify_release --results artifacts/evidence
python scripts/verify_v11.py
python scripts/report_v11.py
python scripts/figures_v11.py
python scripts/check_docs_v11.py --tracked
```

## Outcomes and limitations

- **Matched performance.** The [final comparison](docs/results_v11.md) includes 1,440 observations with all configurations represented. On the eight held-out Qwen trajectories the complete cache step took 8.51% less time than the fastest of three measured FlashInfer BF16 modes. The 95% interval was 6.75–9.91% lower. The 10% target did not reproduce. Full-model decode latency fell 0.96%. SmolLM2 model latency rose 0.86%. FlashInfer won all seven static single-layer cases under both matched launch modes.
- **Replication.** The [first run](docs/results_initial_v11.md) measured reductions of 13.15% and 1.06% on Qwen. It failed a profiler audit because stack and static local storage were compared directly. The [investigation](docs/experiments.md#checking-stack-and-local-memory) preserves the failed ledger, binary evidence and corrected audit. The full workflow was repeated after fixing the verifier and a page label. A difference between event and host intervals and run-to-run latency variation remain unexplained.
- **Memory.** The 512 MiB budget admitted four PageTurn requests at 124.28 outputs/s versus two BF16 requests at 77.54 outputs/s. With a 16,384-token prompt and 256 outputs at batch one, live KV measured 239.0 versus 455.0 MiB. Peak PyTorch allocation was 3,528.5 versus 3,871.7 MiB. The [technical report](docs/technical_report.md) distinguishes these from sampled device usage.
- **Quality.** Qwen conditional perplexity rose at most 0.165% over 14,336 scored continuation tokens per backend. RULER correctness matched BF16 on all 384 prompts. Fixed-scale FP8 exceeded the 2% perplexity target at every context. The [native SDPA versus FlashInfer logit target](docs/model_validation.md) remains unmet for both checkpoints. Matched-arithmetic controls passed without relaxing thresholds. Task quality was measured only for Qwen.
- **Scope.** Two pinned checkpoints, one device, fixed ragged batches up to eight and one owning stream. MHA coverage is synthetic. Other hardware, additional checkpoints and continuous scheduling remain unverified. Host-specific profiler binaries stay local with [original hashes](artifacts/v1.1/results/local-input-sha256.json). [Portable checksums](artifacts/v1.1/checksums.json) cover the published measurements.

The [original specification](docs/build_spec.md), [v1.0 evidence](artifacts/evidence) and [v1.0.1 state](https://github.com/AhanBhatt/PageTurn/blob/v1.0.1/PROJECT_STATE.md) remain available separately.
