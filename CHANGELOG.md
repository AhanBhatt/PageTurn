# Changelog

## v1.1 · December 14, 2026

[Technical report](docs/technical_report.md) · [Measurement tables](docs/results_v11.md) · [Reproduction](scripts/reproduction.md)

- Separated the paged cache and attention code from model-specific adapters. Added a Python engine, CLI model selection and a validated Llama-family path for SmolLM2 alongside Qwen2. Both use BF16 weights. See [compatibility](docs/compatibility.md).
- Added grouped KV reuse, split selection through each model's context limit, selective append forwarding and capability-based dispatch. Kept sealing after attention. Reused valid FlashInfer plans and added a tuned fixed-split comparison.
- Published development sweeps, matching eager and CUDA Graph controls, FP8 comparisons and paired confidence intervals. Across the eight held-out Qwen cases on [ENV-01](README.md#benchmark-environment), final cache-step and model latency fell 8.51% and 0.96%. The 10% cache target did not reproduce. SmolLM2 model latency rose 0.86%.
- Recorded the [first measurements](docs/results_initial_v11.md) and resolved a verifier mismatch between binary stack and static local storage. The independent cross-kernel logit exception remains documented for both models. Fixed-scale FP8 exceeded the conditional perplexity target.
- Rebuilt the viewer around Explore, Compare and Evidence. Added live model selection, event playback, keyboard controls, a narrow layout, reduced motion, a [captioned recording](artifacts/demo/PageTurn-v1.1-demo.mp4) and source hashes.

## [v1.0.1](https://github.com/AhanBhatt/PageTurn/releases/tag/v1.0.1)

Added ragged Qwen integration checks, sampled device memory during the capacity experiment and improved clean Linux checkout validation. [Historical state](https://github.com/AhanBhatt/PageTurn/blob/v1.0.1/PROJECT_STATE.md)

## [v1.0](https://github.com/AhanBhatt/PageTurn/releases/tag/v1.0)

Introduced 64-token pages, a mutable BF16 tail, INT8 sealed history, Triton decode attention, the Qwen runner, a FlashInfer reference and the first benchmark and quality suite. [Historical measurements](artifacts/evidence)
