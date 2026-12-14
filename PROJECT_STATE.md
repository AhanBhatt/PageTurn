# PageTurn v1.1 development state

December 14, 2026. The public [repository](https://github.com/AhanBhatt/PageTurn) is on main. The previous [release state](https://github.com/AhanBhatt/PageTurn/blob/v1.0.1/PROJECT_STATE.md), [original specification](docs/build_spec.md) and [published v1.0 evidence](artifacts/evidence) are preserved. ENV-01 is the reference machine described at the end of the README.

## Current work

The release is in progress. Commit cfb2f31 freezes the [matrix and estimators](docs/v11_protocol.md) before optimization. The fresh development comparison uses the runtime at 3ac4bbc in an isolated checkout. Commit 4845050 adds the paired driver and a CPU audit that checks ordering, validation hashes, coverage, memory and confidence intervals.

The first 64-position cache sweep measured 12.36 ms per step for the original mixed cache at batch 1 starting at 16,385 tokens. The faster of two BF16 configurations took 1.97 ms. A separate two-step profile shows a large increase in per-query attention time after leaving the old dispatch table. At 8K, BF16 matrix-vector products account for much of the full-model kernel time.

Commits 9e63f23 and 134c5db introduce model-specific configuration checks and rotations, geometry-driven cache allocation, extended scheduling, grouped attention, append forwarding, baseline plan reuse and graph experiments. The GitHub CPU workflow passed for 134c5db. The baseline and the candidates require separate GPU measurements.

## Release gates still open

- Finish development calibration and validate selected schedules, both adapters and the independent cross-kernel controls.
- Run the full clean-checkout workflow including quality, capacity, repeated model workloads, profiler counters and sanitizer checks.
- Archive the ledger, measured matrix and recording. Regenerate public charts and documentation from those measurements and verify offline on CPU.
- Publish v1.1 only after these checks. No experimental target is assumed.
