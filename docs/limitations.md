# Scope and limitations

## Supported configuration

- NVIDIA GeForce RTX 5070 Laptop GPU, 8,151 MiB reported VRAM, SM120,
  WSL2 Ubuntu 24.04, CUDA 13.0 runtime in PyTorch and CUDA 13.3 toolkit.
  The hardware fingerprint controls the tuning table. Other devices have
  no measured performance or correctness claim.
- Qwen2.5-1.5B-Instruct at the revision in the [asset lock](../artifacts/assets.json).
  All weights and activations use BF16. The Triton programs assume a
  head dimension of 128 and a 64-token page. Editing the configuration
  alone cannot retarget the model.
- One worker on one stream. Fixed batches of 1, 2, 4 or 8 prompt sequences
  with per-request lengths. Admission reserves the entire token budget
  up front. Cancellation takes effect between iterations. No continuous
  scheduling, prefix sharing, offload, training or CUDA Graphs.
- Total prompt plus requested continuation cannot exceed 32,768 tokens
  per request. The [longest functional run](../artifacts/environment/model-maximum-length.json)
  used batch 1, a 32,512-token prompt and 256 predictions. It exercised
  the non-split fallback on every step. Quality was measured at prompt
  lengths or total budgets through 16,384. A successful 32K execution
  establishes that the workload fits and completes.
- A 16-request isolated kernel case represents one layer. Full-model
  batches have an eight-slot limit. Each batch must also pass memory
  admission. The 512 MiB capacity trial imposes a cache-only budget
  and leaves space for weights, workspace and other GPU clients.

## Interpreting the measurements

- Live cache counts valid token data and their scales. Reserved cache
  includes all backing pages, scales, tails and GPU cache metadata.
  A pool can stay allocated after all live tokens have been released.
  Neither number alone describes the memory footprint of inference.
- A larger admitted batch can improve aggregate throughput while
  increasing time per step. The capacity run uses one measured pass
  per admitted batch. Use the repeated same-token suite for latency.
  TTFT includes sequential prefix construction. Traced generation has
  additional instrumentation and can include first-use overhead.
- FP32 comparison against the same stored integers isolates kernel
  arithmetic. [Cross-kernel logit differences](model_validation.md)
  between native HF SDPA and optimized FlashInfer exceed the specified
  bounds even without quantization.
- The small conditional likelihood set uses overlapping text contexts.
  Paired window intervals describe uncertainty under that resampling
  design. They do not imply general equivalence. The optional fixed-scale
  FlashInfer E4M3FN baseline regressed by 16–32% at these settings.
  These results apply only to this format and scale choice.
- RULER results cover two synthetic retrieval tasks in a Qwen chat
  template, with the upstream case-insensitive substring metric. A
  correct substring can occur in a longer or ambiguous answer. Prompt
  lengths are measured after wrapping. The nominal length is a budget.
  A weak BF16 baseline limits quality-preservation claims.
- GPU clocks, laptop thermals and other display work can change times.
  CUDA event timings of repeated eager operations include idle gaps
  inside the event range. Device-wide samples can miss brief peaks.
  Profiler replays are excluded from the performance numbers.

## Installation

The vendor's minimal FlashInfer installer omits five other GPU kernel
providers that its generic package declares. Plain `pip check` emits
those missing-provider warnings. The [lock check](../scripts/check_environment.py)
verifies all required pins and allows only those exact omissions.
The locked Starlette test client also emits a deprecation warning for
its current HTTP client interface. Runtime services bind only to loopback.

## Profiling on this Windows host

Nsight Systems captured the four prescribed cases. The
[timeline analysis](../artifacts/evidence/profiles/timeline.json)
pairs each kernel with its launch and NVTX range. The capture command
discards process environment variables. Original command paths in
`profile.json` refer to the collection folder. The archived logs,
reports and SQLite databases sit beside the manifest.

After the host owner enabled [NVIDIA counter access](https://developer.nvidia.com/ERR_NVGPUCTRPERM),
all four Nsight Compute workloads completed. One short-context replay
stalled during a FlashInfer merge while collecting additional counters.
That incomplete capture was set aside and the full case was rerun.
The [counter data](../artifacts/evidence/profiles/counters.json) include
one paired step per case. The [CUDA resource measurements](../artifacts/evidence/profiles/kernel-resources.json)
describe compiler allocations and theoretical occupancy ceilings.
Nsight Compute replays and flushes caches to collect different metrics.
Physical traffic can include other device activity, and a write that
stays in cache may produce zero observed DRAM writes during a launch.
Use the timed workload matrix for latency comparisons.
The [reproduction guide](../scripts/reproduction.md) explains how to
identify a [Windows driver permission restriction](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html#system-requirements)
on another host.
