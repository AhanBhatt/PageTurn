# Experiment log

## v1.1 development on ENV-01

The [frozen protocol](v11_protocol.md) predates the runtime changes. Measurements below distinguish a complete all-layer wall time from isolated CUDA timings. The [original runtime](../artifacts/v1.1/baseline/summary.json) used the prior schedule table. It selected a single partition as soon as the visible length exceeded 16,384. A separate [two-step profile](../artifacts/v1.1/baseline/cache-pageturn-int8-16385.json) measured 23.21 ms in attention alone. The [8K model trace](../artifacts/v1.1/baseline/model-pageturn-int8-8193.json) spent much of its device time on matrix-vector products, so an isolated kernel improvement could only address part of total latency.

| Development workload | Original PageTurn cache step | Faster BF16 cache step | PageTurn / BF16 model time |
| --- | ---: | ---: | ---: |
| B1, first visible 2,049 | 1.565 ms | 1.234 ms | 1.047× |
| B1, first visible 8,193 | 1.837 ms | 1.251 ms | 1.059× |
| B4, first visible 8,193 | 5.535 ms | 3.366 ms | 1.087× |
| B1, first visible 16,385 | 12.355 ms | 1.972 ms | 1.553× |
| B1, first visible 24,577 | 18.291 ms | 2.650 ms | 1.781× |

### Scheduling and arithmetic

The [three-round calibration](kernel_tuning_v11.md) first varied context splitting and KV reuse. Grouping let the queries for one KV head share loads. It also raised register pressure. A second sweep varied tiling, warp counts and channel blocking. The third compared forwarding a freshly appended row with a separate append. The selected profile retains changes only when measured improvements clear the selection rule. Sealing remains ordered after attention in its own kernel. Reusing a full tail for writes inside a reader block would require synchronization across blocks. A separate pack occurs only on page boundaries.

The [static CUDA Graph ablation](../artifacts/v1.1/tuning/graph.json) used the same input, plan lifetime, output checks and execution mode for each backend. FlashInfer won all seven isolated workloads in both modes. The production runner stays eager. These single-layer captures omit page-table changes and transformer work.

### Strengthening the controls

The [FlashInfer sweep](../artifacts/v1.1/tuning/flashinfer.json) ran six measured rounds after warmup on each development case. It validated final-layer attention against the independent FP32 reference at submissions 1, 2 and 64, using the original elementwise tolerances. Reusing a valid FA2 plan improved the overall result over unconditional replanning. Disabling splits lost substantial time at long contexts. Fixed splits of 16 pages led the sweep by geometric mean, 1.82% below automatic tensor-core splitting. The final experiment adds that competitor alongside both automatic modes. The release archives the original two-mode comparison separately.

Packing Q/K/V and gate/up projections together reduced launches. Four batch-one [development cases](../artifacts/v1.1/projections/paired.json) ran about 5–7% faster while missing the original logit thresholds. Both batch-four intervals included parity. The candidate remains available only as a [reproduction experiment](../scripts/profile_projections.py). The released model runner uses separate projections for every backend.

### First results on the held-out trajectories

The stronger control changed the Qwen cache-step reduction from 14.33% to 13.15%. Reselecting the fastest BF16 mode in each draw gave a 95% interval of 10.94% to 14.69% lower latency. The model reduction was 1.06%, with a paired interval of 0.46% to 1.39%. Both comparisons had seven lower point estimates out of eight. At B1 starting at 6,145, the cache step took 0.82% longer and the model took 1.74% longer. Those are [geometric mean ratios and per-case results](../artifacts/v1.1/initial/summary.json) over one environment and fixed inputs.

The SmolLM2 geometry behaves differently. Its three trajectories had 1.13% higher cache-step latency overall and 0.93% higher full-model latency. A group has three queries instead of six, so it offers less reuse per key/value read. More layers also change the number of launches. The experiment does not isolate either variable independently.

### Checking stack and local memory

The [first candidate](results_initial_v11.md) completed the full performance and quality matrix. The [last ledger entry](../artifacts/v1.1/initial/reproduction-steps.tsv) reported that the batch-eight grouped launch did not match its static resource record. We retained the original attempt and inspected the compiled kernel with [cuobjdump](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#resource-usage-information-res-usage). Its SHA-256 begins with `db46212443ee`. The binary listed 240 bytes of stack and zero static local bytes per thread. The [CUDA driver query](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html) returned 240 bytes, while the timeline's local-memory field contained zero. Nsight Compute also measured 260,832 spill instructions. A zero static allocation does not establish zero spill traffic.

A second [resource capture](../artifacts/v1.1/initial/profiles/checked-usage.json) matched every [original binary digest and launch field](../artifacts/v1.1/initial/profiles/kernel-resources.json). Across the twelve launch definitions, the trace matched the static local field and the driver matched the sum of local and stack storage. The revised verifier checks both equalities, the register count and the Triton word count. It still rejects mismatched resources. The [recheck](../artifacts/v1.1/initial/corrected-audit.json) used the original captures plus those binary dumps. The dirty tuning flag refers to the historical v1.0 calibration linked for backward compatibility. The [initial checkout](../artifacts/v1.1/initial/initial-status.txt) was clean.

A replay label also displayed a negative last page after all pages had been freed. We fixed that label and added browser assertions for released requests. We repeated the full workflow after these changes, with identical kernels, benchmarks, weights, thresholds and workload definitions. Both attempts remain available. We report each run separately to avoid selecting by outcome.

### Clean replication on the corrected candidate

The [final summary](../artifacts/v1.1/summary.json) shows an 8.51% reduction in complete cache time over the eight held-out trajectories. The 95% interval was 6.75–9.91% lower. The 10% target did not reproduce, including against the original two BF16 modes (9.73% lower). The full-model result was 0.96% lower with a 0.13–1.46% reduction interval. SmolLM2 took 1.83% longer on the cache and 0.86% longer on the model.

The paired provenance records match except for the commit. The largest change occurred at 22,529 visible tokens. Every PageTurn round took longer on repeat. The fastest BF16 mean also increased. We have no simultaneous device telemetry for those paired rounds to attribute the change to a particular hardware state. Retuning after observing these cases would compromise the held-out test. The frozen profile remains in use.

The [fresh static graph comparison](../artifacts/v1.1/results/graphs.json) again favored FlashInfer on every case. Repeating one layer can keep recently accessed KV in the device cache. Iterating over all layers reads separate physical regions and includes planning and commit costs. The combination changes the opportunity to benefit from lower storage traffic. The two measurements answer different performance questions.

## Historical v1.0 experiments

### Development measurements

The [seed-17 timing run](../artifacts/evidence/tune/run.json) recorded
revision `121b425` and a dirty working tree. The [frozen choices](../configs/dispatch.json)
and all [352 operation records](../artifacts/evidence/tune/raw.jsonl)
were committed in `be2b3c6`. These measurements used a hot one-layer
fixture, 50 warmups, seven rounds of 30 launches, randomized physical
pages and CUDA events. All values below are medians in microseconds.
The release matrix uses separate seeds and more rounds.

| Batch | Visible tokens | Best non-split | Best split including merge | FlashInfer CUDA cores | FlashInfer tensor cores |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 19.14 | 26.86 (2 splits) | 35.16 | 22.32 |
| 1 | 8,192 | 202.88 | 53.19 (16 splits) | 31.10 | 28.52 |
| 8 | 8,192 | 419.38 | 360.45 (16 splits) | 230.24 | 228.73 |

### Split every query

A single query-head program exposes little parallelism at batch 1.
Splitting a long history across programs lets more blocks run in parallel.
At 8,192 visible tokens, the best batch-1 split reduced the PageTurn
attention time by 74% relative to PageTurn non-split. It still trailed
FlashInfer BF16. At 512 tokens, even the fastest split increased the
PageTurn median by 40%. The extra launch and FP32 state traffic have
less work to amortize at short lengths. The dispatch table keeps a
single program per query head for the short batch-1 bucket.

### Rely on non-split at larger batches

Eight active requests offer more query heads to schedule. A simpler
non-split kernel might therefore avoid merge overhead at batch 8. On
the 8,192-token development case it was still slower than 16 splits.
The best split reduced latency by only 14%, much less than at batch 1.
The table selects schedules per batch and visible-length ceiling.
An unmatched shape or hardware fingerprint takes a validated non-split
path and records the step in the run trace.

### Keep CUDA-core FlashInfer as the control

This geometry has six queries per KV head. The [independent mode
comparison](../artifacts/environment/flashinfer-bf16-modes.json) measured
both supported settings over 16 shapes and found a geometric mean
speed ratio of 1.185 in favor of tensor cores. The development search
also preferred tensor cores overall. We retained the faster aggregate
choice for the baseline. FlashInfer plans once per model iteration and
shares that plan across layers. Isolated experiments use a ready plan.

### Numerical controls

With matched attention arithmetic the explicit BF16 runner and native
Qwen agree on saved teacher-forced inputs. Changing the attention
implementation alone can exceed the logit bounds. See [model
validation](model_validation.md) for the unsuccessful cross-kernel
comparison and the layer checks. The runner still uses FlashInfer
for the production BF16 control. The [conditional likelihood
evaluation](../artifacts/evidence/eval-conditional-ppl) uses that same
control to measure the effect of compression on the actual decode path.

### Held-out timing

[All 466 one-layer fixtures](../artifacts/evidence/bench-kernels)
completed with 5,358 operation records. The median paired ratio of
FlashInfer time to PageTurn attention time was 0.496 across the 120
regular cases. PageTurn won 18 of those attention comparisons. The
combined operation won **none of the 466** paired comparisons after
including append and every required seal. These are one-layer results.

On a random-layout 8,192-token fixture at batch 1 and seed 101, dispatch
took 53.65 µs including merge. Non-split PageTurn took 208.12 µs, explicit
FP32 materialization followed by dense attention took 131.41 µs, and
preplanned FlashInfer BF16 took 22.85 µs. Rotating 16 copies raised
FlashInfer to 35.16 µs while PageTurn measured 53.43 µs. The active
rotating payloads were 128.00 and 67.48 MiB respectively on ENV-01. Both workloads exceed twice L2 capacity. Reuse within a
launch or between variants can still occur.

The [full model matrix](../artifacts/evidence/bench-decode) places those
differences in context. At batch 1 and 8K, PageTurn's median step was
2.4% slower. Peak PyTorch allocation fell 6.8%, including the weights.
At batch 8 and 8K those changes became 16.3% slower and 19.7% less
allocated memory. Four decode steps per request sealed pages, one
during TTFT. Each median sealing measurement therefore pools just 15
post-TTFT batch steps. Small differences from ordinary-step latency
can be dominated by clock variation and host dispatch. The much larger
16K penalty coincides with dispatch crossing into the non-split path
after output one.

### Why fixed-scale FP8 regressed

The [validation-only probe](../artifacts/evidence/fp8-diagnostic.json)
used the frozen E4M3FN implementation after the held-out run. It
observed the original BF16 projections on three independent windows
at 2,048, 8,192 and 16,384 tokens, with eight decode steps apiece.
It retained the original global scales and the original test results.

- All 641,836 clipped key scalars came from layer 0. Keys reached an
  absolute value of 328 during prefill against an effective range of
  ±112. Only 12 value scalars clipped, in layers 26 and 27.
- Nine first-prediction probes at layers 0, 14 and 27 found zero stored
  FP8 byte mismatches. The largest relative L2 error between FA2 and
  the BF16-rounded FP32 oracle on the same stored codes was 0.00313.
- Holding queries fixed and comparing FP32 attention on the same
  projected inputs, clipping alone changed the layer-0 output by up to
  0.07090 relative L2. Rounding after clipping changed it by up to
  0.27458 relative L2 on the 8K probe. The effects use different
  denominators and cannot be added.

Both range and precision losses are visible before the FlashInfer
kernel runs. This diagnostic cannot assign a fraction of the final
perplexity regression to either one. Testing different scales would
be a new development experiment. The published comparison applies to
this exact fixed-scale implementation.

```bash
python scripts/diagnose_fp8.py --output artifacts/results/fp8-diagnostic.json
```

### Where the memory savings went

The [four hardware profiles](https://github.com/AhanBhatt/PageTurn/blob/v1.0.1/docs/technical_report.md#measured-hardware-counters)
pair each attention launch with the matching backend, shape and NVTX range.
The batch-1 short attention grid has only 12 blocks on ENV-01. Measured
occupancy was 8.41%. At 8,191 visible tokens, 16 splits expose 192 blocks,
and achieved occupancy rises to 26.14% against the compiled 33.3% ceiling.
At batch 8 it reaches 32.30%. All three kernels used 128 registers per
thread. Nsight Compute recorded zero executed register spills.

At batch 1 and 8,191 visible tokens, the PageTurn attention launch read
4,455,680 bytes from DRAM compared with 8,422,144 for FlashInfer. The
PageTurn launch used 37.23% of peak sustained SM throughput versus
16.29% for FlashInfer. In the separate Nsight Systems run its device
time was longer, 39.69 µs versus 8.08 µs before either merge. More
compute per byte and the extra split state traffic are plausible costs
of this implementation. A single replay cannot isolate the latency
contribution of each instruction or establish a bandwidth limit.

The 64-token trace also shows why the seal belongs inside combined
timings. The separate pack kernel took 3.29 µs versus 1.97 µs for
PageTurn attention itself. The full application amortizes that pack
over a page of appends, while the sealing token pays the entire cost.
