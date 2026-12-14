# PageTurn v1.1 technical report

[Measurement tables](results_v11.md) · [Protocol](v11_protocol.md) · [Reproduction](../scripts/reproduction.md) · [Historical report](https://github.com/AhanBhatt/PageTurn/blob/v1.0.1/docs/technical_report.md)

On the eight held-out Qwen trajectories, compressed attention reduced **complete cache-step latency by 8.51%** and **full-model decode latency by 0.96%** in the final run relative to the fastest measured FlashInfer BF16 configuration. The final cache result missed the 10% target. The [first clean run](results_initial_v11.md) had cleared it at 13.15%, with a 1.06% model reduction. Neither number describes an isolated kernel, prefill or the benefit of fitting more requests into memory.

All results here refer to [ENV-01](../README.md#benchmark-environment). The [release candidate](https://github.com/AhanBhatt/PageTurn/commit/ee55800bdf2398fc00be06d82d60f9f1df28a0ca) used the pinned BF16 weights and the [validated geometry](compatibility.md) of each checkpoint. The measurements include slower cases, per-case uncertainty and FP8 controls. The cross-kernel logit discrepancy remains open.

## What changed

The [original implementation](../artifacts/v1.1/baseline/summary.json) lost every development workload in both timed scopes. Its dispatch table ended at 16,384 visible tokens. Above that point a long history suddenly ran in a single partition. At batch one starting at 16,385 the cache step took 12.36 ms against 1.97 ms for the faster original BF16 control. The [two-step profiler capture](../artifacts/v1.1/baseline/cache-pageturn-int8-16385.json) showed 23.21 ms of attention work across the two submissions.

The new schedule covers both checkpoint limits. Queries sharing one KV head can load each tile once. The kernel applies channel scales to queries and token scales to softmax weights, then uses compensated BF16 dot products and FP32 accumulation. Split blocks produce local softmax states, which a second kernel merges. The new profile spent about 1.99 ms in grouped attention and merge together in the [corresponding two-step capture](../artifacts/v1.1/results/comparison/cache-pageturn-int8-16385.json). Profiler sums show where time went. They include instrumentation effects and exclude gaps between launches.

We compared 1,888 schedules across three calibration rounds. The selected profile uses grouped loads in 61 of 65 buckets, channel blocking in ten and forwarded append in 24. Forwarding sends the newest row directly to its readers while a single owner writes it. Once attention and any merge are finished, a separate launch packs a full BF16 tail. Sealing inside a block could race other readers. The allocator publishes the page only after all layers finish. See [kernel development](kernel_tuning_v11.md), [cache ownership](architecture.md) and [numerical controls](numerics.md).

Packing the transformer's projections also reduced launch overhead in a separate experiment. Its batch-one logit errors exceeded the original tolerances, so we kept the same unpacked projections for every backend. The [experiment log](experiments.md) includes that rejection and the FlashInfer tuning sweep.

## Comparison design

We froze the [matrix](../configs/v11.json) before changing the runtime. Each of 16 cases has a synthetic all-layer cache trajectory and a real transformer trajectory. There are five Qwen development cases, eight Qwen held-out cases and three SmolLM2 compatibility cases. Each backend ran once for warmup and eight times for measurement in rotating, reversing order. All 1,440 [observations](../artifacts/v1.1/results/comparison/rounds.jsonl), including warmups, are available.

- **Cache step.** Starting with identical BF16 Q, K and V inputs, the eager loop plans the batch, updates metadata, appends and attends in every layer, merges partial states, seals full tails and commits lengths. Layers have distinct storage. The timer includes dispatch, transient allocation, workspace use and host launch costs. It excludes model projections, initial arena creation and prefix construction.
- **Model decode.** Both runners prefill the same prefix through the penultimate prompt token, then submit the final prompt token for the first prediction. They consume the same 63 continuation IDs from validation data and transfer all 64 argmax results to the host. Model weights, positions and input traces match. Changing precision can change predicted IDs. Forcing the continuation prevents those differences from changing the workload.
- **Controls.** FlashInfer BF16 ran with automatic CUDA-core and tensor-core planning plus a tensor-core split fixed at 16 pages. We selected the extra control on development data. The wrapper reuses FA2 plans only while their inputs remain valid. The timed path includes any necessary replan. The fixed-scale E4M3FN KV path is a separate lower-precision competitor.

Each trajectory finishes with a seal per request. We divide synchronized wall time by 64, compare mean times within each case and take the geometric mean of the PageTurn-to-fastest-BF16 ratios. Each of 10,000 bootstrap draws resamples paired rounds independently within each case and reselects the fastest BF16 mode. The 95% intervals describe round variation on this machine and these inputs. They do not quantify variation across devices, models or unseen prompts.

## Latency and regressions

![Latency differences on all eight held-out trajectories](media/latency.svg)

For the final run the 95% interval was 6.75% to 9.91% lower cache latency. Against just the two original BF16 configurations the point estimate was 9.73% lower. The model interval ranged from 0.13% to 1.46% lower. Six of eight cache and seven of eight model point estimates favored PageTurn. At batch one starting at 6,145 tokens, the cache step was 3.23% slower and model decode 6.25% slower.

We repeated the workflow after [fixing a profiler audit and a playback label](experiments.md#checking-stack-and-local-memory). The [first](../artifacts/v1.1/initial/comparison/provenance.json) and [final](../artifacts/v1.1/results/comparison/provenance.json) comparisons have identical input, driver-script and runtime fingerprints. The largest change was at 22,529 tokens. PageTurn went from 1.877 to 2.865 ms while the fastest BF16 mean went from 2.357 to 2.820 ms. A 20.40% gain became a 1.59% loss. All eight PageTurn rounds were slower than the first run's slowest round there. Both competitors also slowed at 17,409. The paired driver did not log simultaneous power and clock samples, so these observations do not establish the cause. Within-run intervals miss this variation. We keep the two runs separate and lead with the final one.

CUDA event intervals in these trajectories exceeded host elapsed times by about 9% at the median in both attempts. The source of this difference is unresolved. All paired latency claims use the prespecified synchronized host times. We report isolated event timings as measured, without using them to predict wall latency.

For the trajectory ending at 32,768, the cache step took 2.343 ms versus 3.062 ms, with FlashInfer FP8 faster still at 2.026 ms. Model decode took 18.556 ms versus 19.158 ms for BF16 and 17.984 ms for FP8. Matrix-vector products and the rest of the transformer still occupy much of the model step. The [longer generation workload](results_v11.md#fixed-qwen-generation-workloads) separately reports first-token time, subsequent median and p95 latency and throughput including prefill and cleanup.

SmolLM2 had 1.83% higher cache latency overall despite two lower point estimates. Model latency rose 0.86% with an interval from 0.33% to 1.77% higher and no winning point estimates. Sharing three query heads per KV head offers less reuse than sharing six. Other differences such as layer count and head dimension also changed. We did not isolate a single cause.

## Why the isolated results differ

The [466 fixtures](results_v11.md#isolated-qwen-kernel-suite) produced 5,358 operation measurements. Among 462 hot fixtures, dispatched attention beat the preplanned BF16 tensor-core median in 132. Combined append, attention, merge and any sealing won 133. Median PageTurn time across fixture ratios was 38.4% higher for attention and 47.5% higher for the combined operation. Among four rotating fixtures the respective counts were two and one. Those four examples are too few to establish a general working-set effect.

FlashInfer also won all seven [fixed-input single-layer cases](results_v11.md#static-one-layer-launch-ablation) with matched eager launches and all seven with matched CUDA Graphs. A preplanned repeatedly accessed layer can retain data close to the processor. The complete cache step walks separate layers and performs real metadata updates. The potential benefit of lower traffic grows with the working set, while unpacking and partial reductions add work. These results are consistent with that explanation. They do not isolate cache residency as the cause. Production decode remains eager.

In the [counter replays](results_v11.md#isolated-profiling-on-env-01), the batch-one long attention kernel read 4.26 MiB from DRAM against 8.03 MiB for FlashInfer BF16. At batch eight the corresponding reads were 33.82 and 64.05 MiB. Those figures cover the attention launches alone. The batch-eight grouped launch also executed 260,832 spill instructions and used 255 registers per thread. The binary has 240 bytes of stack per thread. The [resource audit](experiments.md#checking-stack-and-local-memory) separates stack size, static local storage and executed spills. The counter replay changes the cache conditions, so its bytes cannot stand in for total application traffic.

## Storage, capacity and VRAM

At the last position of the 32,768-token paired model run, live KV storage was **469.0 MiB versus 896.0 MiB**. Peak PyTorch allocation during decode was **3,440.8 MiB versus 3,989.0 MiB**. That peak includes weights, reserved buffers and scratch. It excludes prefix preparation and memory held outside PyTorch. The workspace alone differed by over 135 MiB. At other lengths a partially filled tail also changes the storage ratio.

![Batch-one memory in the separate 256-output study](media/memory.svg)

With a 512 MiB cache budget, PageTurn admitted four 8,192-token prompts with 256 predictions each. FlashInfer admitted two. The arenas reserved 511.41 and 511.00 MiB respectively. Median step time was 18.48 ms at four requests versus 18.88 ms at two. PageTurn delivered 124.28 output tokens/s against 77.54 for BF16. The higher admitted batch can amortize weight reads across more requests. When both backends handled four in the fixed generation test, their throughput was much closer at 124.54 and 121.96 tokens/s respectively.

The [device samples](results_v11.md#sampled-device-usage) are one-second observations over the entire benchmark process, including setup and other clients. Their maximum gives a lower bound on actual device-wide peak usage. The cache budget alone cannot predict this peak.

## Quality and numerical limits

The [held-out Qwen evaluation](results_v11.md#qwen-quality-on-held-out-test-inputs) used 56 WikiText windows and 14,336 scored tokens per backend. Conditional continuation perplexity rose by 0.010%, 0.023% and 0.165% at 2,048, 8,192 and 16,384 tokens. All three point estimates and paired upper bounds were below the 2% threshold. RULER single-key retrieval scored 64/64 at each budget. Multi-key retrieval scored 64/64, 61/64 and 59/64. PageTurn and BF16 agreed on correctness for every example. These limited tests say little about other tasks or SmolLM2 quality.

Fixed-scale FP8 passed same-cache checks but lost quality. Perplexity increased by 30.39%, 16.42% and 31.61%. At the longest multi-key budget FP8 answered 53/64 correctly, down 9.38 percentage points from BF16. In a separate real-projection sample 3,170 of 924,672 Qwen key elements exceeded the representable magnitude of 112. The observed maximum was 320. Clipping is a plausible contributor, but the experiment does not separate clipping from other rounding errors. Both runs produced identical quality summaries.

The [BF16 isolation study](model_validation.md) alternated SDPA and FlashInfer independently in prefill and decode. With matched attention arithmetic, the native SDPA and paged FlashInfer controls passed. Changing either attention implementation alone could move logits beyond the original bounds of 0.01 relative L2 and 0.02 mean absolute error. Both checkpoints retain this **unresolved cross-kernel exception**, which is present even without INT8. Passing same-cache and matched-arithmetic checks cannot establish equivalence across different attention implementations.

## Audit trail

The [clean-start receipt](../artifacts/v1.1/results/initial-status.txt) is deliberately empty. The [ledger](../artifacts/v1.1/results/reproduction-steps.tsv), [source revision](../artifacts/v1.1/results/commit.txt), [audit](../artifacts/v1.1/results/audit.json) and [portable hashes](../artifacts/v1.1/checksums.json) bind the results to the measured checkout. Host-specific binary traces remain local. [Original file hashes](../artifacts/v1.1/results/local-input-sha256.json) and extracted profiler tables identify their provenance. The [methodology](benchmark_method.md) documents independent timing boundaries, the [limitations](limitations.md) cover deployment and statistical scope, and [reproduction instructions](../scripts/reproduction.md) explain how to rerun or verify the records.
