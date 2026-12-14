# Benchmark method

Use the pinned [ENV-01](../README.md#benchmark-environment) environment and prepared assets from the project checkout.
Run GPU experiments sequentially. The run manifests record the project
revision, environment, input hashes, and resolved settings. The CSV files
summarize per-case measurements, and the JSONL files hold individual timing
rounds, functional results, and failures.

## Paired v1.1 measurements

The [frozen protocol](v11_protocol.md) defines the primary result. A case comprises a full trajectory. The v1.0 kernel suite had individual 6,145 and 12,289 fixtures. No v1.1 calibration used the held-out trajectories. Each full cache and model workload includes 64 positions, starting with the prompt's last token, finishing on a seal. Times use the synchronized wall duration of the entire loop divided by 64. CUDA event durations can include host launch gaps and are secondary. The cache input generator reuses a request's synthetic prefix across layers but allocates independent stores for every layer and generates fresh BF16 query, key and value inputs at each step. It skips only the unused prefill attention output. The warmup checks finiteness and records planning and fallback details, outside measured rounds.

The model trajectories sample offsets deterministically from WikiText validation. SmolLM2 re-encodes the decoded validation text with its own tokenizer. For each trajectory the runner prefills P − 1 tokens, feeds the prompt's final token and then feeds 63 known continuation IDs. Each of the 64 predictions includes an argmax transfer to the host. No text decoding or UI work is timed. A prediction hash can differ between precisions, while the validation trace hash must match. The final prediction need not occupy cache storage. This lets the last submitted position reach the model limit.

## Isolated kernel tests

See the [kernel experiments](kernel_tuning_v11.md) for calibration. The separate v1.0 search and its frozen profile remain archived. The isolated matrix uses preplanned FlashInfer BF16 tensor cores, a different boundary from the paired complete-step measurements.

Release timings use independent seeds 101, 2027, and 9001. The configured
cases cover batch sizes 1, 2, 4, 8, and 16, regular and irregular lengths,
page boundaries, both contiguous and randomized physical page order,
and a dedicated ragged suite. The held-out fixture uses a separate RNG
for page order so contiguous and permuted layouts share the exact same
Q/K/V values. Development tuning retains its original RNG draw order.
The untimed checks poison the intended write locations, verify the
BF16 append and compare sealed codes and scales exactly to the independent
CPU packer. The first and last replica receive these checks for rotating
cases. Each timed operation runs at least 50
warmup launches, followed by 30 rounds of 100 launches with CUDA events.
Round order alternates, and each event interval is complete before the
harness reads it. Reported units are microseconds per execution. The
summary reports a median, p95, and interquartile range. The paired speedup
interval bootstraps matched per-round baseline-to-candidate timing ratios.
Quick runs use the smaller settings recorded with their output.

Attention variants include preplanned FlashInfer BF16, custom BF16
paged decode, fused mixed decode with and without splits, and explicit
FP32 dequantization followed by dense attention. The mixed split timing
includes partial attention and merge. The combined operation includes
append, attention, and the seals indicated by the input lengths.
FlashInfer uses its unified BF16 pages and appends in place. The isolated
FlashInfer attention and combined timings begin with a ready plan.
Model timings include plan construction.

The harness prepares projections, cache areas, and output buffers before
timing. Explicit dequantization also preallocates the materialized K/V
history, logits, and probability buffers. Eager dispatch still creates
small host objects. CUDA event timing includes any idle time between
launches within the recorded interval.

The rotating suite cycles independent cache regions containing the same
logical histories. The number of regions makes the logical attention
payload exceed twice the reported GPU L2 size for either cache format.
When L2 is unavailable, the harness uses a disclosed 128 MiB target.
Reported attention working-set bytes reflect logical payload touched
across regions. Arena reservation and workspace appear separately.
Append, seal, and merge touch smaller operation-specific ranges, and
their records report those footprints. Split merge reuses the partial
buffer and measures merge alone.

Use a separate capture for profiling. Nsight Systems records CUDA, NVTX,
and host API activity around warmed steps. Nsight Compute collects
launch, occupancy, memory, and source-counter sections where the driver
permits hardware counters. The profile cases cover short batch-1
attention, long batch-1 attention, long batch-8 attention, and a sealing
boundary. Profiler overhead stays outside all reported benchmark timing. Nsight
Compute uses its default replay cache control. Hardware counter results
can therefore differ from hot-cache timing conditions. Reusing an export
requires a successful statistics import and the expected kernels.
The sealing profile also requires an actual pack launch.

## Integrated model latency

This 256-output test measures fixed generation workloads separately from the 64-step paired v1.1 experiment.

The two primary backends share one loaded BF16 Qwen2.5-1.5B-Instruct
model and the same non-attention runner. The trace manifest records saved
offsets into the locked WikiText validation token stream. Both backends
receive the same prompt and continuation token IDs, behavior at EOS is
disabled for this workload, and prompt prefill uses the same chunked MLP.

Each run prefills all prompt tokens up to the final token. The final
prompt token goes through single-token decode and predicts the first
of 256 outputs. The remaining 255 steps each feed the next saved
continuation token. The measured work is independent of differences
in the models' greedy output. The same-token workload covers batches
1, 2, 4, and 8 at 512, 2,048, and 8,192 prompt tokens, plus batch 1 at
16,384 tokens. There is one warmup and five measured runs per backend,
with backend order reversed every other round.

Time to first token starts before request admission and includes
sequential prefix prefill, cache writes, final prompt decode, planning,
and argmax. The benchmark synchronizes when it copies argmax token IDs
to the host. Decode median and p95 cover the 255 later steps. For each
step the raw records indicate how many pages sealed, so the summary can
report ordinary and sealing steps separately. Throughput divides the
number of outputs by model-run wall time including cleanup. Model loading,
cache pool initialization, and final text detokenization are outside
that interval. The run records model loading and pool initialization
separately.

Each backend receives sufficient page capacity for the admitted token
workload plus eight spare physical pages. The two page formats use their
own byte accounting. Preflight combines the cache pool, workspace,
a prefill temporary estimate, and configured headroom. If that sum
exceeds free device memory, the harness records the original case as
unsupported by the memory check.

## Equal-cache-budget admission

The capacity run uses a 512 MiB cache budget, eight available request
slots, and 8,192 prompt plus 256 continuation tokens per request. It
reserves requests one at a time using the production allocator. It then
runs the admitted workload using the corresponding prefix of the same
saved trace, with a warmup before measurement. Its throughput describes
the batch each cache can admit under that budget.

Cache reservations count page payload, scales, allocated BF16 tails
where applicable, and cache metadata, including unused reserved
storage. Live bytes reflect the active logical cache. The records keep
the cache reservation, live bytes, attention workspace, and PyTorch
allocated and reserved memory peaks in separate fields. PyTorch peaks
cover its allocator. The runs also query device free memory for admission
and omit the global device high-water mark.

## Quality

WikiText evaluation scores the locked 256-token ground-truth continuation
after each prepared prompt. The scoring loop uses final-prompt-token
replay and the same production single-token paths. It sums negative log
likelihood over scored tokens and exponentiates the mean. Paired
uncertainty resamples matched windows.

RULER evaluates the two locked synthetic retrieval tasks with the
upstream task scoring logic and the same paired inputs. Greedy decoding
uses the model's recorded EOS IDs and the fixed task output limit. Each
task and context report records paired score differences and checks the
BF16 baseline floor. These quality measurements answer a different
question from numerical comparisons against the same compressed cache.

## Commands

See [reproducing v1.1](../scripts/reproduction.md#inspecting-measurements) for the paired comparisons, bootstrap analysis and graph study.

```bash
python scripts/check_dispatch_v11.py
pageturn bench kernels --config configs/release.yaml
pageturn bench decode --config configs/release.yaml
pageturn bench capacity --cache-budget-mib 512
pageturn eval conditional-ppl --split test --include-fp8
pageturn eval retrieval --split test --include-fp8
python -m pageturn.bench.profile collect --tool both --run-dir artifacts/results/profiles/release
```
