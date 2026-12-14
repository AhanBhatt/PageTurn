# Model validation

## v1.1 arithmetic isolation

On [ENV-01](../README.md#benchmark-environment), all [18 adapter tests](../artifacts/v1.1/adapters/pytest.log)
passed. The **separate cross-kernel logit target remains unmet on both
checkpoints**. The original limits require both relative L2 at most 0.01 and
mean absolute error at most 0.02. The table reports the worst value of
each metric over a 126-token prompt and eight teacher-forced continuations.
The first decode predicts a token from the final prompt token. Each later
decode consumes the same saved input ID in every run.

| Model | Prefix attention | Decode attention | Worst relative L2 | Worst mean absolute | Worst maximum absolute | First differing residual layer at step 0 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen](../artifacts/v1.1/adapters/cross-kernel-qwen2.json) | SDPA | SDPA | 0 | 0 | 0 | None |
| Qwen | SDPA | FlashInfer | 0.01489 | 0.04742 | 0.23438 | 0 |
| Qwen | FlashInfer | SDPA | 0.02140 | 0.06371 | 0.25000 | 1 |
| Qwen | FlashInfer | FlashInfer | 0.04213 | 0.14300 | 0.34375 | 0 |
| [SmolLM2](../artifacts/v1.1/adapters/cross-kernel-llama.json) | SDPA | SDPA | 0 | 0 | 0 | None |
| SmolLM2 | SDPA | FlashInfer | 0.04423 | 0.09573 | 0.28320 | 0 |
| SmolLM2 | FlashInfer | SDPA | 0.03168 | 0.07330 | 0.43750 | 1 |
| SmolLM2 | FlashInfer | FlashInfer | 0.04482 | 0.09049 | 0.43750 | 0 |

All four paths use BF16 weights, real BF16 page construction and identical
positions. The reference is native Transformers SDPA with a separate dense
cache. Substituting FlashInfer for decode alone changes the first layer's
residual. Substituting it for prefill alone changes the next layer's residual.
Layer 0 projects its cached keys and values from the original embeddings.
Layer 1 sees the first prefill attention output. That timing is consistent
with differing finite-precision attention calculations propagating through
the model. These data do not identify a specific reduction or rounding
instruction responsible for the difference.

The [Qwen](../artifacts/v1.1/adapters/adapter-qwen2.json) and
[SmolLM2](../artifacts/v1.1/adapters/adapter-llama.json) controls also
match native model logits exactly with the same attention math and
independent cache construction. This isolates an arithmetic sensitivity
from a model-wiring failure on the tested inputs. The release preserves
the original exception and thresholds. Matching attention controls
cannot establish equivalence to native SDPA when the kernels differ.
Use the strict cross-kernel flag in the [reproduction workflow](../scripts/reproduction.md)
to make the original Qwen comparison a hard failure.

### Precision and boundary checks

Both adapters process the final legal position and reject one more
position for each of the BF16, FP8 and PageTurn INT8 caches. The ragged
test crosses two distinct sealing boundaries and compares every layer
with the FP32 oracle over the same stored bytes. The largest relative L2
was 0.0001761 for Qwen and 0.0005928 for SmolLM2. Reused FA2 plans
matched fresh plans bitwise for BF16 tensor-core and CUDA-core paths
and for FP8, including reordered batches and a step retry.

The real-projection FP8 check records the representable range before
clamping and compares each stored byte with an independent E4M3FN cast.
The [Qwen sample](../artifacts/v1.1/adapters/fp8-projections-qwen2.json)
clipped 3,170 of 924,672 key elements at magnitude 112 and no value elements.
Its largest key magnitude was 320. The
[SmolLM2 sample](../artifacts/v1.1/adapters/fp8-projections-llama.json)
clipped no key or value elements out of 1,320,960 of each. Both passed the
original FP8 same-cache attention check. Byte accuracy validates the
packing implementation. It does not remove clipping error or establish
model quality for arbitrary prompts.

### Rejected projection packing experiment

The [development ablation](../artifacts/v1.1/projections/paired.json)
combined Q/K/V into one BF16 linear operation and the MLP's gate and up
projections into another. The native modules pointed into the same packed
storage, so the experiment held only one set of weights. Packing took
116.3 ms once and temporarily allocated another 52.5 MiB. Live allocated
bytes returned to their original count.

Each row uses six alternating pairs on the same seeded synthetic token
stream drawn from the Qwen vocabulary. The first prediction is warmup for the decode interval. For the
remaining 31 steps, wall time includes input staging, model execution,
cache operations and the transfer of GPU argmax results to the host.
The ratio is the median of paired step-median ratios. Below 1 means
packing reduced latency. Intervals resample whole pairs 10,000 times
with seed 4105. The error columns compare all 32 predictions with the
unpacked runner on the same backend.

| Backend | Batch | Prompt | Packed / original latency, 95% interval | Worst relative L2 | Worst mean absolute |
| --- | ---: | ---: | ---: | ---: | ---: |
| FlashInfer BF16 | 1 | 2,049 | 0.944 [0.914, 0.960] | 0.02274 | 0.07503 |
| PageTurn INT8 | 1 | 2,049 | 0.955 [0.948, 0.966] | 0.01828 | 0.06149 |
| FlashInfer BF16 | 1 | 8,193 | 0.949 [0.926, 0.966] | 0.01634 | 0.05072 |
| PageTurn INT8 | 1 | 8,193 | 0.935 [0.914, 0.955] | 0.02091 | 0.07220 |
| FlashInfer BF16 | 4 | 8,193 | 1.014 [0.916, 1.097] | 0 | 0 |
| PageTurn INT8 | 4 | 8,193 | 0.983 [0.944, 1.012] | 0 | 0 |

Every batch-one comparison missed both original logit thresholds even
though the selected token IDs agreed. The batch-four comparisons
matched logits exactly, with intervals spanning equal latency.
Production keeps separate projections. The private experiment runner
remains available through `python scripts/profile_projections.py`.
The archived measurement predates the calibrated dispatch table. Its
[source revision](https://github.com/AhanBhatt/PageTurn/tree/e4ea82af5374df0b4bec099cd26b319d0d1d75ed)
and executable hashes identify the exact version measured.

## Historical v1.0 evidence

The model comparisons used the pinned Qwen2.5-1.5B-Instruct BF16
weights on ENV-01. They cover 16 fixed prompts from 1
through 512 tokens. Each run prefills the prompt prefix, feeds the final
prompt token through single-token decode, and then feeds 64 saved
continuation IDs one at a time. The comparison checks vocabulary
logits at the final prompt token and at every subsequent teacher-forced
step. The [model evidence](../artifacts/environment/model-integration.json)
includes the prompt and continuation IDs.

| Comparison | Worst relative L2 | Worst mean absolute error | Worst maximum absolute error |
| --- | ---: | ---: | ---: |
| Actual BF16 paged prefix, append and gather with SDPA vs original Hugging Face Qwen with native SDPA | 0 | 0 | 0 |
| Explicit runner with diagnostic dense SDPA vs original Hugging Face Qwen with native SDPA | 0 | 0 | 0 |
| Paged FlashInfer BF16 runner vs original Hugging Face Qwen with an independent cache and the same FlashInfer attention math | 0 | 0 | 0 |
| Paged FlashInfer BF16 runner vs original Hugging Face Qwen with native SDPA and the same prefix/final-token split | 0.04019745 | 0.12569846 | 0.5625 |
| First-token diagnostic using paged FlashInfer final-token replay vs an original native SDPA full-prompt forward | 0.03030759 | 0.08837494 | 0.3125 |

The [paged SDPA check](../artifacts/evidence/test-gpu/model_paged_sdpa_integration.json)
runs the production BF16 page allocator, prefix writes, in-place appends
and length publication. In this test only, a diagnostic gathers the valid
entries in logical order and computes native SDPA. Each of the 16 prompts
passed at the last prompt token and through 64 teacher-forced continuations.
Intermediate states at layers 0, 13 and 26 were checked at steps 0 and 64.
This gives a direct comparison against unmodified Hugging Face Qwen with
the same attention algorithm. [All logit checks](../artifacts/evidence/test-gpu/model-logit-gates.json)
retain the original bounds, including the failures across different kernels.

The [dense SDPA evidence](../artifacts/environment/model-dense-sdpa-integration.json)
checks the explicit runner's projections, rotary positions, residuals,
normalization, MLP, and LM head against the original model with the
same attention operation. The FlashInfer comparison uses original
Hugging Face Qwen execution and an independent native dense cache. Its
test adapter packs the dense history into temporary BF16 pages so
FlashInfer sees the same inputs under separate cache construction.
The bitwise agreement exercises the production BF16 page mapping,
in-place appends, and final-prompt-token replay independently of
cross-kernel numerical differences.

The prescribed native SDPA versus optimized paged FlashInfer gate
requires relative L2 at most 0.01 and mean absolute logit error at
most 0.02. The strict cross-kernel gate remains unmet. Every tested
prompt exceeded at least one bound at a measured step with the same
prompt split. The independent same-kernel tests isolate these
deviations to the differing attention paths and rule out a wiring
difference on the tested prompt recipes. The original numerical
bounds and the optimized production paths were retained.
[Per-prompt results](../artifacts/environment/model-integration.json)

The model-side seal test compares each of 28 attention layers with
the FP32 oracle using the exact 64 BF16 entries visible to the
current query. The worst relative L2 after BF16 rounding was
0.00001349 and the maximum absolute error was 0.00024414. Both model
backends also completed the same locked 32,512-token prompt and 256
output predictions with finite logits and zero live cache bytes
after release. At the final measured decode, FlashInfer used
939,495,424 live cache bytes and PageTurn used 492,630,024 bytes, a
47.56% reduction. The PageTurn run recorded the default non-split
kernel at all 256 steps because the context exceeded the tuned
buckets. [Maximum-length evidence](../artifacts/environment/model-maximum-length.json)

## Reproduction

In the pinned ENV-01 environment, download
the locked assets and prepare the deterministic WikiText traces. The
pytest output prints the paths to its model evidence JSON files.

```bash
source scripts/activate.sh
pageturn assets download
pageturn assets download --model smollm2 --model-only
pageturn data prepare --suite development
python -m pytest -q -s tests/gpu/test_model_integration.py tests/gpu/test_gpu_adapters.py \
  --basetemp /tmp/pageturn-model-validation
find /tmp/pageturn-model-validation -name '*.json' -print
```

## Device telemetry

The [benchmark method](benchmark_method.md) defines the measurement
boundaries. Integrated timing shares model weights, input IDs, forced
continuation IDs, and prefill across the two backends. Wall-clock token
timings include model operations, cache appends, sealing when required,
and synchronization at sampled-token transfer. FlashInfer's CPU planning contributes
to elapsed time. Generation records include per-step planning times
and fallback indices. In the separate paired v1.1 experiment, each trial
records plan and reuse counts and the final algorithm. Only the excluded
warmup records individual planning times and a fallback count.

The ordinary run records report PyTorch allocator peaks, live and
reserved cache bytes, and separately counted attention workspace.
Those fields give distinct views of memory usage. For a device-wide
view, wrap a run with the independent sampler.

```bash
python scripts/sample_device.py --gpu 0 --interval-ms 1000 -- \
  pageturn bench capacity --cache-budget-mib 512
```

The wrapper appends observations to `device-telemetry.jsonl` in the
result directory reported by PageTurn. It includes device memory in
MiB, power in watts, graphics, SM and memory clocks in MHz, utilization,
temperature, and receipt timestamps. The maximum observed memory
sample is a device-wide lower bound on the actual peak. Samples include
desktop and other GPU clients and may miss a short allocation between
polls. A field unavailable from the driver appears as JSON null. The
separate sampler can still affect timing through host and driver
activity. Label instrumented runs and use the same sampling setup for
any timed results compared with one another.
[NVIDIA sampling interface](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
