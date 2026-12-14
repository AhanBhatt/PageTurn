# Model validation

The model comparisons used the pinned Qwen2.5-1.5B-Instruct BF16
weights on the RTX 5070 Laptop GPU. They cover 16 fixed prompts from 1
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

In the pinned WSL environment at `/mnt/d/Projects/PageTurn`, download
the locked assets and prepare the deterministic WikiText traces. The
pytest output prints the paths to its model evidence JSON files.

```bash
source scripts/activate.sh
pageturn assets download
pageturn data prepare --suite development
python -m pytest -q -s tests/gpu/test_model_integration.py \
  --basetemp /tmp/pageturn-model-validation
find /tmp/pageturn-model-validation -name 'model*.json' -print
```

## Device telemetry

The [benchmark method](benchmark_method.md) defines the measurement
boundaries. Integrated timing shares model weights, input IDs, forced
continuation IDs, and prefill across the two backends. Wall-clock token
timings include model operations, cache appends, sealing when required,
and synchronization at sampled-token transfer. FlashInfer's CPU
planning is included in elapsed time and recorded separately. Hardware
and software matching select tuned PageTurn buckets. The raw records
preserve the actual algorithm names and the exact step indices that
used default dispatch, including steps that cross the upper tuned
length.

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
polls. A field unavailable through WSL appears as JSON null. The
separate sampler can still affect timing through host and driver
activity. Label instrumented runs and use the same sampling setup for
any timed results compared with one another.
[NVIDIA sampling interface](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
