# Kernel choices and experiments

## Development measurements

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
