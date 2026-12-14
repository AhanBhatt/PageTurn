# PageTurn project state

The authoritative source is `D:\Projects\PageTurn`, mounted in Ubuntu as
`/mnt/d/Projects/PageTurn`. Work here takes precedence over the alternate
checkout location in the [original specification](docs/build_spec.md).
The upstream is [AhanBhatt/PageTurn](https://github.com/AhanBhatt/PageTurn).

## Verified foundation

Tests ran in WSL2 Ubuntu 24.04 on the NVIDIA GeForce RTX 5070 Laptop GPU,
SM120, with 8,151 MiB of reported device memory and 32 MiB of L2. The
Windows driver reported 610.74. The CUDA runtime in PyTorch is 13.0.
The installed compiler is nvcc 13.3.33. The runtime uses Python 3.12.3,
PyTorch 2.11.0+cu130, Triton 3.6.0, Transformers 4.57.1, and FlashInfer
0.7.7. See the [hardware check](artifacts/environment/doctor.json) and
[package lock](requirements.lock).

These commands ran from the project root in WSL.

```bash
cd /mnt/d/Projects/PageTurn
source scripts/activate.sh
python scripts/download_assets.py
pageturn doctor
pageturn data prepare --suite development
pageturn data prepare --suite release
pageturn test --suite cpu
python -m pytest -q -s tests/gpu/test_kernels.py
python -m pytest -q -s tests/gpu/test_model_integration.py
python -m pytest -q tests/gpu/test_flashinfer_fp8.py
python scripts/compare_flashinfer_decode.py
pageturn tune --config configs/tune.yaml
python -m pageturn.demo.trace
pageturn bench capacity --cache-budget-mib 512
pageturn demo --port 8000
```

- A separate fresh `PAGETURN_VENV=$HOME/.venvs/pageturn-repro bash scripts/bootstrap.sh`
  install reproduced the locked packages exactly. Its initial 17 CPU tests
  passed. The primary environment passed 21 CPU tests after viewer coverage.
- Model and dataset revisions were resolved through the upstream APIs.
  The 3,087,467,144-byte safetensors file matched the recorded upstream
  SHA-256. The RULER gitlink and checksums are pinned in
  [the asset manifest](artifacts/assets.json). The validation and test
  streams contain 262,337 and 299,078 tokens. We prepared 48 development
  and 384 final retrieval examples, retaining measured lengths and hashes.
- Doctor passed BF16 matmul, simple Triton, causal BF16 prefill, FlashInfer
  BF16 decode in both modes, E4M3FN decode, and native HF model generation
  on CUDA. All weights remained BF16 on one device.
- The first 37 kernel tests passed, including exact pack codes and scales,
  mixed attention through 32,768 tokens, split/merge and 100 reuse cycles.
  The optional FP8 storage test passed separately. See [numerics](docs/numerics.md).
- Nine integration tests passed across the full first run and an additional
  dense SDPA test. Over 16 saved prompts with 64 teacher-forced follow-ups
  each, both the [native SDPA wiring check](artifacts/environment/model-dense-sdpa-integration.json)
  and the [independent HF-cache FlashInfer check](artifacts/environment/model-integration.json)
  matched their respective same-math references bitwise.
- **Cross-kernel discrepancy remains.** Optimized FlashInfer versus native HF
  SDPA with matching prompt splits reached worst relative L2 0.04020 and
  mean absolute error 0.12570, above 0.01 and 0.02. The tests isolate
  runner wiring from changes in attention arithmetic. No threshold was
  relaxed. These results do not establish interchangeability of the two
  BF16 implementations.
- Both backends completed the identical 32,512-token prefix-plus-final-token
  prompt and 256 output predictions with finite logits. At the last input
  (32,767 cached tokens), live bytes were 939,495,424 BF16 and 492,630,024
  PageTurn. The 47.56% reduction applies to live KV storage. PyTorch peak
  allocation and the non-split fallback on all 256 PageTurn steps are in
  the [maximum-length record](artifacts/environment/model-maximum-length.json).
- The [initial batch-1 trace](artifacts/examples/initial-generation/generation.json)
  contains 106 prompt tokens, 96 greedy predictions, two decode seals,
  and zero live bytes after cleanup. Before the final prompt token it had
  105 cached tokens, one sealed page and 41 BF16 tail entries. Replay the
  exact prompt from its [run manifest](artifacts/examples/initial-generation/run.json).
- The [512 MiB capacity trial](artifacts/evidence/bench-capacity/summary.csv)
  admitted 2 FlashInfer BF16 requests versus 4 PageTurn requests. Each
  reserved 8,192 + 256 tokens. At those different batches, measured
  throughput was 73.06 versus 104.94 outputs/s and median step time was
  19.16 versus 23.25 ms. One warm-up and one measured execution per backend
  demonstrate admission and behavior. This is not an equal-batch speedup.

## Implementation decisions

See [architecture](docs/architecture.md) and [benchmark method](docs/benchmark_method.md).
Each physical page spans all 28 layers. The allocator excludes reserved but
unpublished pages from attention. Every layer attends to the just-appended
BF16 entry before sealing a full 64-token tail. Only then, once all layers
have run, does the engine publish the completed page and increment the
request length. Keys are post-RoPE. INT8 scales are FP32, per KV head and
channel for K, per KV head and token for V. Production decode dequantizes
in registers. The dense FP32 path is diagnostic.

The runner prefills exactly the first C−1 prompt tokens in BF16, then runs
the last token through the real decode path for prediction one. Both
backends share all non-attention layers, chunk prefill MLP work at 1,024
tokens, and compute logits only at decode. FlashInfer appends directly to
a unified BF16 arena and plans once per iteration. Its tensor-core mode
won the [development comparison](artifacts/environment/flashinfer-bf16-modes.json).
[Measured dispatch](configs/dispatch.json) covers specific SM120 batches
through 16,384 tokens and records non-split fallback outside the table.

## Held-out likelihood

`pageturn eval conditional-ppl --split test --include-fp8` finished all
168 evaluations, 56 per backend. The [per-window records](artifacts/evidence/eval-conditional-ppl)
include each prefix length and final-token replay state. Over 14,336 scored
tokens per backend, PageTurn relative conditional perplexity changes were
−0.012%, −0.121%, and +0.097% at 2,048, 8,192, and 16,384 tokens. All
three met the 2% target. The optional globally scaled FP8 path regressed
by 30.39%, 16.42%, and 31.61%. The [README](README.md) gives absolute
values and paired uncertainty. The offline audit recomputed the scores
and intervals directly from the raw data.

## Retrieval

`pageturn eval retrieval --split test --include-fp8` completed all
[1,152 runs](artifacts/evidence/eval-retrieval). PageTurn and BF16 both
scored 376 of 384 with no paired success changes. Two PageTurn token
sequences differed while still matching their official references.
Each BF16 cell cleared the 70% floor. The FP8 path scored 370 of 384,
including six net additional misses at 16K multi-key retrieval. The
audit reproduced all paired scores and intervals.

## Paired decode

`python scripts/sample_device.py --interval-ms 1000 -- pageturn bench decode --config configs/release.yaml`
completed the full repeated matrix. All 26 backend/shape pairs passed warmup
and five measured rounds. All 13 paired token traces fit without a memory
exception. The [raw records](artifacts/evidence/bench-decode) include
the first-prompt seal, three post-TTFT seals per request, plan cost and
actual fallback steps. This run began at `47fed1d` with pending retrieval
evidence in the working tree. The manifest includes implementation hashes.
At batch 1 and 8K, PageTurn used 121.72 MiB of live cache versus 230.97 MiB,
with a 19.36 ms median step versus 18.91 ms. The 16K regression was larger
because 255 of 256 steps used non-split fallback.

## Limits and remaining v1 checks

- One GPU, one stream, fixed requests, one model geometry. Cancellation is
  handled between iterations. No offload, prefix sharing, dynamic arrivals,
  model-weight quantization, or production serving integration.
- The vendor's minimal kernel downloader installs the SM120f provider.
  Its shim declares five extra architectures, so plain `pip check` reports
  those five omissions. `python scripts/check_environment.py` checks all
  locked versions and rejects any other dependency mismatch.
- Recorded timings from generation include tracing and startup. Release
  latency and quality results require separate runs. The unmodified HF
  comparison above remains a disclosed numerical limitation.
- [x] Locked bootstrap, downloaded assets and actual GPU smoke checks.
- [x] CPU and GPU cache, kernel, reuse, model and 32K checks.
- [x] Tuning, real generation, both recorded viewer presets and capacity.
- [x] Focused Compute Sanitizer memcheck and synccheck. All three selected boundary and ragged tests passed under both tools with zero errors.
- [x] Held-out conditional likelihood and paired window intervals.
- [x] RULER retrieval and paired intervals.
- [x] Integrated timing matrix with measured memory, plans, seals and device samples.
- [ ] Isolated timing matrix, ablations and profiling.
- [ ] Final release report, reproduction script, demo video, clean release tag.
