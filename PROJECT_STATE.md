# PageTurn v1.0 project state

Verified on December 13, 2026, Pacific time. The authoritative checkout is
`D:\Projects\PageTurn`, mounted at `/mnt/d/Projects/PageTurn` in Ubuntu
under WSL2. The [original specification](docs/build_spec.md) is a byte-for-byte
copy of `PageTurn_build_spec.md`. The checkout location follows the owner's
explicit request. The GitHub repository is [AhanBhatt/PageTurn](https://github.com/AhanBhatt/PageTurn).
The repository and both tagged releases are publicly accessible.

**Result.** PageTurn admitted four 8K requests under the same 512 MiB cache
budget that admitted two with FlashInfer BF16. With one 8K request on each backend,
live KV fell 47.3%, peak PyTorch allocation fell 6.8%, and the median
decode step took 2.4% longer. The benefit is capacity. Performance depends
on shape, and the cache saving does not extend to the BF16 weights.

[Technical report](docs/technical_report.md) · [Audit](artifacts/evidence/audit.json) ·
[Demo video](artifacts/demo/PageTurn-v1-demo.mp4) · [Captions](artifacts/demo/PageTurn-v1-demo.srt) ·
[Reproduction guide](scripts/reproduction.md)

## What ran

The [hardware check](artifacts/environment/doctor.json) identified an RTX
5070 Laptop GPU, SM120, 8,151 MiB of device memory, 32 MiB L2 and driver
610.74. The machine has 32 GB of system RAM. The tested setup uses Ubuntu
24.04, Python 3.12.3, nvcc 13.3.33, PyTorch 2.11.0+cu130, Triton 3.6.0,
Transformers 4.57.1 and FlashInfer 0.7.7.
The [dependency lock](requirements.lock) and [asset lock](artifacts/assets.json)
record the versions and file checksums. Compiler caches and Python environments
live inside WSL.

| Asset | Immutable revision |
| --- | --- |
| Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| WikiText-2 raw | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| NVIDIA RULER submodule | `db43f92ff634bbce1c33d1fb15858aec4bba509a` |

The model's 3,087,467,144-byte safetensors file matched its recorded SHA-256.
The WikiText validation and test streams contain 262,337 and 299,078 tokens.
The retrieval suite uses 48 development examples and 384 held-out examples.

## Design decisions

- **Page ownership.** Admission reserves a slot and a full request budget.
  One logical page maps to one physical ID across all 28 layers. Attention
  sees only published pages and the valid tail. Cancellation and completion
  release ownership on the engine stream. An idle pool retains its allocation.
- **Order at a boundary.** A layer appends the current K and V to its BF16
  tail, attends to all 64 entries when full, then packs that layer. After
  all layers finish, the runner publishes the page and commits the new
  length. No token attends to a prematurely quantized copy of its own tail.
- **Representation.** Post-RoPE keys have one FP32 scale per page, KV
  head and channel. Values have one per page, KV head and token. INT8 uses
  symmetric codes from −127 through 127. Triton expands tiles in registers
  and performs online softmax in FP32. Split contexts use an FP32 merge.
  Production decode never materializes a full dequantized history.
- **First prediction.** Causal prefill consumes exactly C−1 tokens. The
  final prompt token runs through one-token decode to generate prediction
  one. The runner chunks the prefill MLP at 1,024 tokens, uses BF16 weights
  throughout and shares non-attention operations between backends.
- **Control.** FlashInfer BF16 writes directly into its unified paged arena.
  It plans once per step across all layers. The faster tensor-core setting
  won the [development comparison](artifacts/environment/flashinfer-bf16-modes.json).
  Integrated results include planning, workspace, sealing and split work.
  The [dispatch table](configs/dispatch.json) records tuned choices through
  16,384 visible tokens. Unmatched shapes use the logged non-split path.

See [architecture](docs/architecture.md), [numerics](docs/numerics.md),
[model validation](docs/model_validation.md) and [measurement method](docs/benchmark_method.md).

## Verification and results

- [CPU tests](artifacts/evidence/test-cpu) passed 49 cases and
  [GPU tests](artifacts/evidence/test-gpu) passed 49, with no skips.
  Coverage includes exact packing, the FP32 oracle, the 63/64/65 and
  127/128/129 transitions, ragged and shuffled layouts, all supported split
  counts, held-out seeds, lengths through 32,768 and 100 cleanup cycles.
  [Memcheck](artifacts/environment/sanitizer-memcheck.txt) and
  [synccheck](artifacts/environment/sanitizer-synccheck.txt) each reported
  zero errors on three focused boundary and ragged tests.
- The [saved batch-1 run](artifacts/examples/initial-generation/generation.json)
  and the [independent checkout replay](artifacts/evidence/checkout-generation/generation.json)
  reproduced the same 96 greedy token IDs and two decode seals. Before
  final-token replay, 105 of 106 prompt tokens occupied one sealed page
  and 41 tail entries. Both runs finished with zero live cache bytes.
- On 16 fixed prompts with 64 teacher-forced follow-ups each, three matched
  attention controls had zero logit differences. They cover dense SDPA,
  actual BF16 pages with SDPA, and paged FlashInfer against HF Qwen with
  the same FlashInfer arithmetic and independent cache construction.
  Intermediate paged SDPA states matched at layers 0, 13 and 26.
- **Cross-kernel comparison failed.** Optimized FlashInfer versus native
  HF SDPA with the identical prompt split reached worst relative L2
  0.04019745 and mean absolute logit error 0.12569846, exceeding 0.01
  and 0.02. The [gate records](artifacts/evidence/test-gpu/model-logit-gates.json)
  retain the failures. The matched controls isolate runner correctness.
  The release workflow reports the additional comparison separately.
  `--strict-cross-kernel` makes it an exit-status gate. No tolerance changed.
- Both paths completed the [32K check](artifacts/environment/model-maximum-length.json)
  with 32,512 prompt tokens plus 256 predictions using the same token trace.
  Logits stayed finite and ownership returned to zero. At the last input,
  live KV was 895.97 MiB BF16 versus 469.81 MiB PageTurn, down 47.56%.
  All 256 PageTurn steps used non-split fallback. This establishes execution
  at the length limit. Quality measurements cover shorter inputs.

### Performance and quality

| Workload | FlashInfer BF16 | PageTurn INT8 |
| --- | ---: | ---: |
| 8K + 256, batch 1, live KV | 230.97 MiB | 121.72 MiB |
| 8K + 256, batch 1, median step | 18.91 ms | 19.36 ms |
| 8K + 256, batch 8, median step | 23.14 ms | 26.92 ms |
| 16K + 256, batch 1, median step | 19.02 ms | 29.11 ms |
| 512 MiB pool, admitted requests | 2 | 4 |
| Reserved pool at admitted batch | 511.00 MiB | 511.41 MiB |
| Admitted batch, median step | 19.16 ms | 23.25 ms |
| Admitted batch, aggregate output rate | 73.06/s | 104.94/s |
| Paired RULER successes | 376/384 | 376/384 |

The [capacity trial](artifacts/evidence/bench-capacity) measured each admitted
batch once after warmup. The batch sizes differ. The [same-token matrix](artifacts/evidence/bench-decode)
completed 13 shapes × 2 backends × 5 timed runs, with no unsupported cases.
At 8K every matched batch was slower with PageTurn. Batch 8 reduced peak
allocation by 19.7% and increased step latency by 16.3%. At 16K, 255
of 256 steps fell outside the tuning table and the median step rose 53.0%.

The [isolated matrix](artifacts/evidence/bench-kernels) completed 466 cases
and 5,358 measurements. PageTurn won 19 attention-only comparisons and
none of the combined append, attention and optional seal comparisons.
The [experiment log](docs/experiments.md) explains the split choices,
rotating sets and negative results. The default audit verified all four
[Nsight Systems and Compute workloads](artifacts/evidence/profiles),
220 timeline launches and 22 hardware-counter launches. The host owner
enabled counters after an initial permission failure. A stalled replay
was replaced with a successful full capture. At batch 1 and 8,191 visible
tokens, PageTurn attention read 4.25 MiB from DRAM versus 8.03 MiB for
FlashInfer. All captured kernels reported zero executed register spills.

- [WikiText-2 raw](artifacts/evidence/eval-conditional-ppl) used 56 test
  windows and 14,336 scored tokens per backend. Conditional perplexity
  changed by −0.012%, −0.121% and +0.097% at 2K, 8K and 16K. PageTurn
  met the 2% target at each length. See the [paired intervals](README.md#wikitext-conditional-continuation-perplexity).
- [RULER](artifacts/evidence/eval-retrieval) used two tasks, three length
  budgets and 64 examples per cell. BF16 and PageTurn had identical
  per-prompt success outcomes. Two output token sequences differed.
  Every BF16 cell exceeded the 70% floor. The zero observed difference
  does not bound risk on unseen prompts.
- Optional fixed-scale FlashInfer E4M3FN regressed by 30.39%, 16.42% and
  31.61% on conditional perplexity and scored 370/384 on retrieval. A
  [separate validation probe](artifacts/evidence/fp8-diagnostic.json)
  found both layer-0 key clipping and rounding error. These results
  apply to these particular scales and this checkpoint.
- The [viewer](http://127.0.0.1:8000) supports the recorded 63-token
  boundary, 8K and capacity presets plus live prompts. A [real worker test](artifacts/evidence/live-worker.json)
  exercised cancellation, HTTP 409 for overlap, subsequent generation
  and release. The silent H.264 walkthrough runs for 102 seconds at
  1280×720 and 24 fps. The [source digest list](artifacts/demo/PageTurn-v1-demo.sources.json)
  identifies the ten measured inputs. See [rendering instructions](docs/render_demo.md).

## Tested commands

These are the commands used across the runs, grouped by purpose. From a
new checkout, first follow the [bootstrap prerequisites](README.md#run-it-in-wsl2).
Run jobs sequentially and keep the live GPU worker idle during benchmarks.

```bash
cd /mnt/d/Projects/PageTurn
bash scripts/bootstrap.sh
source scripts/activate.sh
python scripts/check_environment.py
pageturn assets download
pageturn doctor
pageturn data prepare --suite development
pageturn data prepare --suite release
pageturn test --suite cpu
pageturn test --suite gpu
bash scripts/check_cuda_sanitizer.sh
```

Replay the same input as the saved batch-1 example.

```bash
prompt=$(python -c "import json; print(json.load(open('artifacts/examples/initial-generation/run.json'))['command'][5])")
pageturn generate --backend pageturn-int8 --prompt "$prompt" --max-new-tokens 96
```

The release benchmarks used the frozen dispatch. The first two commands
below rerun development measurements and can change that dispatch.

```bash
python scripts/compare_flashinfer_decode.py
pageturn tune --config configs/tune.yaml
python scripts/sample_device.py --interval-ms 1000 -- pageturn bench kernels --config configs/release.yaml
python scripts/sample_device.py --interval-ms 1000 -- pageturn bench decode --config configs/release.yaml
pageturn bench capacity --cache-budget-mib 512
pageturn eval conditional-ppl --split test --include-fp8
pageturn eval retrieval --split test --include-fp8
```

The two profilers ran separately on the same four cases. The wrapper
uses a fresh attempt directory. Existing profiler exports are imported
and checked before reuse. Historical log paths describe the collection
location. The archived inputs sit beside the profile manifest.

```bash
profile_dir=artifacts/results/profiles/reproduction
python -m pageturn.bench.profile collect --tool both --run-dir "$profile_dir"
python scripts/analyze_profiles.py --run-dir "$profile_dir"
python scripts/analyze_counters.py --run-dir "$profile_dir"
python scripts/kernel_resources.py --output "$profile_dir/kernel-resources.json"
python -m pageturn.demo.trace
python scripts/check_live_demo.py
python scripts/render_demo.py --output artifacts/results/PageTurn-v1-demo.mp4
pageturn report --results artifacts/evidence
python -m pageturn.verify_release --results artifacts/evidence
bash scripts/reproduce_release.sh --reuse-env --preserve-dispatch --include-fp8 --dry-run
pageturn demo --port 8000
```

## Reproducibility and remaining checklist

The [reproduction script](scripts/reproduce_release.sh) runs the suite and
writes a step ledger under `assets/reproduction-<UTC>`. Omit `--dry-run`
for a new full measurement. The archived measurements came from executing
the stages individually across development commits. The final combined
wrapper was checked with Bash syntax validation and dry runs. There was
no second full end-to-end timing and quality campaign.

A separate GitHub checkout under the ignored `artifacts/results` directory
used its own `$HOME/.venvs/pageturn-repro` environment. The locked install
passed the environment check. We reused the cached model and dataset,
verified the pinned files offline and repeated the real GPU generation
at `07c2e5f`. After fetching the release evidence, the independent checkout
passed 48 CPU tests and the default offline audit. It also regenerated
all 23 release input files with `pageturn data prepare --suite release`.
Each matched the original byte for byte. A second audit against the
rebuilt inputs matched the published JSON. The technical report also
regenerated byte for byte. FFmpeg decoded all 2,448 frames and all ten input
hashes matched. The environment check allows only the vendor minimal
installer's five omitted, non-target GPU kernel packages. Plain `pip check`
reports those omissions. The tests retain upstream deprecation warnings.

**Provenance.** The [published audit](artifacts/evidence/audit.json)
reports `verified` with no missing or invalid evidence. It checks the
measurement records, including the unsuccessful cross-kernel comparison
and optional FP8 results. Four manifests record local changes at run
start, for tuning (`121b425`), capacity (`95c51f7`), conditional likelihood
(`04d0d63`) and integrated decode (`47fed1d`). The original manifests
retain these flags and the run-specific software versions. The early
tuning and capacity records predate some later provenance fields.
The capacity run also predates the independent device sampler.
Treat its allocator peaks separately from device-wide utilization.

- [x] Pinned assets and environment, GPU doctor, exact packing and cache lifecycle.
- [x] BF16 controls, compressed Qwen generation, FP32 oracle, sanitizer and 32K checks.
- [x] Frozen tuning, held-out timings, all ablations, capacity and both quality suites.
- [x] All four workloads under both Nsight tools, with measured counters and archived captures.
- [x] Live and recorded demo, captioned video, technical report and independent checkout verification.
- [x] Versioned source and evidence in the [v1.0 release](https://github.com/AhanBhatt/PageTurn/releases/tag/v1.0).

The measured limitations remain open research questions. In particular,
the optimized BF16 backends exceed the direct cross-kernel logit target,
the fixed-scale FP8 control misses the quality target, and long-context
decode needs more work to compete on latency. No pending core implementation
item depends on those outcomes. Fixed batches of 1, 2, 4 or 8 requests,
one model geometry, one stream and one GPU define the supported scope.
Continuous scheduling, shared prefixes, CPU offload, INT4, CUDA Graphs and
production engine integration remain outside v1. See [limitations](docs/limitations.md).

## v1.0.1 follow-up verification

- A clean Linux CPU-only checkout passed 49 tests, lint and the default
  offline audit. The [CPU workflow](.github/workflows/cpu.yml) runs the
  same gates. GitHub's hosted jobs stopped before runner assignment and
  reported a payment or spending-limit restriction. The workflow has a
  manual route for an isolated runner registered to this repository for
  one job. See the [Actions history](https://github.com/AhanBhatt/PageTurn/actions/workflows/cpu.yml)
  and [local equivalents](scripts/reproduction.md#cpu-ci-and-local-gpu-validation).
- The 49-case GPU suite passed again on the RTX 5070 Laptop GPU. A later
  full repeat stopped during the teacher-forced BF16 comparison after
  making no visible progress for several minutes. Both targeted new
  [ragged model checks](artifacts/evidence/ragged-model-check) passed.
  They used 63, 64, 127 and 2,050 input tokens in a single batch per
  backend. PageTurn sealed one page on the first step and two on the
  second. Both backends finished with zero live cache bytes.
- A [sampled 512 MiB repeat](artifacts/evidence/bench-capacity-sampled/telemetry.md)
  again admitted four PageTurn requests and two FlashInfer BF16 requests.
  Measured device-wide peaks were 4,787 and 4,908 MiB, respectively.
  Those one-second samples include desktop activity and can miss brief
  peaks. The two batches execute different numbers of requests.
- Both Nsight outputs regenerated byte for byte from the four sets of raw
  captures. The [original recording](artifacts/demo/PageTurn-v1-demo.mp4)
  still references the frozen v1.0 measurements.
