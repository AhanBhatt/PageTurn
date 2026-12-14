# PageTurn

PageTurn is a single-GPU implementation of **paged attention over a mixed INT8 and BF16 KV cache** for Qwen2.5-1.5B-Instruct. It tests whether compressing completed pages can fit more concurrent requests on an 8 GB laptop GPU, and measures the cost in latency and model quality.

A 512 MiB cache budget admitted **four requests with PageTurn and two with FlashInfer BF16** on an RTX 5070 Laptop GPU. Each request reserved 8,192 input tokens and 256 outputs. At these different batch sizes, the median step took 23.25 ms and 19.16 ms respectively. The result establishes a capacity benefit. At equal batch sizes, PageTurn was slower at every tested 8K shape.

[Watch the 102-second demo](artifacts/demo/PageTurn-v1-demo.mp4) · [Captions](artifacts/demo/PageTurn-v1-demo.srt) · [Technical report](docs/technical_report.md) · [Verification record](PROJECT_STATE.md)

![One decode step at the page boundary](docs/architecture.svg)

## How it works

- The runner uses BF16 checkpoint weights on one GPU. Both backends prefill exactly the first C−1 tokens and decode the final prompt token to predict the first answer. Even that first answer reads any pages already compressed.
- Each 64-token page has a single physical ID across 28 layers. The [Triton packer](src/pageturn/kernels/seal.py) stores post-RoPE keys with one FP32 scale per KV head and channel. Values use one scale per KV head and token.
- The [mixed attention kernel](src/pageturn/kernels/decode.py) expands INT8 tiles in registers, combines them with the valid BF16 tail using FP32 online softmax, and optionally splits the page range across GPU programs. Only the [diagnostic oracle](src/pageturn/cache/reference.py) and the explicit materialization ablation expand full histories.
- The [BF16 control](src/pageturn/backends/flashinfer_bf16.py) uses FlashInfer with a unified paged arena, in-place writes, tensor cores selected on development shapes, and one plan per step reused across all layers. Integrated timings include planning.
- A fixed batch can contain 1, 2, 4, or 8 prompts with different lengths. The maximum total length is 32,768 tokens per request, subject to cache admission and available VRAM. Single-stream execution keeps page reuse ordered.

Read the [architecture](docs/architecture.md), [precision contract](docs/numerics.md), [model checks](docs/model_validation.md) and [benchmark method](docs/benchmark_method.md).

## Run it in WSL2

The tested setup uses Ubuntu 24.04, Python 3.12, CUDA toolkit 13.3 at `/usr/local/cuda`, a CUDA-capable Windows driver and the RTX 5070 Laptop GPU (SM120). Python packages are [locked](requirements.lock), including PyTorch 2.11.0+cu130, Triton 3.6.0, Transformers 4.57.1 and FlashInfer 0.7.7. The model and evaluation assets are [pinned](artifacts/assets.json). Allow space for a 3.09 GB checkpoint, CUDA wheels, kernel caches and prepared data. Use AC power and run the GPU jobs sequentially.

For a new checkout in an empty destination, run `git clone --recurse-submodules https://github.com/AhanBhatt/PageTurn.git /mnt/d/Projects/PageTurn`. For the existing checkout start here.

```bash
cd /mnt/d/Projects/PageTurn
bash scripts/bootstrap.sh
source scripts/activate.sh
pageturn assets download
pageturn doctor
pageturn generate --backend pageturn-int8 \
  --prompt "Explain why a GPU cache needs a page table." --max-new-tokens 128
pageturn demo --port 8000
```

Open [the cache explorer](http://127.0.0.1:8000). Play the recorded 63-token boundary trace, jump to a seal, or switch to the 8K replay. Comparison includes the 512 MiB trial. Live prompt loads the checkpoint in a single local worker. Stop the viewer before benchmarking if it has loaded GPU weights. The [batch-1 example](artifacts/examples/initial-generation/generation.json) is an actual run with 106 input tokens, 96 predictions and two decode seals.

The environment and compiler caches live in WSL. The source of truth for this installation is `D:\Projects\PageTurn`. The bootstrap uses the vendor's minimal SM120f kernel set. The package shim lists five other architectures, so raw `pip check` reports those absent dependencies. `python scripts/check_environment.py` validates every locked version and rejects unrelated conflicts.

## Measurements

The [technical report](docs/technical_report.md) includes all 13 integrated cases, 466 isolated cases, five ablations, paired quality intervals, and four [Nsight Systems captures](artifacts/evidence/profiles). PageTurn won 19 isolated attention comparisons and zero comparisons including append and any required seal. The [experiment log](docs/experiments.md) explains the dispatch choices.

| Experiment | FlashInfer BF16 | PageTurn INT8 |
| --- | ---: | ---: |
| Live KV at 32,767 cached tokens | 895.97 MiB | 469.81 MiB |
| Requests admitted under 512 MiB | 2 | 4 |
| Pool reserved at that budget | 511.00 MiB | 511.41 MiB |
| Median step at admitted batch | 19.16 ms | 23.25 ms |
| Aggregate output rate at admitted batch | 73.06/s | 104.94/s |

The [32K functional run](artifacts/environment/model-maximum-length.json) used 32,512 prompt tokens and 256 output predictions on the same saved trace. PageTurn used its non-split fallback above 16,384 visible tokens. **Live KV shrank by 47.56%** at the last input. This fraction excludes weights, workspace, inactive pool storage and allocator retention. The [capacity records](artifacts/evidence/bench-capacity) cover one measured run per backend after warmup. The [instrumented capacity repeat](artifacts/evidence/bench-capacity-sampled/telemetry.md) also records device-wide VRAM during each measured run.

### Same-token model performance

All 13 workloads fit on the laptop GPU. [The full matrix](artifacts/evidence/bench-decode/summary.csv) contains 130 measured runs. Each backend predicts 256 outputs using the same token IDs. Step medians exclude TTFT. Output rates include TTFT and cleanup. Memory is in MiB.

| Prompt | Batch | BF16 step | PT step | BF16 outputs/s | PT outputs/s | Live BF16 / PT | PT peak allocation change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 19.16 ms | 18.84 ms | 51.98 | 52.45 | 20.97 / 11.80 | -4.4% |
| 2,048 | 1 | 19.14 ms | 19.28 ms | 50.16 | 49.86 | 62.97 / 33.78 | -4.8% |
| 8,192 | 1 | 18.91 ms | 19.36 ms | 44.45 | 44.01 | 230.97 / 121.72 | -6.8% |
| 8,192 | 2 | 19.68 ms | 20.40 ms | 74.11 | 72.51 | 461.95 / 243.44 | -9.3% |
| 8,192 | 4 | 20.21 ms | 21.72 ms | 116.30 | 111.43 | 923.89 / 486.88 | -13.6% |
| 8,192 | 8 | 23.14 ms | 26.92 ms | 157.37 | 144.24 | 1,847.78 / 973.77 | -19.7% |
| 16,384 | 1 | 19.02 ms | 29.11 ms | 36.22 | 26.85 | 454.97 / 238.97 | -8.9% |

PageTurn improved aggregate throughput in two of the 13 cases. The differences in those two cases were under 1.3%. At batch 8 with 8,192 prompt tokens, peak PyTorch allocation fell 19.7% while median step time rose 16.3%. At 16,384 tokens the last prompt token used tuned split attention, then all 255 subsequent steps fell outside the tuning table. Median decode latency rose 53.0%. The results support a cache capacity tradeoff, with no general speedup claim.

### WikiText conditional continuation perplexity

These [paired test windows](artifacts/evidence/eval-conditional-ppl) score 14,336 ground-truth continuation tokens per backend. The 95% intervals use 10,000 paired window resamples. The percentages compare each candidate with FlashInfer BF16.

| Prompt | Windows | BF16 | PageTurn INT8 | INT8 change [95% CI] | FlashInfer FP8 | FP8 change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 32 | 7.9213 | 7.9204 | −0.012% [−0.106%, +0.079%] | 10.3283 | +30.39% |
| 8,192 | 16 | 6.6795 | 6.6714 | −0.121% [−0.248%, −0.002%] | 7.7759 | +16.42% |
| 16,384 | 8 | 8.7960 | 8.8045 | +0.097% [−0.037%, +0.242%] | 11.5764 | +31.61% |

PageTurn met the 2% target at every tested length. The optional E4M3FN path with fixed global scales missed it in every cell. This small subset measures conditional continuations only. It cannot establish general model quality.

### RULER retrieval subset with Qwen chat formatting

The [1,152 scored responses](artifacts/evidence/eval-retrieval) cover 384 prompts per backend. Counts use the official case-insensitive substring rule, greedy generation, EOS handling and at most 32 new tokens. Each budget includes the output allowance.

| Task | Budget | Actual input tokens | BF16 | PageTurn | FP8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| niah_single_1 | 2,048 | 1,843–1,851 | 64/64 | 64/64 | 64/64 |
| niah_single_1 | 8,192 | 7,411–8,013 | 64/64 | 64/64 | 64/64 |
| niah_single_1 | 16,384 | 16,195–16,203 | 64/64 | 64/64 | 64/64 |
| niah_multikey_2 | 2,048 | 1,742–1,870 | 64/64 | 64/64 | 63/64 |
| niah_multikey_2 | 8,192 | 7,924–8,010 | 61/64 | 61/64 | 62/64 |
| niah_multikey_2 | 16,384 | 15,615–16,206 | 59/64 | 59/64 | 53/64 |

PageTurn and BF16 scored **376/384** with identical per-prompt outcomes. Two generated token sequences differed. Every paired accuracy interval collapses to [0, 0] because the observed differences are all zero. This empirical bootstrap cannot bound the risk of failures on unseen prompts. FP8 lost seven BF16 successes and gained one on 16K multi-key retrieval, a net loss of six in 64 (−9.38 percentage points, paired 95% interval −17.19 to −1.56).

**Numerical limitation.** The explicit BF16 runner matched original Hugging Face execution bitwise with the same attention arithmetic. Optimized FlashInfer compared directly to native SDPA exceeded the proposed logit bounds. Worst relative L2 was 0.04020 and worst mean absolute error was 0.12570. The [validation report](docs/model_validation.md) separates these checks from quantization quality.

## Reproduce and inspect

```bash
source scripts/activate.sh
pageturn data prepare --suite development
pageturn data prepare --suite release
pageturn test --suite cpu
pageturn test --suite gpu
bash scripts/reproduce_release.sh --dry-run
bash scripts/reproduce_release.sh --reuse-env --preserve-dispatch --include-fp8
```

For a CPU-only check of the published measurements, run `python -m pageturn.verify_release --results artifacts/evidence`. The [recorded audit](artifacts/evidence/audit.json) reports `verified` with no missing or invalid checks. It reconciles 220 traced launches with 22 launches profiled for hardware counters across the four workloads. At batch 1 and 8,191 visible tokens, PageTurn attention read 4.25 MiB from DRAM versus 8.03 MiB for FlashInfer. The [measured counters](docs/technical_report.md#measured-hardware-counters) show zero executed register spills in these captures. Reduced traffic alone did not deliver lower latency.

The repository includes a CPU-only GitHub Actions workflow for lint, tests and the release evidence audit. The same commands run locally in an isolated Python 3.12 environment. See [CPU CI and local GPU validation](scripts/reproduction.md#cpu-ci-and-local-gpu-validation).

See the [reproduction guide](scripts/reproduction.md) for profiler requirements, output paths, strict cross-kernel checks, and optional retuning. Each invocation of the CLI prints a run directory with a manifest, raw JSONL, a CSV summary, a failure log and a Markdown report. The [offline audit](src/pageturn/verify_release.py) checks test coverage, timing rounds, seals, quality denominators and confidence intervals. Downloaded weights, raw datasets and temporary results stay outside Git.

Original code is licensed under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY.md) and the [original design specification](docs/build_spec.md). Continuous batching, shared prefixes, offload, weight quantization and production-engine integration are outside v1.
