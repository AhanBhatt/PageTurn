![PageTurn – Compressed KV caching and GPU paged attention for LLM inference.](docs/media/banner.svg)

[![CPU validation](https://github.com/AhanBhatt/PageTurn/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/AhanBhatt/PageTurn/actions/workflows/cpu.yml) [![Release](https://img.shields.io/github/v/release/AhanBhatt/PageTurn?color=204ed3)](https://github.com/AhanBhatt/PageTurn/releases/latest) [![License](https://img.shields.io/badge/license-Apache%202.0-354559)](LICENSE)

A decoder keeps a key and a value for every token at every layer. Longer prompts leave less room for concurrent requests, and each new token has more history to read. PageTurn lets inference engineers measure how much of that memory and traffic they can save by compressing the history as it grows.

It includes a GPU cache library, a small model runner and a trace viewer. You can compare the same workload with FlashInfer, inspect the page that holds a particular token, or try a new attention schedule against an independent reference.

**With a 512 MiB cache budget, PageTurn fit four concurrent requests where BF16 fit two.** At equal batch sizes on eight held-out long-context workloads, the complete cache step took 8.51% less time in the final run. Full-model decode improved by 0.96%. The smaller model ran slightly slower.

[Technical report](docs/technical_report.md) · [Demo video](artifacts/demo/PageTurn-v1.1-demo.mp4) · [Captions](artifacts/demo/PageTurn-v1.1-demo.srt) · [Reproduction guide](scripts/reproduction.md)

## One page at a time

A request writes into a 64-token BF16 tail. When the last slot fills, attention still reads the full tail at its original precision. Only then does the layer seal it as INT8. The runtime publishes the page once every layer has finished. This order keeps the newest key and value at full precision and avoids repeatedly computing scales while a page is changing.

![Append the current row, attend to the page history, then seal a complete tail](docs/media/architecture.svg)

Keys use a separate scale per channel, values a separate scale per token. Triton reads the codes and scales directly. Queries that share a KV head can reuse a tile. For long contexts the GPU can divide the history among more blocks and merge their partial softmax results. More splits bring extra writes and a second launch, so the runtime chooses a measured schedule for each supported shape or generates a conservative one from the device capabilities.

The allocator reserves capacity at admission. This makes ownership and release simple but can waste space on short or cancelled requests. See the [cache layout and lifetime rules](docs/architecture.md), [numerics](docs/numerics.md) and [tuning experiments](docs/kernel_tuning_v11.md).

## Installation

Use a Linux environment with Python 3.12, Git, a C++ compiler and CUDA development tools. Native BF16 operations and the pinned FlashInfer build are required for model runs. The [tested setup](#benchmark-environment) is ENV-01. The [package lock](requirements.lock) and [model locks](docs/compatibility.md) identify the tested inputs.

```bash
git clone --recurse-submodules https://github.com/AhanBhatt/PageTurn.git
cd PageTurn
git checkout v1.1
bash scripts/bootstrap.sh
source scripts/activate.sh
pageturn assets download
pageturn assets download --model smollm2 --model-only
pageturn doctor
pageturn generate --model smollm2 --backend pageturn-int8 \
  --prompt "Explain why a GPU cache needs a page table." --max-new-tokens 128
```

The default download includes the Qwen checkpoint and evaluation assets. For the smaller example alone, use the second download command and skip the Qwen-based doctor. Change `--model` to `qwen` to use the longer context. The Python interface keeps weights and the arena resident across calls.

```python
from pageturn import PageTurn

engine = PageTurn.from_pretrained("smollm2", cache_budget_mib=256)
batch = engine.generate(["What is a KV cache?", "What is a page table?"], max_new_tokens=32)
print(*batch.texts, sep="\n")
print(batch.final_cache_stats["live_cache_bytes"])
```

| Pinned checkpoint | Adapter | Query / KV heads | Head dimension | Token limit |
| --- | --- | ---: | ---: | ---: |
| [Qwen2.5-1.5B-Instruct](artifacts/assets.json) | Qwen2 | 12 / 2 | 128 | 32,768 |
| [SmolLM2-360M-Instruct](artifacts/assets-smollm2.json) | Llama | 15 / 5 | 64 | 8,192 |

Both checkpoints use BF16 weights and grouped-query attention. The kernel tests also cover ordinary multi-head attention with synthetic inputs. The loader validates rotary settings and dimensions before allocating the cache. See the [compatibility matrix](docs/compatibility.md) for supported backends and explicit limits.

## Explore a real decode

Run `pageturn demo --port 8000` and open [the local viewer](http://127.0.0.1:8000). The bundled replays need no model download. Select **Live GPU** to generate locally with a downloaded checkpoint. A live run occupies the single worker, so close it before benchmarking.

![Recorded runtime events showing a BF16 tail filling and a new INT8 page appearing](docs/media/page-seal.gif)

**Explore** follows each request from admission through release. Pause or step with the arrow keys. Shift plus an arrow jumps to a sealing boundary. **Compare** aligns two runs by cached tokens. **Evidence** links timing and quality results to the measured workload.

| [Explore](docs/media/explore.png) | [Compare](docs/media/compare.png) | [Evidence](docs/media/evidence.png) |
| --- | --- | --- |
| ![Playback and physical pages](docs/media/explore.png) | ![Cache storage over time](docs/media/compare.png) | ![Measured workflow results](docs/media/evidence.png) |

[Mobile layout](docs/media/explore-mobile.png) · [Viewer controls](docs/atlas.md) · [Recording sources](artifacts/demo/PageTurn-v1.1-demo.sources.json)

## Measured results

The [predeclared comparison](docs/v11_protocol.md) uses eight long-context Qwen trajectories, 64 steps apiece. Each includes a seal. PageTurn stores completed pages as INT8 with a BF16 tail. The reference uses BF16 throughout. The chart uses the fastest measured FlashInfer mode per case, including a tuned 16-page split.

![Cache-step and model latency changes by batch and visible length with paired intervals](docs/media/latency.svg)

PageTurn had lower latency in six of eight cases for the cache and seven for the model. The geometric mean reduction was 8.51% for the cache (95% interval 6.75–9.91%) and 0.96% for the model (0.13–1.46%). The 10% cache target was met in the [first run](docs/results_initial_v11.md) at 13.15% but missed on repeat. At batch one starting at 6,145 tokens, both were slower. On the three SmolLM2 workloads, full-model latency increased by 0.86%. FlashInfer also won all seven repeated single-layer cases under both eager execution and CUDA Graphs.

![Live cache and peak allocator usage in the same batch-one workloads](docs/media/memory.svg)

The memory plot uses a separate 256-output study. With a 16,384-token prompt, live KV fell from 455.0 to 239.0 MiB. Peak PyTorch allocation fell from 3,871.7 to 3,528.5 MiB. Weights and other allocations still occupy most of the memory. The [report](docs/results_v11.md) also lists sampled device-wide usage.

Under the 512 MiB cache budget, four requests delivered 124.28 output tokens/s versus 77.54 for two BF16 requests. Each used an 8,192-token prompt and 256 outputs. This comparison measures the benefit of admitting a larger batch.

For Qwen, conditional continuation perplexity increased by at most 0.165% over BF16 on the three WikiText contexts. The two caches agreed on correctness for all 384 examples in the RULER retrieval subset. Fixed-scale FP8 was often fast but increased perplexity by 16.4–31.6%.

The separate BF16 comparison against native SDPA exceeded the original logit limits on both checkpoints. Matched-arithmetic controls passed. The [investigation](docs/model_validation.md) isolates the effects of prefill and decode arithmetic. The [full report](docs/technical_report.md) includes regressions, uncertainty, FP8 controls and the distinction between warm kernels and end-to-end throughput.

## Reproduce or contribute

The [clean-checkout workflow](scripts/reproduction.md) covers downloads, tests, sanitizers, quality, timing, profiling and recording. With the GPU and capture dependencies installed, run `bash scripts/reproduce_release.sh --v11 --reuse-env` in a fresh checkout. For a CPU-only review, run `python scripts/verify_v11.py` in the [CI environment](scripts/reproduction.md#cpu-ci-and-local-gpu-validation). The [v1.0 results](artifacts/evidence) remain separate.

Changes to cache semantics should include a boundary or lifetime test. Kernel changes should include a same-cache reference comparison and paired timings, with regressions visible. Run `python -m ruff check src scripts tests` and `python -m pytest -q tests/cpu` before submitting a pull request. Describe any missing GPU checks in the pull request.

The runner uses one device and a fixed batch with up to eight active requests. Continuous scheduling, prefix sharing, weight compression and host offload are outside the current scope. [Limitations](docs/limitations.md) · [Experiment log](docs/experiments.md) · [Changelog](CHANGELOG.md) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY.md)

## Benchmark environment

**ENV-01** uses an NVIDIA GeForce RTX 5070 Laptop GPU with 8 GB VRAM (8,151 MiB reported), SM120 and 32 MiB L2, an AMD Ryzen AI 7 350 CPU and 32 GB system RAM. Tests ran in Ubuntu 24.04.3 LTS under WSL2, with NVIDIA driver 610.74, CUDA toolkit 13.3.33, Python 3.12.3, PyTorch 2.11.0+cu130, Triton 3.6.0, Transformers 4.57.1 and FlashInfer 0.7.7. Other machines may select different schedules. Performance and compatibility outside this setup remain unverified.
