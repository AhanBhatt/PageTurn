# PageTurn: complete build specification

Prepared for Ahan Bhatt on December 13, 2026.

## 0. Project definition and status

**Build PageTurn, a single-GPU paged-attention backend that stores completed KV-cache pages as INT8, retains a mutable BF16 tail, and reads both directly inside a custom decode kernel. Integrate it into a real Qwen2.5-1.5B-Instruct decoder and publish reproducible correctness, memory, latency, and quality results on the RTX 5070 Laptop GPU.**

This document specifies work to implement. It is not an implementation, a tested installation receipt, or a report of achieved GPU performance. Commands beginning with `pageturn` define the CLI the project must provide. Performance and quality thresholds below are project targets, not measured results.

The project is deliberately bounded. Its central contribution is the cache representation, kernels, model integration, and evidence. The v1 runner supports fixed batches with varying sequence lengths; it is not a claim to replace a production continuous-batching engine.

### Fixed v1 choices

| Item | Decision |
| --- | --- |
| Target hardware | User's RTX 5070 Laptop GPU, previously specified as 8 GB VRAM; 32 GB system RAM |
| Execution environment | Ubuntu 24.04 inside WSL2; use the Linux filesystem for the working checkout |
| Working directory | `~/projects/PageTurn` inside WSL |
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Model revision | Resolve verified short revision `989aa79` to its full SHA once; record and reuse the full SHA |
| Model weights and activations | BF16; no model-weight quantization |
| Model geometry | 28 layers; hidden size 1536; 12 query heads; 2 KV heads; head dimension 128 |
| KV format | Completed pages: signed INT8. Live tail: BF16. Scales: FP32 |
| Page size | 64 tokens |
| Scale axes | K: one scale per page, KV head, channel. V: one scale per page, KV head, token |
| Execution | One CUDA stream; one engine worker owns mutation of cache state |
| Decode | One input token per active request per iteration |
| Batching | Fixed batches of 1, 2, 4, or 8 requests; sequential prefill, batched decode |
| Maximum supported total length | 32,768 tokens, including prompt and continuation, matching this checkpoint's configuration |
| Core evaluated prompt lengths | 512, 2,048, 8,192, and batch-1 16,384; one additional maximum-length functional check uses 32,512 |
| Performance continuation length | 256 tokens; EOS disabled only for the explicitly labeled fixed-length workload |
| Quality generation | Greedy decoding; model's recorded EOS configuration; task-specific maximum length |
| Default interactive cache budget | 1,024 MiB, subject to physical memory admission checks |
| Capacity demonstration budget | 512 MiB of cache storage; include cache payload, scales, tails, and cache metadata |
| Training | None required |
| Required data | Official model; WikiText-2 raw; two generated RULER retrieval tasks; seeded tensor and traffic cases |
| Required UI | A local trace viewer with actual page state, memory accounting, and latency results |
| License | Apache-2.0 for original project code; retain notices for reused code and dataset sources |

### Required release versus later work

**Required for v1.0:** correct quantization and paging; BF16 baseline; fused mixed-cache decode; split-context option; Qwen integration; variable-length fixed batches; cleanup; complete evaluation; demo; reproduction script; technical report.

**After v1.0:** shared prefix pages and partial-tail copy-on-write, continuous batching, CPU offload, INT4, CUDA Graph capture, additional model families, and a production-engine backend. These do not block the first finished release. Do not claim these features before implementing and testing them.

## 1. Research position and prior work

KIVI established that key and value caches have different useful quantization groupings. PageTurn borrows that observation but uses the explicit symmetric INT8 scheme in this document. It does not reproduce KIVI's exact 2-bit affine quantizer. Paging, residual full-precision cache regions, quantized attention, and prefix reuse already exist in the literature and serving libraries.

The defensible contribution is:

> A reproducible implementation of mixed INT8/BF16 paged decode attention for consumer SM120 hardware, including page transitions, actual model integration, strong baselines, and a documented memory/latency/quality tradeoff.

Read these before implementing:

1. [KIVI paper](https://proceedings.mlr.press/v235/liu24bz.html)
2. [KIVI implementation](https://github.com/jy-yuan/KIVI)
3. [FlashInfer KV layouts](https://docs.flashinfer.ai/tutorials/kv_layout.html)
4. [FlashInfer attention API](https://docs.flashinfer.ai/api/attention.html)
5. [Triton fused attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
6. [Qwen2 implementation pinned to Transformers 4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2/modeling_qwen2.py)

The tutorial is a source for online softmax and implementation structure. Do not copy datacenter-specific instructions under the assumption that all Blackwell GPUs support them. [NVIDIA's SM120 documentation](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms) explains the architectural distinction.

## 2. Environment and reproducibility

### 2.1 Host setup

1. Use Windows 11 with a current NVIDIA production driver compatible with the selected CUDA 13.0 runtime and tools.
2. Install or update WSL2 and Ubuntu 24.04.
3. Keep the checkout in `~/projects/PageTurn` inside WSL. Open it through VS Code Remote WSL.
4. Install the Linux CUDA toolkit and profiling tools using NVIDIA's WSL instructions. Use the toolkit package rather than a Linux display-driver installation inside WSL.
5. Enable GPU performance-counter access in NVIDIA Control Panel if Nsight Compute requests it.
6. Run performance measurements plugged into AC power, with a recorded laptop power profile and without another GPU workload running.

Sources: [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), [CUDA toolkit downloads](https://developer.nvidia.com/cuda-downloads), [Nsight Compute WSL requirements](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html).

Allow approximately 30 GB of free disk space as an initial working budget for environments, the model, compilation caches, and selected traces. Inspect disk use rather than downloading every optional kernel architecture or dataset.

### 2.2 Proposed starting software stack

Use Python 3.12, PyTorch 2.11.0 from the CUDA 13.0 wheel index, Transformers 4.57.1, and FlashInfer 0.7.7. Retain the Triton version resolved with PyTorch. Auxiliary Python packages are resolved once during bootstrap and then frozen.

These choices are source-verified package/interface targets. Their combined installation is **not yet tested on the laptop**. The environment is accepted only after `pageturn doctor` succeeds.

Initial shell commands, after WSL and the CUDA tools are available:

```bash
sudo apt update
sudo apt install -y git build-essential cmake ninja-build python3.12-venv python3-pip
mkdir -p ~/projects/PageTurn
cd ~/projects/PageTurn
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install torch==2.11.0 transformers==4.57.1 flashinfer-python==0.7.7 datasets huggingface_hub safetensors numpy scipy pandas matplotlib pyyaml fastapi uvicorn pytest build ruff wonderwords nltk tenacity tqdm
python -m nltk.downloader punkt punkt_tab
python -m pip check
flashinfer download-kernels --mode minimal
flashinfer show-config
```

Do not install a different Triton release independently. Do not install an unversioned `flashinfer-cubin` from PyPI; use FlashInfer's downloader to obtain matching binaries. If the dependency resolver reports an incompatibility, stop at this environment gate, record the conflict, and revise the smallest set of pins. Do not proceed with a silently substituted environment.

Once the smoke tests pass, save:

```bash
mkdir -p artifacts/environment
python -m pip freeze > requirements.lock
python -m pip inspect > artifacts/environment/pip-inspect.json
flashinfer show-config > artifacts/environment/flashinfer-config.txt
```

The lock records all resolved transitive packages. Bootstrap/reproduction scripts must preserve the CUDA wheel index and the FlashInfer binary-download procedure, not merely feed the lock into default PyPI.

Sources: [PyTorch version-specific installation](https://pytorch.org/get-started/previous-versions/), [FlashInfer installation](https://docs.flashinfer.ai/installation.html).

### 2.3 `pageturn doctor` contract

Implement a command that fails with a nonzero exit status if a required check fails. Download the locked model assets before running the full doctor command, because it includes a model-generation check. An optional `--kernels-only` mode may be used before that download. The full command must:

- Record OS, WSL kernel, Python, driver, CUDA runtime/toolkit, PyTorch, Triton, Transformers, FlashInfer, GPU name, compute capability, total/free VRAM, and available L2 information.
- Confirm that the target device is SM120. A different GPU can be permitted under an explicit portability mode, but its results are a separate hardware report.
- Run and verify a BF16 matrix multiplication.
- Compile and verify a simple Triton kernel.
- Execute BF16 prefill and paged decode with Qwen's `Hq=12,Hkv=2,D=128` geometry.
- Verify those operations against a short FP32 reference.
- Check both CUDA-core and tensor-core FlashInfer decode configurations where supported.
- Check an optional FP8 baseline independently and record unsupported configurations explicitly.
- Confirm that the intended model and a short generation fit without CPU model offload.
- Write `artifacts/environment/doctor.json` and the exact resolved package versions.

Mandatory BF16 operations must work before proceeding. Optional FP8 support may be unavailable; never silently use a BF16 result under an FP8 label.

## 3. Assets, revisions, and downloads

### 3.1 Required assets

| Asset | Exact source | Use |
| --- | --- | --- |
| Model and tokenizer | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Integrated inference and quality tests |
| Model configuration | [config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json) | Validate the supported geometry and positional settings |
| WikiText | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), configuration `wikitext-2-raw-v1` | Conditional continuation likelihood |
| RULER | [NVIDIA/RULER](https://github.com/NVIDIA/RULER) | Synthetic retrieval data and official scoring |
| Tensor cases | Generated by project code from recorded seeds | Numerical correctness and isolated performance |
| Performance token traces | Derived deterministically from WikiText validation token IDs | Fixed-workload model benchmarks |

No fine-tuning or proprietary dataset is required.

### 3.2 Lock the Hugging Face revisions

The model's observed short revision is `989aa79`, and the WikiText dataset's observed short revision is `b08601e`. Resolve each to a full immutable SHA rather than inventing one. The download script must perform this once and then reuse the saved full hashes.

Core Python for `scripts/download_assets.py`:

```python
from pathlib import Path
import json
from huggingface_hub import HfApi, snapshot_download
from datasets import load_dataset

api = HfApi()
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
dataset_id = "Salesforce/wikitext"
manifest_path = Path("artifacts/assets.json")
manifest_path.parent.mkdir(parents=True, exist_ok=True)

if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
else:
    manifest = {
        "model_id": model_id,
        "model_revision": api.model_info(model_id, revision="989aa79").sha,
        "dataset_id": dataset_id,
        "dataset_revision": api.dataset_info(dataset_id, revision="b08601e").sha,
        "dataset_config": "wikitext-2-raw-v1",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

snapshot_download(
    model_id,
    revision=manifest["model_revision"],
    local_dir="assets/model",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
)
dataset = load_dataset(
    dataset_id,
    manifest["dataset_config"],
    revision=manifest["dataset_revision"],
)
dataset.save_to_disk("assets/wikitext2")
```

Implement explicit refresh behavior separately. A rerun must not silently replace the manifest with the current upstream `main`. Record SHA256 hashes for downloaded configuration/tokenizer files and each prepared token-ID file. If a partial download fails, retain the intended revision and resume it.

Model history: [revision source](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/commits/main). Dataset history: [revision source](https://huggingface.co/datasets/Salesforce/wikitext/commits/main).

### 3.3 Lock RULER

Add RULER as a Git submodule under `third_party/RULER`. The initial add resolves upstream once; commit the resulting gitlink before generating any dataset. That gitlink is the immutable RULER revision for the project. Record it and the synthetic task YAML hash in the asset manifest.

Use its generator and scoring logic. Do not modify task definitions to make the model appear better. The chosen HF-tokenizer synthetic generation path uses `wonderwords`, `nltk`, `tenacity`, `tqdm`, NumPy, PyYAML, and Transformers; bootstrap installs these and the NLTK tokenization resources. Avoid its legacy all-in-one Docker requirements, which can pull unrelated serving frameworks and NeMo. If generation needs an isolated environment because of a version conflict, record that environment separately.

Preserve notices for source code and data. Keep downloaded model weights and raw datasets out of the source repository. Publish generators, revisions, hashes, selected example IDs, and evaluation outputs.

## 4. Repository and component responsibilities

Use a Python package with `src/pageturn/` and a console entry point named `pageturn`.

| Path | Required responsibility |
| --- | --- |
| `pyproject.toml` | Package metadata, dependencies, CLI entry point, pytest configuration |
| `requirements.lock` | Resolved package versions after the environment gate |
| `src/pageturn/cli.py` | All commands specified later; argument validation and run-directory creation |
| `src/pageturn/doctor.py` | Environment and kernel smoke checks |
| `src/pageturn/model/loader.py` | Load official weights once; validate model configuration |
| `src/pageturn/model/qwen2_runner.py` | Explicit prefill and decode using reused HF modules |
| `src/pageturn/model/generation.py` | Greedy generation, teacher forcing, EOS handling, fixed batches |
| `src/pageturn/cache/page_pool.py` | Physical page reservation, ownership, release, byte accounting |
| `src/pageturn/cache/request_state.py` | Lengths, page tables, active slots, tail state |
| `src/pageturn/cache/quantization.py` | Exact reference quantization and format version |
| `src/pageturn/cache/reference.py` | Logical gather, dequantization, FP32 attention oracle |
| `src/pageturn/kernels/append.py` | BF16 tail append |
| `src/pageturn/kernels/seal.py` | INT8 pack and FP32 scale creation |
| `src/pageturn/kernels/decode.py` | Non-split paged attention |
| `src/pageturn/kernels/split_decode.py` | Partial softmax states over context partitions |
| `src/pageturn/kernels/merge.py` | Stable merge of partial states |
| `src/pageturn/backends/base.py` | Common backend contract |
| `src/pageturn/backends/flashinfer_bf16.py` | Strong BF16 paged baseline |
| `src/pageturn/backends/flashinfer_fp8.py` | Optional validated quantized baseline |
| `src/pageturn/backends/pageturn_int8.py` | PageTurn cache/kernel orchestration |
| `src/pageturn/bench/kernels.py` | Isolated operation benchmarks |
| `src/pageturn/bench/decode.py` | Same-runner model benchmarks |
| `src/pageturn/bench/memory.py` | Equal-workload and equal-cache-budget comparisons |
| `src/pageturn/bench/harness.py` | Warmup, events, repetitions, manifests, raw results |
| `src/pageturn/eval/conditional_ppl.py` | Teacher-forced continuation likelihood |
| `src/pageturn/eval/retrieval.py` | RULER subset execution and paired scoring |
| `src/pageturn/demo/server.py` | Local FastAPI endpoints and one GPU worker |
| `src/pageturn/demo/static/` | Plain HTML/CSS/JavaScript trace viewer; no separate frontend build required |
| `configs/model.yaml` | Frozen model and cache geometry |
| `configs/tune.yaml` | Development-only shape/search cases |
| `configs/release.yaml` | Frozen correctness, benchmark, and quality suite |
| `tests/cpu/` | Quantizer, allocator, state-machine, and dataset-manifest tests |
| `tests/gpu/` | Kernel, model, lifecycle, and memory checks |
| `scripts/download_assets.py` | Revision-locked downloads |
| `scripts/prepare_data.py` | Token windows, RULER wrapping, and trace generation |
| `scripts/reproduce_release.sh` | Run required gates and write the release report |
| `docs/architecture.md` | Tensor layouts and ownership model |
| `docs/numerics.md` | Quantization, online softmax, precision contracts |
| `docs/benchmark_method.md` | Baselines, timing, memory, and quality protocols |
| `docs/limitations.md` | Supported shapes/features and measured regressions |
| `THIRD_PARTY.md` | Sources, licenses, and attribution |
| `artifacts/` | Small manifests and representative outputs; large traces excluded from Git |

Choose Triton for the first kernels. CUDA C++ or CuTe is a later implementation option only if a measured bottleneck justifies it. This avoids maintaining multiple kernel languages before one path works.

## 5. Exact cache representation

Let:

```text
L = 28       number of transformer layers
P = 64       tokens per page
Hq = 12      query heads
Hkv = 2      KV heads
D = 128      head dimension
R = 8        maximum request slots
M = 512      logical pages per request at the 32,768-token limit
N            allocated physical page capacity
```

Allocate these tensors on the GPU:

| Tensor | Shape | Dtype |
| --- | --- | --- |
| `k_pages` | `[L,N,Hkv,P,D]` | INT8 |
| `v_pages` | `[L,N,Hkv,P,D]` | INT8 |
| `k_scales` | `[L,N,Hkv,D]` | FP32 |
| `v_scales` | `[L,N,Hkv,P]` | FP32 |
| `k_tail` | `[L,R,Hkv,P,D]` | BF16 |
| `v_tail` | `[L,R,Hkv,P,D]` | BF16 |
| `page_table` | `[R,M]` | INT32 |
| `sealed_page_count` | `[R]` | INT32 |
| `tail_length` | `[R]` | INT32 |
| `sequence_length` | `[R]` | INT32 |
| `active_slots` | `[R]`, with a separate active count | INT32 |

Use contiguous head dimension. A physical page ID identifies storage for the same logical token interval across every layer. The CPU allocator owns reservations; GPU metadata is updated through stream-ordered operations.

Keys in every format are **post-RoPE**. Values are unrotated. Position IDs derive from logical sequence lengths, never page IDs. Map query head `h` to KV head `h // 6`. Do not expand two cached KV heads into twelve stored copies.

### 5.1 Quantization equations

For a full page, work in FP32 and use signed integers from -127 through 127.

For keys:

\[
s^K_{h,d}=\max\left(\frac{\max_{0\le t<P}|K_{h,t,d}|}{127},10^{-8}\right)
\]

\[
q^K_{h,t,d}=\operatorname{clip}\left(\operatorname{roundEven}(K_{h,t,d}/s^K_{h,d}),-127,127\right).
\]

For values:

\[
s^V_{h,t}=\max\left(\frac{\max_{0\le d<D}|V_{h,t,d}|}{127},10^{-8}\right)
\]

\[
q^V_{h,t,d}=\operatorname{clip}\left(\operatorname{roundEven}(V_{h,t,d}/s^V_{h,t}),-127,127\right).
\]

`roundEven` means nearest integer with ties to even. Dequantize as `float32(q) * stored_float32_scale`. There is no zero point and no -128 code. Reject NaN/Inf in debug validation. An all-zero group has scale `1e-8` and all-zero codes.

The initial GPU packer must use correctly rounded FP32 division and the specified rounding rule. Approximate reciprocal optimizations can change codes near half-integer boundaries; treat them as a separately tested format/implementation change.

### 5.2 Exact memory arithmetic

One sealed page, one layer:

| Component | Bytes |
| --- | ---: |
| INT8 K | 16,384 |
| INT8 V | 16,384 |
| FP32 K scales | 1,024 |
| FP32 V scales | 512 |
| Total | **34,304** |
| Equivalent BF16 K+V | **65,536** |

The sealed-page storage ratio is `65,536 / 34,304 = 1.910447...`, a **47.65625% reduction** before tails and other allocations.

Across 28 layers, one sealed logical page costs **960,512 bytes**, versus **1,835,008 bytes** for BF16. One allocated BF16 tail slot across all layers costs **1.75 MiB**. Eight tail slots cost **14 MiB**.

Derive `N` by integer division after subtracting tails and cache metadata from the configured cache budget. Keep attention scratch/workspace separately accounted and included in total device memory. The fixed cache-budget comparison must state this boundary and show workspace use alongside it.

Always report four distinct numbers:

1. Live logical cache bytes, including scales and valid tail entries.
2. Reserved cache-pool bytes, including unused pages, full allocated tails, and metadata.
3. PyTorch allocated and reserved device memory.
4. Overall peak device use when available, with the measurement method stated.

The model weights stay BF16. A 47.66% reduction in sealed cache bytes does not imply a 47.66% reduction in total VRAM.

## 6. Ownership, append, seal, and release

### 6.1 Admission

For v1, reserve each admitted request's worst-case page capacity using prompt length and the requested output limit. Reject an over-budget batch before launching model work. This bounds the implementation and prevents allocation failure halfway through a transformer step.

Keep reserved-but-unfilled pages separate from sealed usable pages. A kernel may read only the published sealed count and valid live-tail entries.

### 6.2 Core invariant

For committed state:

```text
sequence_length = sealed_page_count * 64 + tail_length
0 <= tail_length < 64
```

During an attention operation, the just-appended tail can temporarily contain 64 tokens. The metadata is committed after the step.

**The current token attends to its live tail in BF16. A newly full tail is sealed after that layer's attention. Future tokens see the sealed INT8 page.**

### 6.3 Decode step ordering

For every active request, snapshot its committed length as `step_position` before layer 0. Use that same position in all 28 layers.

For each layer:

1. Compute Q, K, and V using the original loaded projections, including biases.
2. Apply RoPE to Q and K using `step_position`.
3. Append K/V to the request's tail at the existing tail offset.
4. Run attention over published sealed pages plus the tail including the current token.
5. If the tail reached 64 entries, seal it into the pre-reserved physical page.
6. Continue with output projection, residual, norm, MLP, and residual.

After all layer operations are submitted in stream order:

- Publish any newly sealed page ID.
- Reset a full tail's length to zero; otherwise increment it.
- Increment request sequence length exactly once.

Do not increment request length inside each layer. The sampled next token is not cached until it is fed through the next iteration.

### 6.4 Release and cancellation

The single engine worker processes cancellation only at a documented iteration boundary. Previously submitted work finishes. Reuse released pages only through the same ordered CUDA stream or after an event proves prior use complete.

Never overwrite a host staging buffer while an asynchronous copy still references it. Keep reference lifetimes and staging buffers explicit.

Required allocator checks:

- No physical page is owned by two independent requests in v1.
- No active page appears on the free list.
- Reserved pages are returned exactly once.
- Cancelling or completing all requests returns live counts to zero, while a retained reusable pool may remain allocated.
- Reusing a request slot does not retain an earlier request's page table, length, or tail validity.

## 7. Attention kernels and numerical contract

### 7.1 Mathematical operation

Given one rotated query per request/head and the logical stored K/V history:

\[
z_t = (Q\cdot\widehat K_t)/\sqrt{128},\qquad
O = \frac{\sum_t e^{z_t}\widehat V_t}{\sum_t e^{z_t}}.
\]

Read sealed values by dequantizing inline. Read live-tail values directly from BF16. Use FP32 products/reductions, running maxima, normalizers, and output accumulators for the first implementation. Cast output to BF16 once at the end.

Do not write a full dequantized history to device memory in the production PageTurn path. The reference path may do so and must be labeled as diagnostic.

### 7.2 Online softmax

Maintain a scalar running maximum `m`, normalizer `z`, and vector numerator `a`. Initialize `m=-inf`, `z=0`, `a=0`.

For each valid tile with scores `s` and values `V`:

\[
m' = \max(m, \max s),\quad \alpha=e^{m-m'},\quad p=e^{s-m'},
\]

\[
z' = \alpha z+\sum p,\qquad a' = \alpha a+\sum_t p_t V_t.
\]

Return `a/z`. Invalid tail entries contribute zero probability. Reject entirely empty attention histories at the API boundary. Skip or explicitly mark empty splits so that `-inf - -inf` is never evaluated as ordinary valid work.

### 7.3 Implementation sequence

Implement and verify these independently:

1. BF16 tail append.
2. INT8 page sealing with FP32 scales.
3. BF16 paged decode, to validate indexing without quantization.
4. Mixed INT8-page/BF16-tail decode.
5. Split-context partial attention.
6. Stable partial-state merge.

Start with one program per `(request, query_head)` and a 64-token tile. This gives only twelve programs at batch 1, so it is a correctness implementation and a potential utilization bottleneck.

For split decode, let `n_tiles = sealed_page_count + int(tail_length_after_append > 0)`. The tail is the final logical tile, even for a history with no sealed pages. Set `S_eff = min(S, n_tiles)`, with requested `S` selected from `1,2,4,8,16`. Split `i` covers tile indices from `floor(i*n_tiles/S_eff)` through `floor((i+1)*n_tiles/S_eff)-1`. Thus every valid tile is covered exactly once. If a padded launch contains inactive splits, write `(m=-inf,z=0,a=0)` and exclude them safely from the merge. Each active split writes FP32 `(m_s,z_s,a_s)`.

Merge using:

\[
M=\max_s m_s,\quad
Z=\sum_s e^{m_s-M}z_s,\quad
O=\frac{\sum_s e^{m_s-M}a_s}{Z}.
\]

Time both the partial kernel and merge. Count scratch storage. Later, test processing two or more query heads together to reuse KV loads, but measure the resulting loss of parallel programs and register pressure.

### 7.4 Tuning space

Keep a finite search space:

- Warps: 4 or 8.
- Token tile: 32 or 64, with 64-token page boundaries handled explicitly.
- Splits: 1, 2, 4, 8, or 16.
- Query heads processed together: 1 initially; 2 and 6 only after the first performance report.

Tune on development cases only. Export the chosen table to `configs/dispatch.json`, including the exact GPU and environment fingerprint. Use the validated non-split path as a documented fallback outside tuned shapes. Record any fallback in each benchmark result.

Do not silently change accumulation precision, quantization, or token coverage to gain speed.

## 8. Integrate a real model without defeating the cache design

### 8.1 Integration approach

Load the official model through Transformers once. Reuse its embedding, Q/K/V/O projections, RMSNorm modules, MLP modules, final norm, and LM head. Write an explicit small Qwen2 runner that dispatches its attention/cache operations through the backend interface.

A custom `Cache.update()` alone is insufficient: the pinned Qwen2 implementation passes returned K/V tensors into attention. Returning a fully expanded BF16 history would bypass PageTurn's objective. Replace the attention path explicitly.

Preserve Q/K/V biases, residual ordering, normalization epsilons, tied embedding/output weights, GQA mapping, rotary layout/frequencies, and absolute positions. Validate `use_sliding_window=false`, `rope_theta=1000000`, and the recorded dimensions. Fail clearly for a different model configuration.

Use `model.eval()` and `torch.inference_mode()`. Do not keep two model copies on the GPU.

### 8.2 Final-prompt-token protocol

For every paired generation and quality run with prompt tokens `x[0:C]`:

1. Run `x[0:C-1]` through the existing BF16 prefill path.
2. At each layer, use proven causal BF16 prefill attention, then write complete pages into the selected cache format and retain the remainder in the live tail.
3. Release that layer's temporary dense K/V after its attention and cache construction complete in stream order.
4. Feed `x[C-1]` at position `C-1` through the actual single-token decode/cache path.
5. Use its logits to predict the first continuation token.

This makes even the first generated answer depend on the compressed cache. Use the identical prefix/final-token split for BF16 and PageTurn. Include cache construction, sealing, final-token execution, and sampling in end-to-end TTFT.

A one-token prompt skips the initial prefill and directly executes the token through the decode path.

### 8.3 Prefill memory requirements

Never allocate `[prompt_length,vocabulary_size]` logits for generation. Apply the LM head only to the required final hidden state. With this model's vocabulary, a BF16 tensor of logits for 16,384 prompt tokens would occupy roughly 5 GB by arithmetic.

Use fused causal prefill attention, not a dense quadratic attention-score allocation for long prompts. If MLP intermediates cause memory pressure, run the position-independent prefill MLP in 1,024-token chunks for both backends. Record this configuration.

### 8.4 Backend interface

Implement these logical operations; exact class syntax can follow normal Python typing:

```python
class AttentionBackend:
    def reserve(self, request_id, prompt_length, max_new_tokens): ...
    def prefill(self, layer_id, request_id, q, k, v, positions): ...
    def append(self, layer_id, request_ids, k, v, step_positions): ...
    def decode(self, layer_id, request_ids, q, step_positions): ...
    def seal_if_full(self, layer_id, request_ids): ...
    def finish_step(self, request_ids): ...
    def release(self, request_id): ...
    def memory_stats(self): ...
```

All supported paths must use the same loaded weights and non-attention model operations.

### 8.5 Required backend names

| Name | Purpose |
| --- | --- |
| `hf-reference` | Verify the runner on short cases; original model execution |
| `flashinfer-bf16` | Main optimized paged BF16 baseline in the same runner |
| `pageturn-reference` | Gather/dequantize the same cache and use an FP32 oracle; diagnostic only |
| `pageturn-int8` | Production fused PageTurn path |
| `flashinfer-fp8` | Optional format-aware baseline, only after its laptop smoke test passes |

For FlashInfer, use `BatchDecodeWithPagedKVCacheWrapper`, the matching `HND` cache layout or a one-time explicit matching layout, page size 64, the supported Qwen geometry, `pos_encoding_mode="NONE"`, and `sm_scale=1/sqrt(128)`. RoPE is already applied.

**BF16 baseline storage differs deliberately:** keep all BF16 K/V, including the mutable final page, in one unified paged arena accepted directly by FlashInfer. Append into that final page in place. At a full boundary its `last_page_len` is 64; advance to the next reserved page when the following token arrives. It does not need PageTurn's separate 14 MiB tail allocation. Do not add a per-step tail gather/copy or duplicate tail storage to force identical physical layouts. The equal-budget comparison counts each backend's actual allocation. The common interface specifies behavior, not identical backing tensors.

Compare both supported `use_tensor_cores` settings on development shapes and lock the stronger choice. Reuse planning metadata across the 28 layers; plan once per batch/step rather than once per layer. Include planning cost in integrated results. Record the actual backend selected by automatic dispatch.

The FlashInfer workspace is a real allocation and must appear in memory reporting. For a single-token PyTorch attention reference, attend to all valid cached positions; do not apply an incorrectly aligned non-square causal mask.

## 9. Correctness gates

### 9.1 Three different comparisons

1. **Model integration:** BF16 runner versus original Hugging Face model.
2. **Kernel correctness:** PageTurn kernel versus FP32 attention on the same quantized integers, scales, page order, and live tail.
3. **Quantization quality:** Integrated PageTurn versus integrated BF16 on held-out likelihood and retrieval tasks.

Do not combine these into one pass/fail metric.

### 9.2 CPU tests

Test byte accounting, exact quantizer arithmetic, zero groups, tie cases, free-list ownership, reservation failure, metadata transitions, request-slot reuse, and deterministic dataset selection. Include `63 -> 64 -> 65` and `127 -> 128 -> 129` logical-length transitions.

### 9.3 GPU test matrix

Use Qwen geometry and the following lengths:

```text
1, 2, 63, 64, 65, 127, 128, 129,
2047, 2048, 2049, 8191, 8192, 8193, 16384, 32767, 32768
```

Use batches `1,2,4,8`, fixed development seed `17`, and held-out correctness seeds `101,2027,9001`.

Required distributions and layouts:

- Standard-normal Q/K/V with a recorded generator.
- All-zero K, all-zero V, and equal attention logits.
- Inputs with selected channels scaled by 0.01, 1, and 100.
- Individual outliers and values near quantization rounding boundaries.
- Random physical page order with unchanged logical order.
- Ragged batches with different lengths.
- No sealed pages, no committed tail, and a temporarily full tail.
- Every supported split count versus the non-split oracle.
- Repeated allocate/decode/release/reuse cycles.

Reference A gathers the exact stored cache, dequantizes in FP32, appends the valid tail in FP32, maps GQA heads, computes stable FP32 attention, and returns FP32 output.

Freeze these initial engineering tolerances before tuning:

| Comparison | Gate |
| --- | --- |
| Pack codes/scales against specified arithmetic | Exact integer codes; scales according to the defined FP32 operations |
| Debug FP32 attention versus Reference A | `rtol=1e-3`, `atol=1e-4` |
| Production BF16 attention versus BF16-rounded Reference A | `rtol=2e-2`, `atol=2e-3` |
| BF16 runner versus HF reference on fixed short cases | Logit relative L2 <= 1e-2; mean absolute logit error <= 2e-2; inspect worst cases |

Also publish maximum absolute error and relative L2. These thresholds are practical validation targets, not mathematical proofs. If a failure suggests that a threshold is unsuitable, preserve the failing input and explain a versioned revision before further tuning. Never loosen a threshold merely to admit an incorrect fast kernel.

For runner verification, use 16 saved short prompts at lengths up to 512 and 64 teacher-forced continuation steps. Include layer-level checks to locate divergence. Greedy text agreement is a diagnostic, not the sole numerical oracle, because near-tied logits can select different tokens.

Add one batch-1 maximum-length functional test with 32,512 prompt tokens and 256 generated outputs, using the same exact token trace for both backends and bounded prefill MLP chunks. Verify position handling, admission, finite logits, and cleanup; reject a request that exceeds the 32,768 total-token limit. This checks the declared support boundary without implying that the quality suite validates every task at that length. If this functional case cannot fit the actual device, lower and publish the supported limit instead of advertising untested 32K support.

### 9.4 Sanitizers and lifecycle tests

Run Compute Sanitizer on a small boundary/ragged suite. Require no unexplained invalid accesses or synchronization findings. Also run 100 request batches with completion/cancellation and assert that live ownership returns to zero after each batch.

Document pool retention separately from leakage. A cached allocator keeping a pool after requests finish is expected.

## 10. Data preparation and quality evaluation

### 10.1 WikiText conditional continuation perplexity

Use `Salesforce/wikitext`, `wikitext-2-raw-v1`, pinned to the asset manifest.

- Development: validation split only.
- Final report: test split only.
- Join all text rows in order using `"\n\n".join(rows["text"])`.
- Tokenize once with `add_special_tokens=False`.
- Do not use the chat template for this likelihood test.
- Save token IDs, dtype, token count, SHA256, tokenizer revision, and selected window offsets.

Set continuation length `S=256` and use this final suite:

| Context C | Number of windows n | Scored continuation tokens |
| ---: | ---: | ---: |
| 2,048 | 32 | 8,192 |
| 8,192 | 16 | 4,096 |
| 16,384 | 8 | 2,048 |
| Total | 56 | **14,336 per backend** |

If the split contains `T` tokens, choose:

```text
start_i = floor(i * (T - C - S) / (n - 1)), for i = 0 ... n-1
```

Fail if there are insufficient tokens. Do not silently shorten a context. Validation can use four windows per context for rapid development.

For each window:

1. Execute the final-prompt-token protocol.
2. Score ground-truth token `x[C]` from those logits.
3. Feed that ground-truth token through the actual PageTurn decode path.
4. Score the following token, continuing for 256 scored tokens.

Feed ground truth, not sampled output. Use FP32 log-softmax for the likelihood calculation. Only 255 additional token forwards are needed after the final-prompt-token replay to score 256 continuation tokens.

Compute `conditional_PPL = exp(total_NLL / total_scored_tokens)`. Report it as **conditional continuation perplexity on the specified WikiText subset**, not standard full-test WikiText perplexity.

Report per-context BF16 and PageTurn values, relative changes, per-window paired NLL differences, and a 10,000-resample paired bootstrap interval with seed 2027. Resample windows, not individual correlated tokens.

**Project target:** relative conditional-PPL increase `(PPL_int8 / PPL_bf16 - 1) <= 0.02` at each context. Report the confidence interval and all cases. A small test does not establish universally unchanged quality.

### 10.2 RULER retrieval subset

Use these exact official tasks:

- `niah_single_1`: retrieve a numeric value associated with a word key in a noise haystack.
- `niah_multikey_2`: retrieve a target key/value among distracting needle records.

These choices avoid requiring the essay corpus used by several other RULER tasks. See [official task definitions](https://github.com/NVIDIA/RULER/blob/main/scripts/synthetic.yaml).

Use total token budgets `2048,8192,16384`, 64 examples per task/budget, evaluation seed 2027, and development seed 17. Development uses eight examples per cell. Final evaluation has **384 prompts per backend**.

Call the pinned generator with the local locked tokenizer and base generator template. For example, from the project root after dependencies are installed:

```bash
python third_party/RULER/scripts/data/prepare.py \
  --save_dir assets/ruler_raw/2048 \
  --benchmark synthetic \
  --task niah_single_1 \
  --tokenizer_path assets/model \
  --tokenizer_type hf \
  --max_seq_length 1984 \
  --model_template_type base \
  --num_samples 64 \
  --random_seed 2027 \
  --subset test
```

The wrapper script must loop over the two tasks and three budgets. Initially set generator maximum length to `budget - 64`, then:

1. Wrap each generated `input` exactly once as a Qwen user message using `apply_chat_template(..., add_generation_prompt=True)`.
2. Reserve 32 output tokens.
3. Check that actual final prompt token count plus 32 is within the requested budget.
4. If any example overflows, reduce generator maximum length by the maximum measured overflow plus 8 and regenerate that cell with the same seed.
5. Use a fresh directory for regeneration, because RULER may skip a file that already contains the expected number of examples.
6. Repeat until valid, with a maximum of eight attempts; report failure if still invalid.

Never truncate a generated retrieval prompt. It could remove the target record or question. Save raw inputs, outputs, final token IDs, final lengths, and generator arguments.

Use greedy decoding, model EOS handling, and at most 32 new tokens. Preserve any generator `answer_prefix` field as metadata; this specified chat protocol sends the generated `input` as the user message and uses the tokenizer's assistant-generation prefix, without appending the generator's separate completion-style prefix. RULER also reserves an internal output allowance, so these length labels are budgets; publish actual final prompt lengths.

Use the official task metric in the pinned `scripts/eval/synthetic/constants.py`: load it with `importlib.util.spec_from_file_location` and use the NIAH metric. Apply the evaluator's prediction cleanup (strip, replace control characters matched by `[\x00-\x1f]` with newline, strip again). For these single-reference tasks the official metric is case-insensitive substring matching; report it as such. Avoid importing the umbrella evaluator solely to score these tasks because it imports NeMo. An additional extracted-number exact-match score can be reported as a diagnostic with its extraction rule stated. Call the main result a **RULER retrieval subset with Qwen chat formatting**.

For every task/length cell, report BF16 accuracy, PageTurn accuracy, paired success/failure transitions, and a paired bootstrap interval. If BF16 accuracy is below 70%, retain the cell but mark it unsuitable for a strong quality-preservation claim. Do not filter headline results to baseline-correct examples.

**Development target:** no more than two additional failures among 64 cases in a cell. This is a practical target, not a statistically established two-percentage-point noninferiority claim.

### 10.3 No training split is needed

PageTurn changes inference, so there is no learned model to train. Validation inputs are used to choose kernel schedules and investigate quality. Test inputs remain held out until the design is frozen.

If final results reveal a problem, record that evaluation, make a versioned change, and disclose that the original test set informed the revision. Do not relabel repeatedly inspected test data as untouched.

## 11. Performance experiments

### 11.1 Baseline rules

The primary causal comparison is `flashinfer-bf16` versus `pageturn-int8` inside the same runner, with the same weights, token IDs, non-attention operations, output lengths, and host configuration.

Also publish the explicit dequantization reference as a diagnostic, and a supported FlashInfer FP8 path when available. A quantized external baseline may have different scales and format, so publish its quality and memory separately.

Use eager execution for both main paths in v1. If adding CUDA Graphs, give both paths comparable graph opportunities and publish those as a separate experiment. Keep compilation and first-use downloads out of steady-state timings and report startup separately.

### 11.2 Kernel tuning and held-out cases

Tune on batches `1,2,4,8` and lengths `512,2048,8192,16384` using seed 17.

After freezing dispatch, run a final isolated one-layer suite with:

- Batches: `1,2,4,8,16`.
- Main lengths: `512,2048,8192,16384`.
- Held-out irregular lengths: `3073,6145,12289`.
- Boundary lengths: `63,64,65,8191,8192,8193`.
- Contiguous and randomized physical page order.
- Ragged batches as a separate named suite.
- Final seeds: `101,2027,9001`.

These are one-layer tensor cases. Their feasibility does not imply the matching full-model batch/context combination fits VRAM.

Measure append, seal, attention, split merge, and combined cache-related work. For kernels without a sealing event, identify the event count explicitly.

### 11.3 Timing method

For each isolated case:

1. Compile and run correctness checks.
2. Warm up at least 50 executions.
3. Collect 30 timing rounds with 100 executions per round using CUDA events; synchronize before reading the completed timing.
4. Alternate baseline/candidate order by round.
5. Report median, interquartile range, raw round measurements, and a paired speedup interval.

Use preallocated output/scratch buffers and include all kernels belonging to the operation. Do not report only the partial attention kernel while excluding merge or packing.

Publish hot-cache timings and a separate rotating-working-set experiment whose data exceed twice the GPU's recorded L2 size. Report the actual working-set bytes. If the L2 size cannot be queried, use a disclosed conservative rotating working set and mark the limitation rather than invent a hardware number.

Detailed Nsight collection occurs in separate profiling runs. Its replay overhead is not part of the claimed runtime.

### 11.4 Integrated fixed-workload matrix

Use batches `1,2,4,8`, prompt lengths `512,2048,8192`, and 256 output steps. Add batch-1 prompt length 16,384. These yield 13 planned main cases.

Prepare deterministic token traces from the WikiText validation stream:

- For each request, choose a saved start offset from the seeded generator.
- Take exactly the requested prompt length and the next 256 token IDs.
- Replay these same continuation IDs for paired timing so every backend processes identical tokens and work.
- Separately run free greedy generation for functional demonstrations and task quality.

For each integrated case, use one warm-up run and five alternating measured runs per backend. The final-prompt-token pass predicts output token 1; feed only the first 255 recorded continuation tokens to produce predictions for outputs 2 through 256. Do not time a 257th output. Include all append/seal events. For an aligned prompt, the final-prompt pass seals one page and the following 255 passes contain three further full-page seals; record the actual counts and separate TTFT from post-TTFT decode timings.

**Memory mode for latency tests:** allocate the number of pages required for that exact workload plus a small fixed reserve of eight physical pages. Each backend uses its real bytes for that count. This is an equal-token comparison, not an equal-reserved-byte comparison.

Compute required pages and peak-workspace estimates before allocating. If a case cannot fit the actual device with headroom, mark it `unsupported_memory`, retain it in the results table, and do not replace it with a smaller case under the original label.

Record:

- TTFT, including cache construction and the final-prompt-token pass.
- End-to-end elapsed time and token throughput.
- Per-step median and p95 latency.
- Sealing-step latency separately from ordinary steps.
- Peak allocated and reserved device memory.
- Cache payload/scales/tails/metadata and attention workspace.
- CPU dispatch/planning cost when material.
- Compilation and startup time separately.

### 11.5 Equal-cache-budget capacity experiment

Use a 512 MiB cache budget, the same maximum eight request slots, and the same accounting boundary for both formats. Include full allocated tails and metadata inside this budget. Attention workspace remains separately visible in total device memory.

Submit requests with 8,192 prompt tokens and a 256-token requested continuation. Reserve capacity before execution and determine how many complete requests can be admitted.

Display admitted requests, reserved pages, active bytes, total device memory, and decode latency. Do not physically exhaust the display GPU to manufacture an OOM demonstration. This experiment tests a declared cache budget.

Do not extrapolate the capacity ratio into a throughput ratio. Execute the admitted workloads and measure throughput separately.

### 11.6 Required ablations

| Ablation | Question it answers |
| --- | --- |
| Custom BF16 paged kernel | What comes from paging/kernel implementation before quantization? |
| Explicit dequantize-then-attend | Does fused inline dequantization avoid meaningful work or storage? |
| Non-split versus split-context | Does additional parallelism justify merge cost? |
| Ordinary steps versus sealing steps | What is the true cost of page conversion? |
| Hot-cache versus rotating working set | Is a microbenchmark result dependent on cache residency? |

## 12. Profiling and optimization priorities

Use Nsight Systems to locate CPU gaps, launches, synchronization, and page-sealing spikes. Use Nsight Compute on a small representative kernel set to examine memory traffic, occupancy, register pressure, spills, and achieved utilization.

Choose four representative profiles after the baseline report:

1. Batch 1, short context.
2. Batch 1, long context.
3. Batch 8, long context.
4. A sealing boundary step.

Optimize in this order:

1. Remove accidental full-cache expansion and repeated allocation.
2. Eliminate redundant host synchronization and metadata work.
3. Add split-context parallelism when the non-split kernel exposes too little parallel work.
4. Improve contiguous loads and repeated KV reuse across query heads.
5. Reduce register spills and tune warp/tile choices.
6. Consider fusing append with another operation only after the measured launch cost warrants it.

Maintain a short experiment log: hypothesis, exact code revision, case, result, explanation, and whether the change stayed. Publish two or three useful failed experiments as part of the technical report.

## 13. Local demonstration

Use FastAPI with plain static HTML/CSS/JavaScript. Keep one worker responsible for GPU operations. The UI consumes recorded events and never fabricates page movements or benchmark values.

### Views

1. **Generation:** prompt, backend, current output, status, TTFT, and decode latency.
2. **Cache:** colored sealed INT8 pages, BF16 live tail, logical-to-physical page mapping, current lengths, and actual byte counts.
3. **Comparison:** baseline and PageTurn traces from sequential runs of the same input; label recorded data clearly.
4. **Evidence:** benchmark heatmap, memory comparison, and quality table, including failures/regressions.

Use three presets:

- `page_boundary`: a 63-token prompt trace and at least 130 token steps, making several seals visible.
- `long_context`: one 8K prompt with 256 steps.
- `capacity_512mib`: equal-cache-budget admission at 8K+256 tokens per request.

Run baseline and candidate sequentially on the single GPU. Simultaneous execution would introduce contention into the comparison.

### Event contract

Emit JSON events with:

```text
run_id, monotonic_timestamp, request_id, step, event_type,
logical_page, physical_page, committed_length, tail_length,
live_cache_bytes, reserved_cache_bytes, step_latency_ms,
backend, config_hash
```

Event types include `request_admitted`, `prefill_complete`, `token_step`, `page_sealed`, `request_completed`, `request_cancelled`, and `pages_released`.

The page event is a logical page across all model layers. Do not count the same seal as 28 independent request pages in the UI.

## 14. CLI and output contracts

Implement these commands:

```bash
pageturn assets download
pageturn doctor
pageturn data prepare --suite development
pageturn data prepare --suite release
pageturn test --suite cpu
pageturn test --suite gpu
pageturn generate --backend pageturn-int8 --prompt "Explain why a GPU cache needs a page table." --max-new-tokens 128
pageturn tune --config configs/tune.yaml
pageturn bench kernels --config configs/release.yaml
pageturn bench decode --config configs/release.yaml
pageturn bench capacity --cache-budget-mib 512
pageturn eval conditional-ppl --split test
pageturn eval retrieval --split test
pageturn demo --port 8000
pageturn report --results artifacts/results
```

All commands must print the run directory and return a nonzero exit status for an unexpected failure. Unsupported optional configurations must be explicit records, not fabricated zero timings.

Each run directory must contain:

- `run.json`: command, resolved configuration, timestamp, Git SHA, dirty status, environment fingerprint, asset hashes.
- `raw.jsonl`: per-case or per-step measurements.
- `summary.csv`: aggregates and status.
- `failures.jsonl`: correctness failures, unsupported shapes, and exceptions.
- `report.md`: human-readable interpretation generated from the saved measurements.

Performance records need `case_id`, backend, actual algorithm, dtype/scales, batch, lengths, page size, layout, warmup, repetitions, timing mode, median/p95 where meaningful, memory fields, correctness status, and fallback status.

## 15. Build sequence with stopping gates

These estimates assume familiarity with Python/PyTorch and some GPU programming. They are planning ranges, not promises. Allow roughly 120-180 focused hours for a carefully scoped release; add time for environment problems or deeper kernel optimization.

| Phase | Work | Required output before proceeding |
| --- | --- | --- |
| 1. Environment and assets | Bootstrap, doctor, immutable downloads, manifest | BF16 operations verified on the actual GPU; official model runs |
| 2. Numerical references | CPU quantizer, page table, allocator, FP32 attention oracle | Exact packing and lifecycle tests pass |
| 3. BF16 model runner | Reuse HF modules, explicit attention interface, original-model comparisons | Short-input layer/logit comparisons pass |
| 4. BF16 paged baseline | FlashInfer decode, ragged metadata, fixed-batch generation | Reproducible BF16 baseline results and real text |
| 5. Mixed cache kernels | Append, seal, non-split attention, boundary tests | Same-quantized-input oracle tests pass |
| 6. Integrated PageTurn | Final-prompt-token protocol, actual cache allocation, cleanup | Real model generation and measured cache accounting |
| 7. Optimization | Split/merge, profiling, bounded tuning, frozen dispatch | Held-out numerical tests pass; complete performance matrix |
| 8. Quality and demo | WikiText conditional likelihood, RULER subset, trace viewer | Paired quality report and truthful local demonstration |
| 9. Release | Reproduction script, docs, representative traces, video | Tagged, reproducible project with explicit limitations |

Do not build the dashboard before a real integrated inference path exists. It should visualize evidence already emitted by the engine.

## 16. Definition of done

### Functional release gates

- Required environment checks pass on the user's actual GPU.
- All CPU and GPU correctness cases pass under the documented precision contract.
- Qwen generates through the custom cache and attention path.
- Long-prompt evaluation reaches compressed attention before predicting the first answer token.
- No full-history dequantization exists in the production path.
- Page ownership and repeated cleanup checks pass.
- Measured cache allocation matches the declared layout within explained allocator overhead.
- All predetermined benchmark cases have results or explicit unsupported statuses.
- Sealing, split merge, planning, and temporary storage are included in the appropriate measurements.
- Both quality evaluations use immutable inputs and the actual decode path.
- The local demo uses actual traces.
- A fresh checkout can reproduce the documented suite through the release script.

### Performance and quality targets

These are targets to evaluate, not prerequisites that justify inventing a result:

- At least 40% reduction in active cache storage for long-context cases after including quantization metadata; report actual reserved and total VRAM separately.
- At most 2% relative increase in the specified conditional-PPL measure at each context, with uncertainty shown.
- Retrieval behavior reported per task/context with paired uncertainty and baseline floor checks.
- A useful measured capacity or latency tradeoff under a defined workload.
- No hidden fallback in a headline result.

If a quality target fails, investigate and document it. A release can report a measured limitation, but cannot advertise that regime as quality-preserving. If speed does not improve, explain the measured memory/capacity benefit and its latency cost. A reproducible negative result is preferable to a misleading speedup.

## 17. Make the work useful in hiring

### Required public artifacts

1. A README with the exact problem, one architecture figure, supported hardware/model, and reproduction commands.
2. A results table showing absolute numbers, baseline settings, quality, and regressions.
3. A 90-120 second video showing page sealing, a fixed-budget capacity comparison, and the evidence page.
4. A technical report explaining layout, scale choices, online softmax, split-context behavior, and profiling results.
5. A small, reviewable kernel implementation with an independent reference and boundary tests.
6. A clean tagged release with manifests and selected raw results.
7. A focused upstream issue or patch only if an independently reproduced issue or useful contribution is found. Describe the proposal and evidence; acceptance is outside your control.

### Suggested report outline

1. Problem and measured hardware.
2. Prior work and the precise contribution.
3. Cache representation and memory accounting.
4. Kernel algorithms and numerical contract.
5. Model integration and state lifecycle.
6. Benchmark methodology and baselines.
7. Memory, performance, quality, and ablation results.
8. Failed optimizations and limitations.
9. Reproduction instructions.

### Resume wording after implementation

Use measured values only:

> Built PageTurn, an SM120 paged-attention backend with INT8 KV pages and a BF16 live tail; reduced measured cache memory by X% and increased supported concurrent sequences from A to B under a fixed cache budget, with Triton kernels, model integration, and reproducible quality evaluation.

If a real end-to-end speed gain is found, add its exact model, batch, context, baseline, and percentage. Do not convert an isolated-kernel gain into a model-throughput claim. If runtime does not improve, use the capacity result and its measured latency tradeoff.

Prepare to explain:

- Why the page size is 64.
- Why K and V use different scale axes.
- Why the live tail stays BF16.
- Why sealing occurs after the current attention calculation.
- Why the final prompt token replay protocol matters for quality evaluation.
- Why batch-1 attention may need split-context parallelism.
- Why an 8-bit cache can be slower despite moving fewer bytes.
- Which measurements prove that the optimization survives complete model execution.

## 18. Extensions after the first release

### Shared immutable prefixes

Share only sealed pages. Include model revision, positional interpretation, tokenizer/template configuration, format version, and preceding token-prefix identity in the cache key. Validate token IDs on a hash hit. Distinguish request references from prefix-index references. Give each request its own tail. Forking a partial tail copies valid BF16 entries. Reclaim pages only when all references and in-flight uses end.

### Production-engine contribution

Port the already verified kernel/backend to one current serving engine only after the standalone results justify the work. Keep numerical tests and trace replay independent of the engine. Do not start by rewriting an entire engine.

### Additional formats or models

INT4, FP8 variants, larger models, and different head geometries each require a new format/numerical contract and quality report. Model training is still unnecessary for the main systems claim.

## 19. Source index

- [Qwen model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
- [Qwen revision history](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/commits/main)
- [Pinned HF Qwen2 implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2/modeling_qwen2.py)
- [KIVI paper](https://proceedings.mlr.press/v235/liu24bz.html)
- [KIVI source](https://github.com/jy-yuan/KIVI)
- [FlashInfer installation](https://docs.flashinfer.ai/installation.html)
- [FlashInfer attention API](https://docs.flashinfer.ai/api/attention.html)
- [FlashInfer cache layout](https://docs.flashinfer.ai/tutorials/kv_layout.html)
- [Triton attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
- [PyTorch versions](https://pytorch.org/get-started/previous-versions/)
- [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [CUDA toolkit downloads](https://developer.nvidia.com/cuda-downloads)
- [Nsight Compute requirements](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html)
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
- [SM120 documentation](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms)
- [WikiText data](https://huggingface.co/datasets/Salesforce/wikitext)
- [WikiText revision history](https://huggingface.co/datasets/Salesforce/wikitext/commits/main)
- [RULER repository](https://github.com/NVIDIA/RULER)
- [RULER generator](https://github.com/NVIDIA/RULER/blob/main/scripts/data/prepare.py)
- [RULER task definitions](https://github.com/NVIDIA/RULER/blob/main/scripts/synthetic.yaml)

All implementation choices, budgets, sample counts, thresholds, and milestone estimates in this document are proposed project decisions unless explicitly attributed to one of these sources.
