# Runtime compatibility

PageTurn accepts two pinned decoder checkpoints. The adapter reads the local Transformers configuration, verifies the attention layout and positional settings, and passes a `Geometry` to the cache backend. Checkpoint names select a validation contract. They do not substitute geometry for the values in a loaded configuration.

| CLI name | Checkpoint and pinned config | Adapter | Layers | Query / KV heads | Channels per head | RoPE base | Context |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen` | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json) | Qwen2, biased Q/K/V | 28 | 12 / 2 | 128 | 1,000,000 | 32,768 |
| `smollm2` | [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/a10cc1512eabd3dde888204e902eca88bddb4951/config.json) | Llama, bias-free Q/K/V | 32 | 15 / 5 | 64 | 100,000 | 8,192 |

Both models use grouped-query attention. Six queries share each KV head in the first model, and three share each KV head in the second. Multi-head attention with one query per KV head is a synthetic kernel test only. Neither adapter claims arbitrary support for other checkpoints in its family.

The weights, token embeddings and tied output head stay in BF16 for every backend. The decoder calls each family's rotary embedding code at the request's absolute position. It applies RoPE to queries and keys once, before caching keys, and keeps values unrotated. Sliding windows, scaled, partial or interleaved RoPE, quantized weights, incompatible head counts, modified context lengths and unrecognized model families are rejected.

## Running both checkpoints

Run from the repository root after [installation](../README.md). Download verification uses the [Qwen and evaluation lock](../artifacts/assets.json) and the [SmolLM2 lock](../artifacts/assets-smollm2.json). The local loader uses only safetensors and never executes remote model code.

```bash
source scripts/activate.sh
pageturn assets download --model qwen --model-only
pageturn assets download --model smollm2 --model-only
pageturn generate --model qwen --prompt "Explain paged attention." --max-new-tokens 24
pageturn generate --model smollm2 --prompt "Explain paged attention." --max-new-tokens 24
```

Repeat `--prompt` for up to eight requests, with independent prompt lengths. The tokenizer applies each model's own chat template. Prompt tokens including chat formatting plus requested output tokens must fit the checkpoint's context. A request can still fail admission if its page reservation exceeds the available cache budget.

```python
from pageturn import PageTurn

engine = PageTurn.from_pretrained("smollm2", cache_budget_mib=256)
batch = engine.generate(["What is a KV cache?", "What is a page table?"], max_new_tokens=32)
print(*batch.texts, sep="\n")
print(batch.final_cache_stats["live_cache_bytes"])
```

The engine retains its weights and physical arena between calls. A completed batch releases its requests, so live bytes return to zero while allocated VRAM can remain high.

For token-level experiments, construct a `DecoderRunner` directly. This example submits the final prompt token through the same decode step as each later token. For a one-token prompt, prefill receives an empty prefix.

```python
from pageturn import make_backend
from pageturn.model.loader import load_model
from pageturn.model.runner import DecoderRunner

loaded = load_model(model="smollm2")
backend = make_backend("pageturn-int8", 256 * 2**20, geometry=loaded.geometry, device=loaded.device)
runner = DecoderRunner(loaded, backend)
ids = loaded.encode_prompt("What does a GPU do?")
backend.reserve("request", len(ids), 1)
try:
    runner.prefill("request", ids[:-1])
    logits = runner.decode(["request"], ids[-1:])
    print(loaded.tokenizer.decode(logits[0].argmax().item()))
finally:
    backend.release("request")
```

For direct attention use, pass `Geometry` to `make_backend`. The backend consumes contiguous BF16 tensors with rows in request order and dimensions `[rows, heads, head_dim]`. A single CUDA stream owns an arena, including reservation, publication and reuse. Each layer appends the current row, attends to that row and its history, then seals full tails. A fused implementation can forward the new row directly into the attention calculation. Only `finish_step()` publishes the new state.

## Storage and execution

| Backend | Cache precision | Decode path |
| --- | --- | --- |
| `pageturn-int8` | BF16 tail, INT8 sealed pages, FP32 scales | Triton online softmax, optional parallel splits and merge |
| `pageturn-reference` | Same pages and tails | Dense FP32 attention over a gathered history, for diagnostics |
| `flashinfer-bf16` | BF16 throughout | FlashInfer paged decode |
| `flashinfer-fp8` | E4M3FN throughout | FlashInfer FA2 with BF16 queries, fixed K and V scales of 0.25 and 0.0625 |
| `hf-reference` | Native Transformers cache | CLI-only, one prompt and at most 1,024 total tokens |

The four paged backends use causal FlashInfer prefill. A BF16 cache token uses 28,672 bytes for Qwen and 40,960 bytes for SmolLM2 across all layers. Each full PageTurn page stores two INT8 matrices per layer and KV head, one FP32 key scale per channel and one FP32 value scale per token. A 64-token page therefore occupies 960,512 bytes for Qwen and 1,392,640 bytes for SmolLM2. Short requests can spend most of their cache memory on BF16 tails.

`cache_budget_for_pages(backend_name, pages, geometry)` returns arena bytes, including PageTurn's eight mutable tails and metadata or FlashInfer's page indices and metadata. Count full reserved pages for PageTurn, and round each request up to a whole page for FlashInfer. The attention workspace, weights, activations, allocator reservations and CUDA context also contribute to total VRAM.

FlashInfer 0.7.7's FA2 planner uses the page counts and fixed kernel settings. While request order and page counts remain fixed, PageTurn updates the last-page lengths in the wrapper's device buffer on the owning stream. The wrapper plans again when page counts or request order change or a request is released. Other FlashInfer implementations replan every step. Use `reuse_plan=False` for the always-replan control. This optimization depends on the pinned FlashInfer implementation. Revalidate it before a dependency upgrade.

## Validation scope

The measured system is **ENV-01**, identified in the [benchmark environment](../README.md#benchmark-environment). The runtime checks for native BF16 CUDA support and selects launch schedules from matching profiles or a conservative generated schedule. This check alone cannot certify the compiler, FlashInfer kernels or memory capacity of another device.

| ENV-01 check | Qwen2.5-1.5B-Instruct | SmolLM2-360M-Instruct |
| --- | --- | --- |
| Identical attention arithmetic against native Transformers | Exact logits on adapter sample | Exact logits on adapter sample |
| PageTurn INT8 attention vs FP32 oracle over the same bytes | Passed | Passed |
| BF16 and FP8 FlashInfer plan reuse vs fresh planning | Bitwise equal | Bitwise equal |
| BF16, FP8 and INT8 last legal position and overflow | 32,768 accepted, 32,769 rejected | 8,192 accepted, 8,193 rejected |
| Optimized BF16 FlashInfer logits vs native SDPA | Exceeds target | Exceeds target |
| FP8 saturation on real projection sample | Some keys clipped | None observed |

The [model validation report](model_validation.md) includes errors, input IDs and the separate prefill and decode controls. Compatibility here covers execution and the stated checks. It does not imply identical generated text or equivalent model quality.

```bash
python -m pytest -q tests/cpu/test_adapters.py
python -m pytest -q -s tests/gpu/test_gpu_adapters.py
python scripts/profile_projections.py
```

The GPU tests exercise the last legal position, reject overflow, replay a ragged batch across page boundaries, and compare the per-layer attention output with an independent FP32 reduction over identical stored inputs. A separate test compares reused and fresh FlashInfer plans and checks the stored BF16 and FP8 bytes. The packed projection experiment compares identical teacher-forced token streams with alternate execution order on development shapes.

The four-way logit diagnostic changes prefill and decode arithmetic independently while holding BF16 page addressing and all weights fixed. It records the first differing residual layer, per-step errors and pass/fail against the original thresholds. Matching attention arithmetic is the wiring control. The direct FlashInfer versus native SDPA result remains a separate comparison.
