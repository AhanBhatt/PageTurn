"""GPU integration evidence for both checkpoint families and FA2 plan reuse."""

import json

import pytest
import torch
from test_model_integration import (
    _check_logits,
    _DenseSDPABackend,
    _errors,
    _native_decode,
    _native_flashinfer,
    _prompt,
    _worst,
)

from pageturn import PageTurn, make_backend
from pageturn.backends import cache_budget_for_pages
from pageturn.backends.base import PAGE_SIZE
from pageturn.cache.reference import attention, gather_history
from pageturn.geometry import QWEN, SMOLLM2
from pageturn.model.generation import generate
from pageturn.model.loader import load_model
from pageturn.model.runner import DecoderRunner

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.fixture(scope="module", params=["qwen", "smollm2"])
def loaded(request):
    return load_model(model=request.param)


@pytest.mark.parametrize("geometry", [QWEN, SMOLLM2], ids=["qwen", "smollm2"])
@pytest.mark.parametrize(
    ("name", "tensor_cores"), [("flashinfer-bf16", True), ("flashinfer-bf16", False), ("flashinfer-fp8", True)]
)
@torch.inference_mode()
def test_fa2_reuse_matches_every_step_replan_and_stored_bytes(geometry, name, tensor_cores):
    """Ragged crossing, reorder, retry, fresh slot and simultaneous page turnover."""
    budget = cache_budget_for_pages(name, 6, geometry)
    fast, fresh = (
        make_backend(name, budget, geometry=geometry, reuse_plan=reuse, tensor_cores=tensor_cores)
        for reuse in (True, False)
    )
    generator = torch.Generator(device="cuda").manual_seed(703)
    n = 136

    def states(heads):
        return torch.randn(
            2, n, heads, geometry.head_dim, generator=generator, device="cuda", dtype=torch.bfloat16
        )

    q, k, v = states(geometry.num_query_heads), states(geometry.num_kv_heads), states(geometry.num_kv_heads)
    prefix = [62, 63]
    for backend in (fast, fresh):
        for i, length in enumerate(prefix):
            backend.reserve(i, length + 1, 70)
            backend.prefill(0, i, q[i, :length], k[i, :length], v[i, :length])
            backend.finish_prefill(i, length)

    def step(backend, active, step_id):
        positions = backend.begin_step(active)
        assert positions == tuple(prefix[i] + step_id for i in active)
        token_ids = tuple(zip(active, positions, strict=True))
        key, value, query = (
            torch.stack([storage[i, j] for i, j in token_ids]) for storage in (k, v, q)
        )
        backend.append(0, key, value)
        out = backend.decode(0, query)
        backend.seal_if_full(0)
        backend.finish_step()
        return out

    for index in range(69):
        requests = [0, 1] if index < 10 else [1, 0]
        if index == 6:
            fast.begin_step(requests)
            fast.abort_step()
        actual = step(fast, requests, index)
        torch.testing.assert_close(actual, step(fresh, requests, index), rtol=0, atol=0)
        if index in (0, 1, 2, 63, 64, 65, 67, 68):
            for row, i in enumerate(requests):
                position = prefix[i] + index
                pages = fast.request_stats(i, include_page_ids=True)["physical_page_ids"]
                history = []
                for arena, source, scale in (
                    (fast._k_pages, k, fast.k_scale),
                    (fast._v_pages, v, fast.v_scale),
                ):
                    expected = source[i, : position + 1]
                    if scale is not None:
                        expected = (expected.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                    stored = torch.cat([
                        arena[0, page].view(torch.uint8).transpose(0, 1) for page in pages
                    ])[: position + 1]
                    torch.testing.assert_close(
                        stored, expected.view(torch.uint8), rtol=0, atol=0
                    )
                    history.append(expected.float() * (scale or 1))
                expected_out = attention(q[i, position], *history).bfloat16()
                atol = 0.003 if name == "flashinfer-fp8" else 0.002
                torch.testing.assert_close(actual[row], expected_out, rtol=0.02, atol=atol)
    assert fresh.memory_stats()["plans"] == 69
    assert fast.memory_stats()["plan_reuses"] >= 60
    assert fast.memory_stats()["plans"] + fast.memory_stats()["plan_reuses"] == 70
    for backend in (fast, fresh):
        backend.release(0)
        backend.release(1)
        assert backend.memory_stats()["live_cache_bytes"] == 0
        assert backend._plan_key is None


@pytest.mark.model
@torch.inference_mode()
def test_adapter_native_bf16_and_compressed_ragged(loaded, tmp_path):
    """Keep the arithmetic fixed for wiring checks, then inspect production cache reads."""
    geometry = loaded.geometry
    assert geometry == loaded.adapter.expected
    prompt, teacher = _prompt(loaded, 126), _prompt(loaded, 6, 17)
    report = {"family": loaded.adapter.family, "prompt": prompt, "teacher": teacher}
    dense = DecoderRunner(loaded, _DenseSDPABackend(loaded.device))
    dense.prefill(0, prompt[:-1])
    metrics = []
    for token, native in zip([prompt[-1], *teacher], _native_decode(loaded, prompt, teacher), strict=True):
        metrics.append(_check_logits(dense.decode([0], [token])[0], native.logits[0, 0]))
    report["dense_sdpa"] = _worst(metrics)

    flash = make_backend("flashinfer-bf16", 64 * 2**20, geometry=geometry)
    runner = DecoderRunner(loaded, flash)
    flash.reserve(0, len(prompt), len(teacher) + 1)
    runner.prefill(0, prompt[:-1])
    metrics = []
    with _native_flashinfer(loaded):
        native = _native_decode(loaded, prompt, teacher)
        for token, output in zip([prompt[-1], *teacher], native, strict=True):
            metrics.append(_check_logits(runner.decode([0], [token])[0], output.logits[0, 0]))
    report["paged_flashinfer"] = _worst(metrics)
    flash.release(0)
    assert flash.memory_stats()["live_cache_bytes"] == 0

    backend = make_backend("pageturn-int8", 64 * 2**20, geometry=geometry)
    decode = backend.decode
    metrics = []

    def verify(layer, query):
        result = decode(layer, query)
        for row, request in enumerate(backend._step.request_ids):
            slot = backend.pool.requests[request].slot
            expected = attention(query[row], *gather_history(backend.pool, layer, slot)).bfloat16()
            torch.testing.assert_close(result[row], expected, rtol=2e-2, atol=2e-3)
            metrics.append(_errors(result[row], expected))
        return result

    backend.decode = verify
    out = generate(
        DecoderRunner(loaded, backend), [_prompt(loaded, 64), _prompt(loaded, 127)], 3,
        stop_at_eos=False, check_finite=True,
    )
    del backend.decode
    assert out.final_cache_stats["live_cache_bytes"] == 0
    assert out.decode_seal_counts == [1, 1, 0]
    assert len(metrics) == 6 * geometry.num_layers
    report["compressed_attention"] = _worst(metrics)
    report["greedy_ids"] = out.token_ids
    report["chat_text"] = PageTurn(DecoderRunner(loaded, flash)).generate("What is 1 + 1?", 4).texts
    path = tmp_path / f"adapter-{loaded.adapter.family}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Adapter evidence {path} {report['compressed_attention']}")


@pytest.mark.model
@torch.inference_mode()
def test_real_fp8_projections_and_saturation(loaded, tmp_path):
    """Inspect every BF16 projection before clipping and every resulting E4M3FN byte."""
    flash = make_backend("flashinfer-fp8", 64 * 2**20, geometry=loaded.geometry)
    scales = (flash.k_scale, flash.v_scale)
    expected = {}
    summary = [
        {"projection": name, "range": 448 * scale, "values": 0, "clipped": 0, "abs_max": 0.0}
        for name, scale in zip(("K", "V"), scales, strict=True)
    ]
    errors = []
    original_prefill, original_append, original_decode = flash.prefill, flash.append, flash.decode

    def observe(layer, k, v):
        for i, source in enumerate((k, v)):
            stats = summary[i]
            values = source.float()
            stats["values"] += values.numel()
            stats["abs_max"] = max(stats["abs_max"], values.abs().amax().item())
            stats["clipped"] += (values.abs() > stats["range"]).sum().item()
            codes = (values / scales[i]).clamp(-448, 448).to(torch.float8_e4m3fn)
            expected.setdefault((layer, i), []).append(codes.view(torch.uint8))

    def prefill(layer, request, q, k, v):
        observe(layer, k, v)
        return original_prefill(layer, request, q, k, v)

    def append(layer, k, v):
        observe(layer, k, v)
        original_append(layer, k, v)

    def decode(layer, q):
        output = original_decode(layer, q)
        history = []
        for i, arena in enumerate(flash._layers[layer]):
            codes = torch.cat(expected[layer, i])
            pages = flash._requests[0].pages[: (len(codes) + PAGE_SIZE - 1) // PAGE_SIZE]
            stored = torch.cat([arena[p].view(torch.uint8).transpose(0, 1) for p in pages])[: len(codes)]
            assert torch.equal(codes, stored)
            history.append(codes.view(torch.float8_e4m3fn).float() * scales[i])
        target = attention(q[0], *history).bfloat16()
        errors.append(_errors(output[0], target))
        torch.testing.assert_close(output[0], target, rtol=0.02, atol=0.003)
        return output

    flash.prefill, flash.append, flash.decode = prefill, append, decode
    result = generate(
        DecoderRunner(loaded, flash), [_prompt(loaded, 127, 6)], 3, check_finite=True, stop_at_eos=False,
    )
    del flash.prefill, flash.append, flash.decode
    assert len(errors) == 3 * loaded.geometry.num_layers
    assert result.final_cache_stats["live_cache_bytes"] == 0
    report = {"values": summary, "worst": _worst(errors), "token_ids": result.token_ids}
    path = tmp_path / f"fp8-projections-{loaded.adapter.family}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"FP8 projection evidence {path}", report)


@pytest.mark.model
@pytest.mark.parametrize("name", ["flashinfer-bf16", "flashinfer-fp8", "pageturn-int8"])
@torch.inference_mode()
def test_maximum_context_and_overflow(loaded, name):
    limit = loaded.geometry.max_length
    budget = cache_budget_for_pages(name, limit // PAGE_SIZE, loaded.geometry)
    backend = make_backend(name, budget, geometry=loaded.geometry)
    runner = DecoderRunner(loaded, backend)
    with pytest.raises(ValueError, match=f"{limit}-token"):
        backend.reserve(0, limit, 1)
    # Process the last legal position, including append and seal.
    prompt = _prompt(loaded, limit)
    backend.reserve(0, limit, 0)
    runner.prefill(0, prompt[:-1])
    logits = runner.decode([0], prompt[-1:])
    assert torch.isfinite(logits).all().item()
    assert backend.request_stats(0)["sequence_length"] == limit
    with pytest.raises(ValueError, match="token limit"):
        runner.decode([0], prompt[-1:])
    backend.release(0)
    assert backend.memory_stats()["live_cache_bytes"] == 0


@pytest.mark.model
@torch.inference_mode()
def test_cross_kernel_prefill_and_decode_isolation(loaded, monkeypatch, tmp_path):
    """Ablate only attention math, preserving the paged BF16 writes and original HF weights."""
    from pageturn.backends import flashinfer_bf16

    def sdpa(q, k, v, *, causal=True):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0), is_causal=causal, enable_gqa=True,
        )[0].transpose(0, 1).contiguous()

    class ControlledPages(flashinfer_bf16.FlashInferBF16Backend):
        def decode(self, layer, q):
            if not self.dense_decode:
                return super().decode(layer, q)
            visible = self._requests[0].length + 1

            def gather(arena):
                order = self._requests[0].pages[: (visible + PAGE_SIZE - 1) // PAGE_SIZE]
                return torch.cat([arena[layer, p].transpose(0, 1) for p in order])[:visible]

            return sdpa(q, gather(self._k_pages), gather(self._v_pages), causal=False)

    geometry = loaded.geometry
    backend = ControlledPages(64 * 2**20, geometry=geometry)
    prompt, teacher = _prompt(loaded, 126, 19), _prompt(loaded, 8, 35)
    native = list(_native_decode(loaded, prompt, teacher, hidden_states=True))
    original_prefill = flashinfer_bf16.causal_prefill
    evidence = {"prompt_ids": prompt, "teacher_ids": teacher, "cases": {}}

    for prefill in ("sdpa", "flashinfer"):
        for decode in ("sdpa", "flashinfer"):
            backend.dense_decode = decode == "sdpa"
            monkeypatch.setattr(
                flashinfer_bf16, "causal_prefill", sdpa if prefill == "sdpa" else original_prefill
            )
            runner = DecoderRunner(loaded, backend)
            backend.reserve(0, len(prompt), len(teacher) + 1)
            runner.prefill(0, prompt[:-1])
            errors, layers = [], {}
            for step, token in enumerate([prompt[-1], *teacher]):
                hidden = {}
                logits = runner.decode(
                    [0], [token], observe_layer=hidden.__setitem__ if step == 0 else None
                )
                errors.append(_errors(logits[0], native[step].logits[0, 0]))
                if step == 0:
                    # The last native HF state is normalized, so compare only residuals.
                    for i in range(geometry.num_layers - 1):
                        layers[i] = _errors(hidden[i][0], native[step].hidden_states[i + 1][0, 0])
            worst = _worst(errors)
            evidence["cases"][f"{prefill}/{decode}"] = {
                "first_decode_layer_errors": layers,
                "first_differing_layer": next((i for i, e in layers.items() if e["max_abs"] > 0), None),
                "logit_errors": errors,
                "worst": worst,
                "meets_logit_target": worst["relative_l2"] <= 1e-2 and worst["mean_abs"] <= 2e-2,
            }
            backend.release(0)

    path = tmp_path / f"cross-kernel-{loaded.adapter.family}.json"
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(f"Cross-kernel evidence {path}", {
        case: row["worst"] for case, row in evidence["cases"].items()
    })
    # The predeclared cross-kernel target is reported independently. The
    # same-arithmetic wiring control must satisfy both original gates.
    assert evidence["cases"]["sdpa/sdpa"]["meets_logit_target"]
