"""Independent BF16 runner wiring checks and same-cache model attention checks."""

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper, single_prefill_with_kv_cache
from transformers.modeling_utils import AttentionInterface

from pageturn.backends import DEFAULT_TENSOR_CORES, make_backend
from pageturn.backends.base import PAGE_SIZE
from pageturn.cache.page_pool import CapacityError
from pageturn.cache.reference import attention, gather_history
from pageturn.model.generation import generate
from pageturn.model.loader import MAX_LENGTH, load_model
from pageturn.model.qwen2_runner import Qwen2Runner

pytestmark = [pytest.mark.gpu, pytest.mark.model]
CACHE_BUDGET = 32 * 2**20
MODEL_TEST_CASES = (1, 2, 7, 17, 31, 63, 64, 65, 95, 127, 128, 129, 179, 257, 383, 512)


@pytest.fixture(scope="module")
def loaded():
    if not torch.cuda.is_available():
        pytest.skip("Model integration requires CUDA")
    assets = Path("assets/model")
    if not list(assets.glob("*.safetensors")):
        pytest.fail("Model integration requires the pinned assets. Run pageturn assets download.")
    return load_model(assets)


def _prompt(loaded, length: int, case: int = 0) -> list[int]:
    seed = loaded.tokenizer.encode(
        f"Case {case}. Explain paged attention in simple terms. Use a concrete example. "
        "A page table maps positions to physical storage so cache pages can be reused. "
        "A decoder appends key and value vectors as it reads each token.",
        add_special_tokens=False,
    )
    return (seed * ((length + len(seed) - 1) // len(seed)))[:length]


def _errors(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    actual = actual.float()
    expected = expected.float()
    delta = actual - expected
    return {
        "relative_l2": (delta.norm() / expected.norm()).item(),
        "mean_abs": delta.abs().mean().item(),
        "max_abs": delta.abs().max().item(),
    }


def _check_logits(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    errors = _errors(actual, expected)
    assert errors["relative_l2"] <= 1e-2 and errors["mean_abs"] <= 2e-2, errors
    return errors


def _native_decode(loaded, prompt_ids: list[int], continued_ids: list[int], *, hidden_states=False):
    """Keep the original HF cache and run its final prompt through single-token decode."""
    model = loaded.model
    original_cache = None
    if len(prompt_ids) > 1:
        prefix = torch.tensor([prompt_ids[:-1]], device=loaded.device)
        original_cache = model(prefix, logits_to_keep=1, use_cache=True).past_key_values
    for token in [prompt_ids[-1], *continued_ids]:
        output = model(
            torch.tensor([[token]], device=loaded.device),
            past_key_values=original_cache,
            logits_to_keep=1,
            use_cache=True,
            output_hidden_states=hidden_states,
        )
        original_cache = output.past_key_values
        yield output


@contextmanager
def _native_flashinfer(loaded):
    """Use the exact HF architecture/positions with an independent native dense cache.

    The adapter packs HF's complete dense history into small temporary BF16
    pages for diagnostics. It exercises the same FlashInfer math as the real
    paged model without participating in its K/V construction or ownership.
    """
    workspace = torch.zeros(128 * 2**20, dtype=torch.uint8, device=loaded.device)
    plan = BatchDecodeWithPagedKVCacheWrapper(workspace, "HND", use_tensor_cores=DEFAULT_TENSOR_CORES)
    last_planned_length = None

    def dispatch(module, query, key, value, attention_mask, *, scaling, **kwargs):
        nonlocal last_planned_length
        assert query.shape[0] == 1
        q = query[0].transpose(0, 1).contiguous()
        if q.shape[0] > 1:
            return single_prefill_with_kv_cache(
                q,
                key[0].transpose(0, 1).contiguous(),
                value[0].transpose(0, 1).contiguous(),
                causal=True,
                kv_layout="NHD",
                pos_encoding_mode="NONE",
                sm_scale=scaling,
                backend="fa2",
            ).unsqueeze(0), None
        _, heads, length, head_dim = key.shape
        page_count = (length + PAGE_SIZE - 1) // PAGE_SIZE
        if last_planned_length != length:
            plan.plan(
                torch.tensor([0, page_count], dtype=torch.int32),
                torch.arange(page_count, dtype=torch.int32),
                torch.tensor([(length - 1) % PAGE_SIZE + 1], dtype=torch.int32),
                q.shape[1],
                heads,
                head_dim,
                PAGE_SIZE,
                pos_encoding_mode="NONE",
                sm_scale=scaling,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
            )
            last_planned_length = length

        def native_pages(states):
            padded = torch.nn.functional.pad(states[0], (0, 0, 0, page_count * PAGE_SIZE - length))
            return padded.view(heads, page_count, PAGE_SIZE, head_dim).transpose(0, 1).contiguous()

        return plan.run(q, (native_pages(key), native_pages(value))).unsqueeze(0), None

    name = "pageturn_native_flashinfer_test"
    AttentionInterface.register(name, dispatch)
    loaded.model.set_attn_implementation(name)
    try:
        yield
    finally:
        loaded.model.set_attn_implementation("sdpa")
        del AttentionInterface._global_mapping[name]


class _DenseSDPABackend:
    """Diagnostic BF16 dynamic cache for the explicit runner, independent of paging."""

    def __init__(self, device):
        self.device = device
        self.length = 0
        self.kv = {}

    def reserve(self, request_id, prompt_length, max_new_tokens):
        pass

    def prefill(self, layer, request_id, q, k, v):
        self.append(layer, k, v)
        return self.decode(layer, q, causal=True)

    def finish_prefill(self, request_id, prefix_length):
        self.length = prefix_length

    def begin_step(self, request_ids):
        assert len(request_ids) == 1
        return (self.length,)

    def append(self, layer, k, v):
        kv = (k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0))
        if layer in self.kv:
            kv = tuple(torch.cat((old, new), dim=2) for old, new in zip(self.kv[layer], kv, strict=True))
        self.kv[layer] = kv

    def decode(self, layer, q, *, causal=False):
        k, v = self.kv[layer]
        return (
            torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), k, v, is_causal=causal, enable_gqa=True
            )[0]
            .transpose(0, 1)
            .contiguous()
        )

    def seal_if_full(self, layer):
        pass

    def finish_step(self):
        self.length += 1

    def abort_step(self):
        self.kv.clear()


@torch.inference_mode()
def test_dense_bf16_runner_matches_original_native_sdpa(loaded):
    prompt = _prompt(loaded, 126)
    runner = Qwen2Runner(loaded, _DenseSDPABackend(loaded.device))
    layers = {}
    runner.prefill("prompt", prompt[:-1])
    actual = runner.decode(["prompt"], [prompt[-1]], observe_layer=lambda i, x: layers.update({i: x.clone()}))
    original = next(_native_decode(loaded, prompt, [], hidden_states=True))
    errors = _check_logits(actual[0], original.logits[0, 0])
    for layer in (0, 13, 26):
        assert _errors(layers[layer][0], original.hidden_states[layer + 1][0, 0])["relative_l2"] <= 1e-2
    print("Dense SDPA runner vs original SDPA:", errors)


@torch.inference_mode()
def test_flashinfer_bf16_matches_native_qwen_with_same_attention(loaded):
    backend = make_backend("flashinfer-bf16", CACHE_BUDGET)
    runner = Qwen2Runner(loaded, backend)
    prompts = [_prompt(loaded, length) for length in (1, 126)]
    requests = ["short", "long"]
    steps = _prompt(loaded, 5, 23)
    saved = {}
    metrics = []
    checkpoints = {0, 13, 26}

    def capture(layer, hidden):
        if layer in checkpoints:
            saved[layer] = hidden.clone()

    for request, prompt in zip(requests, prompts, strict=True):
        backend.reserve(request, len(prompt), len(steps) + 2)
        runner.prefill(request, prompt[:-1])
    try:
        with _native_flashinfer(loaded):
            for request, prompt in zip(requests, prompts, strict=True):
                observed = [
                    runner.decode([request], [token], observe_layer=capture if index == 0 else None)
                    for index, token in enumerate([prompt[-1], *steps])
                ]
                for index, original in enumerate(_native_decode(loaded, prompt, steps, hidden_states=True)):
                    metrics.append(_check_logits(observed[index][0], original.logits[0, 0]))
                    if index == 0:
                        for layer in checkpoints:
                            errors = _errors(saved[layer][0], original.hidden_states[layer + 1][0, 0])
                            assert errors["relative_l2"] <= 2e-2, errors
        assert backend.request_stats("short")["sequence_length"] == 6
        assert backend.request_stats("long")["page_count"] == 3
        assert backend.request_stats("long")["tail_length"] == 3
        ragged = runner.decode(requests, [steps[-1], steps[-1]])
        assert ragged.shape[0] == 2 and torch.isfinite(ragged).all().item()
        assert backend.request_stats("long")["tail_length"] == 4
    finally:
        for request in requests:
            backend.release(request)
    assert backend.memory_stats()["live_cache_bytes"] == 0
    print("FlashInfer vs original Qwen with equivalent attention:", _worst(metrics))


def _worst(metrics: list[dict]) -> dict:
    return {key: max(row[key] for row in metrics) for key in metrics[0]}


@torch.inference_mode()
def test_pageturn_first_token_after_prefill_reads_existing_sealed_page(loaded):
    runner = Qwen2Runner(loaded, make_backend("pageturn-int8", CACHE_BUDGET))
    result = generate(runner, [_prompt(loaded, 65)], 4, stop_at_eos=False, check_finite=True)
    (before,) = result.first_step_cache["before_decode"]
    (after,) = result.first_step_cache["after_decode"]
    assert before["sequence_length"] == 64
    assert before["sealed_page_count"] == 1
    assert before["tail_length"] == 0
    assert after["sequence_length"] == 65
    assert after["sealed_page_count"] == 1
    assert after["tail_length"] == 1
    assert len(result.token_ids[0]) == 4
    assert len(result.decode_step_ms) == 3
    assert result.final_cache_stats["live_cache_bytes"] == 0

    reused = generate(runner, [_prompt(loaded, 1)], 1, stop_at_eos=False)
    assert reused.first_step_cache["before_decode"][0]["sequence_length"] == 0
    assert reused.first_step_cache["after_decode"][0]["tail_length"] == 1
    assert reused.final_cache_stats["live_cache_bytes"] == 0


@torch.inference_mode()
def test_full_tail_attends_to_same_bf16_values_before_seal(loaded, monkeypatch):
    prompt = _prompt(loaded, 64)
    backend = make_backend("pageturn-int8", CACHE_BUDGET)
    runner = Qwen2Runner(loaded, backend)
    original_decode = backend.decode
    checks = []

    def verify_attention(layer, q):
        state = backend.pool.requests["boundary"]
        assert state.sealed_page_count == 0 and state.tail_length == 63
        k, v = gather_history(backend.pool, layer, state.slot)
        assert k.shape[0] == v.shape[0] == 64
        expected = attention(q[0], k, v).to(torch.bfloat16)
        actual = original_decode(layer, q)[0]
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
        checks.append(_errors(actual, expected))
        return actual.unsqueeze(0)

    monkeypatch.setattr(backend, "decode", verify_attention)
    backend.reserve("boundary", 64, 1)
    try:
        runner.prefill("boundary", prompt[:-1])
        runner.decode(["boundary"], [prompt[-1]])
        assert backend.request_stats("boundary")["sealed_page_count"] == 1
        assert backend.request_stats("boundary")["tail_length"] == 0
    finally:
        backend.release("boundary")
    assert len(checks) == 28
    print("Full BF16 tail vs identical cached input in FP32 oracle:", _worst(checks))


def test_failed_batch_admission_cleans_up_before_prefill(loaded):
    runner = Qwen2Runner(loaded, make_backend("pageturn-int8", CACHE_BUDGET))
    prompt = _prompt(loaded, 8)
    with pytest.raises(CapacityError):
        generate(runner, [prompt, prompt], 1024)
    assert runner.backend.memory_stats()["live_cache_bytes"] == 0
    with pytest.raises(ValueError, match="32768-token"):
        generate(runner, [[prompt[0]] * MAX_LENGTH], 1)


@torch.inference_mode()
def test_full_teacher_forced_model_verification(loaded, tmp_path):
    """Sixteen fixed prompt recipes and 64 subsequent single-token steps each."""
    backend = make_backend("flashinfer-bf16", 256 * 2**20)
    runner = Qwen2Runner(loaded, backend)
    rows = []
    for case_id, length in enumerate(MODEL_TEST_CASES):
        prompt = _prompt(loaded, length, case_id)
        teacher = _prompt(loaded, 64, case_id + len(MODEL_TEST_CASES))
        backend.reserve(case_id, len(prompt), len(teacher) + 1)
        try:
            runner.prefill(case_id, prompt[:-1])
            logits = torch.stack([runner.decode([case_id], [token])[0] for token in [prompt[-1], *teacher]])
        finally:
            backend.release(case_id)

        same_flashinfer = []
        original_sdpa = []
        with _native_flashinfer(loaded):
            for index, original in enumerate(_native_decode(loaded, prompt, teacher)):
                same_flashinfer.append(_errors(logits[index], original.logits[0, 0]))
        for index, original in enumerate(_native_decode(loaded, prompt, teacher)):
            original_sdpa.append(_errors(logits[index], original.logits[0, 0]))
        native_full_prompt = loaded.model(
            torch.tensor([prompt], device=loaded.device), logits_to_keep=1, use_cache=False
        ).logits[0, 0]
        rows.append(
            {
                "prompt_length": length,
                "teacher_forced_steps": len(teacher),
                "prompt_ids": prompt,
                "teacher_ids": teacher,
                "same_attention_worst": _worst(same_flashinfer),
                "native_sdpa_same_split_worst": _worst(original_sdpa),
                "native_sdpa_same_split_worst_mean_abs_step": max(
                    range(len(original_sdpa)), key=lambda index: original_sdpa[index]["mean_abs"]
                ),
                "native_sdpa_full_prompt": _errors(logits[0], native_full_prompt),
            }
        )
    assert backend.memory_stats()["live_cache_bytes"] == 0
    evidence = {
        "cases": rows,
        "same_attention_worst": _worst([row["same_attention_worst"] for row in rows]),
        "native_sdpa_same_split_worst": _worst([row["native_sdpa_same_split_worst"] for row in rows]),
        "native_sdpa_full_prompt_worst": _worst([row["native_sdpa_full_prompt"] for row in rows]),
    }
    path = tmp_path / "model_integration.json"
    path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        f"Model verification evidence: {path}; "
        + json.dumps({k: v for k, v in evidence.items() if k != "cases"})
    )
    agreement = evidence["same_attention_worst"]
    assert agreement["relative_l2"] <= 1e-2 and agreement["mean_abs"] <= 2e-2, agreement


@torch.inference_mode()
def test_cancelled_generation_releases_slots_and_records_real_tokens(loaded):
    events = []
    runner = Qwen2Runner(loaded, make_backend("pageturn-int8", CACHE_BUDGET))
    result = generate(
        runner, [_prompt(loaded, 64)], 4, stop_at_eos=False, on_event=events.append, cancelled=lambda: True
    )
    assert result.cancelled and len(result.token_ids[0]) == 1
    assert [row["event_type"] for row in events] == [
        "request_admitted",
        "prefill_complete",
        "token_step",
        "page_sealed",
        "request_cancelled",
        "pages_released",
    ]
    assert events[2]["sampled_token_id"] == result.token_ids[0][0]
    assert events[3]["physical_page"] == events[3]["physical_page_ids"][0]
    assert events[-1]["live_cache_bytes"] == 0
    assert result.final_cache_stats["live_cache_bytes"] == 0


@pytest.mark.parametrize("backend_name", ("flashinfer-bf16", "pageturn-int8"))
@torch.inference_mode()
def test_ragged_model_decode_keeps_positions_and_pages_per_request(loaded, backend_name):
    lengths = (63, 64, 127, 2050)
    steps = 4
    prompts = [_prompt(loaded, length, case) for case, length in enumerate(lengths)]
    continuations = [_prompt(loaded, steps, case + 10) for case in range(len(lengths))]
    backend = make_backend(backend_name, 128 * 2**20, device=loaded.device)
    runner = Qwen2Runner(loaded, backend)
    events = []
    result = generate(
        runner, prompts, steps, continuations=continuations, stop_at_eos=False,
        check_finite=True, on_event=events.append,
    )

    assert [len(ids) for ids in result.token_ids] == [steps] * len(lengths)
    assert [row["sequence_length"] for row in result.first_step_cache["before_decode"]] == [
        length - 1 for length in lengths
    ]
    assert [row["sequence_length"] for row in result.first_step_cache["after_decode"]] == list(lengths)
    for step in range(steps):
        tokens = [event for event in events if event["event_type"] == "token_step" and event["step"] == step]
        assert [event["request_id"] for event in tokens] == list(range(len(lengths)))
        assert [event["committed_length"] for event in tokens] == [length + step for length in lengths]
        all_pages = [page for event in tokens for page in event["physical_page_ids"]]
        assert len(all_pages) == len(set(all_pages))

    if backend_name == "pageturn-int8":
        seals = [
            (event["step"], event["request_id"], event["logical_page"])
            for event in events if event["event_type"] == "page_sealed"
        ]
        assert seals == [(0, 1, 0), (1, 0, 0), (1, 2, 1)]
        assert result.decode_seal_counts == [1, 2, 0, 0]
        if not result.dispatch_fallback_steps:
            assert "triton-split-online-softmax" in result.decode_algorithms
        backend.pool.check_invariants()
    else:
        assert result.decode_seal_counts == [0] * steps
    assert sum(event["event_type"] == "pages_released" for event in events) == len(lengths)
    assert result.final_cache_stats["live_cache_bytes"] == 0


@torch.inference_mode()
def test_maximum_length_fixed_trace_and_memory_accounting(loaded, tmp_path):
    from pageturn.bench.decode import BACKENDS, DECODE_DEFAULTS, load_traces, trace_rows

    manifest, tokens = load_traces(DECODE_DEFAULTS["trace_manifest"], DECODE_DEFAULTS["validation_tokens"])
    case = next(row for row in manifest["cases"] if row["case_id"] == "b1_p32512")
    prompts, continuations = trace_rows(case, tokens)
    evidence = {}
    for name in BACKENDS:
        runner = Qwen2Runner(loaded, make_backend(name, 1024 * 2**20))
        result = generate(
            runner,
            prompts,
            256,
            stop_at_eos=False,
            continuations=continuations,
            check_finite=True,
        )
        assert len(result.token_ids[0]) == 256
        assert result.first_step_cache["before_decode"][0]["sequence_length"] == 32511
        assert result.first_step_cache["after_decode"][0]["sequence_length"] == 32512
        assert result.final_cache_stats["live_cache_bytes"] == 0
        evidence[name] = {
            "cache": result.last_in_use_cache_stats,
            "live_before_final_release": result.last_in_use_cache_stats["live_cache_bytes"],
            "dispatch_fallback_steps": result.dispatch_fallback_steps,
            "algorithms": result.decode_algorithms,
            "peak_torch_allocated_bytes": result.peak_torch_allocated_bytes,
            "peak_torch_reserved_bytes": result.peak_torch_reserved_bytes,
            "elapsed_ms": result.elapsed_ms,
        }
        del runner
        torch.cuda.empty_cache()
    reduction = (
        1
        - evidence["pageturn-int8"]["live_before_final_release"]
        / evidence["flashinfer-bf16"]["live_before_final_release"]
    )
    assert reduction >= 0.4
    evidence["live_cache_reduction"] = reduction
    path = tmp_path / "model_maximum_length.json"
    path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Maximum-length verification evidence: {path}; cache reduction {reduction:.2%}")


@torch.inference_mode()
def test_dense_native_sdpa_teacher_forcing_all_fixed_prompts(loaded, tmp_path):
    rows = []
    for case_id, length in enumerate(MODEL_TEST_CASES):
        prompt = _prompt(loaded, length, case_id)
        teacher = _prompt(loaded, 64, case_id + len(MODEL_TEST_CASES))
        runner = Qwen2Runner(loaded, _DenseSDPABackend(loaded.device))
        runner.prefill(case_id, prompt[:-1])
        native = _native_decode(loaded, prompt, teacher)
        scores = []
        for token, original in zip([prompt[-1], *teacher], native, strict=True):
            explicit = runner.decode([case_id], [token])[0]
            scores.append(_errors(explicit, original.logits[0, 0]))
        rows.append(
            {
                "prompt_length": length,
                "teacher_forced_steps": len(teacher),
                "metrics": _worst(scores),
            }
        )
    evidence = {"cases": rows, "worst": _worst([row["metrics"] for row in rows])}
    path = tmp_path / "model_dense_sdpa_integration.json"
    path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Dense native SDPA teacher-forced evidence: {path}; " + json.dumps(evidence["worst"]))
    assert evidence["worst"]["relative_l2"] <= 1e-2 and evidence["worst"]["mean_abs"] <= 2e-2


@torch.inference_mode()
def test_native_sdpa_through_real_bf16_pages(loaded, tmp_path, monkeypatch):
    """Keep production addressing, prefix copies, and appends while controlling only attention math."""
    from pageturn.backends import flashinfer_bf16

    def sdpa(q, k, v, *, causal=True):
        return (
            torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=causal,
                enable_gqa=True,
            )[0]
            .transpose(0, 1)
            .contiguous()
        )

    class DiagnosticPages(flashinfer_bf16.FlashInferBF16Backend):
        def reserve(self, request_id, prompt_length, max_new_tokens):
            super().reserve(request_id, prompt_length, max_new_tokens)
            self.order = torch.tensor(self._requests[request_id].pages, device=self.device)

        def decode(self, layer, q):
            (request_id,) = self._step().request_ids
            visible = self._requests[request_id].length + 1

            def gather(arena):
                pages = arena[layer].index_select(0, self.order[: (visible + PAGE_SIZE - 1) // PAGE_SIZE])
                return pages.transpose(1, 2).flatten(0, 1)[:visible]

            return sdpa(q, gather(self._k_pages), gather(self._v_pages), causal=False)

    monkeypatch.setattr(flashinfer_bf16, "causal_prefill", sdpa)
    backend = DiagnosticPages(CACHE_BUDGET)
    runner = Qwen2Runner(loaded, backend)
    rows = []
    for i, length in enumerate(MODEL_TEST_CASES):
        prompt = _prompt(loaded, length, i)
        teacher = _prompt(loaded, 64, i + len(MODEL_TEST_CASES))
        backend.reserve(i, length, len(teacher) + 1)
        scores, layers = [], {}
        try:
            runner.prefill(i, prompt[:-1])
            native = _native_decode(loaded, prompt, teacher, hidden_states=True)
            for index, (token, original) in enumerate(zip([prompt[-1], *teacher], native, strict=True)):
                saved = {}
                observe = index in (0, len(teacher))
                logits = runner.decode(
                    [i],
                    [token],
                    observe_layer=(lambda number, h, saved=saved: saved.update({number: h.clone()}))
                    if observe
                    else None,
                )
                scores.append(_errors(logits[0], original.logits[0, 0]))
                if observe:
                    layers[index] = {
                        n: _errors(saved[n][0], original.hidden_states[n + 1][0, 0]) for n in (0, 13, 26)
                    }
            rows.append(
                {
                    "prompt_length": length,
                    "teacher_forced_steps": len(teacher),
                    "metrics": _worst(scores),
                    "layers": layers,
                }
            )
        finally:
            backend.release(i)
        assert backend.memory_stats()["live_cache_bytes"] == 0
    worst = _worst([r["metrics"] for r in rows])
    evidence = {"cases": rows, "worst": worst}
    path = tmp_path / "model_paged_sdpa_integration.json"
    path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Paged BF16 vs native SDPA evidence: {path} " + json.dumps(worst))
    assert worst["relative_l2"] <= 1e-2 and worst["mean_abs"] <= 2e-2
    for row in rows:
        for checkpoint in row["layers"].values():
            assert all(measurement["relative_l2"] <= 1e-2 for measurement in checkpoint.values())
