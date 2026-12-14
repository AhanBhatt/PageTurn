import json
import math
from types import SimpleNamespace

import pytest
import torch

from pageturn.eval.conditional_ppl import score_window
from pageturn.eval.data import RULER_ROOT, performance_traces, window_starts, wrap_ruler_rows
from pageturn.eval.records import append_record, paired_ci, resume_records
from pageturn.eval.retrieval import METRIC_SOURCE, clean_prediction, load_ruler_metric


def test_wikitext_windows_use_exact_even_integer_offsets() -> None:
    assert window_starts(114, 64, 10, 4) == [0, 13, 26, 40]
    assert window_starts(74, 64, 10, 1) == [0]
    with pytest.raises(ValueError, match="enough tokens"):
        window_starts(73, 64, 10, 4)
    with pytest.raises(ValueError, match="distinct window starts"):
        window_starts(75, 64, 10, 4)


def test_performance_traces_are_repeatable_and_cover_release_shapes() -> None:
    traces = performance_traces(99_999)
    assert traces == performance_traces(99_999)
    assert len(traces) == len({trace["case_id"] for trace in traces}) == 14
    for trace in traces:
        assert len(set(trace["starts"])) == trace["batch"]
        assert trace["continuation_length"] == 256
        assert max(trace["starts"]) + trace["prompt_length"] + 256 <= 99_999
    assert traces[-1]["prompt_length"] == 32_512
    assert traces[-1]["batch"] == 1


def test_ruler_wrapper_calls_chat_template_once_and_preserves_answer_prefix() -> None:
    calls = []

    def chat_template(messages, **kwargs):
        calls.append((messages, kwargs))
        return [15, 25, 35]

    tokenizer = SimpleNamespace(apply_chat_template=chat_template)
    raw = {"input": "the haystack", "index": 0, "answer_prefix": "The answer is ", "outputs": ["123"]}
    wrapped = wrap_ruler_rows([raw], tokenizer)
    assert wrapped == [{**raw, "token_ids": [15, 25, 35], "prompt_length": 3}]
    assert calls == [
        ([{"role": "user", "content": "the haystack"}], {"tokenize": True, "add_generation_prompt": True})
    ]


def test_official_ruler_substring_metric_and_control_character_cleanup() -> None:
    metric = load_ruler_metric(RULER_ROOT / METRIC_SOURCE)
    assert clean_prediction("   first\x01SECOND\tthird\t") == "first\nSECOND\nthird"
    assert metric(["needle: K2F", "wrong"], [["k2f"], ["expected"]]) == 50
    assert metric(["answer 1234"], [["123"]]) == 100


def test_teacher_forcing_scores_first_suffix_from_replayed_final_prompt_token() -> None:
    calls = []
    backend = SimpleNamespace(
        reserve=lambda request, prompt_size, limit: calls.append(("reserve", request, prompt_size, limit)),
        release=lambda request: calls.append(("release", request)),
        request_stats=lambda request: {},
        memory_stats=dict,
        dispatch_stats=lambda: ("test", False),
    )

    def decode(requests, tokens):
        calls.append(("decode", list(requests), list(tokens)))
        return torch.zeros((1, 20), dtype=torch.bfloat16)

    runner = SimpleNamespace(
        backend=backend,
        loaded=SimpleNamespace(device="cpu"),
        prefill=lambda request, tokens: calls.append(("prefix", request, tokens)),
        decode=decode,
    )
    result = score_window(runner, [3, 4, 5], [6, 7, 8, 9])
    assert result["scored_tokens"] == 4
    assert result["nll"] == pytest.approx(4 * math.log(20))
    assert calls == [
        ("reserve", 0, 3, 4),
        ("prefix", 0, [3, 4]),
        ("decode", [0], [5]),
        ("decode", [0], [6]),
        ("decode", [0], [7]),
        ("decode", [0], [8]),
        ("release", 0),
    ]


def test_paired_bootstrap_and_interrupted_record_recovery(tmp_path) -> None:
    assert paired_ci([0.1, 0.1, 0.1]) == pytest.approx((0.1, 0.1))
    assert paired_ci([0.1, 0.1], log_ratio=True) == pytest.approx((math.expm1(0.1), math.expm1(0.1)))
    stamp = {"split": "test", "sha256": "immutable"}
    assert resume_records(tmp_path, stamp) == {}
    raw = tmp_path / "raw.jsonl"
    finished = {"backend": "pageturn-int8", "case_id": "first", "nll": 23.45}
    append_record(raw, finished)
    with raw.open("a", encoding="utf-8") as stream:
        stream.write('{"case_id": "interrupted')
    assert resume_records(tmp_path, stamp) == {("pageturn-int8", "first"): finished}
    assert json.loads(raw.read_text(encoding="utf-8")) == finished
    with pytest.raises(ValueError, match="fingerprint"):
        resume_records(tmp_path, {**stamp, "split": "validation"})
