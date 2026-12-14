"""Viewer tests use committed recordings and never invoke a GPU worker."""

import json

import pytest
from fastapi.testclient import TestClient

from pageturn.demo.server import create_app, latest_summary, published_cases
from pageturn.demo.trace import BACKENDS, check_bundle, trace_file


def test_loopback_and_input_validation():
    with TestClient(create_app()) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/catalog", headers={"Host": "unexpected.example"}).status_code == 400
        assert client.get("/api/trace/nonexistent").status_code == 404
        assert client.get("/api/jobs/invalid").status_code == 404
        assert client.post("/api/jobs", json={"prompt": "   ", "backend": "pageturn-int8"}).status_code == 422
        assert client.post("/api/jobs", json={"prompt": "hello", "backend": "unknown"}).status_code == 422
        assert (
            client.post(
                "/api/jobs", json={"prompt": "hi", "backend": "pageturn-int8", "model": "x"}
            ).status_code
            == 422
        )
        catalog = client.get("/api/catalog").json()
        assert catalog["environment"] == "ENV-01" and "gpu" not in catalog


def test_matrix_missing_or_incomplete(tmp_path):
    matrix = tmp_path / "summary.json"
    assert published_cases(matrix) == []
    matrix.write_text("{")
    assert published_cases(matrix) == []
    matrix.write_text('{"cases": [{"scope": "cache"}]}')
    assert published_cases(matrix) == [{"scope": "cache"}]


@pytest.mark.parametrize(
    ("preset", "prompt", "steps"), [("page_boundary", 63, 160), ("long_context", 8192, 256)]
)
def test_recorded_pair(preset, prompt, steps):
    trace = json.loads(trace_file(preset).read_text())
    check_bundle(trace)
    assert trace["input_tokens"] == prompt
    for backend in BACKENDS:
        events = trace["runs"][backend]["events"]
        assert events[0]["event_type"] == "request_admitted"
        assert events[1]["event_type"] == "prefill_complete"
        assert events[1]["committed_length"] == prompt - 1
        assert events[-1]["event_type"] == "pages_released"
        assert events[-1]["live_cache_bytes"] == 0
        tokens = [e for e in events if e["event_type"] == "token_step"]
        assert len(tokens) == steps
        assert all(e["committed_length"] == prompt + i for i, e in enumerate(tokens))
        if backend == "pageturn-int8":
            seals = [e for e in events if e["event_type"] == "page_sealed"]
            assert [e["committed_length"] for e in seals] == [
                n for n in range(prompt, prompt + steps) if n % 64 == 0
            ]
            for e in tokens:
                assert e["committed_length"] == 64 * len(e["physical_page_ids"]) + e["tail_length"]
                assert e["tail_length"] < 64


def test_ignore_failed_and_development_evidence(tmp_path):
    category = "eval-conditional-ppl"
    for name, status, split in [
        ("a", "completed", "test"),
        ("b", "failed", "test"),
        ("c", "completed", "validation"),
    ]:
        folder = tmp_path / category / name
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(
            json.dumps(
                {
                    "configuration": {"split": split},
                    "timestamp": "9999" + name,
                    "git_sha": name,
                    "status": status,
                }
            )
        )
        (folder / "summary.csv").write_text("items\n56\n")
    assert latest_summary(category, tmp_path)["revision"] == "a"


def test_trace_rejects_stale_input_or_mixed_runs():
    trace = json.loads(trace_file("long_context").read_text())
    with pytest.raises(ValueError, match="Raw trace"):
        check_bundle(trace, raw_events=[])
    trace["input_sha256"] = "stale"
    with pytest.raises(ValueError, match="different run"):
        check_bundle(trace)


def test_viewer_bundles_optional_quality_with_the_matching_bf16_control():
    with TestClient(create_app()) as client:
        evidence = client.get("/api/catalog").json()["evidence"]
    for category, count in (("eval-conditional-ppl", 3), ("eval-retrieval", 6)):
        # A local, more recent single-candidate run must not borrow stale FP8 scores.
        primary = evidence[category]["rows"]
        assert len(primary) == count
        extra = evidence[category]["fp8"]
        if extra is not None:
            assert len(extra) == count
            key = "bf16_accuracy" if category == "eval-retrieval" else "bf16_ppl"
            assert [r[key] for r in primary] == [r[key] for r in extra]
