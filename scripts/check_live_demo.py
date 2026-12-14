#!/usr/bin/env python3
"""Exercise the FastAPI worker and cancellation against a real CUDA model, without opening a port."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from fastapi.testclient import TestClient

from pageturn.assets import write_json
from pageturn.demo.server import create_app
from pageturn.demo.trace import BOUNDARY_PROMPT


def check(client, backend, model="qwen", cancel=False):
    payload = {
        "model": model,
        "backend": backend,
        "prompt": BOUNDARY_PROMPT,
        "max_new_tokens": 160 if cancel else 8,
    }
    response = client.post("/api/jobs", json=payload)
    response.raise_for_status()
    endpoint = "/api/jobs/" + response.json()["id"]
    rejected = client.post("/api/jobs", json=payload)
    if rejected.status_code != 409:
        raise RuntimeError("The worker accepted simultaneous requests")
    events = []
    cancelled = False
    deadline = monotonic() + 180
    while True:
        if monotonic() > deadline:
            raise TimeoutError("Live worker exceeded the 180-second smoke test limit")
        result = client.get(endpoint, params={"offset": len(events)}).raise_for_status().json()
        events.extend(result["events"])
        if result["status"] not in ("loading", "running"):
            break
        if cancel and not cancelled and any(e["event_type"] == "page_sealed" for e in events):
            client.delete(endpoint).raise_for_status()
            cancelled = True
        sleep(0.04)
    expected = "cancelled" if cancel else "completed"
    if result["status"] != expected:
        raise RuntimeError(f"Expected {expected}, got {result['status']} {result.get('error')}")
    if not events or events[-1]["event_type"] != "pages_released" or events[-1]["live_cache_bytes"]:
        raise RuntimeError("Live cache did not drain")
    tokens = [e for e in events if e["event_type"] == "token_step"]
    if not tokens or (not cancel and len(tokens) != 8):
        raise RuntimeError("Unexpected response length")
    if (
        model == "qwen"
        and backend == "pageturn-int8"
        and not any(e["event_type"] == "page_sealed" for e in events)
    ):
        raise RuntimeError("The 63-token prompt did not exercise page sealing")
    return {
        "model": model,
        "backend": backend,
        "status": expected,
        "predictions": len(tokens),
        "output": tokens[-1]["output"],
        "first_prediction_ms": result["ttft_ms"],
        "overlapping_request_status": rejected.status_code,
        "final_live_bytes": events[-1]["live_cache_bytes"],
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/results/live-worker.json"))
    args = parser.parse_args()
    with TestClient(create_app()) as client:
        records = [
            check(client, name, model, cancel)
            for model, name, cancel in (
                ("qwen", "pageturn-int8", True),
                ("qwen", "pageturn-int8", False),
                ("qwen", "flashinfer-bf16", False),
                ("smollm2", "pageturn-int8", False),
                ("smollm2", "flashinfer-bf16", False),
            )
        ]
    write_json(args.output, {"prompt": BOUNDARY_PROMPT, "runs": records})
    for row in records:
        print(json.dumps({k: v for k, v in row.items() if k != "events"}))


if __name__ == "__main__":
    main()
