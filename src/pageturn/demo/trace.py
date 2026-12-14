"""Record paired model executions for the trace viewer."""

import json
from pathlib import Path
from statistics import median

from pageturn.assets import sha256, write_json
from pageturn.runs import fingerprint, run_directory

HISTORY_ROOT = Path("artifacts/examples")
TRACE_ROOT = Path("artifacts/v1.1/examples")


def trace_file(preset: str) -> Path:
    name = f"{preset}.json"
    path = TRACE_ROOT / name
    return path if path.is_file() else HISTORY_ROOT / name


BOUNDARY_PROMPT = (
    "Write a numbered list of twelve facts about how a language model uses a cache to generate words. "
    "Explain each fact in plain English. Include examples of how memory is used."
)
BACKENDS = ("flashinfer-bf16", "pageturn-int8")


def check_bundle(bundle, raw_events=None):
    """Reconcile serialized events and their source identity before publication."""
    fields = {k: v for k, v in bundle.items() if k not in ("run_id", "revision", "timestamp", "runs")}
    expected_hash = fingerprint(fields)
    events = []
    if tuple(bundle["runs"]) != BACKENDS:
        raise ValueError("A trace requires both sequential backends")
    for name, run in bundle["runs"].items():
        for event in run["events"]:
            if (
                event["config_hash"] != expected_hash
                or event["run_id"] != bundle["run_id"]
                or event["backend"] != name
            ):
                raise ValueError("Trace event belongs to a different run, input or backend")
            events.append(event)
    if raw_events is not None and raw_events != events:
        raise ValueError("Raw trace differs from the playback bundle")
    if bundle.get("trace_source") is not None:
        source = bundle["trace_source"]
        receipt = Path("assets/prepared/perf-traces.json")
        if not receipt.exists():
            receipt = Path("artifacts/inputs/perf-traces.json")
        manifest = json.loads(receipt.read_text())
        case = source["case"]
        if (
            sha256(receipt) != source["manifest_sha256"]
            or source["split"] != "validation"
            or case not in manifest["cases"]
            or case["case_id"] != "b1_p8192"
            or manifest["token_sha256"] != source["token_sha256"]
        ):
            raise ValueError("Unrecognized validation trace")
        tokens = Path(manifest["token_file"])
        if tokens.exists():
            import numpy as np

            if sha256(tokens) != source["token_sha256"]:
                raise ValueError("Validation token file has changed")
            stream = np.load(tokens, allow_pickle=False, mmap_mode="r")
            start = case["starts"][0]
            middle = start + case["prompt_length"]
            end = middle + case["continuation_length"]
            if (
                fingerprint([stream[start:middle].tolist()]) != bundle["input_sha256"]
                or fingerprint([stream[middle:end].tolist()]) != bundle["continuation_sha256"]
            ):
                raise ValueError("Trace input or continuation differs from the saved validation window")


def capture() -> None:
    import torch

    from pageturn.backends import make_backend
    from pageturn.bench.decode import DECODE_DEFAULTS, load_traces, trace_rows
    from pageturn.model.generation import generate
    from pageturn.model.loader import load_model
    from pageturn.model.runner import DecoderRunner

    loaded = load_model(model="qwen")
    prompt = loaded.encode_prompt(BOUNDARY_PROMPT)
    if len(prompt) != 63:
        raise ValueError(f"Expected a 63-token boundary preset, got {len(prompt)}")
    source, stream = load_traces(DECODE_DEFAULTS["trace_manifest"], DECODE_DEFAULTS["validation_tokens"])
    case = next(c for c in source["cases"] if c["case_id"] == "b1_p8192")
    long_inputs, targets = trace_rows(case, stream)
    for preset, text, inputs, steps, truth in [
        ("page_boundary", BOUNDARY_PROMPT, [prompt], 160, None),
        (
            "long_context",
            "WikiText validation excerpt at offset " + str(case["starts"][0]),
            long_inputs,
            256,
            targets,
        ),
    ]:
        config = {
            "environment": "ENV-01",
            "model": "qwen",
            "preset": preset,
            "prompt": text,
            "input_sha256": fingerprint(inputs),
            "continuation_sha256": fingerprint(truth) if truth else None,
            "trace_source": {
                "case": case,
                "split": source["split"],
                "token_sha256": source["token_sha256"],
                "manifest_sha256": sha256(Path(DECODE_DEFAULTS["trace_manifest"])),
            }
            if truth
            else None,
            "steps": steps,
            "input_tokens": len(inputs[0]),
            "cache_budget_mib": 512,
            "mode": "teacher-forced replay" if truth else "fixed-length greedy",
            "eos": False,
        }
        with run_directory("trace", config) as (path, manifest):
            bundle = {
                **config,
                "run_id": path.name,
                "revision": manifest["git_sha"],
                "timestamp": manifest["timestamp"],
                "runs": {},
            }
            for name in BACKENDS:
                backend = make_backend(
                    name,
                    config["cache_budget_mib"] * 2**20,
                    device=loaded.device,
                    geometry=loaded.geometry,
                )
                runner = DecoderRunner(loaded, backend)
                # Initialize the relevant JITs on this device before recording an illustrative run.
                generate(runner, [prompt], 4, stop_at_eos=False)
                events = []
                result = generate(
                    runner,
                    inputs,
                    steps,
                    stop_at_eos=False,
                    continuations=truth,
                    on_event=events.append,
                    check_finite=True,
                )
                if result.final_cache_stats["live_cache_bytes"] != 0:
                    raise RuntimeError("Live bytes remain after capture")
                tokens = result.token_ids[0]
                for event in events:
                    event.update(run_id=path.name, config_hash=manifest["config_hash"])
                    if event["event_type"] == "token_step" and truth is None:
                        event["output"] = loaded.tokenizer.decode(
                            tokens[: event["step"] + 1], skip_special_tokens=True
                        )
                bundle["runs"][name] = {
                    "events": events,
                    "ttft_ms": result.ttft_ms,
                    "median_step_ms": median(result.decode_step_ms),
                    "peak_allocated_bytes": result.peak_torch_allocated_bytes,
                    "memory": result.last_in_use_cache_stats,
                    "algorithms": result.decode_algorithms,
                    "fallback_steps": result.dispatch_fallback_steps,
                }
                with (path / "raw.jsonl").open("a") as f:
                    for event in events:
                        print(json.dumps(event), file=f)
                print(f"{preset} {name}: {len(tokens)} tokens, {sum(result.decode_seal_counts)} seals")
                del runner, backend
                torch.cuda.empty_cache()
            events = [json.loads(line) for line in (path / "raw.jsonl").read_text().splitlines()]
            check_bundle(bundle, events)
            write_json(TRACE_ROOT / f"{preset}.json", bundle)


if __name__ == "__main__":
    capture()
