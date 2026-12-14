"""Record paired model executions for the trace viewer."""

import json
from pathlib import Path
from statistics import median

from pageturn.assets import MODEL_PATH, write_json
from pageturn.runs import fingerprint, run_directory

TRACE_ROOT = Path("artifacts/examples")
BOUNDARY_PROMPT = (
    "Write a numbered list of twelve facts about how a language model uses a cache to generate words. "
    "Explain each fact in plain English. Include examples of how memory is used."
)
BACKENDS = ("flashinfer-bf16", "pageturn-int8")


def capture() -> None:
    import torch

    from pageturn.backends import make_backend
    from pageturn.bench.decode import DECODE_DEFAULTS, load_traces, trace_rows
    from pageturn.model.generation import generate
    from pageturn.model.loader import load_model
    from pageturn.model.qwen2_runner import Qwen2Runner

    loaded = load_model(MODEL_PATH)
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
            "preset": preset,
            "prompt": text,
            "input_sha256": fingerprint(inputs),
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
                backend = make_backend(name, config["cache_budget_mib"] * 2**20, device=loaded.device)
                runner = Qwen2Runner(loaded, backend)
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
                }
                with (path / "raw.jsonl").open("a") as f:
                    for event in events:
                        print(json.dumps(event), file=f)
                print(f"{preset} {name}: {len(tokens)} tokens, {sum(result.decode_seal_counts)} seals")
                del runner, backend
                torch.cuda.empty_cache()
            write_json(TRACE_ROOT / f"{preset}.json", bundle)


if __name__ == "__main__":
    capture()
