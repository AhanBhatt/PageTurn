#!/usr/bin/env python3
"""Diagnose the optional scaled E4M3FN cache on locked WikiText validation data.

Run from the checkout with the PageTurn WSL environment activated:

    python scripts/diagnose_fp8.py --preflight
    python scripts/diagnose_fp8.py --output artifacts/results/fp8-diagnostic.json

The default samples one saved validation window at each of 2K, 8K and 16K,
runs eight one-token forwards per window, and probes attention at layers 0,
14 and 27 during final-prompt replay. Set --probe-steps 0 for projection
statistics only. Cold model loading or CUDA compilation can add startup time.

The script uses the released FP8 divisors and saturation bounds. It compares
four attention values with the same Q and captured BF16 projections: raw FP32,
clamp-only FP32, FP32 after dequantizing the actual cache bytes, and the FA2
result. Unexpected byte mismatches implicate the pack/store path. Kernel error
is measured against the stored-byte oracle rounded to the actual output dtype.
Clipping and rounding differences are local to the sampled activations and
can interact. This diagnostic leaves all release settings unchanged.
"""

import argparse
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pageturn.assets import MODEL_PATH, read_lock, sha256, verify_hashes, write_json
from pageturn.cache.reference import attention
from pageturn.cache.request_state import PAGE_SIZE
from pageturn.eval.data import CONTEXTS, CONTINUATION, PREPARED, WINDOW_COUNTS, window_starts

ROOT = Path(__file__).resolve().parents[1]
FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
CACHE_BUDGET = 256 * 2**20
MEASURED_COUNTS = (
    "nonfinite_count",
    "clipped_count",
    "tokens_with_clipping",
    "rail_code_count",
    "changed_from_bf16_count",
    "rounded_after_clip_count",
    "underflow_to_zero_count",
)
COUNTS = ("scalar_count", "token_count", *MEASURED_COUNTS)
VALUES = ("input_min", "input_max", "source_energy", "clip_error_energy", "round_error_energy")


def validation_inputs(contexts: Sequence[int], index: int | None, steps: int) -> tuple[dict, list[dict]]:
    lock = read_lock()
    root = PREPARED / "wikitext"
    manifest = root / "validation.json"
    token_path = root / "validation.tokens.npy"
    info = json.loads(manifest.read_text(encoding="utf-8"))
    checks = {
        "split": "validation",
        "dataset_id": lock["dataset_id"],
        "dataset_config": lock["dataset_config"],
        "dataset_revision": lock["dataset_revision"],
        "tokenizer_revision": lock["model_revision"],
        "tokenizer_file_sha256": lock["model_sha256"]["tokenizer.json"],
        "token_sha256": sha256(token_path),
        "continuation_length": CONTINUATION,
    }
    if any(info[key] != expected for key, expected in checks.items()):
        raise ValueError("prepared WikiText validation data differs from the immutable input lock")
    tokens = np.load(token_path, allow_pickle=False, mmap_mode="r")
    if tokens.dtype != np.int32 or tokens.shape != (info["token_count"],):
        raise ValueError("unexpected WikiText validation token dtype or shape")
    expected_windows = [
        {"context": length, "starts": window_starts(len(tokens), length, CONTINUATION, count)}
        for length, count in zip(CONTEXTS, WINDOW_COUNTS["validation"], strict=True)
    ]
    if expected_windows != info["windows"]:
        raise ValueError("validation window offsets differ from the pinned selection rule")
    by_context = {group["context"]: group["starts"] for group in expected_windows}
    cases = []
    for length in contexts:
        selected = CONTEXTS.index(length) if index is None else index
        start = by_context[length][selected]
        stop = start + length
        cases.append(
            {
                "context_tokens": length,
                "window_index": selected,
                "start": start,
                "prompt": tokens[start:stop].tolist(),
                "targets": tokens[stop : stop + steps].tolist(),
            }
        )
    return {
        **checks,
        "manifest_sha256": sha256(manifest),
        "model_weights_sha256_from_lock": lock["model_sha256"]["model.safetensors"],
    }, cases


def quantized_values(raw: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a software clamped tensor and the expected E4M3FN bytes."""
    limit = FP8_MAX * scale
    clamped = raw.clamp(-limit, limit)
    codes = (clamped / scale).to(FP8)
    return clamped, codes


def projection_stats(source: torch.Tensor, scale: float) -> torch.Tensor:
    """Count FP8 saturation and rounding effects before writing the cache."""
    source = source.float()
    finite = torch.isfinite(source)
    raw = source.masked_fill(~finite, 0)
    clamped, codes = quantized_values(raw, scale)
    decoded = codes.float() * scale
    changed = raw != clamped
    per_token = changed.flatten(1).any(dim=1)
    counts = (
        (~finite).sum(),
        changed.sum(),
        per_token.sum(),
        (decoded.abs() == FP8_MAX * scale).sum(),
        (decoded != raw).sum(),
        (decoded != clamped).sum(),
        ((clamped != 0) & (decoded == 0)).sum(),
    )
    values = (
        source.masked_fill(~finite, torch.inf).amin(),
        source.masked_fill(~finite, -torch.inf).amax(),
        raw.square().sum(),
        (raw - clamped).square().sum(),
        (clamped - decoded).square().sum(),
    )
    return torch.stack(counts + values)


def difference(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    actual, reference = actual.float(), reference.float()
    delta = actual - reference
    return torch.stack((delta.abs().max(), delta.norm(), reference.norm()))


def packed_bytes(pages: torch.Tensor, indices: torch.Tensor, length: int) -> torch.Tensor:
    """Gather through uint8 so the diagnostic never needs float8 indexing."""
    selected = pages.view(torch.uint8).index_select(0, indices)
    return selected.transpose(1, 2).reshape(-1, pages.shape[1], pages.shape[-1])[:length]


def probe_attention(
    q: torch.Tensor,
    output: torch.Tensor,
    original: tuple[torch.Tensor, torch.Tensor],
    encoded: tuple[torch.Tensor, torch.Tensor],
    scales: tuple[float, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    dtype = output.dtype
    raw = tuple(tensor.float() for tensor in original)
    k_clamp, k_codes = quantized_values(raw[0], scales[0])
    v_clamp, v_codes = quantized_values(raw[1], scales[1])
    mismatches = torch.stack(
        (
            (k_codes.view(torch.uint8) != encoded[0]).sum(),
            (v_codes.view(torch.uint8) != encoded[1]).sum(),
        )
    )
    k_stored = encoded[0].view(FP8).float() * scales[0]
    v_stored = encoded[1].view(FP8).float() * scales[1]
    original_attention = attention(q, *raw)
    clipped_attention = attention(q, k_clamp, v_clamp)
    expected_rounded = attention(q, k_codes.float() * scales[0], v_codes.float() * scales[1])
    decoded_attention = attention(q, k_stored, v_stored)
    return mismatches, {
        "clipping": difference(clipped_attention, original_attention),
        "rounding_after_clipping": difference(expected_rounded, clipped_attention),
        "stored_vs_expected_codes": difference(decoded_attention, expected_rounded),
        "fa2_vs_stored_code_oracle": difference(output, decoded_attention.to(dtype)),
        "fa2_vs_bf16_history_oracle": difference(output, original_attention.to(dtype)),
    }


def diagnostic_backend(projection_rows, attention_rows, wanted_layers, probe_steps, device):
    from pageturn.backends.flashinfer_fp8 import FlashInferFP8Backend

    class DiagnosticFP8(FlashInferFP8Backend):
        def select(self, case: dict) -> None:
            self.context = case["context_tokens"]
            self.start = case["start"]
            self.pos = -1
            self.history = {}

        def observe(self, layer, stage, k, v):
            for kind, values, scale in (("K", k, self.k_scale), ("V", v, self.v_scale)):
                tag = {
                    "context_tokens": self.context,
                    "start": self.start,
                    "layer": layer,
                    "phase": stage,
                    "position": self.pos if stage == "decode" else None,
                    "projection": kind,
                    "scalar_count": values.numel(),
                    "token_count": len(values),
                    "scale": scale,
                    "saturation_limit": FP8_MAX * scale,
                }
                projection_rows.append((tag, projection_stats(values, scale)))

        def prefill(self, layer, request_id, q, k, v):
            self.observe(layer, "prefill", k, v)
            if probe_steps and layer in wanted_layers:
                self.history[layer] = ([k], [v])
            return super().prefill(layer, request_id, q, k, v)

        def begin_step(self, request_ids):
            (self.pos,) = super().begin_step(request_ids)
            return (self.pos,)

        def append(self, layer, k, v):
            self.observe(layer, "decode", k, v)
            if layer in self.history and self.pos - self.context + 1 < probe_steps:
                k_parts, v_parts = self.history[layer]
                k_parts.append(k)
                v_parts.append(v)
            super().append(layer, k, v)

        def decode(self, layer, q):
            output = super().decode(layer, q)
            if layer not in self.history or self.pos - self.context + 1 >= probe_steps:
                return output
            request = self._requests[self._step().request_ids[0]]
            length = self.pos + 1
            page_ids = torch.tensor(
                request.pages[: math.ceil(length / PAGE_SIZE)], dtype=torch.long, device=q.device
            )
            k_codes = packed_bytes(self._k_pages[layer], page_ids, length)
            v_codes = packed_bytes(self._v_pages[layer], page_ids, length)
            k_parts, v_parts = self.history[layer]
            mismatches, metrics = probe_attention(
                q[0],
                output[0],
                (torch.cat(k_parts), torch.cat(v_parts)),
                (k_codes, v_codes),
                (self.k_scale, self.v_scale),
            )
            tag = {
                "context_tokens": self.context,
                "start": self.start,
                "layer": layer,
                "position": self.pos,
                "attended_tokens": length,
                "algorithm": self.dispatch_stats()[0],
                "code_count_per_projection": k_codes.numel(),
            }
            attention_rows.append((tag, mismatches, metrics))
            return output

    return DiagnosticFP8(CACHE_BUDGET, device=device)


def reduce_metrics(row: dict) -> dict:
    count = row["scalar_count"] - row["nonfinite_count"]
    energy = row["source_energy"]
    return {
        **row,
        "clipped_fraction": row["clipped_count"] / max(count, 1),
        "rail_code_fraction": row["rail_code_count"] / max(count, 1),
        "tokens_with_clipping_fraction": row["tokens_with_clipping"] / max(row["token_count"], 1),
        "changed_from_bf16_fraction": row["changed_from_bf16_count"] / max(count, 1),
        "rounded_after_clip_fraction": row["rounded_after_clip_count"] / max(count, 1),
        "underflow_to_zero_fraction": row["underflow_to_zero_count"] / max(count, 1),
        "clip_relative_l2": math.sqrt(row["clip_error_energy"] / energy) if energy else 0.0,
        "round_relative_l2": math.sqrt(row["round_error_energy"] / energy) if energy else 0.0,
    }


def summarize_projections(rows: list[dict]) -> list[dict]:
    result = []
    for stage in ("prefill", "decode"):
        for kind in ("K", "V"):
            group = [row for row in rows if row["phase"] == stage and row["projection"] == kind]
            fields = (*COUNTS, "source_energy", "clip_error_energy", "round_error_energy")
            totals = {field: sum(row[field] for row in group) for field in fields}
            valid = [row for row in group if row["input_min"] is not None]
            result.append(
                reduce_metrics(
                    {
                        **totals,
                        "projection": kind,
                        "phase": stage,
                        "saturation_limit": group[0]["saturation_limit"],
                        "input_min": min((row["input_min"] for row in valid), default=None),
                        "input_max": max((row["input_max"] for row in valid), default=None),
                    }
                )
            )
    return result


def projection_records(rows) -> list[dict]:
    tensor = torch.stack([values for _, values in rows]).cpu().tolist()
    records = []
    for (tag, _), numbers in zip(rows, tensor, strict=True):
        num_counts = len(MEASURED_COUNTS)
        counts = dict(zip(MEASURED_COUNTS, map(int, numbers[:num_counts]), strict=True))
        values = {
            key: number if math.isfinite(number) else None
            for key, number in zip(VALUES, numbers[num_counts:], strict=True)
        }
        records.append(reduce_metrics({**tag, **counts, **values}))
    return records


def attention_records(rows) -> list[dict]:
    records = []
    for tag, mismatches, metrics in rows:
        counts = mismatches.cpu().tolist()
        differences = {}
        for name, values in metrics.items():
            max_abs, l2, denominator = values.cpu().tolist()
            if not all(map(math.isfinite, (max_abs, l2, denominator))):
                raise RuntimeError(f"nonfinite attention in probe {tag}")
            differences[name] = {
                "max_abs": max_abs,
                "l2": l2,
                "reference_l2": denominator,
                "relative_l2": l2 / denominator if denominator else None,
            }
        records.append({**tag, "k_code_mismatches": counts[0], "v_code_mismatches": counts[1], **differences})
    return records


@torch.inference_mode()
def run(cases: list[dict], args: argparse.Namespace) -> dict:
    from pageturn.model.loader import load_model
    from pageturn.model.qwen2_runner import Qwen2Runner

    started = perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("The diagnostic needs CUDA. Use --preflight for a CPU-only input check.")
    lock = read_lock()
    verify_hashes(
        MODEL_PATH,
        {
            name: lock["model_sha256"][name]
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json")
        },
    )
    loaded = load_model(MODEL_PATH)
    projection_rows, attention_rows = [], []
    backend = diagnostic_backend(
        projection_rows, attention_rows, set(args.layers), args.probe_steps, loaded.device
    )
    runner = Qwen2Runner(loaded, backend)
    for case in cases:
        print(f"Validation context {case['context_tokens']:,} at offset {case['start']:,}", flush=True)
        prompt, targets = case["prompt"], case["targets"]
        backend.select(case)
        backend.reserve(0, len(prompt), len(targets))
        try:
            runner.prefill(0, prompt[:-1])
            for token in [prompt[-1], *targets[:-1]]:
                runner.decode([0], [token])
        finally:
            backend.release(0)
            backend.history.clear()
    torch.cuda.synchronize(loaded.device)
    projections = projection_records(projection_rows)
    checks = attention_records(attention_rows)
    return {
        "gpu": torch.cuda.get_device_name(loaded.device),
        "torch": torch.__version__,
        "elapsed_seconds_including_model_load": perf_counter() - started,
        "scales": {"K": backend.k_scale, "V": backend.v_scale},
        "projection_totals": summarize_projections(projections),
        "projection_rows": projections,
        "attention_rows": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contexts", type=int, choices=CONTEXTS, nargs="+", default=CONTEXTS)
    parser.add_argument(
        "--window-index", type=int, choices=range(4), help="Override the saved window selected per context"
    )
    parser.add_argument("--steps", type=int, default=8, help="Teacher-forced one-token forwards per case")
    parser.add_argument(
        "--layers", type=int, nargs="+", default=(0, 14, 27), help="Layers for the attention probes"
    )
    parser.add_argument("--probe-steps", type=int, default=1, help="Probe this many initial decode steps")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/results/fp8-diagnostic.json")
    parser.add_argument(
        "--preflight", action="store_true", help="Verify validation input selection without GPU work"
    )
    args = parser.parse_args()
    if not 1 <= args.steps <= 32 or not 0 <= args.probe_steps <= min(args.steps, 4):
        parser.error("use 1–32 decode steps and at most four attention probe steps")
    if not 1 <= len(set(args.layers)) <= 6 or any(layer not in range(28) for layer in args.layers):
        parser.error("use between one and six distinct probe layers in [0, 27]")
    if len(set(args.contexts)) != len(args.contexts):
        parser.error("contexts must be distinct")
    output = args.output.absolute()
    os.chdir(ROOT)
    provenance, cases = validation_inputs(args.contexts, args.window_index, args.steps)
    selection = [{key: case[key] for key in ("context_tokens", "window_index", "start")} for case in cases]
    setup = {
        "input": provenance,
        "windows": selection,
        "teacher_forced_steps": args.steps,
        "attention_probe_layers": sorted(set(args.layers)),
        "attention_probe_steps": args.probe_steps,
    }
    if args.preflight:
        print(json.dumps(setup, indent=2))
        return
    result = run(cases, args)
    write_json(output, {**setup, **result})
    for row in result["projection_totals"]:
        bounds = [abs(row[key]) for key in ("input_min", "input_max") if row[key] is not None]
        magnitude = f"{max(bounds):.4g}" if bounds else "no finite values"
        print(
            f"{row['phase']:>7s} {row['projection']}: max |x| "
            f"{magnitude} vs {row['saturation_limit']:g} limit, "
            f"{row['clipped_fraction']:.3%} clipped and {row['rounded_after_clip_fraction']:.3%} rounded"
        )
    if result["attention_rows"]:
        probes = result["attention_rows"]
        mismatches = sum(row["k_code_mismatches"] + row["v_code_mismatches"] for row in probes)
        print(f"{len(probes)} attention probes, {mismatches} stored-code mismatches")
        for component in ("clipping", "rounding_after_clipping", "fa2_vs_stored_code_oracle"):
            values = [row[component]["relative_l2"] for row in probes]
            top = max((value for value in values if value is not None), default=None)
            if top is not None:
                print(f"  {component}: max relative L2 {top:.6g}")
    print(output)


if __name__ == "__main__":
    main()
