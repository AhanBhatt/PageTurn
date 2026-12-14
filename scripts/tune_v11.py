"""Development-only fixed-input CUDA graph tuning. No held-out cases or seeds."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch

from pageturn.cache.reference import attention
from pageturn.geometry import QWEN, SMOLLM2
from pageturn.kernels.append import append_tail, copy_prefill_tail
from pageturn.kernels.decode import SUPPORTED_SPLITS, _launch_mixed, decode
from pageturn.kernels.dispatch import (
    AUTO_DISPATCH,
    DEFAULT_CHOICE,
    DEFAULT_DISPATCH,
    DecodeChoice,
    DecodeDispatch,
    profile_key,
)
from pageturn.kernels.seal import pack_pages

ROOT = Path("artifacts/v1.1/tuning")
DEVICE = torch.device("cuda")
MODELS = {"qwen": QWEN, "smollm2": SMOLLM2}
SEED = 17
WARMUP = 25
ROUNDS = 7
REPEATS = 25


def geometry_tuple(model):
    g = MODELS[model]
    return g.num_query_heads, g.num_kv_heads, g.head_dim, g.max_length


def _metadata(values):
    return torch.tensor(values, device=DEVICE, dtype=torch.int32)


class DevelopmentCase:
    """One layer of slotted HND cache. No model, host planning or sealing in timing."""

    def __init__(self, model, batch, length):
        hq, hkv, d, limit = geometry_tuple(model)
        pages, offset = divmod(length - 1, 64)
        rng = torch.Generator(device=DEVICE).manual_seed(SEED)
        self.slots = _metadata(range(batch))
        self.offsets = _metadata([offset] * batch)
        self.table = torch.full((batch, limit // 64), -1, device=DEVICE, dtype=torch.int32)
        ids = torch.randperm(batch * pages, device=DEVICE, generator=rng).int().view(batch, pages)
        self.table[:, :pages] = ids
        k = torch.empty((batch * pages, hkv, 64, d), dtype=torch.int8, device=DEVICE)
        v = torch.empty_like(k)
        ks = torch.empty((batch * pages, hkv, d), device=DEVICE)
        vs = torch.empty((batch * pages, hkv, 64), device=DEVICE)
        kt = torch.full((batch, hkv, 64, d), torch.nan, dtype=torch.bfloat16, device=DEVICE)
        vt = torch.full_like(kt, torch.nan)
        self.tails = kt, vt
        self.q = torch.randn((batch, hq, d), device=DEVICE, generator=rng).bfloat16()
        self.output = torch.empty_like(self.q)
        self.diagnostic = torch.empty_like(self.q, dtype=torch.float32)
        self.new_k = torch.empty((batch, hkv, d), dtype=torch.bfloat16, device=DEVICE)
        self.new_v = torch.empty_like(self.new_k)
        self.args = (
            self.q, k, v, ks, vs, kt, vt, self.table, _metadata([pages] * batch), self.offsets, self.slots,
        )
        self.cache_bytes = sum(t.nbytes for t in self.args[1:])
        self.scratch = torch.empty(batch * hq * max(SUPPORTED_SPLITS) * (d + 2), device=DEVICE)
        refs = []
        for row in range(batch):
            key, value = torch.randn((2, length, hkv, d), generator=rng, device=DEVICE).bfloat16()
            idx = ids[row]
            pack_pages(key[:-1], value[:-1], k, v, ks, vs, idx)
            copy_prefill_tail(key[:-1], value[:-1], kt, vt, row, pages * 64)
            self.new_k[row] = key[-1]
            self.new_v[row] = value[-1]
            keys = (k[idx].float() * ks[idx, :, None, :]).transpose(1, 2).reshape(-1, hkv, d)
            values = (v[idx].float() * vs[idx, :, :, None]).transpose(1, 2).reshape(-1, hkv, d)
            refs.append(attention(
                self.q[row], torch.cat((keys, key[pages * 64:].float())),
                torch.cat((values, value[pages * 64:].float())),
            ))
        self.reference = torch.stack(refs)

    def prepare(self, choice, fused):
        batch, heads, dim = self.q.shape
        options = choice._asdict()
        workspace = 0
        if choice.splits > 1:
            size = batch * heads * choice.splits * (dim + 2)
            options["scratch"] = self.scratch[:size].view(batch, heads, choice.splits, dim + 2)
            workspace = options["scratch"].nbytes
        if fused:
            options.update(append_k=self.new_k, append_v=self.new_v)

        def launch(fp32=False):
            if not fused:
                append_tail(*self.tails, self.new_k, self.new_v, self.slots, self.offsets)
            return decode(
                *self.args, **options, output_fp32=fp32, output=self.diagnostic if fp32 else self.output,
            )

        def poison():
            for tail in self.tails:
                tail[self.slots, :, self.offsets] = torch.nan

        def verify():
            for tail, expected in zip(self.tails, (self.new_k, self.new_v), strict=True):
                torch.testing.assert_close(tail[self.slots, :, self.offsets], expected, atol=0, rtol=0)
            torch.testing.assert_close(self.output, self.reference.bfloat16(), atol=2e-3, rtol=2e-2)

        poison()
        fp32 = launch(True)
        torch.testing.assert_close(fp32, self.reference, atol=1e-4, rtol=1e-3)
        error = (fp32 - self.reference).abs().max().item()
        poison()
        launch()
        verify()
        # Inspect the actual BF16-output kernel (or FP32 partial producer)
        # outside both capture and measurement, including the fused variant.
        kernel = _launch_mixed(
            *self.args, options.get("scratch", self.output), **choice._asdict(),
            include_append=True, validate_metadata=False, append_k=options.get("append_k"),
            append_v=options.get("append_v"),
        )
        resources = {
            "registers_per_thread": kernel.n_regs, "spills": kernel.n_spills,
            "shared_bytes": kernel.metadata.shared,
        }
        graph = capture(launch)
        poison()
        graph.replay()
        verify()
        return graph.replay, workspace, error, resources


def capture(launch):
    """Capture warmed, preallocated work on the calling nondefault stream."""
    for _ in range(3):
        launch()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        launch()
    finally:
        graph.capture_end()
    return graph


def measure(launches):
    times = [[] for _ in launches]
    for launch in launches:
        for _ in range(WARMUP):
            launch()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    order = list(range(len(launches)))
    for round_id in range(ROUNDS):
        rotation = (round_id // 2) % len(order)
        current = order[rotation:] + order[:rotation]
        for i in current if round_id % 2 == 0 else reversed(current):
            launch = launches[i]
            start.record()
            for _ in range(REPEATS):
                launch()
            end.record()
            end.synchronize()
            times[i].append(round(start.elapsed_time(end) * 1000 / REPEATS, 5))
    return times


def old_choice(model, batch, length):
    # Reconstruct the legacy cutoff for the control, including its fallback.
    if model == "qwen":
        for entry in json.loads(DEFAULT_DISPATCH.read_text())["choices"]:
            if entry["batch"] == batch and length <= entry["length"]:
                return DecodeChoice(entry["splits"], entry["num_warps"], entry["tile_tokens"])
    return DEFAULT_CHOICE


def candidates(phase, model, batch, length, prior):
    control = old_choice(model, batch, length)
    yield control, False
    if phase == "split":
        for grouped in (False, True):
            for count in SUPPORTED_SPLITS:
                if count <= min(length // 64, 128 if grouped else 32):
                    yield DecodeChoice(count, 4, 64, grouped), False
    elif phase == "tile":
        for grouped in (False, True):
            best = fastest([row for row in prior["records"] if row["choice"]["grouped"] == grouped])
            selected = DecodeChoice(**best["choice"])
            for warps, tile in [(4, 64), (2, 32), (4, 32), (2, 64), (8, 64)]:
                yield selected._replace(num_warps=warps, tile_tokens=tile), False
                if grouped and MODELS[model].head_dim == 128:
                    yield selected._replace(num_warps=warps, tile_tokens=tile, blocked=True), False
    elif phase == "fusion":
        best = DecodeChoice(**fastest(prior["records"])["choice"])
        yield best, False
        yield best, True


def fastest(records):
    return min(records, key=lambda record: record["median_us"])


def measure_case(case, schedules):
    launches = []
    records = []
    for choice, fused in dict.fromkeys(schedules):
        launch, workspace, error, resources = case.prepare(choice, fused)
        launches.append(launch)
        records.append({
            "choice": choice._asdict(), "fused_append": fused, "workspace_bytes": workspace,
            "max_abs_fp32": error, "correctness": "passed", "kernel": resources,
        })
    for record, times in zip(records, measure(launches), strict=True):
        record.update(round_us=times, median_us=statistics.median(times))
    return records


def cases():
    for model, geometry in MODELS.items():
        for length in (512, 1024, 2048, 4096, 8192, 16384, 24576, 32768):
            if length > geometry.max_length:
                continue
            for batch in (1, 2, 4, 8, 16):
                yield model, batch, length


def read_rows(path):
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(row["model"], row["batch"], row["length"]): row for row in rows}


def tune(root, phase):
    previous = {"split": None, "tile": "split", "fusion": "tile"}[phase]
    prior = read_rows(root / f"{previous}.jsonl") if previous else {}
    dest = root / f"{phase}.jsonl"
    existing = read_rows(dest)
    identity = profile_key(DEVICE)
    for row in (*existing.values(), *prior.values()):
        if row["profile_key"] != identity:
            raise RuntimeError("output already contains data for a different environment")
    for key in cases():
        if key in existing:
            continue
        model, batch, length = key
        case = DevelopmentCase(*key)
        schedules = candidates(phase, *key, prior[key] if previous else None)
        records = measure_case(case, schedules)
        record = {
            "phase": phase, "model": model, "batch": batch, "length": length,
            "geometry": geometry_tuple(model), "profile_key": identity,
            "cache_bytes": case.cache_bytes, "records": records,
        }
        with dest.open("a") as out:
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
        winner = fastest(records)
        print(phase, key, winner["choice"], winner["fused_append"], winner["median_us"], flush=True)
        del case


def freeze(root, dest):
    results = read_rows(root / "fusion.jsonl")
    choices = []
    identity = profile_key(DEVICE)
    for key in cases():
        row = results[key]
        if row["profile_key"] != identity:
            raise RuntimeError("cannot freeze results from a different device")
        candidates = row["records"]
        best = fastest(candidates)
        # Prefer a standalone append unless fusion wins by at least 2%.
        unfused = fastest([r for r in candidates if not r["fused_append"]])
        if best["median_us"] >= 0.98 * unfused["median_us"]:
            best = unfused
        control = candidates[0]
        if best["median_us"] >= 0.98 * control["median_us"]:
            best = control
        choices.append({
            "geometry": row["geometry"], "batch": row["batch"], "length": row["length"],
            **best["choice"], "fused_append": best["fused_append"], "median_us": best["median_us"],
        })
    profile = {
        "schema": 2, "profile_key": identity, "choices": choices,
        "environment": json.loads((root / "method.json").read_text())["environment"],
        "selection_sha256": hashlib.sha256((root / "fusion.jsonl").read_bytes()).hexdigest(),
        "length_policy": "First measured ceiling within a batch and geometry. SM-aware fallback elsewhere.",
    }
    dest.write_text(json.dumps(profile, indent=2) + "\n")
    for model, batch, length in cases():
        hq, hkv, d, limit = geometry_tuple(model)
        dispatch = DecodeDispatch(
            DEVICE, dest, query_heads=hq, kv_heads=hkv, head_dim=d, max_length=limit,
        )
        for visible in range(length - 64, length + 1):
            _, fallback = dispatch.pick(batch, visible)
            if fallback:
                raise AssertionError((model, batch, visible))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["split", "tile", "fusion", "freeze", "all"])
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--profile", type=Path, default=AUTO_DISPATCH)
    parser.add_argument("--environment", default="local")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    metadata = {
        "environment": args.environment, "profile_key": profile_key(DEVICE), "seed": SEED,
        "sources": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path("scripts/tune_v11.py"), Path("configs/dispatch.json"),
                *sorted(Path("src/pageturn/kernels").glob("*.py")),
            ]
        },
        "warmup": WARMUP, "rounds": ROUNDS, "repetitions": REPEATS, "page_size": 64,
        "precision": "BF16 projections, tail and output, INT8 K/V, FP32 scales and accumulation",
        "layout": "permuted HND, uniform lengths per batch",
        "timing": "CUDA events, alternating single-layer graph replay, static warm cache",
        "selection": "Retain a change only if its median is more than 2% below the control.",
        "scope": "append + attention + merge where split, excluding seal, host planning and metadata commit",
    }
    path = args.output / "method.json"
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError("use a fresh directory for a changed environment or timing protocol")
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        for phase in ("split", "tile", "fusion", "freeze"):
            if args.phase in (phase, "all"):
                if phase == "freeze":
                    freeze(args.output, args.profile)
                else:
                    tune(args.output, phase)


if __name__ == "__main__":
    main()
