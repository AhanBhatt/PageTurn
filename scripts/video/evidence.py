"""Read and validate the recorded inputs shown in the PageTurn demo."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

BF16 = "flashinfer-bf16"
INT8 = "pageturn-int8"
BACKENDS = (BF16, INT8)
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Trace:
    path: Path
    info: dict
    frames: dict[str, list[dict]]
    seals: list[dict]

    @classmethod
    def read(cls, path: Path, prompt_tokens: int, minimum_steps: int) -> "Trace":
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["input_tokens"] != prompt_tokens or info["steps"] < minimum_steps:
            raise ValueError(f"Unexpected workload in {path}")
        frames = {}
        for backend in BACKENDS:
            events = info["runs"][backend]["events"]
            prefill = [event for event in events if event["event_type"] == "prefill_complete"]
            steps = [event for event in events if event["event_type"] == "token_step"]
            if len(prefill) != 1 or len(steps) != info["steps"]:
                raise ValueError(f"Incomplete {backend} events in {path}")
            committed = [event["committed_length"] for event in prefill + steps]
            if committed != list(range(prompt_tokens - 1, prompt_tokens + info["steps"])):
                raise ValueError(f"Invalid committed length sequence in {path}")
            frames[backend] = prefill + steps

        seals = [event for event in info["runs"][INT8]["events"] if event["event_type"] == "page_sealed"]
        expected_lengths = [
            event["committed_length"] for event in frames[INT8][1:] if event["committed_length"] % 64 == 0
        ]
        if [seal["committed_length"] for seal in seals] != expected_lengths:
            raise ValueError(f"Incomplete seal events in {path}")
        for seal in seals:
            length = seal["committed_length"]
            if (
                seal["tail_length"] != 0
                or seal["logical_page"] != length // 64 - 1
                or seal["physical_page_ids"][-1] != seal["physical_page"]
            ):
                raise ValueError(f"Invalid sealed page transition in {path}")
        return cls(path, info, frames, seals)

    def frame(self, backend: str, step: int) -> dict:
        return self.frames[backend][step + 1]


@dataclass(frozen=True)
class Summary:
    path: Path
    run: dict
    rows: list[dict[str, str]]


def latest_summary(category: str, evidence: Path, results: Path | None) -> Summary | None:
    candidates = [evidence / category / "run.json"]
    if results is not None:
        candidates.extend((results / category).glob("*/run.json"))
    options = []
    for path in candidates:
        if not path.is_file():
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        settings = run.get("configuration", {})
        if run.get("status") != "completed":
            continue
        if category == "bench-capacity" and settings.get("cache_budget_mib") != 512:
            continue
        if category == "bench-decode" and Path(str(settings.get("config"))).name != "release.yaml":
            continue
        if category.startswith("eval-") and settings.get("split") != "test":
            continue
        summary = path.with_name("summary.csv")
        if summary.is_file():
            with summary.open(encoding="utf-8", newline="") as stream:
                options.append(Summary(summary, run, list(csv.DictReader(stream))))
    return max(options, key=lambda entry: entry.run["timestamp"], default=None)


@dataclass(frozen=True)
class Evidence:
    boundary: Trace
    long_context: Trace
    capacity: dict[str, dict]
    timing: dict[str, dict]
    timing_source: str
    ppl: list[dict]
    retrieval: list[dict]
    files: list[Path]

    @classmethod
    def load(cls, examples: Path, evidence: Path, results: Path | None) -> "Evidence":
        boundary = Trace.read(examples / "page_boundary.json", 63, 130)
        long_context = Trace.read(examples / "long_context.json", 8192, 256)
        if boundary.info["mode"] != "fixed-length greedy":
            raise ValueError("Expected a recorded greedy page-boundary run")
        if long_context.info["mode"] != "teacher-forced replay" or long_context.info["steps"] != 256:
            raise ValueError("Expected the recorded 256-step teacher-forced 8K run")

        capacity = latest_summary("bench-capacity", evidence, results)
        if capacity is None:
            raise FileNotFoundError("Missing a completed 512 MiB capacity summary")
        rows = {row["backend"]: row for row in capacity.rows if row["status"] == "ok"}
        if rows.keys() != set(BACKENDS) or any(
            int(row["cache_budget_bytes"]) != 512 * 2**20 for row in rows.values()
        ):
            raise ValueError("Capacity must contain both backends under the same 512 MiB budget")
        files = [boundary.path, long_context.path, capacity.path, capacity.path.with_name("run.json")]

        timing, timing_source = cls._timings(long_context, evidence, results, files)
        ppl, retrieval = [], []
        for category, table, expected in (
            ("eval-conditional-ppl", ppl, 3),
            ("eval-retrieval", retrieval, 6),
        ):
            entry = latest_summary(category, evidence, results)
            if entry is not None:
                if len(entry.rows) != expected:
                    raise ValueError(f"Incomplete completed test summary in {entry.path}")
                table.extend(entry.rows)
                files.extend((entry.path, entry.path.with_name("run.json")))
        ppl.sort(key=lambda row: int(row["context_tokens"]))
        retrieval.sort(key=lambda row: (row["task"], int(row["budget"])))
        return cls(boundary, long_context, rows, timing, timing_source, ppl, retrieval, files)

    @staticmethod
    def _timings(trace: Trace, evidence: Path, results: Path | None, files: list[Path]) -> tuple[dict, str]:
        latest = latest_summary("bench-decode", evidence, results)
        if latest is not None:
            # Compare equal workloads and only use completed, finite 8K results.
            rows = {
                row["backend"]: row
                for row in latest.rows
                if row["status"] == "ok"
                and row["backend"] in BACKENDS
                and int(row["batch"]) == 1
                and int(row["prompt_length"]) == 8192
                and int(row["continuation_length"]) == 256
            }
            if rows.keys() == set(BACKENDS):
                files.extend((latest.path, latest.path.with_name("run.json")))
                return (
                    rows,
                    f"Release benchmark · {min(int(row['runs']) for row in rows.values())} measured runs per backend",
                )
        return {
            backend: {
                "median_ttft_ms": trace.info["runs"][backend]["ttft_ms"],
                "median_step_ms": trace.info["runs"][backend]["median_step_ms"],
            }
            for backend in BACKENDS
        }, "Recorded preset · one replay per backend"

    def source_hashes(self) -> dict[str, str]:
        hashes = {}
        for path in self.files:
            absolute = path.absolute()
            name = absolute.relative_to(ROOT) if absolute.is_relative_to(ROOT) else absolute
            with path.open("rb") as stream:
                hashes[str(name)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return hashes
