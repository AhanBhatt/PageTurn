"""Regenerate the technical report's measurement tables from portable v1.1 evidence."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path("artifacts/v1.1")
RUN = ROOT / "results"
PT = "pageturn-int8"
LABEL = {PT: "PT", "bf16-tc": "TC", "bf16-core": "Core", "bf16-tc-16": "TC16", "fp8": "FP8"}
SECTIONS = {"development": "Qwen development", "held_out": "Qwen held-out", "smollm2": "SmolLM2"}
OUTPUT = Path("docs/results_v11.md")


def load(path):
    return json.loads(path.read_text())


def rows(name, file="summary.csv"):
    with (RUN / name / file).open() as handle:
        return list(csv.DictReader(handle))


def records(name):
    with (RUN / name / "raw.jsonl").open() as handle:
        return [json.loads(line) for line in handle]


def table(headings, data):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    yield line(headings)
    yield line(["---"] + ["---:"] * (len(headings) - 1))
    for row in data:
        if len(row) != len(headings):
            raise ValueError(f"Bad row for {headings}")
        yield line(row)
    yield ""


def amount(value, digits=2):
    return "—" if value in (None, "") else f"{float(value):,.{digits}f}"


def mib(value):
    return amount(int(value) / 2**20, 1) if value else "—"


def change(ratio):
    return "—" if ratio is None else f"{ratio - 1:+.2%}"


def interval(ci):
    return " to ".join(change(x) for x in ci)


def paired(summary):
    yield "## Paired cache and model workloads\n"
    yield (
        "All times are mean synchronized wall milliseconds per step, including the final prompt replay. "
        "Each case has eight matched 64-step rounds and one excluded warmup. Pairs share weights and "
        "validation tokens in the model run. Synthetic cache runs use matching inputs for every layer. "
        "Every trajectory ends with a seal. See [the protocol](v11_protocol.md) for the time boundaries.\n"
    )
    yield (
        "PT uses INT8 pages and a BF16 tail. Core and TC are FlashInfer BF16 with CUDA and tensor cores. "
        "TC16 fixes the tensor-core split at 16 pages. FP8 is the E4M3FN KV control. The BF16 minimum is "
        "reselected inside each paired bootstrap draw. Negative change favors PT. The two-mode column "
        "keeps the preregistered comparison, excluding only TC16. The suite rows use equal-weight geometric "
        "mean ratios. Missing observations appear as dashes.\n"
    )
    original = summary["preregistered"]
    aggregates = []
    for group, old in zip(summary["suites"], original["suites"], strict=True):
        aggregates.append(
            [
                SECTIONS[group["suite"]],
                group["scope"],
                group["paired"],
                group.get("wins", "—"),
                change(group.get("ratio")),
                interval(group.get("ci", [])),
                change(old.get("ratio")),
                interval(old.get("ci", [])),
            ]
        )
    yield from table(
        ["Suite", "Scope", "Pairs", "PT wins", "Change", "95% interval", "Two modes", "95% interval"],
        aggregates,
    )
    for scope in ("cache", "model"):
        yield "### " + ("Complete cache step" if scope == "cache" else "Full-model decode") + "\n"
        data = []
        for row, old in zip(summary["cases"], original["cases"], strict=True):
            if row["scope"] != scope:
                continue
            data.append(
                [
                    SECTIONS[row["suite"]],
                    row["batch"],
                    f"{row['visible']:,}",
                    *(amount(row["mean_ms"].get(k), 3) for k in LABEL),
                    LABEL.get(row.get("fastest"), "—"),
                    change(row["ratio"]),
                    interval(row.get("ci", [])),
                    change(old["ratio"]),
                ]
            )
        yield from table(
            [
                "Suite",
                "B",
                "Visible",
                *LABEL.values(),
                "BF16 winner",
                "PT change",
                "95% interval",
                "Two modes",
            ],
            data,
        )
    yield "### Model memory at the final position\n"
    yield (
        "Each pair gives PT then the fastest BF16 mode for that case, in MiB. Live storage counts "
        "valid KV, scales and live metadata. Reserved includes capacity that was never populated. "
        "The peak is the maximum PyTorch allocation during decode, after preparing the prefix.\n"
    )
    data = []
    for row in summary["cases"]:
        if row["scope"] != "model" or row["ratio"] is None:
            continue
        values = [
            " / ".join(mib(row[key][m]) for m in (PT, row["fastest"]))
            for key in ("logical_bytes", "reserved_bytes", "workspace_bytes", "peak_bytes")
        ]
        data.append(
            [SECTIONS[row["suite"]], row["batch"], row["visible"] + 63, *values, row["fallback_steps"][PT]]
        )
    yield from table(
        ["Suite", "B", "Last position¹", "Live KV", "Reserved", "Workspace", "Peak", "Fallbacks"], data
    )
    yield (
        "¹ One-based position, after 64 submissions. Fallback counts come from warmup. "
        "[Raw trajectories](../artifacts/v1.1/results/comparison/rounds.jsonl) include individual "
        "model timings, planning samples, validation hashes and unsupported rows.\n"
    )


def graph():
    yield "## Static one-layer launch ablation\n"
    yield (
        "Wall µs per repeated fixed input. Each launch includes append, attention, merge when split, "
        "and any seal. Both modes reuse a prebuilt plan. Graph capture and replay here cannot measure "
        "dynamic metadata or full-model latency. [Round data](../artifacts/v1.1/results/graphs.json).\n"
    )
    data = []
    for case in load(RUN / "graphs.json")["cases"]:
        for ratio in case["ratios"]:
            modes = {r["backend"]: r["mean_us"] for r in case["records"] if r["mode"] == ratio["mode"]}
            data.append(
                [
                    ratio["mode"],
                    case["batch"],
                    case["length"],
                    *(amount(modes[k]) for k in LABEL if k != "fp8"),
                    change(ratio["pt_over_fastest_bf16"]),
                    interval(ratio["paired_95pct"]),
                ]
            )
    yield from table(["Mode", "B", "Tokens", "PT", "TC", "Core", "TC16", "PT change", "95% interval"], data)


def kernels():
    yield "## Isolated Qwen kernel suite\n"
    cases = records("bench-kernels")
    measured = [case for case in cases if case.get("records")]
    total = sum(len(c["records"]) for c in measured)
    yield (
        f"{len(measured)} of {len(cases)} fixtures completed with {total:,} operation measurements. "
        "Each fixture includes untimed numerical checks and repeated CUDA events. For each workload, "
        "take the median time over rounds, then the median PT / preplanned FlashInfer BF16 tensor-core "
        "ratio across seeds and layouts. Combined includes append, merge and any seal. "
        "[Complete observations](../artifacts/v1.1/results/bench-kernels/raw.jsonl) include the custom BF16, "
        "explicit dequantization, split, non-split, rotation and isolated-operation controls.\n"
    )
    grouped = defaultdict(list)
    for case in measured:
        index = {r["backend"]: r for r in case["records"]}
        row = index["pageturn-dispatch"]
        key = row["suite"], row["timing_mode"], row["batch"], max(row["lengths"])
        grouped[key].append(
            [
                row["median_us"] / index["flashinfer-bf16"]["median_us"],
                index["pageturn-combined"]["median_us"] / index["flashinfer-bf16-combined"]["median_us"],
                int(row["fallback"]),
            ]
        )
    data = []
    for (suite, mode, b, length), samples in sorted(grouped.items()):
        attention, combo, fallbacks = zip(*samples, strict=True)
        data.append(
            [
                suite,
                mode,
                b,
                length,
                len(samples),
                change(median(attention)),
                sum(x < 1 for x in attention),
                change(median(combo)),
                sum(x < 1 for x in combo),
                sum(fallbacks),
            ]
        )
    yield from table(
        ["Suite", "Cache", "B", "Max visible", "Cases", "Attention", "Wins", "Combined", "Wins", "Fallbacks"],
        data,
    )
    for case in cases:
        if not case.get("records"):
            yield f"- {case['case_id']} — {case['status']}\n"


def integrated():
    yield "## Fixed Qwen generation workloads\n"
    yield (
        "These are a separate five-run comparison with 256 teacher-forced outputs. BF16 uses FlashInfer "
        "tensor cores. First-token time includes prefill. Decode median and p95 cover subsequent steps. "
        "Outputs/s includes prefill and cleanup. Live KV, workspace and PyTorch peak allocation are in MiB. "
        "[Raw runs](../artifacts/v1.1/results/bench-decode/raw.jsonl).\n"
    )
    data = []
    for r in rows("bench-decode"):
        data.append(
            [
                "PT" if r["backend"] == PT else "BF16",
                r["batch"],
                r["prompt_length"],
                r["status"],
                *(
                    amount(r[k])
                    for k in ("median_ttft_ms", "median_step_ms", "p95_step_ms", "median_tokens_per_second")
                ),
                *(mib(r[k]) for k in ("live_cache_bytes", "workspace_bytes", "peak_torch_allocated_bytes")),
            ]
        )
    yield from table(
        [
            "KV",
            "B",
            "Prompt",
            "Status",
            "First ms",
            "Median ms",
            "p95 ms",
            "Outputs/s",
            "Live KV",
            "Space¹",
            "Peak",
        ],
        data,
    )
    yield "¹ Attention workspace, separate from the reserved cache.\n"
    yield "## Admission under a 512 MiB cache budget\n"
    yield (
        "Each request reserves 8,192 prompt positions and 256 output positions. Different admitted "
        "batch sizes change the workload and can amortize weight reads. [Capacity records]"
        "(../artifacts/v1.1/results/bench-capacity/raw.jsonl).\n"
    )
    yield from table(
        [
            "KV",
            "Admitted",
            "Reserved MiB",
            "Live MiB",
            "Workspace MiB",
            "Peak MiB",
            "Median ms",
            "p95 ms",
            "Outputs/s",
        ],
        [
            [
                "PT" if r["backend"] == PT else "BF16",
                r["admitted"],
                *(
                    mib(r[k])
                    for k in (
                        "reserved_cache_bytes",
                        "live_cache_bytes",
                        "workspace_bytes",
                        "peak_torch_allocated_bytes",
                    )
                ),
                *(amount(r[k]) for k in ("median_step_ms", "p95_step_ms", "tokens_per_second")),
            ]
            for r in rows("bench-capacity")
        ],
    )
    yield "### Sampled device usage\n"
    yield (
        "One-second device samples include other GPU clients. The largest observed value is a lower bound "
        "on the actual peak. Each row spans both backends and includes startup.\n"
    )
    data = []
    for category in ("bench-kernels", "bench-decode", "bench-capacity"):
        source = RUN / category / "device-telemetry.jsonl"
        sampled = [json.loads(s) for s in source.read_text().splitlines()]
        vals = [r["memory_used_mib"] for r in sampled if r.get("memory_used_mib") is not None]
        if vals:
            data.append([category, len(vals), amount(min(vals), 0), amount(max(vals), 0)])
    yield from table(["Stage", "Samples", "Min MiB", "Max MiB"], data)


def quality():
    yield "## Qwen quality on held-out test inputs\n"
    yield (
        "Each WikiText window scores 256 continuation tokens conditioned on the indicated context. "
        "Relative perplexity change uses the matched BF16 scores. The quality target permits a 2% increase "
        "per context. Retrieval uses 64 matched examples per task and budget. Intervals resample paired "
        "windows or prompts. Retrieval differences are percentage points and the BF16 floor is 70%.\n"
    )
    ppl, retrieval = [], []
    for code, label, filename in [("pageturn", "PT", "summary.csv"), ("fp8", "FP8", "fp8-summary.csv")]:
        for r in rows("eval-conditional-ppl", filename):
            ppl.append(
                [
                    label,
                    r["context_tokens"],
                    r["windows"],
                    r["scored_tokens_per_backend"],
                    amount(r["bf16_ppl"], 4),
                    amount(r[code + "_ppl"], 4),
                    f"{float(r['relative_ppl_change']):+.3%}",
                    " to ".join(f"{float(r[k]):+.3%}" for k in ("paired_ci_low", "paired_ci_high")),
                    r["meets_2pct_target"],
                ]
            )
        for r in rows("eval-retrieval", filename):
            retrieval.append(
                [
                    label,
                    r["task"],
                    r["budget"],
                    f"{float(r['bf16_accuracy']):.2%}",
                    f"{float(r[code + '_accuracy']):.2%}",
                    f"{float(r['accuracy_change']) * 100:+.2f}",
                    " to ".join(f"{float(r[k]) * 100:+.2f}" for k in ("paired_ci_low", "paired_ci_high")),
                    r["baseline_meets_70pct_floor"],
                ]
            )
    yield from table(
        [
            "KV",
            "Context",
            "Windows",
            "Scored tokens",
            "BF16 PPL",
            "PPL",
            "Change",
            "95% interval",
            "Target met",
        ],
        ppl,
    )
    yield from table(
        ["KV", "RULER task", "Budget", "BF16", "Score", "Δ pp", "95% interval", "Floor met"], retrieval
    )
    yield (
        "[WikiText windows](../artifacts/v1.1/results/eval-conditional-ppl/raw.jsonl) · "
        "[RULER examples](../artifacts/v1.1/results/eval-retrieval/raw.jsonl) · "
        "[Cross-kernel controls](../artifacts/v1.1/results/model-logit-gates.json)\n"
    )


def profiles():
    yield "## Isolated profiling on ENV-01\n"
    folder = RUN / "profiles"
    traces = {r["case"]: r for r in load(folder / "timeline.json")["profiles"]}
    counters = load(folder / "counters.json")["profiles"]
    phases = {
        "BatchPrefillWithPagedKVCacheKernel": "Attention",
        "PersistentVariableLengthMergeStatesKernel": "Merge",
        "_decode_grouped": "Grouped",
        "_decode_paged": "Per head",
        "_merge": "Merge",
        "_append": "Append",
        "_pack": "Seal",
    }
    yield (
        "The Nsight Systems column gives median µs per launch over ten pairs. The other columns "
        "come from separate Nsight Compute counter replays of one pair. Reads and writes are physical DRAM "
        "traffic. Fused append appears inside the attention launch. Registers are per thread, occupancy and "
        "SM throughput are percentages, spills count executed spill instructions.\n"
    )
    data = []
    for case in counters:
        traced = traces[case["case"]]["per_kernel"]
        for launch in case["kernels"]:
            metrics = launch["metrics"]
            backend, kernel = launch["backend"], launch["name"]
            event = next(r for r in traced if (r["backend"], r["name"]) == (backend, kernel))
            data.append(
                [
                    case["case"],
                    "PT" if backend == PT else "BF16",
                    phases.get(kernel, kernel),
                    amount(event["device_time"]["median_us"]),
                    metrics["registers_per_thread"],
                    amount(metrics["achieved_occupancy_pct"]),
                    amount(metrics["sm_throughput_pct"]),
                    amount(metrics["dram_read_bytes"] / 2**20, 4),
                    amount(metrics["dram_write_bytes"] / 2**20, 4),
                    metrics["register_spill_instructions"],
                ]
            )
    yield from table(
        ["Case", "KV", "Phase", "µs", "Regs", "Occ.", "SM", "Read MiB", "Write MiB", "Spills"], data
    )
    yield (
        "[Counter records](../artifacts/v1.1/results/profiles/counters.json) · "
        "[Timeline summaries](../artifacts/v1.1/results/profiles/timeline.json) · "
        "[Compiled resources](../artifacts/v1.1/results/profiles/kernel-resources.json)\n"
    )
    yield "## Profiling the complete step and the transformer\n"
    yield (
        "A separate PyTorch profiler pass samples two submissions, the penultimate ordinary step and "
        "the sealing step of each trajectory. The total sums CUDA operation times in the profile. It excludes "
        "host gaps and is sensitive to profiler overhead. The original column uses the pre-optimization "
        "runtime with the original schedule. GEMV includes kernels with gemv in their profiled names.\n"
    )
    data = []
    for name, path in [("Original", ROOT / "baseline"), ("Candidate", RUN / "comparison")]:
        for profile in sorted(path.glob("*-pageturn-int8-*.json")):
            scope, _, _, visible = profile.stem.split("-")
            ops = [op for op in load(profile) if op["type"].endswith("CUDA")]

            def total(substrings, operations=ops):
                return (
                    sum(r["device_us"] for r in operations if any(k in r["op"].lower() for k in substrings))
                    / 1000
                )

            data.append(
                [
                    name,
                    scope,
                    int(visible),
                    sum(o["count"] for o in ops),
                    *(
                        amount(total(keys), 3)
                        for keys in [("_decode_",), ("_merge",), ("_pack",), ("gemv",), ("",)]
                    ),
                ]
            )
    yield from table(
        [
            "Runtime",
            "Scope",
            "First visible",
            "CUDA ops",
            "Attention ms",
            "Merge ms",
            "Seal ms",
            "GEMV ms",
            "Sum ms",
        ],
        data,
    )


def build():
    initial = RUN.name == "initial"
    data = load((RUN if initial else ROOT) / "summary.json")
    sections = [
        "# PageTurn v1.1 measurement tables\n",
        (
            f"ENV-01 · Candidate [`{data['commit'][:7]}`](https://github.com/AhanBhatt/PageTurn/commit/{data['commit']}) "
            "· [Interpretation](technical_report.md) · [Ledger](../artifacts/v1.1/results/reproduction-steps.tsv)\n"
        ),
        (
            "Qwen denotes Qwen2.5-1.5B-Instruct. SmolLM2 denotes SmolLM2-360M-Instruct. "
            "Weights are BF16 throughout. The cache format varies by column.\n"
        ),
        *paired(data),
        *integrated(),
        *quality(),
        *graph(),
        *kernels(),
        *profiles(),
    ]
    if initial:
        sections[0] = "# PageTurn v1.1 first candidate measurements\n"
        sections.insert(
            2,
            "This run completed the benchmarks but failed the original profiler audit. "
            "See the [original audit](../artifacts/v1.1/initial/original-audit.json), "
            "[recheck](../artifacts/v1.1/initial/corrected-audit.json) and "
            "[investigation](experiments.md#checking-stack-and-local-memory).\n",
        )
    return "\n".join(sections).replace("../artifacts/v1.1/results/", f"../{RUN.as_posix()}/")


if __name__ == "__main__":
    OUTPUT.write_text(build())
    RUN = ROOT / "initial"
    OUTPUT.with_name("results_initial_v11.md").write_text(build())
