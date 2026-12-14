"""Rebuild a technical report offline from the published runs or a local results tree."""

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import median

from pageturn.assets import sha256
from pageturn.runs import record, write_summary

MIB = 2**20
BF16, INT8 = "flashinfer-bf16", "pageturn-int8"
SECTIONS = ("bench-capacity", "bench-decode", "bench-kernels", "eval-conditional-ppl", "eval-retrieval")


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _select(root, category):
    folder = root / category
    matches = []
    for path in [folder / "run.json", *folder.glob("*/run.json")]:
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        cfg = meta["configuration"]
        if meta.get("category") != category or meta["status"] != "completed" or cfg.get("quick"):
            continue
        if category.startswith("eval-") and cfg.get("split") != "test":
            continue
        if category == "bench-capacity" and cfg.get("cache_budget_mib") != 512:
            continue
        if category in ("bench-decode", "bench-kernels") and cfg.get("config") != "configs/release.yaml":
            continue
        matches.append((path.parent, meta))
    return max(matches, key=lambda item: item[1]["timestamp"], default=None)


def _table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(item).replace("|", "\\|") for item in row) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def _mib(row, field):
    return f"{float(row[field]) / MIB:,.2f}"


def _ms(row, field):
    return f"{float(row[field]):,.2f}" if row.get(field) else "—"


def _capacity(folder):
    rows = _csv(folder / "summary.csv")
    values = []
    for row in rows:
        if row["status"] != "ok":
            values.append([row["backend"], row["status"], *(["—"] * 8)])
            continue
        values.append(
            [
                row["backend"],
                row["admitted"],
                row["reserved_request_pages"],
                _mib(row, "live_cache_bytes"),
                _mib(row, "reserved_cache_bytes"),
                _mib(row, "workspace_bytes"),
                _mib(row, "peak_torch_allocated_bytes"),
                _ms(row, "median_step_ms"),
                _ms(row, "p95_step_ms"),
                _ms(row, "tokens_per_second"),
            ]
        )
    return [
        "## Admission under a 512 MiB cache budget",
        (
            "Each request reserves 8,192 prompt tokens and 256 outputs before execution. "
            "The pool includes metadata and all eight PageTurn tails. The workspace is separate. "
            "The two admitted batches run sequentially, once after warmup. Throughput here describes "
            "each admitted batch. Compare equal workloads in the next section. Memory units are MiB."
        ),
        _table(
            [
                "Backend",
                "Requests",
                "Pages assigned",
                "Live",
                "Pool",
                "Workspace",
                "Peak allocated",
                "Step ms",
                "p95 ms",
                "Outputs/s",
            ],
            values,
        ),
    ]


def _decode(folder):
    rows = _csv(folder / "summary.csv")
    raw = _jsonl(folder / "raw.jsonl")
    samples = {(r["case_id"], r["backend"]): r for r in raw}
    timings, memory, paired, startup = [], [], defaultdict(dict), []
    for r in rows:
        name = r["backend"]
        key = (r["case_id"], name)
        label = [r["batch"], r["prompt_length"], name]
        if r["status"] != "ok":
            timings.append([*label, r["status"], *(["—"] * 8)])
            continue
        paired[key[0]][name] = r
        s = samples[key]
        timings.append(
            [
                *label,
                r["algorithm"],
                _ms(r, "median_ttft_ms"),
                _ms(r, "median_step_ms"),
                _ms(r, "p95_step_ms"),
                _ms(r, "median_ordinary_step_ms"),
                _ms(r, "median_sealing_step_ms"),
                _ms(r, "median_cpu_planning_ms"),
                _ms(r, "median_tokens_per_second"),
                len(s["fallback_steps"]),
            ]
        )
        memory.append(
            [
                *label,
                *(
                    _mib(s, k)
                    for k in (
                        "live_cache_bytes",
                        "reserved_cache_bytes",
                        "reserved_cache_payload_bytes",
                        "reserved_cache_scales_bytes",
                        "reserved_cache_tails_bytes",
                        "reserved_cache_metadata_bytes",
                        "workspace_bytes",
                    )
                ),
                _mib(r, "peak_torch_allocated_bytes"),
                _mib(r, "peak_torch_reserved_bytes"),
            ]
        )
        startup.append(
            [
                *label,
                _ms(s, "model_load_ms"),
                f"{s['warmup_setup_elapsed_ms'][0][0]:,.2f}",
                f"{s['warmup_setup_elapsed_ms'][0][1]:,.2f}",
            ]
        )
    ratios = []
    for group in paired.values():
        if {BF16, INT8} <= group.keys():
            before, after = group[BF16], group[INT8]

            def change(key, before=before, after=after):
                return float(after[key]) / float(before[key]) - 1

            ratios.append(
                [
                    before["batch"],
                    before["prompt_length"],
                    f"{change('median_tokens_per_second'):+.1%}",
                    f"{change('median_step_ms'):+.1%}",
                    f"{change('live_cache_bytes'):+.1%}",
                    f"{change('cache_bytes'):+.1%}",
                    f"{change('peak_torch_allocated_bytes'):+.1%}",
                ]
            )
    return [
        "## Same-token Qwen decode",
        (
            "Both backends predict 256 outputs from identical token IDs. Five alternating measurements follow "
            "one warmup per backend. TTFT includes admission, sequential prefix prefill and final-token decode. "
            "Step statistics pool the 255 post-TTFT steps across rounds. Planning is host time already included "
            "in the run. Throughput includes prefill and cleanup. Fallback counts are per run out of 256. "
            "The frozen table ends at 16,384 visible tokens. Longer steps use non-split attention."
        ),
        _table(
            [
                "B",
                "Prompt",
                "Backend",
                "Algorithm or status",
                "TTFT ms",
                "Step ms",
                "p95 ms",
                "Ordinary ms",
                "Seal ms",
                "Plan ms",
                "Outputs/s",
                "Fallback",
            ],
            timings,
        ),
        "### Relative changes from FlashInfer BF16 to PageTurn",
        "Higher throughput and lower step time are favorable. Only completed pairs contribute.",
        _table(["B", "Prompt", "Outputs/s", "Step ms", "Live cache", "Pool", "Peak allocated"], ratios),
        "### Memory in MiB",
        (
            "Each pool reserves the exact page count for the workload plus eight spare pages. "
            "Live bytes measure committed data at the last input. Pool columns include capacity for "
            "unused slots. Workspace and PyTorch allocator peaks are separate. Peak allocated includes "
            "weights and intermediate buffers. Peak reserved includes allocator retention."
        ),
        _table(
            [
                "B",
                "Prompt",
                "Backend",
                "Live",
                "Pool",
                "Payload",
                "Scales",
                "Tails",
                "Metadata",
                "Workspace",
                "Peak allocated",
                "Peak reserved",
            ],
            memory,
        ),
        "<details><summary>Startup and warmup in milliseconds</summary>\n\n"
        "Model loading is shared across the matrix. Warmup includes first-use costs, which can vary "
        "with the compiler cache. The harness does not attribute every millisecond to compilation.\n\n"
        + _table(["B", "Prompt", "Backend", "Shared load", "Initial setup", "Warmup"], startup)
        + "\n\n</details>",
    ]


def _kernels(folder):
    rows = _csv(folder / "summary.csv")
    selections = defaultdict(dict)
    suites = defaultdict(set)
    for row in rows:
        key = row["case_id"]
        suites[row["suite"]].add(key)
        selections[key][row["backend"]] = row
    summary = []
    for suite, keys in suites.items():
        ratios = [float(selections[k]["pageturn-dispatch"]["speedup_median"]) for k in keys]
        combined = [float(selections[k]["pageturn-combined"]["speedup_median"]) for k in keys]
        summary.append(
            [
                suite,
                len(keys),
                f"{median(ratios):.3f}×",
                sum(r > 1 for r in ratios),
                f"{median(combined):.3f}×",
                sum(r > 1 for r in combined),
                sum(selections[k]["pageturn-dispatch"]["fallback"] == "True" for k in keys),
            ]
        )
    operations = (
        "flashinfer-bf16",
        "triton-bf16",
        "explicit-dequantized",
        "pageturn-nonsplit",
        "pageturn-split",
        "split-merge",
        "pageturn-dispatch",
        "pageturn-append",
        "pageturn-seal",
        "flashinfer-bf16-combined",
        "pageturn-combined",
    )
    examples, rotating = [], []
    for row in rows:
        if row["backend"] != "pageturn-dispatch" or row["seed"] != "101" or row["layout"] != "random":
            continue
        length = max(json.loads(row["lengths"]))
        group = selections[row["case_id"]]
        if row["timing_mode"] == "rotating":
            hot = next(
                r
                for r in rows
                if r["backend"] == row["backend"]
                and r["layout"] == row["layout"]
                and r["lengths"] == row["lengths"]
                and r["seed"] == row["seed"]
                and r["timing_mode"] == "hot"
            )
            rotating.append(
                [
                    row["batch"],
                    length,
                    _mib(row, "l2_bytes"),
                    row["working_set_copies"],
                    _mib(group[BF16], "working_set_bytes"),
                    _mib(row, "working_set_bytes"),
                    _ms(hot, "median_us"),
                    _ms(row, "median_us"),
                    _ms(group[BF16], "median_us"),
                ]
            )
        if row["suite"] == "main" or (
            row["suite"] == "boundary" and length in (63, 64, 65) and row["batch"] == "1"
        ):
            examples.append(
                [
                    row["batch"],
                    length,
                    row["splits"],
                    *(_ms(group.get(op, {}), "median_us") for op in operations),
                    (
                        f"{float(row['speedup_median']):.2f}× "
                        f"[{float(row['speedup_ci_low']):.2f}, {float(row['speedup_ci_high']):.2f}]"
                    ),
                ]
            )
    failures = _jsonl(folder / "failures.jsonl")
    return [
        "## One-layer isolated attention",
        (
            f"The harness recorded {len(selections)} timed cases, {len(rows):,} measured operations and "
            f"{len(failures)} failure or unsupported entries. The CSV includes every shape and seed. "
            "Each ratio is FlashInfer time divided by PageTurn time. Above 1× favors PageTurn. "
            "Suite rows give the median of per-case paired ratios, with equal weight per case. "
            "The 8,192 length occurs in both the main and boundary suites. Fallback indicates the "
            "non-split default outside the tuned batch or length table."
        ),
        _table(["Suite", "Cases", "Attention", "Wins", "Combined", "Wins", "Fallback"], summary),
        "### Ablations in microseconds",
        (
            "Random page order, seed 101, hot working set. Each row shows absolute medians. "
            "The split column includes merge. The separate merge column measures just that stage. "
            "Combined includes append, attention and any seal. FlashInfer uses a ready plan here. "
            "The paired attention ratio and 95% interval resample 30 matched rounds of 100 launches "
            "after 50 warmups. A dash means no such operation occurred."
        ),
        _table(
            [
                "B",
                "Visible",
                "Splits",
                "FI BF16",
                "Triton BF16",
                "Explicit FP32",
                "No split",
                "Split",
                "Merge",
                "Dispatch",
                "Append",
                "Seal",
                "Combined FI",
                "Combined PT",
                "Ratio [95%]",
            ],
            examples,
        ),
        "### Working set and L2 residency",
        (
            "These rows rotate populated attention buffers. Sizes are logical payload in MiB. "
            "The smaller append, merge and seal operations touch different ranges. Their raw records "
            "carry operation-specific footprints."
        ),
        _table(
            [
                "B",
                "Visible",
                "L2 MiB",
                "Copies",
                "FI MiB",
                "PT MiB",
                "PT hot µs",
                "PT rotating µs",
                "FI rotating µs",
            ],
            rotating,
        ),
    ]


def _quality(folder, *, ppl):
    raw = _jsonl(folder / "raw.jsonl")
    tables = []
    if ppl:
        tables.extend(
            [
                "## WikiText conditional continuation perplexity",
                (
                    "These are test windows from WikiText-2 raw. The model scores 256 ground-truth tokens "
                    "per window with FP32 log-softmax. Exponentiating total NLL divided by the token count "
                    "gives conditional continuation perplexity for the specified subset. Each relative change "
                    "uses FlashInfer BF16 as the denominator. The paired 95% intervals use 10,000 window "
                    "resamples with seed 2027. The 2% target applies to point estimates."
                ),
            ]
        )
    else:
        tables.extend(
            [
                "## RULER retrieval subset with Qwen chat formatting",
                (
                    "The pinned NIAH metric checks a case-insensitive substring in the cleaned greedy "
                    "response. Each task and budget uses 64 paired examples with up to 32 outputs. "
                    "The interval is the 95% paired change in percentage points over 10,000 example "
                    "resamples with seed 2027. A loss is a BF16 success and candidate failure. A gain "
                    "is the reverse. A BF16 score below 70% makes preservation claims unreliable. "
                    "The target allows up to two net additional failures per cell."
                ),
            ]
        )
    for filename, label, title in (
        ("summary.csv", "pageturn", "PageTurn INT8"),
        ("fp8-summary.csv", "fp8", "FlashInfer E4M3FN"),
    ):
        if not (folder / filename).exists():
            continue
        rows = _csv(folder / filename)
        tables.append(f"### {title}")
        entries = []
        for r in rows:
            ci = f"[{100 * float(r['paired_ci_low']):+.2f}, {100 * float(r['paired_ci_high']):+.2f}]"
            if ppl:
                entries.append(
                    [
                        r["context_tokens"],
                        r["windows"],
                        r["scored_tokens_per_backend"],
                        f"{float(r['bf16_ppl']):.4f}",
                        f"{float(r[label + '_ppl']):.4f}",
                        f"{float(r['relative_ppl_change']):+.2%}",
                        ci,
                        _mib(r, label + "_live_cache_bytes"),
                        _mib(r, label + "_reserved_cache_bytes"),
                        "met" if r["meets_2pct_target"] == "True" else "**missed**",
                    ]
                )
            else:
                net = int(r["bf16_only"]) - int(r[label + "_only"])
                entries.append(
                    [
                        r["task"],
                        r["budget"],
                        f"{r['min_prompt_tokens']}–{r['max_prompt_tokens']}",
                        f"{float(r['bf16_accuracy']):.2%}",
                        f"{float(r[label + '_accuracy']):.2%}",
                        r["both_correct"],
                        r["both_wrong"],
                        r["bf16_only"],
                        r[label + "_only"],
                        f"{100 * float(r['accuracy_change']):+.2f}",
                        ci,
                        "met" if r["baseline_meets_70pct_floor"] == "True" else "**low**",
                        "met" if net <= 2 else "**missed**",
                    ]
                )
        header = (
            [
                "Context",
                "Windows",
                "Scored",
                "BF16",
                title,
                "Change",
                "95% (%)",
                "Live MiB",
                "Pool MiB",
                "Target",
            ]
            if ppl
            else [
                "Task",
                "Budget",
                "Actual prompt",
                "BF16",
                title,
                "Both right",
                "Both wrong",
                "Lost",
                "Gained",
                "Δ pp",
                "95% (pp)",
                "Floor",
                "Target",
            ]
        )
        tables.append(_table(header, entries))
    steps = [len(s["dispatch_fallback_steps"]) for s in raw if s["backend"] == INT8]
    if steps:
        tables.append(
            f"PageTurn used the non-split fallback on {sum(steps):,} decode steps "
            f"across {sum(v > 0 for v in steps)} of {len(steps)} inputs."
        )
    return tables


def _telemetry(runs):
    summaries = []
    for name, (folder, _) in runs.items():
        path = folder / "device-telemetry.jsonl"
        if not path.is_file():
            continue
        values = [s for s in _jsonl(path) if s["event"] == "sample"]

        def measure(key, fn=max, values=values):
            items = [v[key] for v in values if v.get(key) is not None]
            return f"{fn(items):,.1f}" if items else "—"

        summaries.append(
            [
                name,
                len(values),
                measure("memory_used_mib"),
                measure("power_draw_w"),
                measure("gpu_temperature_c"),
                measure("sm_clock_mhz", median),
            ]
        )
    if not summaries:
        return []
    return [
        "## Device-wide telemetry",
        (
            "Periodic NVIDIA samples include the desktop and other processes. Maxima are the largest "
            "samples observed during the command. Brief peaks between samples can be missed. "
            "The median clock includes setup and idle periods."
        ),
        _table(["Run", "Samples", "Max used MiB", "Max W", "Max °C", "Median SM MHz"], summaries),
    ]


def _link(path, output):
    return Path(os.path.relpath(path.resolve(), output.parent.resolve())).as_posix().replace(" ", "%20")


def build_report(root: Path, run_dir: Path, output: Path):
    runs = {name: source for name in SECTIONS if (source := _select(root, name))}
    if not runs:
        raise ValueError(f"No completed release measurements under {root}")
    missing = [name for name in SECTIONS if name not in runs]
    sources = []
    hardware = set()
    for name, (folder, meta) in runs.items():
        hardware.add(meta["environment"].get("gpu") or "unreported")
        files = (
            "run.json",
            "summary.csv",
            "raw.jsonl",
            "failures.jsonl",
            "fp8-summary.csv",
            "device-telemetry.jsonl",
        )
        hashes = {f: sha256(folder / f) for f in files if (folder / f).is_file()}
        record(run_dir / "raw.jsonl", {"category": name, "source": str(folder), "sha256": hashes})
        sources.append(
            [
                f"[{name}]({_link(folder / 'run.json', output)})",
                meta["timestamp"][:19],
                meta["git_sha"][:10] if meta["git_sha"] else "unknown",
                meta["dirty"],
                f"[CSV]({_link(folder / 'summary.csv', output)})",
                f"[JSONL]({_link(folder / 'raw.jsonl', output)})",
                f"[Log]({_link(folder / 'failures.jsonl', output)})",
            ]
        )
    parts = ["# PageTurn technical report"]
    if missing:
        parts.append("**Partial report.** Missing completed release runs for " + ", ".join(missing) + ".")
    parts.extend(
        [
            "## Question and hardware",
            (
                "How much memory can an eager Qwen2.5-1.5B-Instruct runner save by compressing completed "
                "KV pages, and what happens to capacity, latency and quality? The control uses the same "
                "BF16 model, projections, positions and prompts with FlashInfer BF16 HND pages. It appends "
                "directly into its final page and plans once per step across 28 layers. The development "
                "comparison selected tensor cores."
            ),
            "GPU, driver, device memory and power limit as recorded by NVIDIA.\n\n"
            + "\n".join("- " + h for h in sorted(hardware)),
            "## Design and numerical contract",
            (
                "PageTurn combines paged KV storage with the asymmetric scale axes studied in "
                "[KIVI](https://arxiv.org/abs/2402.02750). The implementation uses 64-token pages, "
                "symmetric signed INT8 and FP32 scales. One scale per post-RoPE key channel accommodates "
                "channels with different magnitudes. Value scales follow the range of each token. "
                "Completed pages cost 960,512 bytes across all layers versus 1,835,008 in BF16. "
                "Eight mutable BF16 tails add 14 MiB. Packing only a complete page avoids recalculating "
                "the key scales after every append."
            ),
            (
                "For a C-token prompt the first C−1 tokens populate the cache during causal BF16 prefill. "
                "The last prompt token enters one-token decode and predicts the first output. Each layer "
                "appends before attending, so all 64 tail entries are still BF16 on the sealing step. "
                "It packs after attention. The runner publishes the new page once all layers finish."
            ),
            (
                "Triton reads the sealed pages through a page table and expands INT8 tiles in registers. "
                "For each tile, the online softmax rescales its running normalizer and weighted value sum "
                "to the larger of the old and new maxima. Split decode creates more independent GPU work "
                "at low batch sizes. Each partition writes an FP32 maximum, normalizer and weighted sum. "
                "A second kernel merges these states with the same rescaling rule. The measured split "
                "operation includes both launches. The explicit FP32 comparison materializes the history."
            ),
            (
                "The correctness tests isolate runner wiring, kernel arithmetic on the same stored cache, "
                "and changes in model behavior. The optimized FlashInfer route and native SDPA differ "
                "beyond the proposed cross-kernel logit tolerances. Matched attention arithmetic is "
                "essential when interpreting the integration checks. See the companion validation notes."
            ),
        ]
    )
    for name, (folder, _) in runs.items():
        if name == "bench-capacity":
            parts.extend(_capacity(folder))
        elif name == "bench-decode":
            parts.extend(_decode(folder))
        elif name == "bench-kernels":
            parts.extend(_kernels(folder))
        else:
            parts.extend(_quality(folder, ppl=name == "eval-conditional-ppl"))
    parts.extend(_telemetry(runs))
    parts.extend(
        [
            "## Reproduction and scope",
            (
                "This is a single-device, single-stream eager implementation for fixed requests and one "
                "Qwen geometry. The 32K functional check exercises the position limit. The quality sets "
                "cover shorter contexts. The measurements cannot establish quality on arbitrary text or "
                "performance on another GPU."
            ),
            "Use the [release script](" + _link(Path("scripts/reproduce_release.sh"), output) + ") from "
            "the repository root. The report selects the latest completed standard run per category "
            "under the requested results tree, excluding quick runs, validation splits and other budgets. "
            "The manifest column links to the recorded environment and configuration. Timestamps are UTC.",
            _table(["Manifest", "Started", "Revision", "Dirty", "Summary", "Raw", "Failures"], sources),
        ]
    )
    companions = [
        ("Architecture", "architecture"),
        ("Numerics", "numerics"),
        ("Model validation", "model_validation"),
        ("Timing method", "benchmark_method"),
        ("Profiling and experiments", "experiments"),
        ("Limitations", "limitations"),
    ]
    links = [
        f"[{title}]({_link(file, output)})"
        for title, name in companions
        if (file := Path(f"docs/{name}.md")).is_file()
    ]
    if links:
        parts.append(" · ".join(links))
    result = "\n\n".join(parts) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result, encoding="utf-8")
    (run_dir / "report.md").write_text(
        f"# PageTurn report\n\n[Read the generated report]({_link(output, run_dir / 'report.md')}). "
        "The raw records contain SHA-256 digests of the measured inputs.\n",
        encoding="utf-8",
    )
    write_summary(
        run_dir / "summary.csv",
        {
            "sections": len(runs),
            "missing": ",".join(missing),
            "report": str(output),
            "sha256": sha256(output),
        },
    )
    print(f"Report {output} ({len(runs)}/{len(SECTIONS)} measurement sections)")
