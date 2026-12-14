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


def _findings(runs):
    if not {"bench-capacity", "bench-decode"} <= runs.keys():
        return []
    capacity = {
        row["backend"]: row["admitted"] for row in _csv(runs["bench-capacity"][0] / "summary.csv")
        if row["status"] == "ok"
    }
    pairs = defaultdict(dict)
    for row in _csv(runs["bench-decode"][0] / "summary.csv"):
        if row["status"] == "ok":
            pairs[row["case_id"]][row["backend"]] = row
    focus = pairs.get("b1_p8192", {})
    if not {INT8, BF16} <= capacity.keys() & focus.keys():
        return []
    before, after = focus[BF16], focus[INT8]
    complete = [pair for pair in pairs.values() if {INT8, BF16} <= pair.keys()]
    faster = sum(float(p[INT8]["median_step_ms"]) < float(p[BF16]["median_step_ms"]) for p in complete)
    return [
        (
            f"**At a 512 MiB cache budget, PageTurn admitted {capacity[INT8]} requests and "
            f"FlashInfer BF16 admitted {capacity[BF16]}.** Each request used 8,192 prompt tokens and "
            "256 outputs. With one request on each backend, live KV at the last input went from "
            f"{_mib(before, 'live_cache_bytes')} to {_mib(after, 'live_cache_bytes')} MiB. "
            f"The median decode step went from {_ms(before, 'median_step_ms')} to "
            f"{_ms(after, 'median_step_ms')} ms. Across all {len(complete)} matched shapes, "
            f"PageTurn had a lower median step time in {faster}. "
            "Use the admission result to size the cache and the matched timings to compare latency."
        ),
    ]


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
            "See the recorded dispatch profile for tuning bounds on the measured revision."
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
            "use of a generated or default schedule outside the measured profile."
        ),
        _table(["Suite", "Cases", "Attention", "Wins", "Combined", "Wins", "Fallback"], summary),
        (
            f"PageTurn won {sum(row[3] for row in summary)} attention-only comparisons and "
            f"{sum(row[5] for row in summary)} combined comparisons. The combined timing includes "
            "the append and, at boundaries, a separate packing launch. The explicit FP32 path also "
            "writes expanded K and V to global memory before attention."
        ),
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
            f"PageTurn used a fallback schedule on {sum(steps):,} decode steps "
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
        if name != "bench-capacity":
            continue
        for row in _jsonl(folder / "raw.jsonl"):
            start, end = row.get("measured_from_utc"), row.get("measured_until_utc")
            if not start or not end:
                continue
            timed = [sample for sample in values if start <= sample["sampled_at_utc"] <= end]
            summaries.append([
                f"{name} / {row['backend']}",
                len(timed),
                measure("memory_used_mib", values=timed),
                measure("power_draw_w", values=timed),
                measure("gpu_temperature_c", values=timed),
                measure("sm_clock_mhz", median, values=timed),
            ])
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


def _profile_manifest(root):
    directory = root / "profiles"
    candidates = [path for path in (directory / "profile.json", *directory.glob("*/profile.json")) if path.is_file()]
    return max(
        candidates,
        key=lambda path: (
            (path.parent / "timeline.json").is_file(),
            (path.parent / "kernel-resources.json").is_file(),
            path.parent.name == "publication",
            path.stat().st_mtime_ns,
        ),
        default=None,
    )


def _profile_value(value, spec=".2f"):
    return format(value, spec) if value is not None else "—"


def _profile_timeline(traces):
    values, host = [], []
    for trace in traces:
        meta = trace["metadata"]
        timing = {
            (row["backend"], row["name"]): row["device_time"]["median_us"]
            for row in trace["per_kernel"]
        }

        def device(backend, name, timing=timing):
            return _profile_value(timing.get((backend, name)))

        values.append(
            [
                meta["batch"], f"{meta['length']:,}", trace["validation"]["paired_steps"], trace["launch_count"],
                _profile_value(trace["device_timeline"]["traced_kernel_busy_fraction"], ".1%"),
                device(BF16, "BatchPrefillWithPagedKVCacheKernel"),
                device(BF16, "PersistentVariableLengthMergeStatesKernel"),
                device(INT8, "_decode_grouped" if (INT8, "_decode_grouped") in timing else "_decode_paged"),
                device(INT8, "_merge"), device(INT8, "_pack"),
            ]
        )
        for backend, summary in trace["host_summary_by_backend"].items():
            host.append(
                [
                    meta["batch"], f"{meta['length']:,}", backend,
                    *(
                        _profile_value((summary.get(key) or {}).get("median_us"))
                        for key in ("nvtx_submit_wall", "cuda_launch_api_union_wall", "between_launch_api_gap")
                    ),
                ]
            )
    return [
        (
            "Nsight Systems captures warmed, isolated cache steps in a single stream. Device times are "
            "medians per kernel launch. Merge appears separately when the backend launches one. "
            "Timeline busy is the union of traced kernel intervals divided by the span from the first "
            "kernel start to the last kernel end, across both backends. Achieved SM occupancy measures "
            "resident warps and requires separate evidence."
        ),
        _table(
            [
                "B", "Visible", "Step pairs", "Launches", "Timeline busy", "FI attention µs", "FI merge µs",
                "PT attention µs", "PT merge µs", "PT seal µs",
            ],
            values,
        ),
        "### Host submission",
        (
            "NVTX ranges enclose host submission. API wall time combines the traced CUDA launch calls in "
            "one step. The gap column is the interval from one launch call's return to the next call's "
            "start in that step. These measurements include profiling overhead and other host work."
        ),
        _table(["B", "Visible", "Backend", "NVTX wall µs", "Launch API wall µs", "Between launches µs"], host),
    ]


def _profile_resources(resources):
    cases = resources.get("cases", {})
    if not cases:
        return []
    names = {"_append": "Append", "_decode_paged": "Attention", "_decode_grouped": "Grouped attention",
             "_merge": "Merge", "_pack": "Seal pack"}
    fields = (
        "threads_per_block", "registers_per_thread", "dynamic_shared_bytes_per_block", "local_bytes_per_thread",
        "max_resident_blocks_per_sm", "theoretical_occupancy",
    )
    grouped = defaultdict(set)
    for case in cases.values():
        for launch in case["launches"]:
            grouped[launch["kernel"], *(launch.get(key) for key in fields)].add(launch["blocks"])
    values = [
        [
            names.get(kernel, kernel), ", ".join(f"{block:,}" for block in sorted(blocks)),
            threads, registers, shared, local, resident, _profile_value(occupancy, ".1%"),
        ]
        for (kernel, threads, registers, shared, local, resident, occupancy), blocks in grouped.items()
    ]
    parts = [
        "### Triton launch resources",
        (
            "CUDA driver occupancy queries give the per-SM ceiling under the recorded block shape "
            "and compiled resources. A grid with fewer blocks than SMs also has a grid-level limit. "
            "Local bytes are compiled per-thread allocation. The JSON includes static local load/store "
            "instruction counts and cubin hashes."
        ),
        _table(
            [
                "Kernel", "Grid blocks observed", "Threads/block", "Registers/thread", "Dynamic shared B/block",
                "Local B/thread", "Resident blocks/SM ceiling", "Occupancy ceiling",
            ],
            values,
        ),
    ]
    short = next(
        (launch for launch in cases.get("batch1-short", {}).get("launches", ())
         if launch["kernel"] in {"_decode_paged", "_decode_grouped"}),
        None,
    )
    long = next(
        (launch for launch in cases.get("batch1-long", {}).get("launches", ())
         if launch["kernel"] in {"_decode_paged", "_decode_grouped"}),
        None,
    )
    sms = resources.get("streaming_multiprocessors")
    if short and long and sms and short["blocks"] < sms and long["blocks"] > short["blocks"]:
        parts.append(
            f"The short batch-1 attention grid launches {short['blocks']} blocks across {sms} SMs, "
            f"so it can place work on at most {short['blocks']} SMs concurrently. "
            f"The long batch-1 split grid launches {long['blocks']} blocks, allowing work on every SM. "
            "The separate merge kernel combines the partial results."
        )
    return parts


def _profile_status(folder, records, traces, output):
    captured = defaultdict(dict)
    denied = {
        trace["case"] for trace in traces if trace.get("nsight_compute", {}).get("status") == "permission_denied"
    }
    for entry in records:
        tool, case, status = entry["tool"], entry["case"], entry["status"]
        passed = status in {"passed", "existing"}
        recorded = entry.get("stats" if passed else "log")
        receipt = folder / Path(recorded).name if recorded else None
        if tool == "ncu":
            if passed:
                denied.discard(case)
            elif (
                "ERR_NVGPUCTRPERM" in entry.get("detail", "")
                or receipt and receipt.is_file()
                and "ERR_NVGPUCTRPERM" in receipt.read_text(encoding="utf-8", errors="replace")
            ):
                denied.add(case)
        label = "Captured" if passed else "Counters denied" if tool == "ncu" and case in denied else status
        captured[case][tool] = f"[{label}]({_link(receipt, output)})" if receipt and receipt.is_file() else label
    successes = sum(entry["tool"] == "ncu" and entry["status"] in {"passed", "existing"} for entry in records)
    attempted = {entry["case"] for entry in records if entry["tool"] == "ncu"}
    parts = []
    if captured:
        parts.append(_table(
            ["Case", "Nsight Systems", "Nsight Compute"],
            [[case, statuses.get("nsys", "—"), statuses.get("ncu", "—")] for case, statuses in captured.items()],
        ))
    if successes:
        parts.append(
            f"Nsight Compute captured hardware counter reports for {successes} of {len(attempted)} cases. "
            "The capture links provide measured occupancy and memory metrics for those cases."
        )
    if denied:
        parts.append(
            f"The driver denied Nsight Compute access to GPU performance counters in {len(denied)} "
            "cases with `ERR_NVGPUCTRPERM`. Those cases lack measured SM occupancy, bandwidth, "
            "and executed local-memory traffic. [NVIDIA GPU counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM)."
        )
    return parts


def _profile_counters(data):
    rows = []
    names = {
        "BatchPrefillWithPagedKVCacheKernel": "Attention",
        "PersistentVariableLengthMergeStatesKernel": "Merge",
        "_append": "Append", "_decode_paged": "Attention", "_decode_grouped": "Grouped attention",
        "_merge": "Merge", "_pack": "Seal",
    }
    for case in data["profiles"]:
        for launch in case["kernels"]:
            m = launch["metrics"]
            rows.append([
                case["batch"], f"{case['visible_length']:,}", "PT" if launch["backend"] == INT8 else "FI",
                names.get(launch["name"], launch["name"]),
                *(_profile_value(m[k]) for k in (
                    "achieved_occupancy_pct", "sm_throughput_pct", "memory_throughput_pct",
                )),
                *(_profile_value(m[k] / 1024 if m[k] is not None else None, ",.1f")
                  for k in ("dram_read_bytes", "dram_write_bytes")),
                m["registers_per_thread"], _profile_value(m["register_spill_instructions"], ",.0f"),
            ])
    return [
        "### Measured hardware counters",
        (
            "Each row covers one kernel launch in a separately replayed, warmed step. FI is FlashInfer "
            "BF16 and PT is PageTurn INT8. Occupancy counts resident warps during active cycles. SM and "
            "memory throughput are percentages of peak sustained throughput over elapsed cycles. "
            "DRAM columns count physical traffic in KiB. Registers are per thread and spills are executed "
            "register spill instructions. Replay and cache flushing can affect these short kernels. "
            "Use the independent timed runs above for latency."
        ),
        _table(
            ["B", "Visible", "Path", "Kernel", "Occupancy %", "SM %", "Memory %", "Read KiB",
             "Write KiB", "Registers", "Spills"],
            rows,
        ),
    ]


def _profiles(root, run_dir, output):
    manifest = _profile_manifest(root)
    if manifest is None:
        return []
    folder = manifest.parent
    timeline = folder / "timeline.json"
    resources = folder / "kernel-resources.json"
    counters = folder / "counters.json"
    paths = [file for file in (manifest, timeline, resources, counters) if file.is_file()]
    record(
        run_dir / "raw.jsonl",
        {"category": "profiles", "source": str(folder), "sha256": {file.name: sha256(file) for file in paths}},
    )
    captures = json.loads(manifest.read_text(encoding="utf-8"))
    traces = json.loads(timeline.read_text(encoding="utf-8"))["profiles"] if timeline.is_file() else []
    launch_resources = json.loads(resources.read_text(encoding="utf-8")) if resources.is_file() else {}
    labels = {"profile.json": "Capture manifest", "timeline.json": "Timeline details", "kernel-resources.json": "Kernel resources"}
    labels["counters.json"] = "Raw counter values and metric definitions"
    parts = ["## GPU profiling"]
    if traces:
        parts.extend(_profile_timeline(traces))
    parts.extend(_profile_resources(launch_resources))
    if counters.is_file():
        parts.extend(_profile_counters(json.loads(counters.read_text(encoding="utf-8"))))
    parts.extend(_profile_status(folder, captures, traces, output))
    parts.append(" · ".join(f"[{labels[file.name]}]({_link(file, output)})" for file in paths))
    return parts


def build_report(root: Path, run_dir: Path, output: Path):
    runs = {name: source for name in SECTIONS if (source := _select(root, name))}
    if not runs:
        raise ValueError(f"No completed release measurements under {root}")
    missing = [name for name in SECTIONS if name not in runs]
    sources = []
    for name, (folder, meta) in runs.items():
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
    parts = ["# PageTurn technical report", *_findings(runs)]
    if missing:
        parts.append("**Partial report.** Missing completed release runs for " + ", ".join(missing) + ".")
    parts.extend(
        [
            "## Question and environment",
            (
                "How much memory can an eager Qwen2.5-1.5B-Instruct runner save by compressing completed "
                "KV pages, and what happens to capacity, latency and quality? The control uses the same "
                "BF16 model, projections, positions and prompts with FlashInfer BF16 HND pages. It appends "
                "directly into its final page and shares its plan across 28 layers. This release "
                "matrix uses tensor cores. The paired v1.1 comparison also measures CUDA cores."
            ),
            ("See the run manifests for local environment fingerprints. Published results use "
            "[ENV-01](https://github.com/AhanBhatt/PageTurn#benchmark-environment)."),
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
    if "bench-kernels" in runs:
        parts.extend([
            "## Historical v1.0 development controls",
            (
                "At batch 1, splitting every short query added a second launch and a round trip through "
                "FP32 scratch. On the 512-token development case the best split took 26.86 µs versus "
                "19.14 µs for one partition. At 8,192 tokens, keeping a single partition took 202.88 µs "
                "versus 53.19 µs for 16 partitions including merge. Batch 8 still benefited from splitting "
                "at 8K, though by a smaller margin. The frozen dispatch therefore depends on both batch "
                "and visible length. These historical timings come from the original seed-17 "
                f"[experiment log]({_link(Path('docs/experiments.md'), output)}). "
                "The tables above use the separate release seeds."
            ),
        ])
    parts.extend(_profiles(root, run_dir, output))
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
