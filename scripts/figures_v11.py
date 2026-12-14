"""Generate the README charts directly from the archived measurements."""

import argparse
import csv
import json
import math
from html import escape
from pathlib import Path

PAPER = "#faf8f0"
INK = "#1f2a38"
BLUE = "#204ed3"
AMBER = "#a65900"
SLATE = "#536478"
GRID = "#d2d5cf"


class Figure:
    def __init__(self, title, subtitle, height):
        self.body = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" width="1160" '
                f'height="{height}" role="img" aria-labelledby="title desc">'
            ),
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
            f'<rect width="1160" height="{height}" fill="{PAPER}"/>',
        ]
        self.text(40, 57, title, 38, family="Georgia,Noto Serif,DejaVu Serif,serif")
        self.text(40, 97, subtitle, 20, SLATE)
        self.text(1120, 47, "ENV-01", 18, SLATE, "end", family="DejaVu Sans Mono,monospace")
        self.line(40, 121, 1120, 121)

    def text(
        self,
        x,
        y,
        label,
        size=19,
        color=INK,
        anchor="start",
        *,
        weight=400,
        family="Inter,Segoe UI,DejaVu Sans,sans-serif",
    ):
        self.body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1):
        self.body.append(
            f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}"/>'
        )

    def point(self, x, y, color):
        if color == AMBER:
            self.body.append(f'<path d="M{x:.2f} {y - 7}l7 7-7 7-7-7Z" fill="{color}"/>')
        else:
            self.body.append(f'<circle cx="{x:.2f}" cy="{y}" r="6" fill="{color}"/>')

    def save(self, path):
        path.write_text("\n".join(self.body + ["</svg>", ""]))


def latency(summary, out):
    cases = {}
    for row in summary["cases"]:
        if row["suite"] == "held_out":
            cases.setdefault((row["batch"], row["visible"]), {})[row["scope"]] = row
    if len(cases) != 8 or not all(set(pair) == {"cache", "model"} for pair in cases.values()):
        raise ValueError("Expected the full eight-case matrix")
    bounds = [100 * (r - 1) for pair in cases.values() for row in pair.values() for r in row["ci"]]
    tick = max(5, math.ceil((max(bounds + [5]) - min(bounds + [-10])) / 30) * 5)
    lo = tick * math.floor(min(bounds + [-10]) / tick)
    hi = tick * math.ceil(max(bounds + [5]) / tick)

    def x(pct):
        return 258 + (pct - lo) * 560 / (hi - lo)

    fig = Figure(
        "Decode latency across the held-out suite",
        "Qwen2.5-1.5B  /  PageTurn INT8 vs fastest FlashInfer BF16 mode  /  Relative change per step",
        810,
    )
    fig.text(40, 161, "Batch", 18, SLATE)
    fig.text(213, 161, "First token¹", 18, SLATE, "end")
    for p in range(lo, hi + 1, tick):
        fig.line(x(p), 178, x(p), 722, INK if p == 0 else GRID, 2 if p == 0 else 1)
        fig.text(x(p), 161, f"{p:+d}%" if p else "0%", 17, SLATE, "middle")
    for pos, name, color in [(912, "Cache", BLUE), (1044, "Model", AMBER)]:
        fig.point(pos - 50, 155, color)
        fig.text(pos, 161, name, 19, color, "middle", weight=600)
    for index, ((b, length), pair) in enumerate(cases.items()):
        y = 212 + index * 68
        fig.line(40, y + 34, 1120, y + 34)
        fig.text(62, y + 7, b, 22, anchor="middle")
        fig.text(210, y + 7, f"{length:,}", 22, anchor="end")
        for key, delta, color, label in [("cache", -10, BLUE, 954), ("model", 10, AMBER, 1086)]:
            row = pair[key]
            a, z = [x(100 * (p - 1)) for p in row["ci"]]
            center = 100 * (row["ratio"] - 1)
            yy = y + delta
            fig.line(a, yy, z, yy, color, 3)
            for end in (a, z):
                fig.line(end, yy - 5, end, yy + 5, color, 2)
            fig.point(x(center), yy, color)
            fig.text(label, y + 7, f"{center:+.1f}%", 22, color, "end", weight=600)
    fig.text(40, 757, "Negative values favor PageTurn. Whiskers show paired 95% bootstrap intervals.", 19)
    fig.text(
        40,
        787,
        "¹ Visible tokens at the first of 64 steps. Each measurement includes a page boundary.",
        18,
        SLATE,
    )
    fig.save(out)


def memory(rows, out):
    rows = [r for r in rows if r["batch"] == "1" and r["status"] == "ok"]
    cases = {}
    for row in rows:
        cases.setdefault(int(row["prompt_length"]), {})[row["backend"]] = row
    if set(cases) != {512, 2048, 8192, 16384}:
        raise ValueError("Expected all four batch-one lengths")
    fig = Figure(
        "Where the memory goes",
        "Qwen2.5-1.5B  /  Batch 1  /  256 predictions  /  MiB  /  Independent scales in each column",
        646,
    )
    fig.text(40, 171, "Prompt", 19, SLATE)
    for x, key, label in [
        (200, "live_cache_bytes", "Live KV"),
        (681, "peak_torch_allocated_bytes", "Peak PyTorch allocation"),
    ]:
        fig.text(x, 171, label, 22, weight=600)
        largest = max(int(r[key]) for r in rows)
        for index, length in enumerate(sorted(cases)):
            y = 225 + index * 85
            if x == 200:
                fig.text(40, y + 7, f"{length:,}", 22)
                fig.line(40, y + 42, 1120, y + 42)
            for mode, shift, color in [("pageturn-int8", -13, BLUE), ("flashinfer-bf16", 13, SLATE)]:
                value = int(cases[length][mode][key])
                yy = y + shift
                fig.line(x, yy, x + value * 329 / largest, yy, color, 15)
                fig.text(x + 424, yy + 6, f"{value / 2**20:,.1f}", 18, color, "end", weight=600)
    for x, label, color in [(40, "PageTurn INT8", BLUE), (288, "FlashInfer BF16", SLATE)]:
        fig.line(x, 557, x + 36, 557, color, 14)
        fig.text(x + 50, 564, label, 20, color, weight=600)
    fig.text(
        40,
        611,
        "Live KV includes valid data, scales and live metadata. The allocator peak excludes other GPU clients.",
        19,
    )
    fig.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts/v1.1"))
    parser.add_argument("--output", type=Path, default=Path("docs/media"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    latency(json.loads((args.archive / "summary.json").read_text()), args.output / "latency.svg")
    with (args.archive / "results/bench-decode/summary.csv").open() as file:
        memory(list(csv.DictReader(file)), args.output / "memory.svg")


if __name__ == "__main__":
    main()
