"""Original data-driven motion graphics for the PageTurn release video."""

from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .evidence import BACKENDS, BF16, INT8, Evidence

WIDTH, HEIGHT = 1280, 720
DURATION = 102.0
BG = "#111b18"
PANEL = "#192622"
INNER = "#121e1b"
RULE = "#3b5148"
WHITE = "#f3f8ef"
MUTED = "#afc3b8"
MINT = "#cef478"
AMBER = "#f8ba75"
PALE = "#789384"
DARK = "#263a32"

LABEL = {BF16: "FlashInfer BF16", INT8: "PageTurn INT8"}
INK = {BF16: AMBER, INT8: MINT}

CUES = (
    (0, 4.3, "PageTurn compresses completed key and value history while Qwen decodes."),
    (4.3, 9, "The current page stays BF16. A sealed page stores INT8 values and FP32 scales."),
    (9, 13.2, "The 63-token prompt prefills 62 tokens. The final prompt token runs through decode."),
    (13.2, 17.5, "When the next input fills the tail, attention reads it in BF16 before the tail is sealed."),
    (17.5, 22.5, "The sealed page becomes visible after every layer finishes."),
    (
        22.5,
        33,
        "Later tokens read INT8 pages directly alongside the BF16 tail. Playback is slowed for display.",
    ),
    (33, 40, "The 8K replay feeds the same prompt and continuation token IDs to both backends."),
    (40, 50, "These bars measure live cache storage. The reserved pool and overall VRAM are separate."),
    (50, 58, "The capacity test gives each backend the same 512 MiB cache budget."),
    (58, 69, "Each admitted request starts with 8,192 prompt tokens and reserves 256 continuation tokens."),
    (
        69,
        83,
        "Generation latency includes the model. Time to first token also includes prefill and final-token replay.",
    ),
    (83, 94, "The quality checks use held-out WikiText and a subset of RULER retrieval tasks."),
    (94, 102, "The capacity result is specific to this GPU, model, workload and cache budget."),
)

FONT_ROOT = Path("/usr/share/fonts/truetype")
FONT_FILES = {
    "body": ("lato/Lato-Regular.ttf", "dejavu/DejaVuSans.ttf"),
    "bold": ("lato/Lato-Bold.ttf", "dejavu/DejaVuSans-Bold.ttf"),
    "display": ("lato/Lato-Black.ttf", "dejavu/DejaVuSans-Bold.ttf"),
    "mono": ("dejavu/DejaVuSansMono.ttf",),
}


@lru_cache
def font(role: str, size: int) -> ImageFont.FreeTypeFont:
    for name in FONT_FILES[role]:
        path = FONT_ROOT / name
        if path.is_file():
            return ImageFont.truetype(path, size=size)
    raise FileNotFoundError("Install Lato or DejaVu Sans fonts in WSL")


@lru_cache
def backdrop() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    canvas = ImageDraw.Draw(image)
    for y in range(0, HEIGHT, 3):
        t = (1 - y / HEIGHT) ** 1.5
        tone = (int(15 + 6 * t), int(25 + 14 * t), int(22 + 10 * t))
        canvas.rectangle((0, y, WIDTH, y + 2), fill=tone)
    for y in range(66, HEIGHT, 22):
        for x in range(16, WIDTH, 22):
            canvas.point((x, y), fill="#335146" if x > 800 else "#273c32")
    return image


class Canvas:
    def __init__(self) -> None:
        self.image = backdrop().copy()
        self.d = ImageDraw.Draw(self.image)

    def text(self, x, y, value, size=20, fill=WHITE, role="body", anchor="lt") -> None:
        self.d.text((x, y), str(value), font=font(role, size), fill=fill, anchor=anchor)

    def box(self, x, y, width, height, fill=PANEL, *, radius=16, outline=RULE) -> None:
        self.d.rounded_rectangle((x, y, x + width, y + height), radius, fill=fill, outline=outline)

    def line(self, x1, y1, x2, y2, fill=RULE, width=1) -> None:
        self.d.line((x1, y1, x2, y2), fill=fill, width=width)

    def tag(self, x, y, value, fill=MUTED) -> None:
        self.text(x, y, value.upper(), 14, fill, "mono")

    def paragraph(self, x, y, value, width, *, size=20, fill=MUTED, limit=4, tail=False) -> None:
        face = font("body", size)
        lines = []
        for paragraph in value.splitlines():
            current = ""
            for word in paragraph.split():
                expanded = (current + " " + word).strip()
                if current and face.getlength(expanded) > width:
                    lines.append(current)
                    current = word
                else:
                    current = expanded
            if current:
                lines.append(current)
        if len(lines) > limit:
            lines = (
                (["… " + lines[-limit]] + lines[-limit + 1 :])
                if tail
                else (lines[: limit - 1] + [lines[limit - 1].rstrip(". ") + "…"])
            )
        for index, line in enumerate(lines):
            self.text(x, y + index * (size + 8), line, size, fill)

    def heading(self, kicker, title, detail) -> None:
        self.tag(64, 92, kicker, MINT)
        self.text(64, 119, title, 53, WHITE, "display")
        self.text(65, 182, detail, 22, MUTED)

    def bar(self, x, y, width, height, fraction, fill) -> None:
        self.box(x, y, width, height, DARK, radius=height // 2, outline=None)
        length = min(width, round(width * fraction))
        if length >= 2:
            self.box(x, y, length, height, fill, radius=min(height, length) // 2, outline=None)

    def chrome(self, timestamp, section) -> None:
        self.box(64, 33, 24, 21, MINT, radius=4, outline=None)
        self.line(70, 43, 80, 43, BG, 2)
        self.line(77, 39, 81, 43, BG, 2)
        self.line(77, 47, 81, 43, BG, 2)
        self.text(99, 34, "PAGETURN", 18, WHITE, "bold")
        self.tag(224, 38, section, MUTED)
        self.text(1216, 38, "RTX 5070 LAPTOP  /  SM120", 14, MUTED, "mono", "rt")
        self.line(64, 66, 1216, 66)
        caption = next(text for start, end, text in CUES if start <= timestamp < end)
        self.line(64, 627, 1216, 627)
        self.line(64, 627, 64 + 1152 * timestamp / DURATION, 627, MINT, 2)
        self.text(64, 653, caption, 20, WHITE)
        self.text(1216, 657, f"{int(timestamp) // 60:02}:{int(timestamp) % 60:02}", 15, PALE, "mono", "rt")


def mib(byte_count) -> float:
    return int(byte_count) / 2**20


def stage_value(time, anchors) -> int:
    for (start, a), (end, b) in pairwise(anchors):
        if start <= time < end:
            return a + round((b - a) * (time - start) / (end - start))
    return anchors[-1][1]


def token_grid(c, x, y, count, color, *, cell=13, gap=4) -> None:
    for index in range(64):
        dx, dy = index % 8 * (cell + gap), index // 8 * (cell + gap)
        c.box(x + dx, y + dy, cell, cell, color if index < count else DARK, radius=2, outline=None)


def intro(c: Canvas, time: float, data: Evidence) -> None:
    c.tag(64, 151, "An open GPU systems project", MINT)
    c.text(58, 193, "PageTurn", 111, WHITE, "display")
    c.paragraph(
        65,
        326,
        "A paged, compressed KV cache for Qwen2.5-1.5B-Instruct.",
        575,
        size=32,
        fill=WHITE,
        limit=2,
    )
    c.line(65, 443, 616, 443)
    c.text(65, 466, "8 GB laptop GPU   /   BF16 model weights", 23, MUTED)
    c.text(65, 508, "Single-device decode with Triton", 23, MUTED)

    c.box(669, 113, 547, 471)
    c.tag(702, 143, "Logical page · 64 token positions", MINT)
    c.line(702, 176, 1183, 176)
    y = 223
    c.tag(701, y, "BF16 live tail", AMBER)
    c.tag(997, y, "INT8 sealed page", MINT)
    count = stage_value(time, ((0, 24), (4.6, 64), (9, 64)))
    token_grid(c, 706, 263, count, AMBER, cell=15, gap=6)
    sealed = time >= 4.6
    token_grid(c, 1000, 263, 64 if sealed else 0, MINT, cell=15, gap=6)
    c.line(885, 344, 974, 344, MINT if sealed else PALE, 2)
    c.line(965, 337, 974, 344, MINT if sealed else PALE, 2)
    c.line(965, 351, 974, 344, MINT if sealed else PALE, 2)
    c.line(701, 467, 1183, 467)
    c.text(701, 492, "One page ID spans all 28 model layers.", 20, WHITE)
    c.text(701, 529, "K and V have separate FP32 scaling axes.", 19, MUTED)


def boundary(c: Canvas, time: float, data: Evidence) -> None:
    trace = data.boundary
    first, second, third = (event["step"] for event in trace.seals[:3])
    step = stage_value(
        time,
        (
            (0, -1),
            (1.8, 0),
            (4.2, 0),
            (4.6, first),
            (9, first),
            (13, second - 1),
            (14, second),
            (16.6, second),
            (19, third - 1),
            (19.8, third),
            (21.4, third),
            (23.2, trace.info["steps"] - 1),
            (24, trace.info["steps"] - 1),
        ),
    )
    event = trace.frame(INT8, step)
    seal = next((point for point in trace.seals if point["step"] == step), None)
    c.heading(
        "Recorded page-boundary trace",
        "The 64th token attends before the seal.",
        f"Qwen2.5-1.5B-Instruct  /  {trace.info['input_tokens']} prompt tokens  /  {trace.info['steps']} greedy predictions",
    )
    c.box(64, 223, 742, 375)
    c.box(826, 223, 390, 375)
    c.tag(88, 247, "Committed context", MUTED)
    c.text(88, 274, f"{event['committed_length']:,}", 58, MINT if seal else WHITE, "display")
    c.text(199, 295, "tokens", 23, MUTED)
    c.text(780, 248, f"{mib(event['live_cache_bytes']):.2f} MiB live", 18, WHITE, "mono", "rt")
    c.tag(88, 361, "Published sealed pages", MINT)
    if not event["physical_page_ids"]:
        c.text(88, 413, "Waiting for the first full tail.", 21, MUTED)
    for logical, physical in enumerate(event["physical_page_ids"]):
        x = 88 + logical * 138
        just_sealed = seal is not None and logical == seal["logical_page"]
        c.box(x, 393, 123, 88, MINT if just_sealed else DARK, radius=10, outline=None)
        color = BG if just_sealed else MINT
        c.text(x + 12, 407, f"Page {logical}", 23, color, "bold")
        c.text(x + 12, 443, f"ID {physical:02}", 17, color, "mono")
    c.tag(644, 294, "BF16 tail", AMBER)
    c.text(778, 324, f"{event['tail_length']:02}/64", 22, AMBER, "mono", "rt")
    token_grid(c, 644, 359, event["tail_length"], AMBER, cell=13, gap=4)
    x, width = 88, 690
    cap = trace.frame(INT8, trace.info["steps"] - 1)["committed_length"]
    c.bar(x, 538, width, 5, event["committed_length"] / cap, MINT)
    for point in trace.seals:
        length = point["committed_length"]
        tick = x + width * length / cap
        c.line(tick, 529, tick, 551, MINT if length <= event["committed_length"] else PALE)
        c.text(tick, 560, length, 14, MUTED, "mono", "mt")

    c.tag(851, 248, "Generation · recorded", MINT)
    c.paragraph(851, 281, trace.info["prompt"], 335, size=17, limit=3)
    c.line(851, 365, 1191, 365)
    output = event.get("output", "").replace("**", "").strip()
    c.paragraph(
        851,
        389,
        output if output else "Final prompt token is still pending.",
        331,
        size=20,
        fill=WHITE,
        limit=4,
        tail=True,
    )
    status = (
        f"SEALED  /  PHYSICAL ID {seal['physical_page']:02}"
        if seal
        else f"PREDICTIONS  /  {max(0, step + 1):03}"
    )
    c.tag(851, 557, status, MINT if seal else MUTED)


def long_context(c: Canvas, time: float, data: Evidence) -> None:
    trace = data.long_context
    step = stage_value(time, ((0, -1), (1.8, -1), (2.5, 0), (13.5, 255), (17, 255)))
    bf16, mixed = (trace.frame(backend, step) for backend in BACKENDS)
    savings = 1 - int(mixed["live_cache_bytes"]) / int(bf16["live_cache_bytes"])
    c.heading(
        "Equal-token replay",
        "Less live cache at 8K.",
        "Batch 1   /   same 8,192-token prompt   /   256 teacher-forced predictions",
    )
    c.box(64, 221, 650, 378)
    c.box(734, 221, 482, 378)
    for index, event in enumerate((bf16, mixed)):
        top = 246 + 175 * index
        backend = BACKENDS[index]
        c.text(89, top, LABEL[backend], 23, INK[backend], "bold")
        c.tag(478, top + 3, f"{event['committed_length']:,} TOKENS")
        count = len(event["physical_page_ids"])
        for i in range(144):
            x, y = 89 + i % 24 * 25, top + 39 + i // 24 * 17
            c.box(x, y, 19, 11, INK[backend] if i < count else DARK, radius=3, outline=None)
        description = (
            f"{count} BF16 pages"
            if index == 0
            else f"{count} sealed pages  ·  {event['tail_length']} BF16 tail tokens"
        )
        c.text(89, top + 143, description, 16, MUTED)
    c.tag(761, 249, "Measured live logical cache", MINT)
    for index, event in enumerate((bf16, mixed)):
        backend = BACKENDS[index]
        top = 291 + 83 * index
        value = mib(event["live_cache_bytes"])
        c.text(761, top, LABEL[backend], 20, WHITE, "bold")
        c.text(1189, top, f"{value:.1f} MiB", 21, INK[backend], "mono", "rt")
        c.bar(762, top + 36, 427, 11, value / mib(bf16["live_cache_bytes"]), INK[backend])
    c.line(761, 457, 1190, 457)
    c.text(761, 477, f"{100 * savings:.1f}%", 66, MINT, "display")
    c.text(977, 505, "less live KV storage", 23, WHITE, "bold")
    c.text(761, 562, f"Prediction {max(0, step + 1):03} of {trace.info['steps']}", 16, MUTED, "mono")


def capacity(c: Canvas, time: float, data: Evidence) -> None:
    c.heading(
        "Equal cache budget",
        "How many requests fit in 512 MiB?",
        "8,192 prompt tokens + 256 continuation tokens per request",
    )
    maximum = max(int(row["admitted"]) for row in data.capacity.values())
    for index, backend in enumerate(BACKENDS):
        x = 64 + index * 587
        row = data.capacity[backend]
        count = int(row["admitted"])
        color = INK[backend]
        c.box(x, 221, 565, 378)
        c.text(x + 24, 245, LABEL[backend], 25, color, "bold")
        c.text(x + 23, 281, count, 83, color, "display")
        c.tag(x + 96, 330, "Requests admitted", WHITE)
        step_width = 514 // maximum
        for i in range(maximum):
            left = x + 24 + i * step_width
            filled = i < count and time >= 0.5 + i * 0.36
            c.box(left, 381, step_width - 10, 44, color if filled else DARK, radius=7, outline=None)
            c.text(
                left + (step_width - 10) // 2,
                394,
                f"REQ {i + 1}" if filled else "—",
                15,
                BG if filled else PALE,
                "mono",
                "mt",
            )
        items = (
            ("Reserved pool", f"{mib(row['reserved_cache_bytes']):.1f} MiB"),
            ("Workspace outside budget", f"{mib(row['workspace_bytes']):.2f} MiB"),
            ("Decode p95 at this batch", f"{float(row['p95_step_ms']):.1f} ms"),
        )
        for i, (key, value) in enumerate(items):
            top = 447 + 46 * i
            c.line(x + 24, top, x + 539, top)
            c.text(x + 24, top + 13, key, 18, MUTED)
            c.text(x + 540, top + 13, value, 18, WHITE, "mono", "rt")


def timing(c: Canvas, time: float, data: Evidence) -> None:
    c.heading(
        "Evidence · end-to-end timing",
        "Latency at the same workload.",
        f"Batch 1  /  8K + 256 teacher-forced predictions  /  {data.timing_source}",
    )
    columns = (("median_ttft_ms", "Time to first token"), ("median_step_ms", "Median decode step"))
    for i, (metric, title) in enumerate(columns):
        x = 64 + 587 * i
        c.box(x, 221, 565, 378)
        c.text(x + 25, 252, title, 29, WHITE, "bold")
        values = [float(data.timing[backend][metric]) for backend in BACKENDS]
        peak = max(values) * 1.07
        for row, (backend, value) in enumerate(zip(BACKENDS, values, strict=True)):
            y = 320 + 84 * row
            c.text(x + 26, y, LABEL[backend], 20, MUTED, "bold")
            precision = 1 if metric == "median_ttft_ms" else 2
            c.text(x + 539, y, f"{value:,.{precision}f} ms", 20, INK[backend], "mono", "rt")
            revealed = min(1.0, max(0.0, time * 1.3 - row * 0.20))
            c.bar(x + 26, y + 36, 512, 12, value / peak * revealed, INK[backend])
        c.line(x + 26, 505, x + 539, 505)
        relative = 100 * (values[1] / values[0] - 1)
        c.text(x + 26, 538, "PageTurn latency change", 20, MUTED)
        c.text(x + 538, 527, f"{relative:+.1f}%", 32, AMBER if relative > 0 else MINT, "display", "rt")


def quality(c: Canvas, time: float, data: Evidence) -> None:
    c.heading(
        "Evidence · held-out quality",
        "Measure the quality cost.",
        "BF16 and PageTurn run the same continuation and retrieval cases.",
    )
    c.box(64, 221, 565, 378)
    c.box(651, 221, 565, 378)
    c.text(89, 248, "WikiText conditional perplexity", 28, WHITE, "bold")
    c.text(676, 248, "RULER retrieval subset", 28, WHITE, "bold")
    if data.ppl:
        c.tag(90, 295, "Context")
        c.tag(223, 295, "BF16")
        c.tag(348, 295, "PageTurn")
        c.text(603, 295, "Δ PPL", 14, MUTED, "mono", "rt")
        for i, row in enumerate(data.ppl):
            y = 333 + 59 * i
            c.line(90, y - 12, 603, y - 12)
            c.text(90, y, f"{int(row['context_tokens']):,}", 19, WHITE, "mono")
            c.text(223, y, f"{float(row['bf16_ppl']):.2f}", 19, AMBER, "mono")
            c.text(348, y, f"{float(row['pageturn_ppl']):.2f}", 19, MINT, "mono")
            delta = 100 * float(row["relative_ppl_change"])
            c.text(603, y, f"{delta:+.2f}%", 19, AMBER if delta > 2 else MINT, "mono", "rt")
        c.text(
            90,
            529,
            f"{sum(int(row['windows']) for row in data.ppl)} paired windows  ·  256 scored tokens each",
            18,
            MUTED,
        )
        c.text(90, 561, "Paired 95% intervals are in the saved report.", 17, MUTED)
    else:
        c.text(90, 322, "No completed test summary selected.", 23, AMBER, "bold")
        c.paragraph(
            90,
            366,
            "WikiText measures likelihood on the actual compressed decode path. See the release evidence for results.",
            482,
        )
    if data.retrieval:
        c.tag(676, 293, "Task and budget")
        c.text(1056, 293, "BF16", 14, MUTED, "mono", "rt")
        c.text(1190, 293, "PAGETURN", 14, MUTED, "mono", "rt")
        floor = False
        for i, row in enumerate(data.retrieval):
            y = 325 + 36 * i
            task = "Single needle" if row["task"] == "niah_single_1" else "Multikey"
            below = float(row["bf16_accuracy"]) < 0.7
            floor |= below
            c.line(676, y - 6, 1190, y - 6)
            c.text(676, y + 2, f"{task}   {int(row['budget']) // 1024}K", 17, WHITE, "mono")
            c.text(
                1056,
                y + 2,
                f"{float(row['bf16_accuracy']):.1%}{'*' if below else ''}",
                17,
                AMBER,
                "mono",
                "rt",
            )
            c.text(1190, y + 2, f"{float(row['pageturn_accuracy']):.1%}", 17, MINT, "mono", "rt")
        note = "* BF16 below the 70% baseline floor." if floor else "Every cell clears the 70% BF16 floor."
        c.text(676, 562, note, 17, MUTED)
    else:
        c.text(676, 322, "No completed test summary selected.", 23, AMBER, "bold")
        c.paragraph(
            676,
            366,
            "RULER compares greedy answers with the official case-insensitive substring metric.",
            476,
        )


def close(c: Canvas, time: float, data: Evidence) -> None:
    before, after = [int(data.capacity[backend]["admitted"]) for backend in BACKENDS]
    c.tag(64, 150, "Measured at a 512 MiB cache budget", MINT)
    c.text(57, 184, f"{before} → {after}", 126, MINT, "display")
    c.text(65, 325, "requests admitted", 54, WHITE, "display")
    c.line(65, 411, 1216, 411)
    c.text(65, 448, "Single GPU  /  fixed batches  /  Qwen2.5-1.5B BF16 weights", 25, MUTED)
    c.text(65, 510, "AhanBhatt/PageTurn", 38, WHITE, "bold")
    c.text(65, 560, "Recorded traces, measured results and reproduction commands", 22, MUTED)


SECTIONS = (
    (0, 9, "Mixed KV cache", intro),
    (9, 33, "Page lifecycle", boundary),
    (33, 50, "Live cache memory", long_context),
    (50, 69, "Fixed-budget admission", capacity),
    (69, 83, "Performance evidence", timing),
    (83, 94, "Quality evidence", quality),
    (94, 102, "PageTurn v1", close),
)


def render(timestamp: float, data: Evidence) -> Image.Image:
    start, end, section, scene = next(item for item in SECTIONS if item[0] <= timestamp < item[1])
    canvas = Canvas()
    scene(canvas, timestamp - start, data)
    canvas.chrome(timestamp, section)
    # Keep the picture visible through every scene cut and avoid blank caption frames.
    fade = min(1.0, 0.72 + min(timestamp - start, end - timestamp) * 1.6)
    if fade < 1:
        return Image.blend(backdrop(), canvas.image, fade)
    return canvas.image
