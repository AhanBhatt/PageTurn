#!/usr/bin/env python3
"""Exercise the loopback viewer and record a captioned walkthrough in Chromium."""

import argparse
import hashlib
import json
import socket
import subprocess
import threading
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import uvicorn
from playwright.sync_api import Page, expect, sync_playwright

from pageturn.demo.server import ARCHIVE, CATEGORIES, MATRIX, STATIC, create_app
from pageturn.demo.trace import TRACE_ROOT, check_bundle, trace_file

MEDIA = Path("docs/media")
DEMO = Path("artifacts/demo")
SCRATCH = Path("artifacts/results/atlas")
DESKTOP = {"width": 1360, "height": 962}
MOBILE = {"width": 390, "height": 844}
VIDEO = {"width": 1536, "height": 756}
STEM = "PageTurn-v1.1-demo"


@contextmanager
def serve():
    """Only the browser test client needs access to this process."""
    config = uvicorn.Config(create_app(), log_level="error")
    server = uvicorn.Server(config)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            timeout = monotonic() + 12
            while not server.started:
                if not thread.is_alive() or monotonic() > timeout:
                    raise RuntimeError("Viewer did not start")
                sleep(0.025)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def viewport_check(page: Page):
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    if overflow > 0:
        raise RuntimeError(f"Viewport overflows by {overflow}px at {page.viewport_size}")


def select_view(page: Page, title: str):
    page.get_by_role("link", name=title).click()
    expect(page.locator(f"#{title.lower()}")).to_be_visible()


def seek(page: Page, value: int, selector="#timeline"):
    """Scrub the real range control. This does not change the trace or its events."""
    page.locator(selector).evaluate(
        """(range, index) => {
            range.value = index;
            range.dispatchEvent(new Event("input", {bubbles: true}));
        }""",
        value,
    )


def check_player(page: Page, base: str, latest: bool):
    page.goto(base)
    expect(page.locator("#explore-title")).to_be_visible()
    expect(page.locator("#position")).to_have_text("Step 106 / 160")
    expect(page.locator("#slabs .occupied")).to_have_count(168)
    viewport_check(page)
    page.keyboard.press("Home")
    expect(page.locator("#event")).to_have_text("Request admitted")
    page.keyboard.press("ArrowRight")
    expect(page.locator("#slabs .occupied")).to_have_count(62)
    page.keyboard.press("ArrowRight")
    expect(page.locator("#slabs .occupied")).to_have_count(63)
    page.keyboard.press("Shift+ArrowRight")
    expect(page.locator("#event")).to_have_text("Page sealed · L0 → P0")
    expect(page.locator("#slabs .occupied")).to_have_count(64)
    page.locator("#nextBoundary").click()
    expect(page.locator("#slabs .occupied")).to_have_count(128)
    page.locator("#prevBoundary").click()
    expect(page.locator("#position")).to_have_text("Step 2 / 160")
    page.locator("#play").click()
    expect(page.locator("#play")).to_have_attribute("aria-label", "Pause")
    expect(page.locator("#position")).not_to_have_text("Step 2 / 160")
    page.locator("#play").click()
    expect(page.locator("#play")).to_have_attribute("aria-label", "Play")
    page.locator("#end").click()
    expect(page.locator("#event")).to_have_text("Pages released")
    expect(page.locator("#window")).to_have_text("0 reserved pages")
    expect(page.locator("#slabs")).to_contain_text("All pages released")
    page.locator("#prev").click()
    expect(page.locator("#event")).to_have_text("Request complete")
    page.locator("#next").click()
    seek(page, 3)
    page.select_option("#backend", "flashinfer-bf16")
    expect(page.locator("#sealed-key")).to_be_hidden()
    expect(page.locator("#slabs .occupied")).to_have_count(64)
    page.locator("#end").click()
    expect(page.locator("#window")).to_have_text("0 reserved pages")
    page.select_option("#backend", "pageturn-int8")
    page.select_option("#preset", "long_context")
    expect(page.locator("#workload")).to_contain_text("8,192")
    seek(page, 2)
    expect(page.locator("#event")).to_contain_text("Page sealed")
    expect(page.locator("#window")).to_have_text("L125–L127 of 132 reserved")
    page.locator("summary").first.click()
    expect(page.locator("#details tbody tr")).to_have_count(128)
    viewport_check(page)
    page.locator("#help").click()
    expect(page.locator("dialog")).to_be_visible()
    page.keyboard.press("Escape")
    select_view(page, "Compare")
    expect(page.locator("#paired-step")).to_be_visible()
    seek(page, 66, "#paired-step")
    expect(page.locator("#pair-metrics")).to_contain_text("128")
    viewport_check(page)
    page.select_option("#comparison", "long_context")
    expect(page.locator("#pair-metrics")).to_contain_text("8,447")
    page.select_option("#comparison", "capacity_512mib")
    expect(page.locator(".admission")).to_have_count(2)
    viewport_check(page)
    select_view(page, "Evidence")
    if latest:
        for suite in ("held_out", "development", "smollm2"):
            page.select_option("#suite", suite)
            for scope in ("cache", "model"):
                page.select_option("#scope", scope)
                expect(page.locator("#matrix tbody").first).to_be_visible()
                viewport_check(page)
        if page.locator("#dataset option[value=release-quality]").count():
            page.select_option("#dataset", "release-quality")
            expect(page.locator("#evidence-content tbody tr")).to_have_count(9)
    page.select_option("#dataset", "decode")
    expect(page.locator("#evidence-content .heat")).to_have_count(13)
    page.select_option("#dataset", "quality")
    expect(page.locator("#evidence-content tbody tr")).to_have_count(9)
    viewport_check(page)


def check_states(page: Page, base: str):
    # Only this test intercepts jobs. The recording path opens a fresh unmodified context.
    recorded = json.loads(Path("artifacts/evidence/live-worker.json").read_text())["runs"][0]
    cancelled = False

    def jobs(route):
        nonlocal cancelled
        if route.request.method == "POST":
            if route.request.post_data_json["prompt"].strip():
                route.fulfill(json={"id": "browser-test"}, status=202)
            else:
                route.fulfill(json={"detail": "Enter a prompt."}, status=422)
        elif route.request.method == "DELETE":
            cancelled = True
            route.fulfill(json={"id": "browser-test"})
        elif cancelled:
            route.fulfill(json={"status": "cancelled", "events": recorded["events"]})
        else:
            route.fulfill(json={"status": "loading", "events": []})

    page.route("**/api/jobs", jobs)
    page.route("**/api/jobs/**", jobs)
    page.route(
        "**/api/catalog",
        lambda route: route.fulfill(
            json={"presets": [], "environment": "ENV-01", "cases": [], "evidence": {}}
        ),
    )
    page.goto(base)
    expect(page.locator("#notice")).to_contain_text("No recordings")
    page.locator("#live").click()
    page.select_option("#model", "smollm2")
    viewport_check(page)
    page.select_option("#model", "qwen")
    page.fill("#prompt", " ")
    page.locator("#generate").click()
    expect(page.locator("#error")).to_have_text("Enter a prompt.")
    page.fill("#prompt", "Check cancellation.")
    page.locator("#generate").click()
    expect(page.locator("#notice")).to_contain_text("Loading model")
    expect(page.locator("#backend")).to_be_disabled()
    page.locator("#cancel").click()
    expect(page.locator("#notice")).to_contain_text("Run cancelled")
    expect(page.locator("#event")).to_have_text("Pages released")
    expect(page.locator("#window")).to_have_text("0 reserved pages")
    expect(page.locator("#backend")).to_be_enabled()
    viewport_check(page)


def check_browser(browser, base):
    errors = []
    for size, motion in [(DESKTOP, "no-preference"), (MOBILE, "reduce")]:
        page = browser.new_page(viewport=size, reduced_motion=motion)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            check_player(page, base, MATRIX.is_file())
            check_states(page, base)
        finally:
            page.close()
        print(f"Checked {size['width']} px, motion {motion}")
    if errors:
        raise RuntimeError(errors)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    sources = [Path(__file__).resolve().relative_to(Path.cwd()), *sorted(STATIC.glob("*"))]
    for artifact in ("page_boundary", "long_context"):
        path = trace_file(artifact)
        check_bundle(json.loads(path.read_text()))
        sources.append(path)
    for archive in [Path("artifacts/evidence"), ARCHIVE]:
        for category in CATEGORIES:
            folder = archive / category
            if (folder / "run.json").exists():
                sources.extend([folder / "run.json", folder / "summary.csv"])
                if (folder / "fp8-summary.csv").exists():
                    sources.append(folder / "fp8-summary.csv")
    if MATRIX.is_file():
        sources.append(MATRIX)
    return {
        str(path.relative_to(Path.cwd()) if path.is_absolute() else path): digest(path) for path in sources
    }


def encode(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def screenshots(page: Page, base, media):
    page.goto(base)
    page.locator("#atlas").wait_for()
    page.screenshot(path=media / "explore.png")
    page.set_viewport_size(MOBILE)
    page.screenshot(path=media / "explore-mobile.png", full_page=True)
    page.set_viewport_size(DESKTOP)
    for name, selector in [("Compare", "#paired-step"), ("Evidence", "#evidence-content table")]:
        select_view(page, name)
        page.locator(selector).first.wait_for()
        page.screenshot(path=media / (name.lower() + ".png"))
    page.goto(base)
    page.locator("#atlas").wait_for()


def gif(page: Page, media, temp):
    panel = page.locator("#atlas")
    # Center the second seal with a short hold for the logical → physical annotation.
    sequence = [*range(42, 67), *([67] * 9), *range(68, 86)]
    previous = None
    for index, cursor in enumerate(sequence):
        if cursor != previous:
            seek(page, cursor)
            frame = panel.screenshot()
        (temp / f"gif-{index:03d}.png").write_bytes(frame)
        previous = cursor
    encode(
        "-framerate",
        "10",
        "-i",
        str(temp / "gif-%03d.png"),
        "-filter_complex",
        "scale=960:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer",
        "-loop",
        "0",
        str(media / "page-seal.gif"),
    )


def timestamp(milliseconds):
    minutes, ms = divmod(milliseconds, 60000)
    seconds, ms = divmod(ms, 1000)
    return f"00:{minutes:02}:{seconds:02},{ms:03}"


class Movie:
    """Build an edit list from screenshots of actual replay controls, then encode once."""

    def __init__(self, page, temp):
        self.page = page
        self.temp = temp
        self.frames = []
        self.captions = []
        self.elapsed = 0

    def shot(self, caption, seconds, values=(), selector="#timeline"):
        values = list(values) or [None]
        end = self.elapsed + int(seconds * 1000)
        self.captions.append(
            f"{len(self.captions) + 1}\n{timestamp(self.elapsed)} --> {timestamp(end)}\n{caption}\n"
        )
        for value in values:
            if value is not None:
                seek(self.page, value, selector)
            filename = f"shot-{len(self.frames):04}.png"
            self.page.screenshot(path=self.temp / filename)
            self.frames.append(f"file '{filename}'\nduration {seconds / len(values):.8f}\n")
        self.elapsed = end

    def save(self, demo):
        concat = self.temp / "frames.ffconcat"
        concat.write_text(
            "ffconcat version 1.0\n" + "".join(self.frames) + self.frames[-1].splitlines()[0] + "\n"
        )
        srt = demo / f"{STEM}.srt"
        srt.write_text("\n".join(self.captions))
        filters = (
            "fps=24,pad=1536:864:0:0:color=0x202734,"
            f"subtitles={srt}:force_style='FontName=Inter,FontSize=8,Alignment=2,MarginV=14,"
            "BorderStyle=1,Outline=0,Shadow=0,PrimaryColour=&H00F9FEFF'"
        )
        encode(
            "-safe",
            "0",
            "-f",
            "concat",
            "-i",
            str(concat),
            "-vf",
            filters,
            "-threads",
            "2",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-t",
            str(self.elapsed / 1000),
            str(demo / f"{STEM}.mp4"),
        )


def walkthrough(page, temp, demo):
    page.set_viewport_size(VIDEO)
    movie = Movie(page, temp)
    shot = movie.shot
    shot("PageTurn keeps a mutable BF16 tail beside compressed pages of past keys and values.", 5, [107])
    shot("This recorded request reserves space for three sealed pages and a separate BF16 tail.", 4, [0])
    shot("Of 63 prompt tokens, the first 62 enter the cache during prefill.", 4, [1])
    shot("The final prompt token goes through decode to predict the first continuation token.", 5, [2])
    shot("At token 64, attention reads the full BF16 tail before PageTurn seals it as INT8.", 5, [3])
    shot("Each tile is one token. The tail refills as the model generates text.", 6.3, range(4, 67))
    shot("Another page fills. The amber markers let you jump directly to each seal.", 4, [67])
    shot("Keys use per-channel scales. Values use per-token scales within each KV head.", 6.4, range(68, 132))
    shot("Subsequent steps attend directly to compressed history and the new tail.", 3.1, range(132, 163))
    shot(
        "The last prediction ends the request. Releasing its pages returns live cache bytes to zero.",
        4,
        [163],
    )
    page.select_option("#backend", "flashinfer-bf16")
    expect(page.locator("#sealed-key")).to_be_hidden()
    shot("The paired FlashInfer run keeps all pages in BF16.", 4, [107])
    page.select_option("#backend", "pageturn-int8")
    page.select_option("#preset", "long_context")
    expect(page.locator("#workload")).to_contain_text("8,192")
    shot("The 8K replay shows the most recent mappings. The full page table is available below.", 5, [107])
    select_view(page, "Compare")
    page.locator("#paired-step").wait_for()
    shot(
        "Compare aligns sequential runs by step. Each seal reduces the live bytes of the INT8 cache.",
        6,
        range(1, 161, 3),
        "#paired-step",
    )
    page.select_option("#comparison", "long_context")
    expect(page.locator("#pair-metrics")).to_contain_text("8,447")
    shot("Both 8K runs consume the same continuation. Live KV excludes unused arena space and weights.", 5)
    page.select_option("#comparison", "capacity_512mib")
    shot("With the same 512 MiB cache budget, the two backends can admit different batch sizes.", 6)
    select_view(page, "Evidence")
    if MATRIX.is_file():
        page.locator("#matrix tbody").first.wait_for()
        shot("The v1.1 cache results compare INT8 with the fastest of three FlashInfer BF16 modes.", 6)
        page.select_option("#scope", "model")
        shot("Full-model timings include the rest of the decoder. Positive changes favor FlashInfer.", 6)
        page.select_option("#suite", "smollm2")
        shot("SmolLM2 uses a different adapter and shorter contexts. Each row has its own baseline.", 5)
    page.select_option("#dataset", "decode")
    shot("The archived v1.0 decode matrix retains the earlier regressions for comparison.", 5)
    quality = (
        "release-quality" if page.locator("#dataset option[value=release-quality]").count() else "quality"
    )
    page.select_option("#dataset", quality)
    shot("The quality checks track conditional perplexity and retrieval separately.", 6)
    select_view(page, "Explore")
    page.select_option("#preset", "page_boundary")
    expect(page.locator("#workload")).to_contain_text("63 prompt")
    shot("Use recorded replay to explore offline, or select Live GPU to run a prompt locally.", 5)
    movie.save(demo)
    return movie.elapsed / 1000


def render(browser, base, preview):
    if not preview and (
        not MATRIX.is_file()
        or not all((TRACE_ROOT / f"{name}.json").is_file() for name in ["page_boundary", "long_context"])
        or not all((ARCHIVE / category / "summary.csv").is_file() for category in CATEGORIES)
    ):
        raise RuntimeError("Release media needs both v1.1 recordings, staged CSVs and the comparison matrix.")
    before = inputs()
    media, demo = (SCRATCH, SCRATCH) if preview else (MEDIA, DEMO)
    media.mkdir(parents=True, exist_ok=True)
    demo.mkdir(parents=True, exist_ok=True)
    page = browser.new_page(viewport=DESKTOP, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        with TemporaryDirectory(prefix="pageturn-atlas-") as folder:
            screenshots(page, base, media)
            gif(page, media, Path(folder))
            duration = walkthrough(page, Path(folder), demo)
    finally:
        page.close()
    if errors or before != inputs():
        raise RuntimeError(errors or "Source data changed during capture")
    outputs = [media / f"{name}.png" for name in ("explore", "explore-mobile", "compare", "evidence")]
    outputs.extend([media / "page-seal.gif", demo / f"{STEM}.mp4", demo / f"{STEM}.srt"])
    manifest = {
        "environment": "ENV-01",
        "inputs": before,
        "outputs": {str(path): digest(path) for path in outputs},
        "frame_size": [1536, 864],
        "fps": 24,
        "seconds": duration,
        "playwright": version("playwright"),
        "chromium": browser.version,
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
    }
    (demo / f"{STEM}.sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Rendered {duration}s of Chromium replay to {demo}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check desktop and narrow browser interactions")
    parser.add_argument("--render", action="store_true", help="Record release images, GIF, MP4 and captions")
    parser.add_argument(
        "--preview", action="store_true", help="Preflight available data in artifacts/results/atlas"
    )
    args = parser.parse_args()
    if args.preview and args.render:
        parser.error("Choose release media or scratch preview")
    with serve() as base, sync_playwright() as engine:
        browser = engine.chromium.launch()
        try:
            if args.check or not (args.render or args.preview):
                check_browser(browser, base)
            if args.render or args.preview:
                render(browser, base, args.preview)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
