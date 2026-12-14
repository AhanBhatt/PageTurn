#!/usr/bin/env python3
"""Render the PageTurn recorded release demo without CUDA or model assets."""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from video.evidence import Evidence
from video.scenes import CUES, DURATION, HEIGHT, WIDTH, render

ROOT = Path(__file__).resolve().parents[1]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=ROOT / "artifacts/examples")
    parser.add_argument("--evidence", type=Path, default=ROOT / "artifacts/evidence")
    parser.add_argument("--results", type=Path, help="Also consider completed release runs in this folder")
    parser.add_argument("--output", type=Path, help="Output MP4, or omit when requesting stills only")
    parser.add_argument("--still", type=float, action="append", default=[], metavar="SECONDS")
    parser.add_argument("--preview-dir", type=Path, default=ROOT / "artifacts/results/demo-video/stills")
    parser.add_argument("--clip", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--width", type=int, default=WIDTH, help="Even frame width, default 1280")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2, help="Encoder threads, default 2")
    args = parser.parse_args()
    if args.width < 320 or args.width > 1920 or args.width % 2:
        parser.error("--width must be an even number between 320 and 1920")
    if not 1 <= args.fps <= 60 or not 1 <= args.threads <= 16:
        parser.error("expected 1–60 frames per second and 1–16 encoder threads")
    if any(not 0 <= time < DURATION for time in args.still):
        parser.error(f"still times must be in [0, {DURATION})")
    if args.clip is not None and not 0 <= args.clip[0] < args.clip[1] <= DURATION:
        parser.error(f"clip bounds must satisfy 0 <= START < END <= {DURATION}")
    if args.output is None and (not args.still or args.clip is not None):
        args.output = ROOT / "artifacts/results/demo-video/PageTurn-v1-demo.mp4"
    if args.output is not None and args.output.suffix.lower() != ".mp4":
        parser.error("--output must use .mp4")
    return args


def scaled_frame(time: float, data: Evidence, size: tuple[int, int]) -> Image.Image:
    frame = render(time, data)
    return frame if size == frame.size else frame.resize(size, Image.Resampling.LANCZOS)


def stills(times: list[float], directory: Path, size: tuple[int, int], data: Evidence) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for time in times:
        path = directory / f"page-turn-{time:06.2f}s.png"
        scaled_frame(time, data, size).save(path)
        print(path.resolve())


def srt_time(time: float) -> str:
    seconds, milliseconds = divmod(round(time * 1000), 1000)
    hours, within_hour = divmod(seconds, 3600)
    minutes, seconds = divmod(within_hour, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def captions(start: float, end: float) -> str:
    entries = []
    for cue_start, cue_end, text in CUES:
        left, right = max(start, cue_start), min(end, cue_end)
        if left < right:
            entries.append(
                f"{len(entries) + 1}\n{srt_time(left - start)} --> {srt_time(right - start)}\n{text}\n"
            )
    return "\n".join(entries)


def video(args: argparse.Namespace, size: tuple[int, int], data: Evidence) -> None:
    output = args.output
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("Install ffmpeg with the libx264 encoder to render an MP4.")
    start, end = args.clip or (0.0, DURATION)
    frame_count = math.ceil((end - start) * args.fps)
    source_hashes = data.source_hashes()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=output.parent) as directory:
        target = Path(directory) / output.name
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{size[0]}x{size[1]}",
            "-framerate",
            str(args.fps),
            "-i",
            "pipe:0",
            "-an",
            "-filter_threads",
            "1",
            "-c:v",
            "libx264",
            "-threads",
            str(args.threads),
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        try:
            for index in range(frame_count):
                time = start + index / args.fps
                frame = scaled_frame(time, data, size)
                process.stdin.write(frame.tobytes())
                if index and index % (args.fps * 10) == 0:
                    print(f"Rendered {index / args.fps:.0f}/{frame_count / args.fps:.0f} seconds", flush=True)
            process.stdin.close()
            status = process.wait()
        except BrokenPipeError as exc:
            status = process.wait()
            raise SystemExit(f"Video encoding stopped before all frames were written ({status}).") from exc
        except BaseException:
            process.terminate()
            process.wait()
            raise
        if status != 0 or not target.is_file():
            raise SystemExit(f"Video encoding failed with status {status}.")
        target.replace(output)
    output.with_suffix(".srt").write_text(captions(start, end), encoding="utf-8")
    source = {
        "inputs": source_hashes,
        "frame_size": size,
        "fps": args.fps,
        "timeline_seconds": [start, end],
        "timing_source": data.timing_source,
        "held_out_wikitext_shown": bool(data.ppl),
        "held_out_ruler_shown": bool(data.retrieval),
    }
    output.with_suffix(".sources.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    print(output.resolve())


def main() -> None:
    args = arguments()
    data = Evidence.load(args.examples, args.evidence, args.results)
    size = (args.width, round(args.width * HEIGHT / WIDTH / 2) * 2)
    if args.still:
        stills(args.still, args.preview_dir, size, data)
    if args.output is not None:
        video(args, size, data)


if __name__ == "__main__":
    main()
