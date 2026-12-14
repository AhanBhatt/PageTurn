#!/usr/bin/env python3
"""Audit local Markdown destinations, SVG references and published v1.1 browser captures."""

import argparse
import hashlib
import html
import json
import re
import struct
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
DEMO = "artifacts/demo/PageTurn-v1.1-demo"
MEDIA = "docs/media/"
RUN = "artifacts/v1.1/"
CATEGORIES = ("bench-capacity", "bench-decode", "eval-conditional-ppl", "eval-retrieval")
LINK = re.compile(r"\]\(\s*(?:<([^>]+)>|((?:[^\s()]|\([^()]*\))+))")
DEFINITION = re.compile(r"^ {0,3}\[[^]]+\]:\s*<?([^>\s]+)")
HTML_LINK = re.compile(r"""\b(?:href|src|poster|srcset)=["']([^"']+)""", re.IGNORECASE)
ANCHOR = re.compile(r"""<[^>]+?\b(?:name|id)=["']([^"']+)""", re.IGNORECASE)
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")
CODE = re.compile(r"(\x60+).*?\1")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)(?:\s+#+)?\s*$")


def markdown(path):
    """Collect GitHub-style ATX anchors and the local link forms used in this repository."""
    anchors, headings, links = set(), set(), []
    fence = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if fence:
            if line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = None
            continue
        if match := FENCE.match(line):
            fence = match[1]
            continue
        if heading := HEADING.match(line):
            label = re.sub(r"\[([^]]+)\]\([^)]*\)|<[^>]*>", r"\1", heading[1])
            slug = re.sub(r"[^\w -]", "", html.unescape(label).lower()).replace(" ", "-")
            candidate, suffix = slug, 0
            while candidate in headings:
                suffix += 1
                candidate = f"{slug}-{suffix}"
            headings.add(candidate)
        line = CODE.sub("", line)
        anchors.update(ANCHOR.findall(line))
        urls = [a or b for a, b in LINK.findall(line)] + HTML_LINK.findall(line)
        if definition := DEFINITION.match(line):
            urls.append(definition[1])
        links.extend((number, html.unescape(url)) for url in urls)
    return anchors | headings, links


def svg(path):
    root = ElementTree.parse(path).getroot()
    if root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("missing SVG root")
    ids = {node.attrib["id"] for node in root.iter() if "id" in node.attrib}
    targets = set()
    for node in root.iter():
        for key, value in node.attrib.items():
            if key.endswith("href") and value.startswith("#"):
                targets.add(value[1:])
            targets.update(re.findall(r"url\(#([^)]+)\)", value))
    if targets - ids:
        raise ValueError(f"missing definitions {sorted(targets - ids)}")
    return ids


def check_links(files, errors):
    docs = {p: markdown(ROOT / p) for p in sorted(files) if p.lower().endswith(".md")}
    anchors = {path: data[0] for path, data in docs.items()}
    drawings = [p for p in files if p.endswith(".svg")]
    for name in drawings:
        try:
            anchors[name] = svg(ROOT / name)
        except (ElementTree.ParseError, OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    checked = 0
    for name, (_, links) in docs.items():
        for line, url in links:
            target = urlsplit(url)
            if target.scheme or target.netloc:
                continue
            checked += 1
            relative = unquote(target.path)
            if relative.startswith("/"):
                dest = ROOT / relative.lstrip("/")
            elif relative:
                dest = (ROOT / name).parent / relative
            else:
                dest = ROOT / name
            where = f"{name}:{line}: {url}"
            try:
                key = dest.resolve().relative_to(ROOT).as_posix()
            except ValueError:
                errors.append(f"{where} leaves the checkout")
                continue
            if dest.is_dir():
                if key != "." and key not in files and not any(p.startswith(key + "/") for p in files):
                    errors.append(f"{where} is not published")
                key = (dest / "README.md").resolve().relative_to(ROOT).as_posix()
            elif key not in files or not dest.is_file():
                errors.append(f"{where} is missing, unpublished or has the wrong case")
                continue
            fragment = unquote(target.fragment)
            if fragment and key in anchors and fragment not in anchors[key]:
                errors.append(f"{where} has no matching anchor")
    print(f"Inspected {len(docs)} Markdown files, {checked} local links and {len(drawings)} SVGs")


def required_inputs():
    required = {"scripts/capture_atlas.py", RUN + "summary.json"}
    required.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/pageturn/demo/static").glob("*"))
    for preset in ("page_boundary", "long_context"):
        required.add(f"{RUN}examples/{preset}.json")
    for folder in ("artifacts/evidence", RUN + "results"):
        for category in CATEGORIES:
            prefix = f"{folder}/{category}/"
            required.update([prefix + "run.json", prefix + "summary.csv"])
            if category.startswith("eval-"):
                required.add(prefix + "fp8-summary.csv")
    return required


def check_hashes(group, recorded, expected, files, errors):
    for missing in sorted(expected - recorded.keys()):
        errors.append(f"Missing capture {group} entry for {missing}")
    for name, digest in recorded.items():
        path = ROOT / name
        if name not in files or not path.is_file():
            errors.append(f"Unpublished {group} file {name}")
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                errors.append(f"SHA-256 mismatch for {name}")


def verify_movie(movie, captions, seconds):
    # capture_atlas uses FFmpeg faststart. Read movie duration without decoding a video.
    with movie.open("rb") as stream:
        data = stream.read(65536)
    start = data.find(b"mvhd")
    if data[4:8] != b"ftyp" or start == -1:
        raise ValueError("MP4 lacks file type or movie header")
    if data[start + 4] == 1:
        scale, duration = struct.unpack_from(">IQ", data, start + 24)
    else:
        scale, duration = struct.unpack_from(">II", data, start + 16)
    if not scale or abs(duration / scale - seconds) > 1 / 24:
        raise ValueError("MP4 duration differs from the capture manifest")
    cues = captions.read_text(encoding="utf-8").strip().split("\n\n")
    end = 0
    for index, cue in enumerate(cues, 1):
        number, interval, text = cue.split("\n", 2)
        times = []
        for stamp in interval.split(" --> "):
            h, m, s, ms = map(int, re.split("[:,]", stamp))
            times.append(((h * 60 + m) * 60 + s) * 1000 + ms)
        if int(number) != index or not text.strip() or times[0] != end or times[1] <= end:
            raise ValueError(f"Invalid caption {index}")
        end = times[1]
    if end != round(seconds * 1000):
        raise ValueError("Captions do not cover the recorded timeline")


def check_media(files, errors):
    for artwork in ("banner.svg", "architecture.svg"):
        if MEDIA + artwork not in files:
            errors.append(f"Missing {MEDIA}{artwork}")
    manifest = f"{DEMO}.sources.json"
    if manifest not in files:
        errors.append(f"Missing {manifest}")
        return
    record = json.loads((ROOT / manifest).read_text(encoding="utf-8"))
    if record["environment"] != "ENV-01" or not 90 <= record["seconds"] <= 120:
        errors.append("Unexpected recording environment or duration")
    shots = [f"{MEDIA}{name}.png" for name in ("explore", "compare", "evidence", "explore-mobile")]
    outputs = {*shots, f"{MEDIA}page-seal.gif", f"{DEMO}.mp4", f"{DEMO}.srt"}
    check_hashes("inputs", record["inputs"], required_inputs(), files, errors)
    check_hashes("outputs", record["outputs"], outputs, files, errors)
    if not outputs <= files or not required_inputs() <= files:
        return
    matrix = json.loads((ROOT / RUN / "summary.json").read_text(encoding="utf-8"))
    for preset in ("page_boundary", "long_context"):
        trace = json.loads((ROOT / RUN / "examples" / f"{preset}.json").read_text(encoding="utf-8"))
        if trace["revision"] != matrix["commit"] or trace["environment"] != record["environment"]:
            errors.append(f"Trace and benchmark provenance differ for {preset}")
    for name in shots:
        with (ROOT / name).open("rb") as stream:
            header = stream.read(24)
        width, height = struct.unpack_from(">II", header, 16)
        if (
            not header.startswith(b"\x89PNG\r\n\x1a\n")
            or width != (390 if "mobile" in name else 1360)
            or height < 844
        ):
            errors.append(f"Unexpected screenshot format or dimensions for {name}")
    gif = (ROOT / f"{MEDIA}page-seal.gif").read_bytes()
    if not gif.startswith(b"GIF89a") or gif.count(b"\x21\xf9\x04") < 2 or not gif.endswith(b";"):
        errors.append("Invalid or static replay GIF")
    verify_movie(ROOT / f"{DEMO}.mp4", ROOT / f"{DEMO}.srt", record["seconds"])
    print(f"Inspected {len(record['inputs'])} capture sources and {len(outputs)} outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--links-only", action="store_true", help="Check docs and SVGs before capturing media"
    )
    parser.add_argument("--tracked", action="store_true", help="Reject untracked local targets")
    args = parser.parse_args()
    command = ["git", "ls-files", "-z", "--cached"]
    if not args.tracked:
        command.extend(["--others", "--exclude-standard"])
    files = set(subprocess.check_output(command, cwd=ROOT).decode().split("\0")) - {""}
    errors = []
    check_links(files, errors)
    if not args.links_only:
        try:
            check_media(files, errors)
        except (OSError, ValueError, IndexError, KeyError, struct.error) as exc:
            errors.append(f"Capture check failed: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Local documentation checks passed")


if __name__ == "__main__":
    main()
