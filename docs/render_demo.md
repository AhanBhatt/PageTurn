# Render the PageTurn demo

## v1.1 browser capture

Follow the [capture tooling setup](atlas.md#capture-tooling) first. The release capture uses the two paired traces under `artifacts/v1.1/examples/`, the published comparison matrix and the staged release summaries. The earlier v1.0 decode heatmap is explicitly labelled in the walkthrough.

```bash
source scripts/activate.sh
export PYTHONPATH="$PWD/src:${PAGETURN_ATLAS_PATH:-$HOME/.cache/pageturn-demo/playwright-1.55.0}${PYTHONPATH:+:$PYTHONPATH}"
python scripts/capture_atlas.py --check --preview
python scripts/capture_atlas.py --render
```

`--preview` writes only to `artifacts/results/atlas/`. It accepts the v1.0 fallback traces if the new recordings are absent. `--render` requires v1.1 inputs and replaces the publication media. Run the [release workflow](../scripts/reproduction.md) to regenerate those inputs on a GPU. To refresh just the two paired recordings after preparing the validation inputs, run `python -m pageturn.demo.trace`. This replaces the v1.1 examples and keeps `artifacts/examples/` intact.

Chromium visits Explore, Compare and Evidence. The renderer scrubs the actual timeline and captures the page map at each recorded state. FFmpeg encodes those frames with captions at 1536 × 864 and 24 fps. The silent walkthrough and GIF use an editorial playback speed. Timings shown in the player are illustrative run observations. The Evidence tables come from benchmark jobs that run separately.

The screenshots and looping GIF land in `docs/media/`. The MP4, SRT and SHA-256 source manifest share the prefix `artifacts/demo/PageTurn-v1.1-demo`. Verify the published files from the repository root with the following command.

```bash
python - <<'PY'
import hashlib, json
from pathlib import Path

record = json.loads(Path("artifacts/demo/PageTurn-v1.1-demo.sources.json").read_text())
for group in ("inputs", "outputs"):
    for filename, expected in record[group].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected, filename
print("Capture sources and outputs match")
PY
```

The source manifest identifies the exact captured files. Different font, browser or encoder versions can change regenerated pixels and hashes.

## Historical v1.0 renderer

Render the 102-second release video in WSL from the project root. The
renderer reads the recorded generation events and result tables. It has
no model or CUDA dependency. Use the pinned Python environment for Pillow
and install FFmpeg with libx264 and the Lato or DejaVu Sans font family.

```bash
source scripts/activate.sh
python scripts/render_demo.py --results artifacts/results \
    --output artifacts/results/demo-video/PageTurn-v1-demo.mp4
```

The renderer uses the committed page-boundary and 8K trace JSONs under
`artifacts/examples`. It reads the measured capacity comparison and
completed release timing and held-out quality summaries from
`artifacts/evidence`. Pass `--results` to also consider completed runs
from a fresh reproduction. Development quality and partial runs are
excluded. Without completed release timing, the video labels the timing
comparison as one recorded 8K replay per backend. A quality table with
missing evidence is shown as unavailable.

The MP4 uses H.264 at 1280 × 720 and 24 frames per second. The video is
silent with on-screen captions. It also emits an SRT caption file and
a JSON file with SHA256 hashes of the evidence used in the render.
Animation playback is retimed for readability. The displayed page
states, event counts, memory, and latency come from the saved runs.

Review stills or a short preview while developing the renderer.

```bash
python scripts/render_demo.py --results artifacts/results \
    --still 4 --still 15 --still 45 --still 61 --still 77 --still 88
python scripts/render_demo.py --clip 13.5 15 --width 640 --fps 8 \
    --output artifacts/results/demo-video/page-seal-preview.mp4
```
