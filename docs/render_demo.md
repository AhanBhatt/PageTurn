# Render the release demo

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
