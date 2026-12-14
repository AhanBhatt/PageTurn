# PageTurn viewer

Run these commands from the checkout root after [installing PageTurn](../README.md).

```bash
source scripts/activate.sh
pageturn demo --port 8000
```

Open [the local viewer](http://127.0.0.1:8000). FastAPI serves the interface and recordings on loopback. Replays work without downloading a checkpoint. All scripts, styles and icons are local. Stop the server with **Ctrl+C**.

## Read a trace

**Explore** starts paused partway through a recorded request so you can see both sealed and mutable storage. Press **Home** to return to admission. Each diamond in the page map represents one of 64 token positions across all layers. `L02 → P07`, for example, would identify the physical slot holding the third logical page. The map follows recent mappings as the context grows. Expand **Page table & event details** to inspect every active mapping and exact byte count.

The 63-token boundary preset prefills 62 tokens. The decoder appends the final prompt token, attends and predicts the first continuation. When a subsequent input fills the BF16 tail, attention uses that full tail before sealing. The runtime publishes a post-commit `token_step` and then a `page_sealed` annotation. The player combines those two records into one step. Release clears the request's live cache while the arena stays allocated.

| Control | Effect |
| --- | --- |
| Space | Play or pause |
| Left / Right | Move back or forward one event or decode step |
| Shift + Left / Right | Jump to the previous or next page boundary |
| Home / End | Jump to admission or release |
| ? / Escape | Open or close the shortcut guide |

The keyboard shortcuts apply outside editable controls. The timeline also supports native keyboard scrubbing. At 1×, ordinary token steps advance ten times per second, with brief holds on lifecycle events. Reduced-motion mode disables the animated transitions. The playback rate has no bearing on measured latency.

**Compare** aligns two sequential batch-one runs by cached token count. Boundary runs start from the same prompt and can diverge under greedy decoding. The 8K replay feeds the same held-out validation continuation to both paths. The live KV chart tracks logical storage, which excludes unused arena space, weights and workspace. The 512 MiB capacity preset uses the release admission experiment. Its backends can admit different batches.

**Evidence** reads the [v1.1 comparison matrix](../artifacts/v1.1/summary.json) and the staged release CSVs under `artifacts/v1.1/results/`. Pick a scope and suite to inspect complete cache steps or the full decoder. Each row compares mean step latency to the faster measured BF16 mode. The interval comes from the paired bootstrap over rounds. The separate decode dataset shows median step latency over 256 teacher-forced steps. The quality tables use held-out test data and pair each optional FP8 result with its own BF16 control. The v1.0 options read the unchanged historical evidence. Local development runs never silently replace published measurements. See [ENV-01](../README.md#benchmark-environment) for the measurement environment.

## Use a live model

Download the [checkpoint assets](compatibility.md#running-both-checkpoints) and choose **Live GPU** in Explore. Select a model and backend, enter a prompt and choose **Generate**. The worker loads the selected checkpoint on demand. A second request receives HTTP 409 while the worker is busy. Cancellation takes effect at a decode boundary, so a load or prefill already in progress can finish first. The last events remain available for replay.

Interactive requests save prompts and decoded outputs locally under `artifacts/results/interactive/`. The server retains up to eight jobs in memory. Keep this loopback service local. Stop it before GPU benchmarks so its loaded checkpoint does not occupy memory during timing.

Run the live smoke test separately from the benchmarks. It uses both adapters and both backends, checks overlapping submissions, cancels a Qwen request after a seal and verifies that live cache bytes drain to zero.

```bash
python scripts/check_live_demo.py --output artifacts/results/live-worker.json
```

## Capture tooling

The viewer has no JavaScript build step. Reproducing the media requires Chromium, Playwright and FFmpeg with libx264, palette filters and libass subtitles. The release uses Inter, Noto Serif and DejaVu Sans Mono with system font fallbacks. In WSL, install the optional capture tools in a separate cache so they do not alter the inference environment.

```bash
source scripts/activate.sh
export PAGETURN_ATLAS_PATH="${PAGETURN_ATLAS_PATH:-$HOME/.cache/pageturn-demo/playwright-1.55.0}"
python -m pip install --target "$PAGETURN_ATLAS_PATH" playwright==1.55.0
export PYTHONPATH="$PWD/src:$PAGETURN_ATLAS_PATH${PYTHONPATH:+:$PYTHONPATH}"
python -m playwright install --only-shell chromium
python -m pytest -q tests/cpu/test_viewer.py
python scripts/capture_atlas.py --check
```

On a minimal Ubuntu installation, the distribution packages `ffmpeg`, `fonts-inter`, `fonts-noto-core` and `fonts-dejavu-core` supply the encoder and fonts. If Chromium reports missing system libraries, use Playwright's `install-deps chromium` command with your system package manager.

The browser check starts its own temporary loopback server. It exercises desktop and narrow views, keyboard controls, playback, page boundaries, backend changes, comparison, evidence and reduced motion. Only the loading, cancellation, error and empty-state tests use intercepted HTTP responses. The renderer opens a fresh browser context and reads unmodified recordings. It never submits live jobs. [Render the demo](render_demo.md) for the exact commands and source manifest.
