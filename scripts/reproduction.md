# Reproducing PageTurn v1.1

The [benchmark environment](../README.md#benchmark-environment) identifies ENV-01. Work from the root of a fresh clone. Record results in a separate checkout to protect local edits and the published evidence. The historical [v1.0.1 workflow](https://github.com/AhanBhatt/PageTurn/blob/v1.0.1/scripts/reproduction.md) remains available with that release.

## CPU CI and local GPU validation

The [CPU workflow](../.github/workflows/cpu.yml) runs on pushes and pull requests. Its locked CPU dependencies do not require a GPU or the model files. Use a dedicated Python 3.12 environment.

```bash
git submodule update --init third_party/RULER
python3.12 -m venv "$HOME/.venvs/pageturn-cpu"
source "$HOME/.venvs/pageturn-cpu/bin/activate"
bash scripts/bootstrap_cpu.sh
CUDA_VISIBLE_DEVICES="" python -m ruff check src scripts tests
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/cpu
python -m pageturn.verify_release --results artifacts/evidence
python scripts/verify_v11.py
```

The two audits serve different archives. The first checks the historical v1.0 results including binary profiler captures. The v1.1 audit checks the release ledger, hashes, paired summaries, gates, kernel coverage, long decode runs, capacity, quality and profiler tables. It uses the raw rounds to repeat baseline selection during every bootstrap draw. CUDA binaries, machine-specific logs and full traces stay with the originating checkout.

For a focused local GPU check, use a different environment with the prerequisites from [Installation](../README.md#installation). The bootstrap script installs the pinned packages with the minimal FlashInfer kernel provider and checks that missing dependencies are confined to unused architecture providers.

```bash
bash scripts/bootstrap.sh
source scripts/activate.sh
pageturn assets download
pageturn assets download --model smollm2 --model-only
pageturn doctor
pageturn data prepare --suite development
pageturn test --suite gpu
bash scripts/check_cuda_sanitizer.sh artifacts/results/sanitizer
```

The doctor verifies native BF16 support, a Triton launch, paged attention, prefill and model generation. It prints the matched or generated schedule at each adapter's maximum context. GPU tests check matched-arithmetic model execution separately from native SDPA versus FlashInfer. See [model validation](../docs/model_validation.md) for the cross-kernel exception and [numerics](../docs/numerics.md) for the same-cache oracle. Sanitizers cover targeted append, prefill copy, packing, attention, split reduction and grouped forwarding workloads. They do not instrument the entire model run.

## Full release workflow

Start clean and install the [browser and video dependencies](../docs/atlas.md#capture-tooling) before the run. Install Nsight Systems, Nsight Compute, Compute Sanitizer and cuobjdump with the CUDA tools. Ensure that hardware counters are accessible. A complete run takes hours. Allow the GPU to run one benchmark at a time and close other GPU workloads.

```bash
git status --porcelain
bash scripts/reproduce_release.sh --v11 --reuse-env
```

The command checks the existing environment and submodule, verifies the pins and prepares both development and release inputs. Pre-existing downloads in the ignored assets directory can be reused after verification. It runs CPU and GPU tests, logit controls, sanitizers and both generation examples. It verifies the frozen profile by reconstructing the selection from development rounds. The v1.0 tuning files linked for the historical audit are separate from v1.1 calibration. Another machine can [generate a profile](../docs/kernel_tuning_v11.md) and run the component benchmarks. The exact release reproduction requires an environment matching the frozen profile.

The measured stages include paired cache and model comparisons, a separate graph experiment, the full isolated kernel suite, 256-prediction fixed workloads, equal-budget capacity, WikiText conditional continuation and RULER retrieval with the fixed-scale FP8 control. The same checkout captures counters, traces and saturation checks. The viewer runs last, using the fresh comparison and release CSV files. Rendering, browser checks and profiling are outside benchmark timings.

Each invocation creates an ignored `assets/reproduction-<UTC>` directory containing a commit receipt, initial status, logs, tab-separated step ledger, links to the CLI run folders, comparison data, quality and profiling evidence. The script also refreshes the v1.1 examples, staged summaries, screenshots and recording in that checkout. A failed or omitted step gives a nonzero exit. The optional `--strict-cross-kernel` flag additionally requires FlashInfer and native SDPA logits to meet both original cross-kernel targets. It is expected to flag the documented discrepancy. The ordinary workflow records that result separately and always enforces the same-arithmetic gates.

## Inspecting measurements

See [the protocol](../docs/v11_protocol.md) for the fixed trajectories, [methodology](../docs/benchmark_method.md) for independent kernel and integrated timings and [kernel calibration](../docs/kernel_tuning_v11.md) for retuning. The scripts below run in the activated GPU environment after release data preparation. Use a new output directory after a code or configuration change.

```bash
python scripts/tune_flashinfer_v11.py --output artifacts/results/flashinfer-options.json
python scripts/compare_v11.py --profile-only --output artifacts/results/paired
python scripts/compare_v11.py --output artifacts/results/paired
python -m pageturn.comparison artifacts/results/paired artifacts/results/paired-summary.json
python scripts/graph_v11.py --environment local --output artifacts/results/graph.json
```

To reproduce the pre-optimization development baseline, keep the v1.1 script in its original checkout and execute it against the historical source tree with the same assets and prepared validation trace. From the v1.1 root in the activated environment, create a separate local clone.

```bash
root="$PWD"
git clone --no-hardlinks . artifacts/results/pre-v11
(
  cd artifacts/results/pre-v11
  git checkout --detach 3ac4bbc
  ln -s "$root/assets" assets
  export PYTHONPATH="$PWD/src"
  for option in --profile-only ""; do
    python "$root/scripts/compare_v11.py" --baseline --output "$root/artifacts/results/baseline" $option
  done
)
python -m pageturn.comparison artifacts/results/baseline artifacts/results/baseline-summary.json --baseline
```

## Archiving a new run

Run `python -m pageturn.verify_release --results assets/reproduction-<UTC>` on the original attempt before moving files. Only a verified attempt with a clean initial status and a complete passing ledger is eligible for archiving. The release team staged a fresh archive in the candidate checkout, then added the resulting evidence and documentation in the publication commit. Use a new archive location for independent work. The script refuses to overwrite an existing full archive.

To export a new verified run without overwriting the published archive, work from the checkout where the run finished. The original CLI events and both 128-token generations are included.

```bash
attempt=$(find assets -maxdepth 1 -type d -name 'reproduction-*' | sort | tail -1)
test -n "$attempt" && test -f "$attempt/reproduction-steps.tsv"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pageturn.verify_release --results "$attempt"
python scripts/archive_v11.py "$attempt" --destination "$attempt/portable"
```

The portable copy omits host identity and static hardware fields. It preserves per-round timings, failures, memory usage and evaluation rows. Original hashes identify local profiler reports and original manifests. The environment fingerprint in each portable manifest refers to the source run. Its environment ID links to the benchmark description. Regenerate the release tables and charts from the portable evidence in the final checkout. The documentation audit includes capture hashes, MP4 duration, subtitle timing, Markdown destinations and SVG references.

```bash
python scripts/report_v11.py
python scripts/figures_v11.py
python scripts/check_docs_v11.py --tracked
```

## Asset changes

An ordinary download uses the full revisions in [the model and evaluation lock](../artifacts/assets.json) and [the second checkpoint lock](../artifacts/assets-smollm2.json). The [Qwen and dataset proposal tool](refresh_asset_lock.py) resolves explicit revisions into a new file. A changed checkpoint requires review of its configuration, license, file hashes and numerical controls. New inputs need new measurements. Keep earlier evidence with its original pins.
