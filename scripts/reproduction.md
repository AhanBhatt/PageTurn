# Reproduce the PageTurn release

Run these commands from the PageTurn checkout under WSL2. The original
hardware run used `/mnt/d/Projects/PageTurn`, an RTX 5070 Laptop GPU, and
the Python and CUDA pins in the repository. The [build specification](../docs/build_spec.md)
lists the host and toolkit prerequisites. For timings, use AC power and
avoid simultaneous GPU workloads.

```bash
bash scripts/reproduce_release.sh --dry-run
bash scripts/reproduce_release.sh --reuse-env --preserve-dispatch
```

Omit `--reuse-env` to install and check the pinned WSL environment with
`scripts/bootstrap.sh`. WSL prerequisites such as Python 3.12, CUDA,
and the host driver must already be available. Omit
`--preserve-dispatch` to remeasure FlashInfer modes and PageTurn tuning
and write a fresh dispatch. Preserving dispatch verifies and includes
the committed [tuning run](../artifacts/evidence/tune/run.json) alongside
the fresh release measurements. It uses the original measured dispatch
choices and leaves `configs/dispatch.json` untouched. The run manifest
still records the hardware and software of each new measurement. The
script loads PageTurn source from this checkout, including when the
reused environment was installed in another checkout.

The full script downloads the pinned assets, runs the model and kernel
doctor, prepares both data suites, runs CPU and GPU tests, records the
model logit comparisons, invokes Compute Sanitizer, and
generates text through the compressed cache. It then runs the full
kernel and model benchmarks, the 512 MiB admission comparison, and
both paired quality evaluations. It collects profiling data, records
the two viewer presets, tests cancellation and recovery on the real
FastAPI worker, builds a Markdown report, renders the video,
and runs the CPU-only result verifier. Every GPU command runs
sequentially. Each timing command uses the independent NVIDIA sampler.
It records one device-wide sample per second where available. The
original capacity trial predates the sampler and reports allocator
peaks and device admission figures in its raw record.

Use `--include-fp8` for the separately labeled FlashInfer FP8 quality
path. Doctor records its own optional FP8 check in either case.
`--skip-profiling` and `--skip-video` produce a partial attempt and a
nonzero exit status. The default requires all four Nsight Systems
captures and all four Nsight Compute captures. When profiling runs,
the workflow also writes `profiles/release/timeline.json` from the
Nsight Systems traces and `profiles/release/kernel-resources.json`
from the compiled CUDA kernels. After successful captures,
`scripts/analyze_counters.py` imports the raw Nsight Compute metrics
into `profiles/release/counters.json` and matches the NVTX ranges,
kernel names, registers and geometry against the traced steps.
Profiling failures remain in the
step ledger. The video renderer requires the tools documented by
`python scripts/render_demo.py --help`.

The release passed with hardware counters enabled.
Pass `--allow-counter-denial` on a Windows host that denies performance
counter access under WSL. The verifier accepts this exception only
when all four Nsight Compute logs contain `ERR_NVGPUCTRPERM` and all
four corresponding Nsight Systems timelines and compiled resource
reports pass verification. In that case the verifier reports
`verified_with_limitations`. Missing tools, other capture errors,
absent alternative evidence, and failures in other release stages
still make the attempt fail. The other release stages can still
produce usable results.

```bash
bash scripts/reproduce_release.sh --reuse-env --preserve-dispatch --allow-counter-denial
```

## Evidence and status

Raw CLI runs in `artifacts/results` have their own timestamped
directories. The script prints a separate, ignored
`assets/reproduction-<UTC>` directory. It links the CLI runs created
by that attempt, preserves per-step logs and a
`reproduction-steps.tsv` ledger, and holds sanitizer logs, profile
files, the technical report, and the video. The only historical
benchmark records included by the index are the tuning inputs
explicitly selected by `--preserve-dispatch`. The Markdown report
defaults to this attempt folder. Use `--publish-report` to replace
`docs/technical_report.md` explicitly.

The script prints the tracked outputs it may refresh. By default
these include the full doctor report and the two viewer trace
examples. Fresh bootstrapping also refreshes the FlashInfer
configuration report, and fresh tuning replaces the frozen
dispatch. The script protects local edits and untracked replacements
at those paths. Run in a separate clean checkout to retain this checkout's original
measured examples verbatim.

Setup, asset, doctor, test, and tuning failures stop dependent work.
Later failed stages leave their evidence and logs. The script always
applies the original relative L2 limit of 0.01 and mean absolute logit
error limit of 0.02 to all tested steps in three model controls. The
dense and production-page-storage SDPA paths both compare with native
Hugging Face SDPA. The third control pairs paged FlashInfer BF16 with
original Hugging Face execution using the same FlashInfer math and an
independent cache. The paged SDPA control checks intermediate layer
checkpoints as well as logits. The verifier audits all three controls
from the pytest work directory or the flat archived evidence.

The independent optimized FlashInfer versus native SDPA comparison
uses the same prompt split and exceeded the original limits. Every
attempt prints its measured status and records any failed thresholds
in `model-logit-gates.json`. Pass `--strict-cross-kernel` to make this
comparison an additional exit-status gate. The full-prompt comparison
is also recorded as a diagnostic. The verifier checks evidence
completeness and consistency. It reconciles benchmark offsets and
quality inputs against the bundled WikiText and RULER receipts when
prepared assets are absent. Measured performance and quality target
misses appear in the evidence and report.
[Model validation and raw comparisons](../docs/model_validation.md)

The viewer is an interactive process outside the batch workflow.

```bash
source scripts/activate.sh
pageturn demo --port 8000
```

## CPU CI and local GPU validation

The [CPU validation workflow](../.github/workflows/cpu.yml) runs on
pushes, pull requests, and manual dispatch. It uses Linux x86_64,
Python 3.12 and the CPU-only PyTorch wheel. The install constrains the
other required packages to the GPU environment's lock. It lints the
code, runs all CPU tests, and validates the committed evidence without
a checkpoint or CUDA. Include the pinned RULER submodule when checking
out the project.

The manual dispatch menu also accepts the `pageturn-cpu-one-shot` label
for a repository-scoped Linux x86_64 runner. That route uses the same
checkout, Python setup, lint, test and audit steps. The automatic
push and pull-request runs use GitHub's hosted runner.

Run the same checks locally in a dedicated Python 3.12 environment.

```bash
git submodule update --init third_party/RULER
python3.12 -m venv "$HOME/.venvs/pageturn-cpu"
source "$HOME/.venvs/pageturn-cpu/bin/activate"
bash scripts/bootstrap_cpu.sh
CUDA_VISIBLE_DEVICES="" python -m ruff check src scripts tests
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/cpu
python -m pageturn.verify_release --results artifacts/evidence
```

For GPU validation, use the separate WSL environment from
`scripts/bootstrap.sh`. On the target GPU, download the pinned assets,
run the doctor, prepare the performance inputs, and run both the GPU
suite and focused Compute Sanitizer checks.

```bash
source scripts/activate.sh
pageturn assets download
pageturn doctor
pageturn data prepare --suite development
pageturn test --suite gpu
bash scripts/check_cuda_sanitizer.sh
```

## Propose a new asset lock

An ordinary download uses the committed full revisions. To resolve
explicit revisions for review, use the separate proposal tool in the
activated environment.

```bash
python scripts/refresh_asset_lock.py \
  --model-revision 989aa79 --dataset-revision b08601e \
  --output /tmp/pageturn-assets-proposed.json
git diff --no-index artifacts/assets.json /tmp/pageturn-assets-proposed.json
```

Each supplied Hugging Face revision resolves to its full immutable
commit. Model file hashes come from the pinned checkpoint metadata
and downloaded content. `--ruler-from-gitlink` uses the exact staged
Git submodule commit and hashes the required files at that commit.
Omitted assets keep their current revisions. The proposal is written
to a new path and leaves the checked-in lock and local assets in
place. A release with deliberately updated inputs needs a reviewed
lock and newly prepared assets, measurements, and verification
evidence.
