#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'EOF'
Usage: bash scripts/reproduce_release.sh [options]

Run the full release workflow sequentially on the target GPU.
  --v11              Require a clean checkout, both models, paired matrix, FP8 and frozen profiles.
  --reuse-env        Check the existing WSL virtualenv instead of bootstrapping it.
  --include-fp8      Run the optional validated FP8 comparison in both quality suites.
  --preserve-dispatch Reuse the bundled tuning evidence and frozen dispatch.
  --publish-report   Write docs/technical_report.md instead of an attempt-local report.
  --strict-cross-kernel Require native SDPA vs optimized FlashInfer to meet the logit gates.
  --allow-counter-denial Allow verified Windows counter denial with full alternative profiling evidence.
  --skip-profiling   Omit Nsight captures and record the missing release evidence.
  --skip-video       Omit the video and record the missing release evidence.
  --dry-run          Print the commands and output locations without running them.
  -h, --help         Show this help.

The workflow can refresh environment reports, the tuned dispatch, and trace
examples. Locally edited tracked outputs are protected.
Read scripts/reproduction.md before replacing published evidence.
EOF
}

dry_run=false
v11=false
reuse_env=false
include_fp8=false
preserve_dispatch=false
publish_report=false
strict_cross_kernel=false
allow_counter_denial=false
skip_profiling=false
skip_video=false
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=true ;;
        --v11) v11=true ;;
        --reuse-env) reuse_env=true ;;
        --include-fp8) include_fp8=true ;;
        --preserve-dispatch) preserve_dispatch=true ;;
        --publish-report) publish_report=true ;;
        --strict-cross-kernel) strict_cross_kernel=true ;;
        --allow-counter-denial) allow_counter_denial=true ;;
        --skip-profiling) skip_profiling=true ;;
        --skip-video) skip_video=true ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
if "$v11"; then
    include_fp8=true
    preserve_dispatch=true
    if "$publish_report"; then
        echo "The combined report is generated separately for v1.1." >&2
        exit 2
    fi
fi

attempt="assets/reproduction-$(date -u +%Y%m%dT%H%M%S.%NZ)"
logs="$attempt/reproduction-logs"
steps="$attempt/reproduction-steps.tsv"
changes=(artifacts/v1.1/examples/page_boundary.json artifacts/v1.1/examples/long_context.json)
if "$v11"; then changes+=(artifacts/v1.1/summary.json); fi
if ! "$preserve_dispatch"; then changes+=(configs/dispatch.json); fi
if "$publish_report"; then changes+=(docs/technical_report.md); fi

printf 'New CLI runs go under artifacts/results. This attempt indexes its runs in %s\n' "$attempt"
printf 'The workflow may refresh these tracked outputs.\n'
printf '  %s\n' "${changes[@]}"
if ! "$dry_run"; then
    if "$v11" && [[ -n "$(git status --porcelain --untracked-files=normal)" ]]; then
        echo "Reproduce v1.1 from a clean checkout. Preserve pending edits first." >&2
        exit 2
    fi
    if ! git diff --quiet -- "${changes[@]}" || ! git diff --cached --quiet -- "${changes[@]}"; then
        printf 'Local edits in a tracked output would be overwritten. Preserve them before reproducing.\n' >&2
        exit 2
    fi
    for path in "${changes[@]}"; do
        if [[ -e "$path" ]] && ! git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
            printf "Untracked output %s would be overwritten. Preserve it before reproducing.\n" "$path" >&2
            exit 2
        fi
    done
    mkdir -p -- "$logs" "$attempt/environment"
    printf 'step\tstatus\texit_code\n' > "$steps"
    git rev-parse HEAD > "$attempt/commit.txt"
    git status --porcelain > "$attempt/initial-status.txt"
fi

failures=0

show_command() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
}

link_evidence() {
    local source=$1 destination=$2
    ln -sr -- "$source" "$destination" || cp -a -- "$source" "$destination"
}

index_runs() {
    local log=$1 line run category name target
    while IFS= read -r line; do
        case "$line" in
            "Run directory artifacts/results/"*)
                run=${line#Run directory }
                if [[ ! -f "$run/run.json" ]]; then continue; fi
                category=$(basename -- "$(dirname -- "$run")")
                name=$(basename -- "$run")
                target="$attempt/$category/$name"
                mkdir -p -- "$attempt/$category"
                if [[ ! -e "$target" ]]; then
                    link_evidence "$run" "$target"
                fi
                ;;
        esac
    done < "$log"
}

run_step() {
    local name=$1
    shift
    show_command "$@"
    if "$dry_run"; then return 0; fi
    local log="$logs/$name.log" status
    local -a codes
    if "$@" 2>&1 | tee "$log"; then
        status=0
    else
        codes=("${PIPESTATUS[@]}")
        status=${codes[0]}
        if (( status == 0 )); then status=${codes[1]}; fi
    fi
    index_runs "$log"
    if (( status == 0 )); then
        printf '%s\tpassed\t0\n' "$name" >> "$steps"
    else
        printf '%s\tfailed\t%s\n' "$name" "$status" >> "$steps"
        printf '%s failed with exit code %s. See %s\n' "$name" "$status" "$log" >&2
    fi
    return "$status"
}

gate() {
    if ! run_step "$@"; then
        printf 'Stopping at prerequisite %s. See %s\n' "$1" "$steps" >&2
        exit 1
    fi
}

collect() {
    if ! run_step "$@"; then failures=$((failures + 1)); fi
}

step_passed() {
    awk -F '\t' -v step="$1" '$1 == step && $2 == "passed" {found = 1} END {exit !found}' "$steps"
}

omit() {
    printf '%s skipped. The release evidence is incomplete.\n' "$1"
    if ! "$dry_run"; then
        printf '%s\tskipped\t\n' "$1" >> "$steps"
        failures=$((failures + 1))
    fi
}

if ! "$reuse_env"; then gate bootstrap bash scripts/bootstrap.sh; fi
show_command source scripts/activate.sh
if ! "$dry_run"; then
    source scripts/activate.sh
    export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
fi
gate checkout-import python -c 'from pathlib import Path; import pageturn; raise SystemExit(Path(pageturn.__file__).resolve().parent != Path("src/pageturn").resolve())'
if "$reuse_env"; then
    gate check-environment python scripts/check_environment.py
    gate submodules git submodule update --init third_party/RULER
fi

gate assets pageturn assets download
if "$v11"; then
    gate assets-smollm2 pageturn assets download --model smollm2 --model-only
fi
gate doctor pageturn doctor
gate development-data pageturn data prepare --suite development
gate release-data pageturn data prepare --suite release
gate cpu-tests pageturn test --suite cpu
gate gpu-tests pageturn test --suite gpu

collect model-logit-gates python - "$attempt" "$strict_cross_kernel" <<'PY'
import json
import sys
from pathlib import Path

from pageturn.verify_release import _find_runs, model_logit_comparisons

root = Path(sys.argv[1])
runs = _find_runs(root / "test", lambda configuration: configuration.get("suite") == "gpu")
if len(runs) != 1 or runs[0][1].get("status") != "completed":
    raise SystemExit("Expected exactly one completed GPU test run in this attempt")
results = model_logit_comparisons(runs[0][0], strict_cross_kernel=sys.argv[2] == "true")
report = json.dumps(results, indent=2, allow_nan=False)
output = root / "model-logit-gates.json"
output.write_text(report + "\n", encoding="utf-8")
print(report)
if any(row["required"] and row["status"] != "passed" for row in results.values()):
    raise SystemExit("At least one required model logit gate is unmet")
PY

collect cuda-sanitizer bash scripts/check_cuda_sanitizer.sh "$attempt/environment"
collect mixed-generation pageturn generate --backend pageturn-int8 \
    --prompt "Explain why a GPU cache needs a page table." --max-new-tokens 128
if "$v11"; then
    collect smollm2-generation pageturn generate --model smollm2 --backend pageturn-int8 \
        --prompt "Explain why a GPU cache needs a page table." --max-new-tokens 128
    gate check-v11-profile python scripts/check_dispatch_v11.py
    collect profile-eager python scripts/compare_v11.py --profile-only --output "$attempt/comparison"
    collect comparison python scripts/compare_v11.py --output "$attempt/comparison"
    collect paired-statistics python -m pageturn.comparison "$attempt/comparison" "$attempt/summary.json"
    collect graphs python scripts/graph_v11.py --environment ENV-01 --output "$attempt/graphs.json"
fi

if "$preserve_dispatch"; then
    gate bundled-tuning python - <<'PY'
import json
from datetime import datetime
from pathlib import Path

root = Path("artifacts/evidence/tune")
for filename in ("run.json", "raw.jsonl", "summary.csv", "failures.jsonl", "report.md"):
    if not (root / filename).is_file():
        raise SystemExit(f"Missing bundled tuning evidence {root / filename}")
manifest = json.loads((root / "run.json").read_text(encoding="utf-8"))
dispatch = json.loads(Path("configs/dispatch.json").read_text(encoding="utf-8"))
recorded_run = datetime.fromisoformat(manifest["timestamp"]).strftime("%Y%m%dT%H%M%S.%fZ")
if manifest["status"] != "completed" or Path(dispatch["development_run"]).name != recorded_run:
    raise SystemExit("The bundled tuning run does not match the frozen dispatch")
print(f"Using bundled tuning run {recorded_run} and the unchanged configs/dispatch.json")
PY
    gate link-bundled-tune link_evidence artifacts/evidence/tune "$attempt/tune"
    gate link-bundled-modes link_evidence artifacts/environment/flashinfer-bf16-modes.json "$attempt/environment/flashinfer-bf16-modes.json"
else
    gate flashinfer-modes python scripts/compare_flashinfer_decode.py --output "$attempt/environment/flashinfer-bf16-modes.json"
    gate tune pageturn tune --config configs/tune.yaml
fi
collect kernels python scripts/sample_device.py --interval-ms 1000 -- pageturn bench kernels --config configs/release.yaml
collect decode python scripts/sample_device.py --interval-ms 1000 -- pageturn bench decode --config configs/release.yaml
collect capacity python scripts/sample_device.py --interval-ms 1000 -- pageturn bench capacity --cache-budget-mib 512

quality_options=()
if "$include_fp8"; then quality_options+=(--include-fp8); fi
collect conditional-ppl pageturn eval conditional-ppl --split test "${quality_options[@]}"
collect retrieval pageturn eval retrieval --split test "${quality_options[@]}"

if "$skip_profiling"; then
    omit profiling
else
    have_counters=true
    if ! run_step profiling python -m pageturn.bench.profile collect --tool both --run-dir "$attempt/profiles/release"; then
        have_counters=false
        if ! "$allow_counter_denial"; then
            failures=$((failures + 1))
        else
            printf 'Profiling failed. The release verifier will check for the allowed counter denial and complete alternative evidence.\n' >&2
        fi
    fi
    collect profile-timeline python scripts/analyze_profiles.py --run-dir "$attempt/profiles/release"
    if "$have_counters"; then
        collect profile-counters python scripts/analyze_counters.py --run-dir "$attempt/profiles/release"
    fi
    collect kernel-resources python scripts/kernel_resources.py --output "$attempt/profiles/release/kernel-resources.json"
fi

if "$v11" && { "$dry_run" || step_passed paired-statistics; }; then
    gate stage-results cp "$attempt/summary.json" artifacts/v1.1/summary.json
    collect stage-tables python scripts/archive_v11.py "$attempt" --stage-ui
fi
collect demo-traces python -m pageturn.demo.trace
collect worker-check python scripts/check_live_demo.py --output "$attempt/live-worker.json"
report_output="$attempt/technical_report.md"
if "$publish_report"; then report_output="docs/technical_report.md"; fi
collect report pageturn report --results "$attempt" --output "$report_output"

if "$skip_video"; then
    omit video
elif "$v11"; then
    atlas_path="${PAGETURN_ATLAS_PATH:-$HOME/.cache/pageturn-demo/playwright-1.55.0}"
    collect browser-check env PYTHONPATH="${PYTHONPATH:-}:$atlas_path" python scripts/capture_atlas.py --check
    collect video env PYTHONPATH="${PYTHONPATH:-}:$atlas_path" python scripts/capture_atlas.py --render
elif "$dry_run" || { step_passed demo-traces && step_passed capacity && step_passed report; }; then
    collect video python scripts/render_demo.py --results "$attempt" --evidence "$attempt" \
        --output "$attempt/PageTurn-v1-demo.mp4"
else
    omit "video (fresh trace, capacity, or report unavailable)"
fi
verify_options=()
if "$allow_counter_denial"; then verify_options+=(--allow-counter-denial); fi
collect verify-release python -m pageturn.verify_release --results "$attempt" "${verify_options[@]}"

if "$dry_run"; then exit 0; fi
printf 'Reproduction step ledger %s\n' "$steps"
if (( failures > 0 )); then
    printf '%s release checks failed or were skipped. See %s and %s\n' "$failures" "$steps" "$logs" >&2
    exit 1
fi
