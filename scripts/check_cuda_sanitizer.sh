#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/activate.sh

log_dir="${1:-artifacts/environment}"
mkdir -p -- "$log_dir"
for tool in memcheck synccheck; do
    log="$log_dir/sanitizer-$tool.txt"
    compute-sanitizer \
        --tool="$tool" \
        --target-processes=application-only \
        --launch-timeout=30 \
        --error-exitcode=77 \
        --kernel-name=kns=_append \
        --kernel-name=kns=_copy_prefill \
        --kernel-name=kns=_pack \
        --kernel-name=kns=_decode_paged \
        --kernel-name=kns=_decode_grouped \
        --kernel-name=kns=_merge \
        --log-file="$log" \
        "$VIRTUAL_ENV/bin/python" -m pytest -q --disable-warnings tests/gpu/test_kernels.py \
        tests/gpu/test_grouped.py -k "exact_seal or full_tail or sanitizer_ragged_smoke or sanitizer_grouped_smoke"
    cat -- "$log"
    grep -Fq "ERROR SUMMARY: 0 errors" "$log"
done
