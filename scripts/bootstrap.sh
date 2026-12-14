#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
venv="${PAGETURN_VENV:-$HOME/.venvs/pageturn}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"

command -v python3.12 >/dev/null
command -v nvcc >/dev/null
command -v g++ >/dev/null
python3.12 -m venv "$venv"
source "$venv/bin/activate"
python -m pip install pip==26.3.1
# Keep CUDA wheels and vendor-distributed kernels on their respective indexes.
python -m pip install --no-deps 'torch==2.11.0+cu130' --index-url https://download.pytorch.org/whl/cu130
grep -Ev '^(flashinfer-(cubin|jit-cache[^=]*)|torch)==' requirements.lock | python -m pip install -r /dev/stdin
python -m pip install --no-build-isolation --no-deps -e .
git submodule update --init third_party/RULER
python -m nltk.downloader punkt punkt_tab
flashinfer download-kernels --mode minimal
mkdir -p artifacts/results/environment
python scripts/check_environment.py
python -m pip inspect > artifacts/results/environment/pip-inspect.json
flashinfer show-config > artifacts/results/environment/flashinfer-config.txt
printf 'Environment ready. Activate with source %s/bin/activate\n' "$venv"
