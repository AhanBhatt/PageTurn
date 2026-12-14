# Source from the checkout root in WSL, e.g. source scripts/activate.sh
source "${PAGETURN_VENV:-$HOME/.venvs/pageturn}/bin/activate"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
