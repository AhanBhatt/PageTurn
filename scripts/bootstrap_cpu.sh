#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
# Use this script inside a dedicated Python 3.12 environment.
python -m pip --isolated install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
# The CPU wheel replaces the CUDA wheel in the main lock. The other
# dependencies still resolve against the exact versions in that lock.
python -m pip --isolated install --constraint requirements.lock \
    setuptools wheel sympy networkx jinja2 filelock fsspec typing_extensions \
    triton transformers numpy PyYAML fastapi pytest httpx ruff
python -m pip --isolated install --no-build-isolation --no-deps -e .
