#!/bin/bash
# Local CUDA 13.2 vLLM install helper (requires uv with --torch-backend cu132).
#
# The vllm runs inside the vLLM Docker container by default
# (see docker-vllm.sh). This script is for bare-metal setups where you
# want to install everything into a local uv venv.
#
# Overrides:
#   PYTHON_VERSION=3.12 TORCH_BACKEND=cu130 ./scripts/install-vllm.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Official vLLM 0.35.0 images default to Python 3.14 and CUDA 13.2.1 (cu132).
# PyPI wheels support Python 3.11-3.14; override PYTHON_VERSION or
# TORCH_BACKEND if your bare-metal host uses a different CUDA/Python stack.
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"
TORCH_BACKEND="${TORCH_BACKEND:-cu132}"
VLLM_VERSION=0.35.0

torch_index=(--torch-backend "$TORCH_BACKEND")
if [[ "$TORCH_BACKEND" == cu130 ]]; then
  # The PyPI CUDA 13.0 distributions provide the torch and torchaudio
  # versions required together by vLLM 0.35.0.
  torch_index=()
fi

uv venv --python "$PYTHON_VERSION" .venv

# Extra deps the profiler / bench / generators import directly:
# datasets (workloads.generators), matplotlib (bench.core.plots), pandas
# (profiler.core.skew + fit_alpha). pandas arrives transitively with
# datasets today, but naming it keeps a datasets release that drops the
# dependency from silently breaking the skew sweep.
# Select the release wheel from the same CUDA variant as PyTorch. Selecting
# only the PyTorch backend would leave vLLM on PyPI's default cu130 wheel.
VLLM_USE_PRECOMPILED=1 uv pip install --python .venv/bin/python \
  --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${TORCH_BACKEND}/" \
  "${torch_index[@]}" --verbose --no-build-isolation \
  "vllm==${VLLM_VERSION}" datasets matplotlib pandas

# Match the container's namespace fix and inert-by-default observers.
for patch in "$SCRIPT_DIR"/patches/*.py; do
  .venv/bin/python "$patch"
done
