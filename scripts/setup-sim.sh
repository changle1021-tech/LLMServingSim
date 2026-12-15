#!/bin/bash
# Fully self-contained, project-local bare-metal setup for LLMServingSim.
#
# Installs ALL C++ build tools (GCC, CMake, Ninja, Protobuf/Abseil, OpenMPI),
# Python 3.10, pinned Python dependencies, Chakra, and ASTRA-Sim / ns-3
# exclusively inside this repository directory:
#   .sim-mamba/   micromamba binary + package cache
#   .sim-env/     isolated conda-forge environment + activate.sh
#   .sim-cache/   pip / XDG cache
#
# Zero sudo, zero apt-get, zero changes to $HOME (~/.bashrc, ~/.local, etc.).
# Deleting this repository directory removes everything cleanly.
#
# Usage:
#   ./scripts/setup-sim.sh [--backend analytical|ns3|all] [--jobs N]
#                          [--channel conda-forge|URL] [--env-dir DIR] [--recreate]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

usage() {
  cat <<'EOF'
Usage: scripts/setup-sim.sh [options]

Options:
  --backend analytical|ns3|all   Backends to compile (default: all)
  --jobs N                       Build parallelism (default: 4)
  --channel CHANNEL_OR_URL       Conda channel for toolchain (default: conda-forge)
  --env-dir DIR                  Project-local env path (default: .sim-env)
  --recreate                     Rebuild .sim-env from scratch if it already exists
  -h, --help                     Show this help
EOF
}

backend=all
jobs=4
channel=conda-forge
env_dir="$REPO_ROOT/.sim-env"
recreate=0

while (($#)); do
  case "$1" in
    --backend)
      (($# >= 2)) || { echo '--backend requires a value' >&2; usage >&2; exit 2; }
      backend="$2"
      shift 2
      ;;
    --jobs)
      (($# >= 2)) || { echo '--jobs requires a value' >&2; usage >&2; exit 2; }
      jobs="$2"
      shift 2
      ;;
    --channel)
      (($# >= 2)) || { echo '--channel requires a value' >&2; usage >&2; exit 2; }
      channel="$2"
      shift 2
      ;;
    --env-dir)
      (($# >= 2)) || { echo '--env-dir requires a value' >&2; usage >&2; exit 2; }
      env_dir="$2"
      [[ "$env_dir" == /* ]] || env_dir="$REPO_ROOT/$env_dir"
      shift 2
      ;;
    --recreate)
      recreate=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$backend" in
  analytical|ns3|all) ;;
  *) echo "Invalid backend: $backend (choose analytical, ns3, or all)" >&2; exit 2 ;;
esac
if [[ ! "$jobs" =~ ^[0-9]+$ ]] || ((10#$jobs < 1)); then
  echo "--jobs must be a positive integer: $jobs" >&2
  exit 2
fi

log() {
  echo "[setup-sim] $*"
}

# Verify minimal host prerequisites (no sudo / compilers / Python needed).
for req in git curl tar bzip2; do
  if ! command -v "$req" >/dev/null 2>&1; then
    echo "ERROR: Missing minimal host tool '$req'." >&2
    exit 1
  fi
done

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  mamba_platform="linux-64" ;;
  Linux-aarch64|Linux-arm64) mamba_platform="linux-aarch64" ;;
  *)
    echo "ERROR: Unsupported platform $(uname -s)-$(uname -m) (Linux x86_64/aarch64 supported)." >&2
    exit 1
    ;;
esac

# Keep every cache and tool strictly inside the repository directory.
MAMBA_DIR="$REPO_ROOT/.sim-mamba"
MAMBA_BIN="$MAMBA_DIR/bin/micromamba"
CACHE_DIR="$REPO_ROOT/.sim-cache"
mkdir -p "$MAMBA_DIR/pkgs" "$MAMBA_DIR/home" "$CACHE_DIR/pip" "$CACHE_DIR/xdg"

export MAMBA_ROOT_PREFIX="$MAMBA_DIR"
export CONDA_PKGS_DIRS="$MAMBA_DIR/pkgs"
export MAMBA_NO_BANNER=1
export CONDARC=/dev/null
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export XDG_CACHE_HOME="$CACHE_DIR/xdg"

# 1. Ensure git submodules are populated.
if [[ ! -f "$REPO_ROOT/astra-sim/CMakeLists.txt" ]]; then
  log "Initializing git submodules..."
  git submodule update --init --recursive
fi

# 2. Download project-local static micromamba binary (~10 MB, no $HOME edits).
if [[ ! -x "$MAMBA_BIN" ]]; then
  log "Downloading project-local micromamba ($mamba_platform) into .sim-mamba/..."
  curl -fsSL "https://micro.mamba.pm/api/micromamba/${mamba_platform}/latest" \
    | tar -xj -C "$MAMBA_DIR" bin/micromamba
fi

# 3. Create isolated toolchain + Python 3.10 environment inside .sim-env/.
if ((recreate == 1)) && [[ -d "$env_dir" ]]; then
  log "Removing existing environment at $env_dir (--recreate)..."
  rm -rf "$env_dir"
fi

if [[ ! -x "$env_dir/bin/python" || ! -x "$env_dir/bin/protoc" || ! -x "$env_dir/bin/mpicc" ]]; then
  log "Creating project-local toolchain environment in $env_dir (channel: $channel)..."
  HOME="$MAMBA_DIR/home" "$MAMBA_BIN" create -y -p "$env_dir" -c "$channel" --override-channels \
    python=3.10 \
    pip \
    c-compiler \
    cxx-compiler \
    'cmake>=3.22,<4' \
    ninja \
    make \
    pkg-config \
    libprotobuf \
    openmpi \
    openmpi-mpicc \
    openmpi-mpicxx \
    zlib
  # Clean downloaded package tarballs to save ~1.5 GB inside .sim-mamba/pkgs.
  HOME="$MAMBA_DIR/home" "$MAMBA_BIN" clean -a -y >/dev/null 2>&1 || true
fi

# 4. Write project-local activation helper (.sim-env/activate.sh).
cat > "$env_dir/activate.sh" <<EOF
# Source this file to activate the project-local LLMServingSim environment:
#   source ${env_dir#"$REPO_ROOT/"}/activate.sh
_llmsim_root="$REPO_ROOT"
_llmsim_env="$env_dir"
export MAMBA_ROOT_PREFIX="\$_llmsim_root/.sim-mamba"
export CONDA_PKGS_DIRS="\$_llmsim_root/.sim-mamba/pkgs"
export CONDARC=/dev/null
export PIP_CACHE_DIR="\$_llmsim_root/.sim-cache/pip"
export XDG_CACHE_HOME="\$_llmsim_root/.sim-cache/xdg"
if [ -n "\${ZSH_VERSION:-}" ]; then
  eval "\$("\$_llmsim_root/.sim-mamba/bin/micromamba" shell hook -s zsh)"
else
  eval "\$("\$_llmsim_root/.sim-mamba/bin/micromamba" shell hook -s bash)"
fi
micromamba activate "\$_llmsim_env"
export CMAKE_PREFIX_PATH="\$_llmsim_env\${CMAKE_PREFIX_PATH:+:\$CMAKE_PREFIX_PATH}"
export PKG_CONFIG_PATH="\$_llmsim_env/lib/pkgconfig\${PKG_CONFIG_PATH:+:\$PKG_CONFIG_PATH}"
unset _llmsim_root _llmsim_env
EOF

# Conda activation scripts may reference unset variables; relax nounset during activate.
set +u
# shellcheck disable=SC1091
source "$env_dir/activate.sh"
set -u

log "Active Python:   $(python --version) ($(command -v python))"
log "Active Compiler: $("${CXX:-g++}" --version | head -n 1) ($(command -v "${CXX:-g++}"))"
log "Active CMake:    $(cmake --version | head -n 1)"
log "Active Protoc:   $(protoc --version)"

# 5. Install pinned simulator Python dependencies (matching scripts/docker-sim.sh).
log "Installing pinned Python dependencies into $env_dir..."
pip install --upgrade pip setuptools wheel
pip install pyyaml pyinstrument rich \
  pandas==1.5.3 numpy==1.23.5 scipy==1.10.1 matplotlib==3.5.3 \
  fastapi uvicorn

# 6. Install Chakra and compile ASTRA-Sim backends.
log "Running scripts/compile.sh --backend $backend --jobs $jobs..."
"$SCRIPT_DIR/compile.sh" --backend "$backend" --jobs "$jobs"

# 7. Verify Chakra import and compiled artifacts.
log "Verifying installation..."
python -c 'from chakra.src.converter.llm_converter import LLMConverter; print("Chakra LLMConverter: OK")'

check_bin() {
  local path="$1"
  if [[ ! -x "$path" ]]; then
    echo "ERROR: Expected binary not found or not executable: $path" >&2
    exit 1
  fi
  if ldd "$path" 2>&1 | grep -qE 'not found|version .* not found'; then
    echo "ERROR: Unresolved shared library in $path:" >&2
    ldd "$path" >&2
    exit 1
  fi
  ls -l "$path"
}

if [[ "$backend" == analytical || "$backend" == all ]]; then
  check_bin "$REPO_ROOT/astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
  check_bin "$REPO_ROOT/astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
fi
if [[ "$backend" == ns3 || "$backend" == all ]]; then
  check_bin "$REPO_ROOT/astra-sim/extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-optimized"
fi

log "Setup complete! All files are isolated inside $REPO_ROOT."
echo "Activate the environment in new shells with:"
echo "  source ${env_dir#"$REPO_ROOT/"}/activate.sh"
