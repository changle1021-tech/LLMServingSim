#!/bin/bash

# Launch the simulator Docker container (ASTRA-Sim + sim Python deps).
#
# Mounts the repo root regardless of where this script is invoked from.
# By default (SIM_AUTO_BUILD=1), ensures Python deps, Chakra, and C++ backends
# are ready on startup (restoring prebuilt binaries automatically when using an
# image built from Dockerfile.sim, or compiling missing ones otherwise).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../scripts
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"                    # .../LLMServingSim

usage() {
  cat <<'EOF'
Usage: scripts/docker-sim.sh [--help]

Environment:
  SIM_CONTAINER_NAME  Docker container name (default: servingsim_docker)
  SIM_DETACHED        0 for interactive mode (default), 1 for detached mode
  SIM_MEMORY          Optional Docker memory limit, also used as memory-swap
  SIM_CPUS            Optional Docker CPU limit
  SIM_WEBUI_PORT      Optional host loopback port forwarded to container WebUI (e.g. 8765)
  SIM_IMAGE           Docker image (default: astrasim/tutorial-micro2024;
                      set to an image built from Dockerfile.sim for zero-compile startup)
  SIM_AUTO_BUILD      1 to auto-prepare Chakra and backends on start (default: 1), 0 to skip
  SIM_BUILD_BACKEND   Backends to prepare when SIM_AUTO_BUILD=1: analytical|ns3|all (default: all)
  SIM_BUILD_JOBS      Build parallelism when compiling (default: 4)
EOF
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  usage
  exit 0
fi
if [[ $# -ne 0 ]]; then
  usage >&2
  exit 2
fi

SIM_CONTAINER_NAME="${SIM_CONTAINER_NAME:-servingsim_docker}"
SIM_DETACHED="${SIM_DETACHED:-0}"
SIM_IMAGE="${SIM_IMAGE:-astrasim/tutorial-micro2024}"
SIM_AUTO_BUILD="${SIM_AUTO_BUILD:-1}"
SIM_BUILD_BACKEND="${SIM_BUILD_BACKEND:-all}"
SIM_BUILD_JOBS="${SIM_BUILD_JOBS:-4}"

if [[ "$SIM_DETACHED" != 0 && "$SIM_DETACHED" != 1 ]]; then
  echo 'SIM_DETACHED must be 0 or 1' >&2
  exit 2
fi
if [[ "$SIM_AUTO_BUILD" != 0 && "$SIM_AUTO_BUILD" != 1 ]]; then
  echo 'SIM_AUTO_BUILD must be 0 or 1' >&2
  exit 2
fi
case "$SIM_BUILD_BACKEND" in
  analytical|ns3|all) ;;
  *) echo 'SIM_BUILD_BACKEND must be analytical, ns3, or all' >&2; exit 2 ;;
esac
if [[ ! "$SIM_BUILD_JOBS" =~ ^[0-9]+$ ]] || ((10#$SIM_BUILD_JOBS < 1)); then
  echo "SIM_BUILD_JOBS must be a positive integer: $SIM_BUILD_JOBS" >&2
  exit 2
fi
if [[ -z "$SIM_CONTAINER_NAME" || -z "$SIM_IMAGE" ]]; then
  echo 'SIM_CONTAINER_NAME and SIM_IMAGE must be non-empty' >&2
  exit 2
fi

docker_args=(run --name "$SIM_CONTAINER_NAME")
if [[ "$SIM_DETACHED" == 1 ]]; then
  docker_args+=(-d)
else
  docker_args+=(-it)
fi
if [[ -n "${SIM_MEMORY:-}" ]]; then
  docker_args+=(--memory "$SIM_MEMORY" --memory-swap "$SIM_MEMORY")
fi
if [[ -n "${SIM_CPUS:-}" ]]; then
  docker_args+=(--cpus "$SIM_CPUS")
fi
if [[ -n "${SIM_WEBUI_PORT:-}" ]]; then
  docker_args+=(-p "127.0.0.1:${SIM_WEBUI_PORT}:${SIM_WEBUI_PORT}")
fi
docker_args+=(
  -e "SIM_AUTO_BUILD=${SIM_AUTO_BUILD}"
  -e "SIM_BUILD_BACKEND=${SIM_BUILD_BACKEND}"
  -e "SIM_BUILD_JOBS=${SIM_BUILD_JOBS}"
  -v "$REPO_ROOT:/app/LLMServingSim"
  -w /app/LLMServingSim
  "$SIM_IMAGE" bash -c
)
if [[ "$SIM_DETACHED" == 1 ]]; then
  docker_args+=('./scripts/sim-container-init.sh && exec sleep infinity')
else
  docker_args+=('./scripts/sim-container-init.sh && exec bash')
fi
exec docker "${docker_args[@]}"
