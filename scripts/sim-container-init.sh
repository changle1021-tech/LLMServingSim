#!/bin/bash
# Container bootstrap invoked by scripts/docker-sim.sh.
# Ensures Python deps, Chakra, and requested C++ backends are ready before
# handing control to bash (or sleeping in detached mode).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SIM_AUTO_BUILD="${SIM_AUTO_BUILD:-1}"
SIM_BUILD_BACKEND="${SIM_BUILD_BACKEND:-all}"
SIM_BUILD_JOBS="${SIM_BUILD_JOBS:-4}"

case "$SIM_BUILD_BACKEND" in
  analytical|ns3|all) ;;
  *) echo "[docker-sim] Invalid SIM_BUILD_BACKEND: $SIM_BUILD_BACKEND (choose analytical, ns3, or all)" >&2; exit 2 ;;
esac

# 1. Install pinned Python deps if not already baked into the image.
if ! python3 -c 'import yaml, pyinstrument, rich, pandas, numpy, scipy, matplotlib, fastapi, uvicorn' >/dev/null 2>&1; then
  echo "[docker-sim] Installing simulator Python dependencies..."
  pip3 install pyyaml pyinstrument rich \
    pandas==1.5.3 numpy==1.23.5 scipy==1.10.1 matplotlib==3.5.3 \
    fastapi uvicorn
fi

bin_ok() {
  local path="$1"
  [[ -x "$path" ]] && ldd "$path" >/dev/null 2>&1 && ! ldd "$path" 2>&1 | grep -qE 'not found|version .* not found'
}

ANALYTICAL_UNAWARE="$REPO_ROOT/astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"
ANALYTICAL_LINK="$REPO_ROOT/astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
ANALYTICAL_AWARE="$REPO_ROOT/astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
NS3_BIN="$REPO_ROOT/astra-sim/extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-optimized"

if [[ "$SIM_AUTO_BUILD" == 1 ]]; then
  # 2. If running a pre-built image (Dockerfile.sim) with a bind-mounted host repo,
  # restore prebuilt binaries into the mounted tree so no compilation is needed.
  if [[ -d /opt/llmsim-prebuilt ]]; then
    if [[ "$SIM_BUILD_BACKEND" == analytical || "$SIM_BUILD_BACKEND" == all ]]; then
      if ! bin_ok "$ANALYTICAL_LINK" || ! bin_ok "$ANALYTICAL_AWARE"; then
        if [[ -x /opt/llmsim-prebuilt/analytical/AstraSim_Analytical_Congestion_Unaware && \
              -x /opt/llmsim-prebuilt/analytical/AstraSim_Analytical_Congestion_Aware ]]; then
          echo "[docker-sim] Restoring prebuilt analytical binaries from image..."
          mkdir -p "$REPO_ROOT/astra-sim/build/astra_analytical/build/bin" \
                   "$REPO_ROOT/astra-sim/build/astra_analytical/build/AnalyticalAstra/bin"
          cp -a /opt/llmsim-prebuilt/analytical/AstraSim_Analytical_Congestion_Unaware "$ANALYTICAL_UNAWARE"
          cp -a /opt/llmsim-prebuilt/analytical/AstraSim_Analytical_Congestion_Aware "$ANALYTICAL_AWARE"
          ln -sfn "$ANALYTICAL_UNAWARE" "$ANALYTICAL_LINK"
        fi
      fi
    fi
    if [[ "$SIM_BUILD_BACKEND" == ns3 || "$SIM_BUILD_BACKEND" == all ]]; then
      if ! bin_ok "$NS3_BIN"; then
        if [[ -x /opt/llmsim-prebuilt/ns3/scratch/ns3.42-AstraSimNetwork-optimized ]]; then
          echo "[docker-sim] Restoring prebuilt ns-3 binary and shared libraries from image..."
          mkdir -p "$REPO_ROOT/astra-sim/extern/network_backend/ns-3/build/scratch" \
                   "$REPO_ROOT/astra-sim/extern/network_backend/ns-3/build/lib"
          cp -a /opt/llmsim-prebuilt/ns3/scratch/ns3.42-AstraSimNetwork-optimized "$NS3_BIN"
          cp -a /opt/llmsim-prebuilt/ns3/lib/libns3.42-*.so* \
            "$REPO_ROOT/astra-sim/extern/network_backend/ns-3/build/lib/"
        fi
      fi
    fi
  fi

  # 3. Check Chakra and backend binaries; compile only what is missing.
  chakra_ok=0
  if python3 -c 'from chakra.src.converter.llm_converter import LLMConverter' >/dev/null 2>&1; then
    chakra_ok=1
  fi

  need_analytical=0
  need_ns3=0
  if [[ "$SIM_BUILD_BACKEND" == analytical || "$SIM_BUILD_BACKEND" == all ]]; then
    if ! bin_ok "$ANALYTICAL_LINK" || ! bin_ok "$ANALYTICAL_AWARE"; then
      need_analytical=1
    fi
  fi
  if [[ "$SIM_BUILD_BACKEND" == ns3 || "$SIM_BUILD_BACKEND" == all ]]; then
    if ! bin_ok "$NS3_BIN"; then
      need_ns3=1
    fi
  fi

  if ((need_analytical == 1 || need_ns3 == 1)); then
    compile_target=all
    if ((need_analytical == 1 && need_ns3 == 0)); then
      compile_target=analytical
    elif ((need_analytical == 0 && need_ns3 == 1)); then
      compile_target=ns3
    fi
    compile_args=(--backend "$compile_target" --jobs "$SIM_BUILD_JOBS")
    if ((chakra_ok == 1)); then
      compile_args+=(--skip-chakra-install)
    fi
    echo "[docker-sim] Building missing backend(s): ${compile_target} (jobs=${SIM_BUILD_JOBS})..."
    "$REPO_ROOT/scripts/compile.sh" "${compile_args[@]}"
  elif ((chakra_ok == 0)); then
    echo "[docker-sim] Backends already built; installing Chakra..."
    (
      cd "$REPO_ROOT/astra-sim/extern/graph_frontend/chakra"
      pip3 install .
    )
  else
    echo "[docker-sim] Chakra and requested backend(s) (${SIM_BUILD_BACKEND}) are ready."
  fi
fi

touch /tmp/llmsim-sim-ready
echo "[docker-sim] Environment ready."
