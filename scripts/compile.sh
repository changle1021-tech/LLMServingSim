#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/compile.sh [--backend analytical|ns3|all] [--jobs N] [--skip-chakra-install]

Options:
  --backend  Backend to compile (default: analytical)
  --jobs     Positive build parallelism, exported as ASTRA_BUILD_JOBS (default: 4)
  --skip-chakra-install  Use an already installed converter (for unprivileged builds)
  -h, --help Show this help
EOF
}

backend=analytical
jobs=4
skip_chakra=0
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
    --skip-chakra-install)
      skip_chakra=1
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

# Check required host build tools before starting a long build.
missing_tools=()
for tool in cmake protoc; do
  command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
done
cxx_cmd="${CXX:-g++}"
cxx_bin="${cxx_cmd%% *}"
command -v "$cxx_bin" >/dev/null 2>&1 || missing_tools+=("$cxx_bin (build-essential)")
if [[ "$backend" == ns3 || "$backend" == all ]]; then
  command -v mpicc >/dev/null 2>&1 || missing_tools+=("mpicc (openmpi-bin / libopenmpi-dev)")
fi
if ((${#missing_tools[@]} > 0)); then
  echo "ERROR: Missing required build tool(s): ${missing_tools[*]}" >&2
  echo "Run ./scripts/setup-sim.sh or install the system dependencies listed in README.md." >&2
  exit 1
fi

# Keep the host's native g++ so libstdc++ matches system libprotobuf.so ABI
# (downgrading GCC below the host compiler breaks linking against GCC 14/15
# system libraries with missing GLIBCXX_3.4.32 / CXXABI_1.3.15 symbols).
# On GCC 13+, force-include <cstdint> for legacy headers (e.g. cxxopts.hpp);
# on GCC 15+, keep C code on gnu17 instead of the new C23 default.
need_cstdint=0
if "$cxx_bin" --version 2>/dev/null | grep -qiE 'g\+\+|gcc|free software foundation'; then
  gxx_major="$("$cxx_bin" -dumpversion | cut -d. -f1)"
  if [[ "$gxx_major" =~ ^[0-9]+$ ]] && ((gxx_major >= 13)); then
    need_cstdint=1
    if [[ " ${CXXFLAGS:-} " != *" -include cstdint "* ]]; then
      export CXXFLAGS="${CXXFLAGS:+${CXXFLAGS} }-include cstdint"
      echo "[compile.sh] GCC ${gxx_major} detected; adding '-include cstdint' for GCC 13+ compatibility."
    fi
  fi
  if [[ "$gxx_major" =~ ^[0-9]+$ ]] && ((gxx_major >= 15)); then
    if [[ " ${CFLAGS:-} " != *" -std="* ]]; then
      export CFLAGS="${CFLAGS:+${CFLAGS} }-std=gnu17"
      echo "[compile.sh] GCC ${gxx_major} detected; adding '-std=gnu17' to CFLAGS."
    fi
  fi
fi

# When building inside a project-local conda/micromamba environment, prioritize
# its prefix for CMake and pkg-config so host system libraries are not mixed in.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  case ":${CMAKE_PREFIX_PATH:-}:" in
    *":${CONDA_PREFIX}:"*) ;;
    *) export CMAKE_PREFIX_PATH="${CONDA_PREFIX}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}" ;;
  esac
  if [[ -d "${CONDA_PREFIX}/lib/pkgconfig" ]]; then
    case ":${PKG_CONFIG_PATH:-}:" in
      *":${CONDA_PREFIX}/lib/pkgconfig:"*) ;;
      *) export PKG_CONFIG_PATH="${CONDA_PREFIX}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}" ;;
    esac
  fi
fi

# Protobuf 25+ (Ubuntu 24.04+ and conda-forge) links against Abseil; CMake's
# legacy FindProtobuf module misses absl targets unless CONFIG mode
# (PROTOBUF_FROM_SOURCE=True) is used.
if [[ -z "${PROTOBUF_FROM_SOURCE:-}" ]] && command -v pkg-config >/dev/null 2>&1; then
  pb_libs="$(pkg-config --libs protobuf 2>/dev/null || true)"
  if [[ "$pb_libs" == *absl* ]]; then
    pb_cfg=""
    for pb_dir in "${CONDA_PREFIX:+$CONDA_PREFIX/lib}" /usr/lib /usr/local/lib; do
      [[ -n "$pb_dir" && -d "$pb_dir" ]] || continue
      pb_cfg="$(find "$pb_dir" -maxdepth 4 \( -name 'protobuf-config.cmake' -o -name 'ProtobufConfig.cmake' \) -print -quit 2>/dev/null || true)"
      [[ -n "$pb_cfg" ]] && break
    done
    if [[ -n "$pb_cfg" ]]; then
      export PROTOBUF_FROM_SOURCE=True
      echo "[compile.sh] Detected Abseil-linked libprotobuf (${pb_cfg}); enabling PROTOBUF_FROM_SOURCE=True."
    fi
  fi
fi

# Clean stale CMake caches if the active C++ compiler or compatibility flags
# changed since the last configure.
active_cxx="$(readlink -f "$(command -v "$cxx_bin")" 2>/dev/null || command -v "$cxx_bin")"
clean_stale_cache() {
  local cache_file="$1"
  local clean_dir="$2"
  local flag_mode="$3"   # arg1 (analytical) or cxxflags (ns3)
  [[ -f "$cache_file" ]] || return 0

  local reason=""
  local cached_cxx
  cached_cxx="$(grep -m1 '^CMAKE_CXX_COMPILER:FILEPATH=' "$cache_file" | cut -d= -f2- || true)"
  if [[ -n "$cached_cxx" ]]; then
    local resolved_cached
    resolved_cached="$(readlink -f "$cached_cxx" 2>/dev/null || echo "$cached_cxx")"
    if [[ "$resolved_cached" != "$active_cxx" ]]; then
      reason="compiler changed (${cached_cxx} -> ${active_cxx})"
    fi
  fi

  if [[ -z "$reason" ]] && ((need_cstdint == 1)); then
    if [[ "$flag_mode" == arg1 ]]; then
      local cached_arg1
      cached_arg1="$(grep -m1 '^CMAKE_CXX_COMPILER_ARG1:STRING=' "$cache_file" | cut -d= -f2- || true)"
      if [[ " ${cached_arg1} " != *" -include cstdint "* ]]; then
        reason="CMAKE_CXX_COMPILER_ARG1 missing '-include cstdint'"
      fi
    else
      local cached_flags
      cached_flags="$(grep -m1 '^CMAKE_CXX_FLAGS:STRING=' "$cache_file" | cut -d= -f2- || true)"
      if [[ " ${cached_flags} " != *" -include cstdint "* ]]; then
        reason="CMAKE_CXX_FLAGS missing '-include cstdint'"
      fi
    fi
  fi

  if [[ -z "$reason" && "${PROTOBUF_FROM_SOURCE:-}" == "True" ]]; then
    if ! grep -q '^protobuf_DIR:' "$cache_file"; then
      reason="PROTOBUF_FROM_SOURCE=True enabled (switching CMake to protobuf CONFIG mode)"
    fi
  fi

  if [[ -n "$reason" ]]; then
    echo "[compile.sh] ${reason}; cleaning ${clean_dir}"
    rm -rf "$clean_dir"
    # Also remove host-generated C++ protobuf files so protoc regenerates them
    # for the active libprotobuf version.
    rm -f "$REPO_ROOT/astra-sim/extern/graph_frontend/chakra/schema/protobuf/et_def.pb.cc" \
          "$REPO_ROOT/astra-sim/extern/graph_frontend/chakra/schema/protobuf/et_def.pb.h"
  fi
}

if [[ "$backend" == analytical || "$backend" == all ]]; then
  clean_stale_cache \
    "$REPO_ROOT/astra-sim/build/astra_analytical/build/CMakeCache.txt" \
    "$REPO_ROOT/astra-sim/build/astra_analytical/build" \
    arg1
fi
if [[ "$backend" == ns3 || "$backend" == all ]]; then
  clean_stale_cache \
    "$REPO_ROOT/astra-sim/extern/network_backend/ns-3/cmake-cache/CMakeCache.txt" \
    "$REPO_ROOT/astra-sim/extern/network_backend/ns-3/cmake-cache" \
    cxxflags
fi

# On a fresh configure (no CMakeCache.txt), clear C++ protobuf outputs so protoc
# regenerates them to match the active libprotobuf headers.
if [[ ( "$backend" == analytical || "$backend" == all ) && ! -f "$REPO_ROOT/astra-sim/build/astra_analytical/build/CMakeCache.txt" ]] || \
   [[ ( "$backend" == ns3 || "$backend" == all ) && ! -f "$REPO_ROOT/astra-sim/extern/network_backend/ns-3/cmake-cache/CMakeCache.txt" ]]; then
  rm -f "$REPO_ROOT/astra-sim/extern/graph_frontend/chakra/schema/protobuf/et_def.pb.cc" \
        "$REPO_ROOT/astra-sim/extern/graph_frontend/chakra/schema/protobuf/et_def.pb.h"
fi

# A container can install Python packages as root, then compile as its owner.
if [[ "$skip_chakra" == 1 ]]; then
  python3 -c 'from chakra.src.converter.llm_converter import LLMConverter'
else
  # Fail early with a clear message on PEP 668 externally-managed system Python.
  if python3 -c 'import os, sys, sysconfig; stdlib = sysconfig.get_path("stdlib") or ""; sys.exit(0 if (sys.prefix == sys.base_prefix and os.path.exists(os.path.join(stdlib, "EXTERNALLY-MANAGED"))) else 1)'; then
    echo "ERROR: Active python3 is a PEP 668 externally-managed system Python." >&2
    echo "Activate your project-local environment (e.g. 'source .sim-env/activate.sh')" >&2
    echo "or run ./scripts/setup-sim.sh for one-step bare-metal setup." >&2
    exit 1
  fi
  (
    cd "$REPO_ROOT/astra-sim/extern/graph_frontend/chakra"
    pip3 install .
  )
fi

if [[ "$backend" == analytical || "$backend" == all ]]; then
  (
    cd "$REPO_ROOT/astra-sim"
    # astra_analytical/CMakeLists.txt sets CMAKE_CXX_FLAGS before project(), which
    # shadows ENV{CXXFLAGS}. Passing -include cstdint via CXX puts it into
    # CMAKE_CXX_COMPILER_ARG1 so every translation unit (e.g. cxxopts.hpp) sees it.
    if ((need_cstdint == 1)) && [[ " $cxx_cmd " != *" -include cstdint "* ]]; then
      CXX="${cxx_cmd} -include cstdint" ASTRA_BUILD_JOBS="$jobs" bash ./build/astra_analytical/build.sh
    else
      ASTRA_BUILD_JOBS="$jobs" bash ./build/astra_analytical/build.sh
    fi
  )
fi

if [[ "$backend" == ns3 || "$backend" == all ]]; then
  (
    cd "$REPO_ROOT/astra-sim"
    ASTRA_BUILD_JOBS="$jobs" bash ./build/astra_ns3/build.sh --compile
  )
fi
