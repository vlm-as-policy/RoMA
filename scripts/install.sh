#!/usr/bin/env bash
# Install RoMA components into the active Python environment.
#
# Targets:
#   client   Install the RoMA Python package + simulator/data extras (CPU-only)
#   sft      Install ms-swift (pinned commit) + DeepSpeed + RoMA for SFT
#   rl       Checkout and patch veRL v0.8.0 under 3rdparty/verl/src and install editable
#   check    Run the CPU test suite and verify shell syntax
#
# Example:
#   bash scripts/install.sh client
#   bash scripts/install.sh rl
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
MS_SWIFT_COMMIT=${MS_SWIFT_COMMIT:-e7119a6b954115eadeb0a975d745395aa912097c}
TARGET=${1:-}

usage() {
  echo "Usage: $0 <client | sft | rl | check>" >&2
  exit 2
}

[ -n "$TARGET" ] || usage

case "$TARGET" in
  client)
    "$PYTHON" -m pip install -e "$ROOT[sim,data]"
    ;;
  sft)
    "$PYTHON" -m pip install \
      "ms-swift @ git+https://github.com/modelscope/ms-swift.git@${MS_SWIFT_COMMIT}" \
      deepspeed
    "$PYTHON" -m pip install --no-deps -e "$ROOT"
    ;;
  rl)
    bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh"
    PIP_EDITABLE_FLAGS=()
    if "$PYTHON" -c "import setuptools, wheel" >/dev/null 2>&1; then
      PIP_EDITABLE_FLAGS+=(--no-build-isolation)
    fi
    if [ "${VERL_INSTALL_DEPS:-0}" = "1" ]; then
      "$PYTHON" -m pip install ${PIP_EDITABLE_FLAGS[@]+"${PIP_EDITABLE_FLAGS[@]}"} -e "$ROOT/3rdparty/verl/src"
    else
      "$PYTHON" -m pip install --no-deps ${PIP_EDITABLE_FLAGS[@]+"${PIP_EDITABLE_FLAGS[@]}"} -e "$ROOT/3rdparty/verl/src"
    fi
    "$PYTHON" -m pip install --no-deps ${PIP_EDITABLE_FLAGS[@]+"${PIP_EDITABLE_FLAGS[@]}"} -e "$ROOT"
    ;;
  check)
    PYTHONPATH="$ROOT" "$PYTHON" -m unittest discover -s "$ROOT/tests" -v
    ;;
  *)
    usage
    ;;
esac
