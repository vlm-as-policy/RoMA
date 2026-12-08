#!/usr/bin/env bash
# Install the dedicated NVIDIA RoboLab / Isaac Sim evaluation environment for RoMA.
#
# Clones upstream NVlabs/RoboLab at its pinned commit with Git LFS assets, creates a
# Python 3.11 uv environment with the isaac50 extra (Isaac Sim 5.0 + Isaac Lab; set
# ROBOLAB_EXTRA=isaac51 for Isaac Sim 5.1), and installs RoMA editable (--no-deps).
#
# Requires: Linux x86_64 with NVIDIA GPU driver, git, git-lfs, and uv.
#
# Example:
#   ROBOLAB_DIR=./3rdparty/robolab bash examples/eval/robolab/install_robolab.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)

# ---- user-adjustable ----
ROBOLAB_DIR=${ROBOLAB_DIR:-$ROOT/3rdparty/robolab}
ROBOLAB_URL=${ROBOLAB_URL:-https://github.com/NVlabs/RoboLab.git}
ROBOLAB_COMMIT=${ROBOLAB_COMMIT:-ad45d4f974725d020f82c2b0d77d78533aeba2b3}
ROBOLAB_PYTHON_VERSION=${ROBOLAB_PYTHON_VERSION:-3.11}
ROBOLAB_EXTRA=${ROBOLAB_EXTRA:-isaac50}
# ---- end user-adjustable ----

CHECKOUT="$ROBOLAB_DIR/src"
ROBOLAB_ENV="$ROBOLAB_DIR/env"

for tool in git git-lfs uv; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' not found in PATH." >&2
    exit 1
  fi
done

mkdir -p "$ROBOLAB_DIR"

echo "== 1. Cloning NVlabs/RoboLab at $ROBOLAB_COMMIT =="
if [ ! -d "$CHECKOUT/.git" ]; then
  git clone --no-checkout "$ROBOLAB_URL" "$CHECKOUT"
fi
git -C "$CHECKOUT" fetch origin "$ROBOLAB_COMMIT"
git -C "$CHECKOUT" checkout --detach --force "$ROBOLAB_COMMIT"
git -C "$CHECKOUT" lfs install --local >/dev/null
git -C "$CHECKOUT" lfs pull

echo "== 2. Syncing RoboLab + Isaac Sim environment ($ROBOLAB_ENV) =="
(
  cd "$CHECKOUT"
  UV_PROJECT_ENVIRONMENT="$ROBOLAB_ENV" \
    uv sync --extra "$ROBOLAB_EXTRA" --python "$ROBOLAB_PYTHON_VERSION"
)

echo "== 3. Installing RoMA editable into $ROBOLAB_ENV =="
UV_PROJECT_ENVIRONMENT="$ROBOLAB_ENV" \
  uv pip install --python "$ROBOLAB_ENV/bin/python" --no-deps -e "$ROOT"

echo ""
echo "RoboLab installation complete."
echo "Run evaluation with:"
echo "  PYTHON=$ROBOLAB_ENV/bin/python BASE_URL=http://127.0.0.1:8000/v1 \\"
echo "    bash examples/eval/robolab/run_eval.sh"
