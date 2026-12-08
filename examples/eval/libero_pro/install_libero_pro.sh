#!/usr/bin/env bash
# Install the dedicated LIBERO-Pro MuJoCo simulator environment for RoMA evaluation.
#
# Clones upstream Zxy-MLlab/LIBERO-PRO at its pinned commit, downloads the perturbed
# 6-cell BDDL + .pruned_init task files from Hugging Face (zhouxueyang/LIBERO-Pro),
# installs robosuite 1.4.1 / MuJoCo / CPU PyTorch, writes a clean LIBERO config, and
# installs RoMA editable into the active Python environment.
#
# Example:
#   LIBERO_PRO_DIR=./3rdparty/libero_pro bash examples/eval/libero_pro/install_libero_pro.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
PYTHON=${PYTHON:-python3}

# ---- user-adjustable ----
LIBERO_PRO_DIR=${LIBERO_PRO_DIR:-$ROOT/3rdparty/libero_pro}
LIBERO_PRO_URL=${LIBERO_PRO_URL:-https://github.com/Zxy-MLlab/LIBERO-PRO.git}
LIBERO_PRO_COMMIT=${LIBERO_PRO_COMMIT:-eafdb809426b13153aa1e4c42d6601844217dfec}
LIBERO_PRO_TASKS_REPO=${LIBERO_PRO_TASKS_REPO:-zhouxueyang/LIBERO-Pro}
LIBERO_PRO_TASKS_REVISION=${LIBERO_PRO_TASKS_REVISION:-c86fc3b8293185a6f373677018ff3e37f8391602}
TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}
# ---- end user-adjustable ----

CHECKOUT="$LIBERO_PRO_DIR/src"
LIBERO_PKG="$CHECKOUT/libero/libero"
CONFIG_DIR="$LIBERO_PRO_DIR/etc/libero"
TASKS_CACHE="$LIBERO_PRO_DIR/tasks_download"

mkdir -p "$LIBERO_PRO_DIR" "$CONFIG_DIR"

echo "== 1. Cloning LIBERO-PRO at $LIBERO_PRO_COMMIT =="
if [ ! -d "$CHECKOUT/.git" ]; then
  git clone "$LIBERO_PRO_URL" "$CHECKOUT"
fi
git -C "$CHECKOUT" fetch origin "$LIBERO_PRO_COMMIT"
git -C "$CHECKOUT" checkout "$LIBERO_PRO_COMMIT"

echo "== 2. Installing simulator Python dependencies =="
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install --index-url "$TORCH_INDEX_URL" torch
"$PYTHON" -m pip install \
  "numpy>=1.26,<2" \
  "scipy>=1.11" \
  "Pillow>=10.0" \
  "robosuite==1.4.1" \
  "mujoco>=3.1" \
  "bddl>=3.5" \
  "easydict" \
  "h5py" \
  "imageio" \
  "matplotlib" \
  "gym>=0.26,<0.27" \
  "huggingface_hub>=0.24" \
  "pyyaml"
"$PYTHON" -m pip install --no-deps -e "$CHECKOUT"
"$PYTHON" -m pip install --no-deps -e "$ROOT"

echo "== 3. Downloading perturbed LIBERO-Pro 6-cell BDDL and init files =="
"$PYTHON" - "$LIBERO_PRO_TASKS_REPO" "$LIBERO_PRO_TASKS_REVISION" "$TASKS_CACHE" "$LIBERO_PKG" << 'PY'
import shutil
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id, revision, cache_dir, pkg_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
cells = [
    "libero_spatial_swap",
    "libero_spatial_task",
    "libero_object_swap",
    "libero_object_task",
    "libero_goal_swap",
    "libero_goal_task",
]
patterns = [f"{kind}/{cell}/*" for kind in ("bddl_files", "init_files") for cell in cells]
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    revision=revision,
    local_dir=str(cache_dir),
    allow_patterns=patterns,
)
for kind in ("bddl_files", "init_files"):
    for cell in cells:
        src = cache_dir / kind / cell
        if not src.is_dir():
            raise SystemExit(f"Expected directory missing from download: {src}")
        dst = pkg_dir / kind / cell
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
print(f"Installed 6 LIBERO-Pro cells into {pkg_dir}")
PY

echo "== 4. Writing LIBERO config to $CONFIG_DIR/config.yaml =="
cat > "$CONFIG_DIR/config.yaml" << YAML
benchmark_root: $LIBERO_PKG
bddl_files: $LIBERO_PKG/bddl_files
init_states: $LIBERO_PKG/init_files
datasets: $LIBERO_PRO_DIR/datasets
assets: $LIBERO_PKG/assets
YAML

echo ""
echo "LIBERO-Pro installation complete."
echo "Export before starting the simulator server:"
echo "  export LIBERO_CONFIG_PATH=$CONFIG_DIR"
echo "  export LIBERO_PRO_BDDL_ROOT=$LIBERO_PKG/bddl_files"
