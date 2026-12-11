#!/usr/bin/env bash
# Launch the multi-worker SAPIEN 3.0 HTTP simulator server implementing the RoMA contract.
#
# Example:
#   REPO_DIR=./data/roma-envs ASSETS_DIR=./data/roma-envs/assets_unpacked \
#     WORKERS=8 PORT=18962 bash examples/envs/sapien/run_sim_server.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ---- user-adjustable ----
REPO_DIR=${REPO_DIR:?Set REPO_DIR to the downloaded roma-envs directory}
ASSETS_DIR=${ASSETS_DIR:-$REPO_DIR/assets_unpacked}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-18962}
WORKERS=${WORKERS:-4}
EPISODES_PER_WORKER=${EPISODES_PER_WORKER:-2}
DEFAULT_MAX_TURNS=${DEFAULT_MAX_TURNS:-25}
SS=${SS:-2}
IMAGE_SIZE=${IMAGE_SIZE:-384}
VULKAN_ICD=${VULKAN_ICD:-${VK_ICD_FILENAMES:-}}
LOG_DIR=${LOG_DIR:-}
PYTHON=${PYTHON:-python3}
# ---- end user-adjustable ----

if [ "${ROMA_SAPIEN_ALLOW_GPU:-0}" != "1" ]; then
  export CUDA_VISIBLE_DEVICES=""
  export NVIDIA_VISIBLE_DEVICES=""
fi
export LP_NUM_THREADS=${LP_NUM_THREADS:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

ARGS=(
  --repo-dir "$REPO_DIR"
  --assets-dir "$ASSETS_DIR"
  --host "$HOST"
  --port "$PORT"
  --workers "$WORKERS"
  --episodes-per-worker "$EPISODES_PER_WORKER"
  --default-max-turns "$DEFAULT_MAX_TURNS"
  --ss "$SS"
  --image-size "$IMAGE_SIZE"
)

if [ -n "$VULKAN_ICD" ]; then
  ARGS+=(--vulkan-icd "$VULKAN_ICD")
fi
if [ -n "$LOG_DIR" ]; then
  ARGS+=(--log-dir "$LOG_DIR")
fi

exec "$PYTHON" -m roma.sim.sapien.server "${ARGS[@]}" "$@"
