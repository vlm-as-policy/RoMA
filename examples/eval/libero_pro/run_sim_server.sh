#!/usr/bin/env bash
# Launch the multi-worker LIBERO-Pro HTTP simulator server implementing the RoMA contract.
#
# Example:
#   WORKERS=8 PORT=8080 bash examples/eval/libero_pro/run_sim_server.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ---- user-adjustable ----
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
WORKERS=${WORKERS:-4}
EPISODES_PER_WORKER=${EPISODES_PER_WORKER:-2}
CACHE=${CACHE:-1}
DEFAULT_LIBERO_CONFIG="$ROOT/3rdparty/libero_pro/etc/libero"
if [ -z "${LIBERO_CONFIG_PATH:-}" ] && [ -d "$DEFAULT_LIBERO_CONFIG" ]; then
  export LIBERO_CONFIG_PATH="$DEFAULT_LIBERO_CONFIG"
fi

DEFAULT_BDDL_ROOT="$ROOT/3rdparty/libero_pro/src/libero/libero/bddl_files"
BDDL_ROOT=${BDDL_ROOT:-${LIBERO_PRO_BDDL_ROOT:-}}
if [ -z "$BDDL_ROOT" ] && [ -d "$DEFAULT_BDDL_ROOT" ]; then
  BDDL_ROOT="$DEFAULT_BDDL_ROOT"
fi
DEFAULT_PROMPT=${DEFAULT_PROMPT:-c1_nodone_think}
MAX_RSS_GB=${MAX_RSS_GB:-8}
MUJOCO_GL=${MUJOCO_GL:-osmesa}
LOG_DIR=${LOG_DIR:-}
PYTHON=${PYTHON:-python3}
# ---- end user-adjustable ----

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export MUJOCO_GL
if [ "$MUJOCO_GL" = "osmesa" ]; then
  export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}
fi

ARGS=(
  --host "$HOST"
  --port "$PORT"
  --workers "$WORKERS"
  --episodes-per-worker "$EPISODES_PER_WORKER"
  --cache "$CACHE"
  --default-prompt "$DEFAULT_PROMPT"
  --max-rss-gb "$MAX_RSS_GB"
  --mujoco-gl "$MUJOCO_GL"
)

if [ -n "$BDDL_ROOT" ]; then
  ARGS+=(--bddl-root "$BDDL_ROOT")
fi
if [ -n "$LOG_DIR" ]; then
  ARGS+=(--log-dir "$LOG_DIR")
fi

exec "$PYTHON" -m roma.sim.libero_pro.server "${ARGS[@]}" "$@"
