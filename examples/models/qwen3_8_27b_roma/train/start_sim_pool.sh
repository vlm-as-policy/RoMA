#!/usr/bin/env bash
# Launch and supervise a CPU-isolated pool of RoMA HTTP simulator servers for RL.
#
# Supports two modes:
#   MODE=local  Launch NUM_SERVERS CPU-isolated HTTP replicas on the current host
#               (with optional Linux taskset core pinning via CPU_CORES=0-95).
#   MODE=ray    Schedule CPU-isolated HTTP simulator server actors across a Ray
#               cluster (auto-sized from RESOURCE=sim_cpu or CPUS_PER_SERVER),
#               automatically restarting crashed servers and refreshing URLS_FILE.
#
# Examples:
#   # 1) Local 4-server CPU pool using the built-in reference tabletop simulator:
#   MODE=local NUM_SERVERS=4 URLS_FILE=/tmp/sim_urls.json \
#     bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh
#
#   # 2) Multi-node Ray CPU pool (each node started with `--resources='{"sim_cpu": 1}'`):
#   MODE=ray RESOURCE=sim_cpu CPUS_PER_SERVER=16 CPU_RENDER=1 \
#     SIM_CMD="roma-libero-pro-server --host {host} --port {port} --workers 16 --episodes-per-worker 3" \
#     URLS_FILE=/shared/sim_urls.json \
#     bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh
set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$RECIPE_DIR/../../../.." && pwd -P)

# ---- user-adjustable ----
MODE=${MODE:-local}
PYTHON=${PYTHON:-python3}
SIM_CMD=${SIM_CMD:-"$PYTHON $ROOT/examples/simulators/tabletop_sim.py --host {host} --port {port} --max-episodes 64"}
URLS_FILE=${URLS_FILE:?Set URLS_FILE to the shared JSON path written with live simulator URLs}
LOG_DIR=${LOG_DIR:-}
NUM_SERVERS=${NUM_SERVERS:-0}
BIND_HOST=${BIND_HOST:-127.0.0.1}
ADVERTISE_HOST=${ADVERTISE_HOST:-}
BASE_PORT=${BASE_PORT:-0}
CPU_CORES=${CPU_CORES:-}
CPU_RENDER=${CPU_RENDER:-0}
THREADS_PER_WORKER=${THREADS_PER_WORKER:-1}
CPUS_PER_SERVER=${CPUS_PER_SERVER:-1}
GPUS_PER_SERVER=${GPUS_PER_SERVER:-0}
RESOURCE=${RESOURCE:-}
RESOURCE_QTY=${RESOURCE_QTY:-1}
RAY_ADDRESS=${RAY_ADDRESS:-auto}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-120}
HEALTH_INTERVAL=${HEALTH_INTERVAL:-10}
# ---- end user-adjustable ----

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

ARGS=(
  --mode "$MODE"
  --cmd "$SIM_CMD"
  --urls-file "$URLS_FILE"
  --num-servers "$NUM_SERVERS"
  --bind-host "$BIND_HOST"
  --base-port "$BASE_PORT"
  --threads-per-worker "$THREADS_PER_WORKER"
  --cpus-per-server "$CPUS_PER_SERVER"
  --gpus-per-server "$GPUS_PER_SERVER"
  --resource-qty "$RESOURCE_QTY"
  --ray-address "$RAY_ADDRESS"
  --startup-timeout "$STARTUP_TIMEOUT"
  --health-interval "$HEALTH_INTERVAL"
)

if [ -n "$ADVERTISE_HOST" ]; then
  ARGS+=(--advertise-host "$ADVERTISE_HOST")
fi
if [ -n "$CPU_CORES" ]; then
  ARGS+=(--cpu-cores "$CPU_CORES")
fi
if [ "$CPU_RENDER" = "1" ] || [ "$CPU_RENDER" = "true" ]; then
  ARGS+=(--cpu-render)
fi
if [ -n "$RESOURCE" ]; then
  ARGS+=(--resource "$RESOURCE")
fi
if [ -n "$LOG_DIR" ]; then
  ARGS+=(--log-dir "$LOG_DIR")
fi

exec "$PYTHON" -m roma.sim.pool "${ARGS[@]}" "$@"
