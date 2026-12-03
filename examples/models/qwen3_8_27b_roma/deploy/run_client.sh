#!/usr/bin/env bash
# Run closed-loop RoMA evaluation episodes against an HTTP simulator and a vLLM server.
#
# Single episode:
#   SIM_URL=http://127.0.0.1:8080 SPEC=place_cube_on_plate SEED=1 \
#     bash examples/models/qwen3_8_27b_roma/deploy/run_client.sh
#
# Task manifest (JSONL):
#   SIM_URL=http://127.0.0.1:8080 TASKS_FILE=examples/data/rl_tasks_sample.jsonl \
#     bash examples/models/qwen3_8_27b_roma/deploy/run_client.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ---- user-adjustable ----
SIM_URL=${SIM_URL:-http://127.0.0.1:8080}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000/v1}
MODEL=${MODEL:-h-siyuan/RoMA-27B}
TEMPERATURE=${TEMPERATURE:-0.3}
TOP_P=${TOP_P:-1.0}
MAX_TOKENS=${MAX_TOKENS:-4096}
MAX_TURNS=${MAX_TURNS:-40}
REASONING_EFFORT=${REASONING_EFFORT:-medium}
SPEC=${SPEC:-}
TASKS_FILE=${TASKS_FILE:-}
SEED=${SEED:-1}
OUTPUT=${OUTPUT:-}
PYTHON=${PYTHON:-python3}
# ---- end user-adjustable ----

ARGS=(
  --sim-url "$SIM_URL"
  --base-url "$BASE_URL"
  --model "$MODEL"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --max-tokens "$MAX_TOKENS"
  --max-turns "$MAX_TURNS"
  --reasoning-effort "$REASONING_EFFORT"
)

if [ -n "$TASKS_FILE" ]; then
  ARGS+=(--tasks-file "$TASKS_FILE")
elif [ -n "$SPEC" ]; then
  ARGS+=(--spec "$SPEC" --seed "$SEED")
else
  ARGS+=(--spec place_cube_on_plate --seed "$SEED")
fi

if [ -n "$OUTPUT" ]; then
  ARGS+=(--output "$OUTPUT")
fi

exec "$PYTHON" -m roma.deploy.runner "${ARGS[@]}" "$@"
