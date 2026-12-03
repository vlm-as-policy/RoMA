#!/usr/bin/env bash
# Serve a RoMA-27B (or compatible Qwen3.8-27B) checkpoint with vLLM's OpenAI-compatible server.
#
# Example:
#   MODEL=h-siyuan/RoMA-27B TP=2 PORT=8000 bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh
set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../qwen3_8_27b.sh
source "$RECIPE_DIR/../qwen3_8_27b.sh"

# ---- user-adjustable ----
MODEL=${MODEL:-$ROMA_MODEL_REPO}
SERVED_MODEL=${SERVED_MODEL:-h-siyuan/RoMA-27B}
TP=${TP:-2}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
# ---- end user-adjustable ----

exec vllm serve "$MODEL" \
  --served-model-name "$SERVED_MODEL" \
  --tensor-parallel-size "$TP" \
  --host "$HOST" \
  --port "$PORT" \
  "${MODEL_SERVER_ARGS[@]}" \
  "$@"
