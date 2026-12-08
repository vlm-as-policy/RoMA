#!/usr/bin/env bash
# Run zero-shot LIBERO-Pro evaluation against a running LIBERO-Pro HTTP simulator and vLLM server.
#
# Matches the paper evaluation protocol (3,000 rollouts = 6 cells x 10 tasks x 50 official init states):
#   temperature=0.3, top_p=1.0, top_k=-1, max_tokens=4096, max_turns=40, reasoning_effort=medium.
#
# Smoke test (60 tasks, seed 1):
#   SEEDS=1 OUT_DIR=/tmp/roma_libero_pro_60 bash examples/eval/libero_pro/run_eval.sh
#
# Full 3,000-episode benchmark (resumable):
#   SEEDS=1..50 CONCURRENCY=32 OUT_DIR=/tmp/roma_libero_pro_3000 bash examples/eval/libero_pro/run_eval.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ---- user-adjustable ----
SIM_URL=${SIM_URL:-http://127.0.0.1:8080}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000/v1}
MODEL=${MODEL:-h-siyuan/RoMA-27B}
DEFAULT_BDDL_ROOT="$ROOT/3rdparty/libero_pro/src/libero/libero/bddl_files"
BDDL_ROOT=${BDDL_ROOT:-${LIBERO_PRO_BDDL_ROOT:-}}
if [ -z "$BDDL_ROOT" ] && [ -d "$DEFAULT_BDDL_ROOT" ]; then
  BDDL_ROOT="$DEFAULT_BDDL_ROOT"
fi
SEEDS=${SEEDS:-1..50}
TASKS_FILE=${TASKS_FILE:-}
OUT_DIR=${OUT_DIR:-./runs/libero_pro_eval}
CONCURRENCY=${CONCURRENCY:-8}
TEMPERATURE=${TEMPERATURE:-0.3}
TOP_P=${TOP_P:-1.0}
TOP_K=${TOP_K:--1}
MAX_TOKENS=${MAX_TOKENS:-4096}
MAX_TURNS=${MAX_TURNS:-40}
REASONING_EFFORT=${REASONING_EFFORT:-medium}
PROMPT_VARIANT=${PROMPT_VARIANT:-c1_nodone_think}
PYTHON=${PYTHON:-python3}
# ---- end user-adjustable ----

mkdir -p "$OUT_DIR"

if [ -z "$TASKS_FILE" ]; then
  TASKS_FILE="$OUT_DIR/tasks.jsonl"
  PREP_ARGS=(--seeds "$SEEDS" --max-turns "$MAX_TURNS" --output "$TASKS_FILE")
  if [ -n "$BDDL_ROOT" ]; then
    PREP_ARGS+=(--bddl-root "$BDDL_ROOT")
  fi
  "$PYTHON" "$ROOT/scripts/prepare_libero_pro_tasks.py" "${PREP_ARGS[@]}"
fi

EPISODES_OUT="$OUT_DIR/episodes.jsonl"
SUMMARY_OUT="$OUT_DIR/summary.json"

"$PYTHON" -m roma.deploy.runner \
  --sim-url "$SIM_URL" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --tasks-file "$TASKS_FILE" \
  --temperature "$TEMPERATURE" \
  --top-p "$TOP_P" \
  --top-k "$TOP_K" \
  --max-tokens "$MAX_TOKENS" \
  --max-turns "$MAX_TURNS" \
  --reasoning-effort "$REASONING_EFFORT" \
  --prompt-variant "$PROMPT_VARIANT" \
  --concurrency "$CONCURRENCY" \
  --resume \
  --output "$EPISODES_OUT" \
  --summary-out "$SUMMARY_OUT" \
  "$@"

"$PYTHON" "$ROOT/scripts/summarize_libero_pro.py" \
  "$EPISODES_OUT" \
  --tasks-file "$TASKS_FILE" \
  --json-out "$OUT_DIR/libero_pro_report.json"
