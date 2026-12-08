#!/usr/bin/env bash
# Run zero-shot RoboLab-120 evaluation across one or more Isaac Sim GPUs.
#
# Defaults match the paper's zero-shot 1,200-episode protocol (120 tasks x 10 episodes):
#   temperature=0.0, max_tokens=16384, reasoning_effort=medium, fast non-descent speed,
#   wide padded 384x384 wrist crop, and pre-close linkage draw-back compensation.
#
# Quick 120-episode run (1 episode per task):
#   GPUS=0,1 EPISODES=1 EPISODES_PER_JOB=1 OUT_DIR=./runs/robolab_120 \
#     bash examples/eval/robolab/run_eval.sh
#
# Full 1,200-episode benchmark on 4 GPUs (2 workers per GPU):
#   GPUS=0,1,2,3 WORKERS_PER_GPU=2 EPISODES=10 EPISODES_PER_JOB=2 OUT_DIR=./runs/robolab_1200 \
#     bash examples/eval/robolab/run_eval.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ---- user-adjustable ----
BASE_URL=${BASE_URL:-http://127.0.0.1:8000/v1}
MODEL=${MODEL:-h-siyuan/RoMA-27B}
GPUS=${GPUS:-0}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-2}
EPISODES=${EPISODES:-10}
START_EPISODE=${START_EPISODE:-0}
EPISODES_PER_JOB=${EPISODES_PER_JOB:-2}
DIFFICULTIES=${DIFFICULTIES:-}
JOBS_FILE=${JOBS_FILE:-}
OUT_DIR=${OUT_DIR:-./runs/robolab_eval}
MAX_JOBS_PER_WORKER=${MAX_JOBS_PER_WORKER:-1}
LAUNCH_STAGGER_S=${LAUNCH_STAGGER_S:-5}
TEMPERATURE=${TEMPERATURE:-0.0}
MAX_TOKENS=${MAX_TOKENS:-16384}
REASONING_EFFORT=${REASONING_EFFORT:-medium}
SPEED=${SPEED:-fast}
export OMNI_KIT_ACCEPT_EULA=${OMNI_KIT_ACCEPT_EULA:-YES}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
DEFAULT_ENV_PY="$ROOT/3rdparty/robolab/env/bin/python"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$DEFAULT_ENV_PY" ]; then
    PYTHON="$DEFAULT_ENV_PY"
  else
    PYTHON=python3
  fi
fi
# ---- end user-adjustable ----

mkdir -p "$OUT_DIR/logs"

if [ -z "$JOBS_FILE" ]; then
  JOBS_FILE="$OUT_DIR/jobs.txt"
  PREP_ARGS=(
    --episodes "$EPISODES"
    --start-episode "$START_EPISODE"
    --episodes-per-job "$EPISODES_PER_JOB"
    --output "$JOBS_FILE"
  )
  if [ -n "$DIFFICULTIES" ]; then
    # shellcheck disable=SC2206
    DIFF_ARR=($DIFFICULTIES)
    PREP_ARGS+=(--difficulties "${DIFF_ARR[@]}")
  fi
  "$PYTHON" "$ROOT/scripts/prepare_robolab_jobs.py" "${PREP_ARGS[@]}"
fi

has_pending_jobs() {
  "$PYTHON" - "$JOBS_FILE" "$OUT_DIR" << 'PY'
import sys
from pathlib import Path
from roma.sim.robolab.protocol import load_robolab_jobs

jobs = load_robolab_jobs(Path(sys.argv[1]))
out_dir = Path(sys.argv[2])
for task, e0, e1 in jobs:
    if (out_dir / "claims" / f"{task}__{e0}-{e1}").exists():
        continue
    if any(
        not (out_dir / "episodes" / task / f"ep{ep:02d}" / "result.json").exists()
        for ep in range(e0, e1 + 1)
    ):
        sys.exit(0)
sys.exit(1)
PY
}

EXTRA_ARGS=("$@")

run_slot() {
  local gpu="$1"
  local slot="$2"
  local wid="g${gpu}_s${slot}"
  local log_file="$OUT_DIR/logs/worker_${wid}.log"
  local worker_cache="$OUT_DIR/cache/${wid}"
  local round=0

  mkdir -p "$worker_cache/kit" "$worker_cache/xdg_cache" "$worker_cache/cuda" "$worker_cache/glcache" "$worker_cache/optix"

  while has_pending_jobs; do
    round=$((round + 1))
    echo "[$wid] starting Isaac Kit process (round $round, GPU $gpu) -> $log_file"
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" \
      XDG_CACHE_HOME="$worker_cache/xdg_cache" \
      CUDA_CACHE_PATH="$worker_cache/cuda" \
      __GL_SHADER_DISK_CACHE_PATH="$worker_cache/glcache" \
      OPTIX_CACHE_PATH="$worker_cache/optix" \
      "$PYTHON" -m roma.sim.robolab.worker \
      --device cuda:0 \
      --active-gpu "$gpu" \
      --kit-cache-dir "$worker_cache/kit" \
      --worker-id "${wid}_r${round}" \
      --jobs "$JOBS_FILE" \
      --out-dir "$OUT_DIR" \
      --base-url "$BASE_URL" \
      --model "$MODEL" \
      --max-jobs "$MAX_JOBS_PER_WORKER" \
      --temperature "$TEMPERATURE" \
      --max-tokens "$MAX_TOKENS" \
      --reasoning-effort "$REASONING_EFFORT" \
      --speed "$SPEED" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} >> "$log_file" 2>&1
    rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
      continue
    elif [ "$rc" -eq 3 ]; then
      echo "[$wid] transient simulator error (exit 3); restarting fresh Kit process in 3s"
      sleep 3
      continue
    else
      echo "[$wid] fatal worker exit code $rc (see $log_file)" >&2
      return "$rc"
    fi
  done
  echo "[$wid] finished"
}

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
PIDS=()
LAUNCHED=0
for gpu in "${GPU_ARR[@]}"; do
  gpu="${gpu// /}"
  [ -z "$gpu" ] && continue
  for slot in $(seq 0 $((WORKERS_PER_GPU - 1))); do
    if [ "$LAUNCHED" -gt 0 ] && [ "$LAUNCH_STAGGER_S" -gt 0 ]; then
      sleep "$LAUNCH_STAGGER_S"
    fi
    run_slot "$gpu" "$slot" &
    PIDS+=("$!")
    LAUNCHED=$((LAUNCHED + 1))
  done
done

FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAILED=1
  fi
done

SUM_ARGS=("$OUT_DIR" --json-out "$OUT_DIR/robolab_report.json")
if [ -z "$DIFFICULTIES" ]; then
  SUM_ARGS+=(--expected-episodes-per-task "$EPISODES")
fi
"$PYTHON" "$ROOT/scripts/summarize_robolab.py" "${SUM_ARGS[@]}"

exit "$FAILED"
