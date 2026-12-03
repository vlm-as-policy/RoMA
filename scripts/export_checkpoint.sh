#!/usr/bin/env bash
# Export a veRL FSDP actor checkpoint to a standalone Hugging Face model directory.
#
# Example:
#   bash scripts/export_checkpoint.sh /runs/roma-grpo/global_step_20 /models/RoMA-27B
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CHECKPOINT=${1:?Usage: $0 <run_dir>/global_step_<step> <target_model_dir>}
TARGET_DIR=${2:?Usage: $0 <run_dir>/global_step_<step> <target_model_dir>}
PYTHON=${PYTHON:-python3}
VERL_SRC=${VERL_CHECKOUT_DIR:-$ROOT/3rdparty/verl/src}

ACTOR_DIR="$CHECKPOINT/actor"
if [ ! -d "$ACTOR_DIR" ]; then
  if [ -d "$CHECKPOINT" ] && [ "$(basename "$CHECKPOINT")" = "actor" ]; then
    ACTOR_DIR="$CHECKPOINT"
  else
    echo "Expected an actor checkpoint directory at $ACTOR_DIR" >&2
    exit 1
  fi
fi

export PYTHONPATH="$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -m verl.model_merger merge \
  --backend fsdp \
  --trust-remote-code \
  --local_dir "$ACTOR_DIR" \
  --target_dir "$TARGET_DIR"
