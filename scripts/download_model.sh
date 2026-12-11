#!/usr/bin/env bash
# Download a Hugging Face checkpoint to a local directory using huggingface_hub.
#
# Examples:
#   DEST=/models/Qwen3.8-27B bash scripts/download_model.sh
#   MODEL_REPO=h-siyuan/RoMA-27B MODEL_REVISION=main DEST=/models/RoMA-27B bash scripts/download_model.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/qwen3_8_27b_roma/qwen3_8_27b.sh}

DEFAULT_REPO=$(sed -n 's/^MODEL_REPO=//p' "$MODEL_FILE" | head -n 1)
DEFAULT_REV=$(sed -n 's/^MODEL_REVISION=//p' "$MODEL_FILE" | head -n 1)

MODEL_REPO=${MODEL_REPO:-$DEFAULT_REPO}
if [ -z "${MODEL_REVISION+x}" ]; then
  if [ "$MODEL_REPO" = "$DEFAULT_REPO" ]; then
    MODEL_REVISION=$DEFAULT_REV
  else
    MODEL_REVISION=main
  fi
fi
DEST=${DEST:?Set DEST to the target local model directory}
PYTHON=${PYTHON:-python3}

if [ -z "$MODEL_REPO" ]; then
  echo "MODEL_REPO is empty" >&2
  exit 1
fi

"$PYTHON" - "$MODEL_REPO" "$MODEL_REVISION" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1:4]
kwargs = {"repo_id": repo_id, "local_dir": local_dir}
if revision:
    kwargs["revision"] = revision
path = snapshot_download(**kwargs)
print(f"Downloaded {repo_id}@{revision or 'default'} -> {path}")
PY
