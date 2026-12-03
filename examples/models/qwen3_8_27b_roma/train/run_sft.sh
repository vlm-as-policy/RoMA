#!/usr/bin/env bash
# Stage 1 (SFT): Supervised fine-tuning of Qwen3.8-27B with ms-swift and DeepSpeed ZeRO-3.
# Vision encoder is frozen while the vision-language aligner and language backbone are updated.
#
# Single-node example (8 GPUs):
#   MODEL=/models/Qwen3.8-27B TRAIN_DATA=/data/train.jsonl OUTPUT=/runs/roma-sft \
#     bash examples/models/qwen3_8_27b_roma/train/run_sft.sh
#
# Multi-node example (run once per node with matching MASTER_ADDR/MASTER_PORT):
#   NNODES=8 NODE_RANK=0 MASTER_ADDR=<head-ip> MASTER_PORT=29500 \
#     MODEL=/models/Qwen3.8-27B TRAIN_DATA=/data/train.jsonl OUTPUT=/runs/roma-sft \
#     bash examples/models/qwen3_8_27b_roma/train/run_sft.sh
set -euo pipefail

# ---- user-adjustable ----
MODEL=${MODEL:?Set MODEL to the base Qwen3.8-27B checkpoint}
TRAIN_DATA=${TRAIN_DATA:?Set TRAIN_DATA to one or more SFT JSONL paths (space-separated)}
OUTPUT=${OUTPUT:?Set OUTPUT to the checkpoint output directory}

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

GLOBAL_BATCH=${GLOBAL_BATCH:-64}
EPOCHS=${EPOCHS:-2}
LR=${LR:-1.4e-5}
MAX_LENGTH=${MAX_LENGTH:-24576}
WARMUP_RATIO=${WARMUP_RATIO:-0.05}
DEEPSPEED=${DEEPSPEED:-zero3}
ATTN_IMPL=${ATTN_IMPL:-flash_attn}
PADDING_FREE=${PADDING_FREE:-true}
USE_LIGER=${USE_LIGER:-true}
SPLIT_RATIO=${SPLIT_RATIO:-0}
SEED=${SEED:-42}
REPORT_TO=${REPORT_TO:-tensorboard}
# ---- end user-adjustable ----

WORLD=$((NNODES * NPROC_PER_NODE))
if ((WORLD < 1 || GLOBAL_BATCH < WORLD || GLOBAL_BATCH % WORLD != 0)); then
  echo "GLOBAL_BATCH ($GLOBAL_BATCH) must be a positive multiple of total GPUs ($WORLD)" >&2
  exit 2
fi
GA=$((GLOBAL_BATCH / WORLD))

export NNODES NODE_RANK NPROC_PER_NODE MASTER_ADDR MASTER_PORT
if [ -n "${ROOT_IMAGE_DIR:-}" ]; then
  export ROOT_IMAGE_DIR
fi

# Split TRAIN_DATA on whitespace so multiple JSONL files can be passed cleanly.
read -r -a DATASET_FILES <<< "$TRAIN_DATA"

exec swift sft \
  --model "$MODEL" \
  --model_type qwen3_5 \
  --template qwen3_8 \
  --dataset "${DATASET_FILES[@]}" \
  --split_dataset_ratio "$SPLIT_RATIO" \
  --output_dir "$OUTPUT" \
  --enable_thinking true \
  --loss_scale default \
  --tuner_type full \
  --torch_dtype bfloat16 \
  --freeze_vit true \
  --freeze_aligner false \
  --learning_rate "$LR" \
  --lr_scheduler_type cosine \
  --warmup_ratio "$WARMUP_RATIO" \
  --num_train_epochs "$EPOCHS" \
  --max_length "$MAX_LENGTH" \
  --truncation_strategy delete \
  --attn_impl "$ATTN_IMPL" \
  --padding_free "$PADDING_FREE" \
  --use_liger_kernel "$USE_LIGER" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps "$GA" \
  --gradient_checkpointing true \
  --deepspeed "$DEEPSPEED" \
  --save_only_model true \
  --seed "$SEED" \
  --data_seed "$SEED" \
  --report_to "$REPORT_TO" \
  "$@"
