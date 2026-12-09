#!/usr/bin/env bash
# Stage 2 (RL): Closed-loop GRPO post-training on veRL v0.8.0 (patched via 3rdparty/verl).
#
# Each episode rolls out up to max_turns independent single-turn observations against
# an HTTP simulator (ROMA_SIM_URL), receives a binary terminal 0/1 check() reward,
# computes episode-level GRPO advantages, and updates the policy in fixed mini-batches
# with the vision encoder frozen.
#
# Example (single node or Ray head):
#   MODEL=/models/roma-sft TRAIN_DATA=/data/train.parquet VAL_DATA=/data/val.parquet \
#     ROMA_SIM_URLS_FILE=/shared/sim_urls.json OUTPUT=/runs/roma-grpo \
#     bash examples/models/qwen3_8_27b_roma/train/run_rl.sh
#   (or set ROMA_SIM_URL=http://sim1:8080,http://sim2:8080 for one or more static endpoints)
set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$RECIPE_DIR/../../../.." && pwd -P)
VERL_SRC=${VERL_CHECKOUT_DIR:-$ROOT/3rdparty/verl/src}

# ---- user-adjustable ----
MODEL=${MODEL:?Set MODEL to the SFT checkpoint directory}
TRAIN_DATA=${TRAIN_DATA:?Set TRAIN_DATA to the training Parquet path}
VAL_DATA=${VAL_DATA:?Set VAL_DATA to the validation Parquet path}
ROMA_SIM_URL=${ROMA_SIM_URL:-}
ROMA_SIM_URLS_FILE=${ROMA_SIM_URLS_FILE:-}
ROMA_SIM_TIMEOUT=${ROMA_SIM_TIMEOUT:-300}
ROMA_SIM_CAPACITY_WAIT=${ROMA_SIM_CAPACITY_WAIT:-600}
ROMA_SIM_KEEPALIVE=${ROMA_SIM_KEEPALIVE:-60}
ROMA_SIM_AFFINITY=${ROMA_SIM_AFFINITY:-spec}
OUTPUT=${OUTPUT:?Set OUTPUT to the run/checkpoint directory}

if [ -z "$ROMA_SIM_URL" ] && [ -z "$ROMA_SIM_URLS_FILE" ]; then
  echo "Set ROMA_SIM_URL (single or comma-separated URLs) or ROMA_SIM_URLS_FILE (JSON/text URL list)" >&2
  exit 2
fi

NNODES=${NNODES:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
TP=${TP:-2}
RAY_ADDRESS=${RAY_ADDRESS:-}
AGENT_WORKERS=${AGENT_WORKERS:-$((NNODES > 1 ? NNODES * 2 : 8))}

# Group batching: sample TARGET_GROUPS + OVERSAMPLE_GROUPS per wave, keep up to
# TARGET_GROUPS signal-bearing (non-zero-variance) groups when FILTER_ZERO_VAR=True.
TARGET_GROUPS=${TARGET_GROUPS:-128}
OVERSAMPLE_GROUPS=${OVERSAMPLE_GROUPS:-48}
FILTER_ZERO_VAR=${FILTER_ZERO_VAR:-True}
ROLLOUT_N=${ROLLOUT_N:-16}
NUM_MINI_BATCHES=${NUM_MINI_BATCHES:-1}

# Sequence & vLLM budgets
MAX_PROMPT=${MAX_PROMPT:-12288}
MAX_RESPONSE=${MAX_RESPONSE:-4096}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-16384}
LIMIT_IMAGES=${LIMIT_IMAGES:-4}
VLLM_MEM=${VLLM_MEM:-0.6}
ENFORCE_EAGER=${ENFORCE_EAGER:-True}
GDN_PREFILL_BACKEND=${GDN_PREFILL_BACKEND:-triton}
DISABLE_CUSTOM_ALL_REDUCE=${DISABLE_CUSTOM_ALL_REDUCE:-True}
TEMPERATURE=${TEMPERATURE:-1.0}
REASONING_EFFORT=${REASONING_EFFORT:-}

# Optimization & KL regularization
LR=${LR:-1e-6}
KL_COEF=${KL_COEF:-0.001}

# FSDP / memory settings for 27B models
FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
FSDP_SIZE=${FSDP_SIZE:--1}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-True}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-True}
FREEZE_VISION_TOWER=${FREEZE_VISION_TOWER:-True}
USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-True}
PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-16384}
LOGP_MAX_TOKEN_LEN=${LOGP_MAX_TOKEN_LEN:-16384}

# Schedule & logging
STEPS=${STEPS:-20}
SAVE_FREQ=${SAVE_FREQ:-5}
TEST_FREQ=${TEST_FREQ:-5}
VAL_N=${VAL_N:-1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-False}
PROJECT_NAME=${PROJECT_NAME:-roma}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-roma_27b_grpo}
LOGGER=${LOGGER:-'["console","tensorboard"]'}
PYTHON=${PYTHON:-python3}
# ---- end user-adjustable ----

TRAIN_BATCH_SIZE=$((TARGET_GROUPS + OVERSAMPLE_GROUPS))
MIN_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
if ((MAX_MODEL_LEN < MIN_MODEL_LEN)); then
  echo "MAX_MODEL_LEN ($MAX_MODEL_LEN) must be >= MAX_PROMPT + MAX_RESPONSE ($MIN_MODEL_LEN)" >&2
  exit 2
fi
if ((MAX_NUM_BATCHED_TOKENS < MAX_PROMPT)); then
  echo "MAX_NUM_BATCHED_TOKENS ($MAX_NUM_BATCHED_TOKENS) must be >= MAX_PROMPT ($MAX_PROMPT)" >&2
  exit 2
fi

if [ "${SKIP_VERL_CHECK:-0}" != "1" ]; then
  VERL_CHECKOUT_DIR="$VERL_SRC" bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check
fi

if PYTHON_BIN=$(command -v "$PYTHON" 2>/dev/null); then
  export PATH="$(dirname "$PYTHON_BIN"):$PATH"
fi

export PYTHONPATH="$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT"

if [ -z "$RAY_ADDRESS" ] && ((NNODES > 1)); then
  RAY_ADDRESS=auto
fi

RAY_INIT_ARGS=()
if [ -n "$RAY_ADDRESS" ]; then
  RAY_INIT_ARGS+=("+ray_kwargs.ray_init.address=\"$RAY_ADDRESS\"")
fi

EXTRA_TEMPLATE_ARGS=()
if [ -n "$REASONING_EFFORT" ]; then
  EXTRA_TEMPLATE_ARGS+=("+data.apply_chat_template_kwargs.reasoning_effort=$REASONING_EFFORT")
fi

VLLM_ENGINE_ARGS=()
if [ -n "$GDN_PREFILL_BACKEND" ]; then
  VLLM_ENGINE_ARGS+=("+actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend=$GDN_PREFILL_BACKEND")
fi
if [ "$DISABLE_CUSTOM_ALL_REDUCE" = "True" ] || [ "$DISABLE_CUSTOM_ALL_REDUCE" = "true" ]; then
  VLLM_ENGINE_ARGS+=("+actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True")
fi

SIM_ENV_ARGS=(
  "+ray_kwargs.ray_init.runtime_env.env_vars.ROMA_SIM_TIMEOUT=\"$ROMA_SIM_TIMEOUT\""
  "+ray_kwargs.ray_init.runtime_env.env_vars.ROMA_SIM_CAPACITY_WAIT=\"$ROMA_SIM_CAPACITY_WAIT\""
  "+ray_kwargs.ray_init.runtime_env.env_vars.ROMA_SIM_KEEPALIVE=\"$ROMA_SIM_KEEPALIVE\""
  "+ray_kwargs.ray_init.runtime_env.env_vars.ROMA_SIM_AFFINITY=\"$ROMA_SIM_AFFINITY\""
)
if [ -n "$ROMA_SIM_URL" ]; then
  SIM_ENV_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.ROMA_SIM_URL=\"$ROMA_SIM_URL\"")
fi
if [ -n "$ROMA_SIM_URLS_FILE" ]; then
  SIM_ENV_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.ROMA_SIM_URLS_FILE=\"$ROMA_SIM_URLS_FILE\"")
fi

exec "$PYTHON" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  "+algorithm.roma_num_mini_batches=$NUM_MINI_BATCHES" \
  "+algorithm.roma_filter_zero_var_groups=$FILTER_ZERO_VAR" \
  "+algorithm.roma_target_groups=$TARGET_GROUPS" \
  "actor_rollout_ref.model.path=$MODEL" \
  actor_rollout_ref.model.trust_remote_code=True \
  "data.train_files=$TRAIN_DATA" \
  "data.val_files=$VAL_DATA" \
  "data.train_batch_size=$TRAIN_BATCH_SIZE" \
  data.shuffle=True \
  "data.max_prompt_length=$MAX_PROMPT" \
  "data.max_response_length=$MAX_RESPONSE" \
  +data.apply_chat_template_kwargs.enable_thinking=True \
  ${EXTRA_TEMPLATE_ARGS[@]+"${EXTRA_TEMPLATE_ARGS[@]}"} \
  "actor_rollout_ref.actor.strategy=$FSDP_STRATEGY" \
  "actor_rollout_ref.ref.strategy=$FSDP_STRATEGY" \
  "actor_rollout_ref.actor.freeze_vision_tower=$FREEZE_VISION_TOWER" \
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=$FSDP_SIZE" \
  "actor_rollout_ref.ref.fsdp_config.fsdp_size=$FSDP_SIZE" \
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OPTIMIZER_OFFLOAD" \
  "actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD" \
  "actor_rollout_ref.ref.fsdp_config.param_offload=$REF_PARAM_OFFLOAD" \
  "actor_rollout_ref.actor.optim.lr=$LR" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  "actor_rollout_ref.actor.kl_loss_coef=$KL_COEF" \
  "actor_rollout_ref.actor.ppo_mini_batch_size=$TARGET_GROUPS" \
  "actor_rollout_ref.actor.use_dynamic_bsz=$USE_DYNAMIC_BSZ" \
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$USE_DYNAMIC_BSZ" \
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$USE_DYNAMIC_BSZ" \
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN" \
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$LOGP_MAX_TOKEN_LEN" \
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$LOGP_MAX_TOKEN_LEN" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name=vllm \
  "actor_rollout_ref.rollout.n=$ROLLOUT_N" \
  "actor_rollout_ref.rollout.tensor_model_parallel_size=$TP" \
  "actor_rollout_ref.rollout.gpu_memory_utilization=$VLLM_MEM" \
  "actor_rollout_ref.rollout.enforce_eager=$ENFORCE_EAGER" \
  ${VLLM_ENGINE_ARGS[@]+"${VLLM_ENGINE_ARGS[@]}"} \
  "actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN" \
  "actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS" \
  "+actor_rollout_ref.rollout.limit_images=$LIMIT_IMAGES" \
  "actor_rollout_ref.rollout.temperature=$TEMPERATURE" \
  "actor_rollout_ref.rollout.val_kwargs.n=$VAL_N" \
  actor_rollout_ref.rollout.agent.default_agent_loop=roma_simulator \
  "actor_rollout_ref.rollout.agent.num_workers=$AGENT_WORKERS" \
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=$RECIPE_DIR/agent_loop.yaml" \
  ${RAY_INIT_ARGS[@]+"${RAY_INIT_ARGS[@]}"} \
  "${SIM_ENV_ARGS[@]}" \
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$ROOT:$VERL_SRC" \
  "trainer.nnodes=$NNODES" \
  "trainer.n_gpus_per_node=$NPROC_PER_NODE" \
  "trainer.project_name=$PROJECT_NAME" \
  "trainer.experiment_name=$EXPERIMENT_NAME" \
  "trainer.total_training_steps=$STEPS" \
  "trainer.save_freq=$SAVE_FREQ" \
  "trainer.test_freq=$TEST_FREQ" \
  "trainer.val_before_train=$VAL_BEFORE_TRAIN" \
  "trainer.logger=$LOGGER" \
  "trainer.default_local_dir=$OUTPUT" \
  "$@"
