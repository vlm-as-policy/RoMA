# shellcheck shell=bash disable=SC2034
# Sourced by Qwen3.8-27B / RoMA-27B deploy and training recipes.

# Base model on Hugging Face Hub (used as the cold-start backbone for SFT).
MODEL_REPO=Qwen/Qwen3.8-27B
MODEL_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0

# Released RoMA-27B checkpoint and collection on Hugging Face Hub.
ROMA_MODEL_REPO=h-siyuan/RoMA-27B
ROMA_MODEL_COLLECTION=https://huggingface.co/collections/h-siyuan/roma

# Standard dual-view image resolution used across RoMA observations.
ROMA_IMAGE_WIDTH=384
ROMA_IMAGE_HEIGHT=384

# Default vLLM serving arguments for RoMA-27B / Qwen3.8-27B (vllm>=0.27.1).
MODEL_SERVER_ARGS=(
  --dtype bfloat16
  --max-model-len "${MAX_MODEL_LEN:-32768}"
  --gpu-memory-utilization "${GPU_MEM:-0.88}"
  --max-num-seqs "${MAX_NUM_SEQS:-64}"
  --limit-mm-per-prompt "{\"image\": ${LIMIT_IMAGES:-6}}"
  --trust-remote-code
)
