# Training RoMA-27B

RoMA post-trains [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) in two stages, keeping the pretrained vision encoder frozen throughout both SFT and RL while updating the vision-language aligner and language backbone.

| Stage | Recipe | Engine | Inputs | Output |
| --- | --- | --- | --- | --- |
| 1. SFT | `run_sft.sh` | `ms-swift` + DeepSpeed ZeRO-3 | Qwen3.8-27B base, JSONL demonstrations | Hugging Face / ms-swift checkpoints |
| 2. GRPO RL | `run_rl.sh` | Patched `veRL v0.8.0` (FSDP2 + vLLM) | SFT checkpoint, Parquet tasks, HTTP simulator URL | FSDP actor checkpoints |

## Stage 1: Supervised Fine-Tuning (SFT)

Each JSONL line contains `messages` and `images`. Place text before ordered `<image>` markers separated by newlines (`<user_text>\n<image>\n<image>`), matching [`examples/data/sft_sample.jsonl`](../../../data/sft_sample.jsonl). Validate before launching:

```bash
python3 scripts/validate_sft_data.py /data/train.jsonl --check-robot-replies
```

Launch SFT (single node or once per node for multi-node training):

```bash
MODEL=/models/Qwen3.8-27B \
  TRAIN_DATA=/data/train.jsonl \
  OUTPUT=/runs/roma-sft \
  NNODES=8 NODE_RANK=0 MASTER_ADDR=<head-ip> MASTER_PORT=29500 NPROC_PER_NODE=8 \
  bash examples/models/qwen3_8_27b_roma/train/run_sft.sh
```

| SFT Setting | Default | Notes |
| --- | --- | --- |
| Global batch size | `64` | `gradient_accumulation_steps` is derived from `NNODES * NPROC_PER_NODE` |
| Learning rate | `1.4e-5` | Cosine decay with `warmup_ratio=0.05` |
| Epochs / max length | `2` / `24576` | `truncation_strategy=delete` |
| Precision / modules | `bfloat16` | `freeze_vit=true`, `freeze_aligner=false`, `deepspeed=zero3`, `flash_attn`, `padding_free`, Liger |

## Stage 2: Closed-Loop GRPO Reinforcement Learning

Ensure the patched veRL v0.8.0 checkout is ready on every node (`bash scripts/install.sh rl`) and convert your JSONL task manifests to Parquet:

```bash
python3 scripts/prepare_rl_data.py /data/rl_train.jsonl /data/rl_train.parquet
python3 scripts/prepare_rl_data.py /data/rl_val.jsonl /data/rl_val.parquet
```

Start your Ray cluster and launch once on the Ray head:

```bash
MODEL=/runs/roma-sft/checkpoint-final \
  TRAIN_DATA=/data/rl_train.parquet \
  VAL_DATA=/data/rl_val.parquet \
  ROMA_SIM_URL=http://<sim-host>:8080 \
  OUTPUT=/runs/roma-grpo \
  NNODES=20 NPROC_PER_NODE=8 \
  bash examples/models/qwen3_8_27b_roma/train/run_rl.sh
```

| RL Setting | Default | Meaning |
| --- | --- | --- |
| `TARGET_GROUPS` + `OVERSAMPLE_GROUPS` | `128` + `48` (`176`) | Groups sampled per wave (`176 × 16 = 2,816` rollouts/step) |
| `FILTER_ZERO_VAR` | `True` | Drop all-0 / all-1 zero-variance groups and keep up to `TARGET_GROUPS` signal groups |
| `ROLLOUT_N` | `16` | Closed-loop rollouts sampled per task group |
| `NUM_MINI_BATCHES` | `1` | Fixed PPO mini-batches per RL update step across all expanded turns |
| `MAX_PROMPT` / `MAX_RESPONSE` | `12288` / `4096` | Per-turn prompt and response token budgets (`MAX_MODEL_LEN=16384`) |
| `LR` / `KL_COEF` | `1e-6` / `0.001` | Actor learning rate and `low_var_kl` coefficient against frozen SFT reference |
| `FREEZE_VISION_TOWER` | `True` | Freezes ViT encoder parameters in FSDP2 while updating aligner + LLM |
| `TP` / `VLLM_MEM` | `2` / `0.6` | Colocated vLLM rollout tensor parallelism and memory fraction |
| `STEPS` / `SAVE_FREQ` / `TEST_FREQ` | `20` / `5` / `5` | Training steps, checkpoint interval, and validation interval |

Extra arguments are forwarded to `verl.trainer.main_ppo` as Hydra overrides.

## Export Checkpoints

After RL finishes, merge an FSDP actor checkpoint to Hugging Face format:

```bash
bash scripts/export_checkpoint.sh /runs/roma-grpo/global_step_20 /models/RoMA-27B
```
