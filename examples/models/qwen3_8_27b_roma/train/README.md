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

Start a CPU-isolated simulator pool (local colocated CPUs or across your Ray cluster) that atomically maintains `sim_urls.json`:

```bash
# Option A: Local / colocated CPU pool (e.g. pin simulator workers to cores 0-95 with GPUs hidden)
MODE=local NUM_SERVERS=4 CPU_CORES=0-95 URLS_FILE=/shared/sim_urls.json \
  SIM_CMD="roma-libero-pro-server --host {host} --port {port} --workers 12 --episodes-per-worker 3" \
  CPU_RENDER=1 \
  bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh

# Option B: Multi-node Ray CPU pool (start Ray nodes with `--resources='{"sim_cpu": 1}'`)
MODE=ray RESOURCE=sim_cpu CPUS_PER_SERVER=16 CPU_RENDER=1 URLS_FILE=/shared/sim_urls.json \
  SIM_CMD="roma-libero-pro-server --host {host} --port {port} --workers 16 --episodes-per-worker 3" \
  bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh
```

Then launch GRPO on the Ray head, pointing to either `ROMA_SIM_URLS_FILE` (hot-reloaded on every `/reset`) or comma-separated `ROMA_SIM_URL`:

```bash
MODEL=/runs/roma-sft/checkpoint-final \
  TRAIN_DATA=/data/rl_train.parquet \
  VAL_DATA=/data/rl_val.parquet \
  ROMA_SIM_URLS_FILE=/shared/sim_urls.json \
  OUTPUT=/runs/roma-grpo \
  NNODES=20 NPROC_PER_NODE=8 \
  bash examples/models/qwen3_8_27b_roma/train/run_rl.sh
```

| RL Setting | Default | Meaning |
| --- | --- | --- |
| `RAY_ADDRESS` | `auto` (`NNODES>1`) / empty (`NNODES=1`) | Ray cluster address passed to `ray_kwargs.ray_init.address` (auto-connects when `NNODES>1`; supports IPv6 `[host]:port`) |
| `AGENT_WORKERS` | `8` (`NNODES=1`) / `2*NNODES` (`NNODES>1`) | Number of Ray `AgentLoopWorker` actors handling rollout tokenization and image preprocessing |
| `ROMA_SIM_URL` / `ROMA_SIM_URLS_FILE` | — | Single/comma-separated URLs or hot-reloaded JSON/text URL list for consistent-hash affinity routing, 429 backoff, and failover |
| `ROMA_SIM_AFFINITY` / `ROMA_SIM_KEEPALIVE` | `spec` / `60` | Affinity key (`spec`, `spec_seed`, `random`) and background `/keepalive` heartbeat interval (seconds) |
| `TARGET_GROUPS` + `OVERSAMPLE_GROUPS` | `128` + `48` (`176`) | Groups sampled per wave (`176 × 16 = 2,816` rollouts/step) |
| `FILTER_ZERO_VAR` | `True` | Drop all-0 / all-1 zero-variance groups and keep up to `TARGET_GROUPS` signal groups |
| `ROLLOUT_N` | `16` | Closed-loop rollouts sampled per task group |
| `NUM_MINI_BATCHES` | `1` | Fixed PPO mini-batches per RL update step across all expanded turns |
| `MAX_PROMPT` / `MAX_RESPONSE` | `12288` / `4096` | Per-turn prompt and response token budgets (`MAX_MODEL_LEN=16384`) |
| `LR` / `KL_COEF` | `1e-6` / `0.001` | Actor learning rate and `low_var_kl` coefficient against frozen SFT reference |
| `FREEZE_VISION_TOWER` | `True` | Freezes ViT encoder parameters in FSDP2 while updating aligner + LLM |
| `PARAM_OFFLOAD` / `OPTIMIZER_OFFLOAD` | `True` / `True` | Offloads FSDP2 actor parameters and optimizer states to CPU between training and rollout (safe for 1×8 H100; set `PARAM_OFFLOAD=False` on large multi-node runs if desired) |
| `TP` / `VLLM_MEM` / `ENFORCE_EAGER` | `2` / `0.6` / `True` | Colocated vLLM rollout tensor parallelism, memory fraction, and eager mode (`GDN_PREFILL_BACKEND=triton`, `DISABLE_CUSTOM_ALL_REDUCE=True` by default for Qwen3.8-27B on `vllm>=0.27.1`) |
| `STEPS` / `SAVE_FREQ` / `TEST_FREQ` | `20` / `5` / `5` | Training steps, checkpoint interval, and validation interval |

Extra arguments are forwarded to `verl.trainer.main_ppo` as Hydra overrides.

## Export Checkpoints

After RL finishes, merge an FSDP actor checkpoint to Hugging Face format:

```bash
bash scripts/export_checkpoint.sh /runs/roma-grpo/global_step_20 /models/RoMA-27B
```
