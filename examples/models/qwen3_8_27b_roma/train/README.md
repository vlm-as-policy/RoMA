# Training RoMA-27B

RoMA post-trains [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) in two stages, keeping the pretrained vision encoder frozen throughout both SFT and RL while updating the vision-language aligner and language backbone.

| Stage | Recipe | Engine | Inputs | Output |
| --- | --- | --- | --- | --- |
| 1. SFT | `run_sft.sh` | `ms-swift` + DeepSpeed ZeRO-3 | Qwen3.8-27B base, JSONL demonstrations | Hugging Face / ms-swift checkpoints |
| 2. GRPO RL | `run_rl.sh` | Patched `veRL v0.8.0` (FSDP2 + vLLM) | SFT checkpoint, Parquet tasks, HTTP simulator URL | FSDP actor checkpoints |

> **What is released vs. user-supplied**: This release includes the post-trained [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) weights, the [`h-siyuan/roma-envs`](https://huggingface.co/datasets/h-siyuan/roma-envs) SAPIEN environment suite (initial release: 100 environments) + standalone simulator (`roma-sapien-server`), and the full SFT/RL training code. The 6,835 SFT demonstration trajectories and the full 5,000-environment training pool are not bundled; supply your own JSONL/Parquet corpora for full-scale training, or set `MODEL=h-siyuan/RoMA-27B` against `roma-envs` to smoke-test closed-loop GRPO end-to-end.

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

Ensure the patched veRL v0.8.0 checkout is ready on every node (`bash scripts/install.sh rl`) and download the SAPIEN environments first if using `roma-envs` ([`examples/envs/sapien/README.md`](../../../envs/sapien/README.md), `bash examples/envs/sapien/download_envs.sh ./data/roma-envs`). For custom JSONL task manifests, convert them to Parquet (`roma-envs` already includes `manifests/rl_tasks.parquet`):

```bash
python3 scripts/prepare_rl_data.py /data/rl_train.jsonl /data/rl_train.parquet
python3 scripts/prepare_rl_data.py /data/rl_val.jsonl /data/rl_val.parquet
```

Start a CPU-isolated SAPIEN simulator pool that atomically maintains `sim_urls.json` (use Option A only for single-node `NNODES=1`; use Option B with a shared-filesystem `URLS_FILE` for multi-node `NNODES>=2`). Always point `SIM_CMD` to the `roma-sapien-server` (or `python -m roma.sim.sapien.server`) inside your dedicated **SAPIEN CPU environment** rather than the GPU RL environment:

```bash
# Option A: Single-node colocated CPU pool (NNODES=1; optionally pass CPU_CORES=0-<N-1> matching your host)
MODE=local NUM_SERVERS=4 URLS_FILE=./runs/sim_urls.json \
  SIM_CMD="/path/to/sapien-env/bin/roma-sapien-server --repo-dir ./data/roma-envs --assets-dir ./data/roma-envs/assets_unpacked --host {host} --port {port} --workers 8 --episodes-per-worker 2" \
  bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh

# Option B: Multi-node Ray CPU pool (NNODES>=2; join CPU nodes first via `ray start --address=<head-ip>:6379 --resources='{"sim_cpu": 1}'`)
MODE=ray RESOURCE=sim_cpu CPUS_PER_SERVER=16 URLS_FILE=/shared/sim_urls.json \
  SIM_CMD="/path/to/sapien-env/bin/roma-sapien-server --repo-dir /shared/roma-envs --assets-dir /shared/roma-envs/assets_unpacked --host {host} --port {port} --workers 8 --episodes-per-worker 2" \
  bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh
```

Then launch GRPO on the Ray head, pointing to either `ROMA_SIM_URLS_FILE` (hot-reloaded on every `/reset`) or comma-separated `ROMA_SIM_URL`:

```bash
# Single-node safe defaults (FSDP2 offload enabled to fit 1x8 80 GB GPUs)
MODEL=/runs/roma-sft/checkpoint-final \
  TRAIN_DATA=/data/rl_train.parquet \
  VAL_DATA=/data/rl_val.parquet \
  ROMA_SIM_URLS_FILE=./runs/sim_urls.json \
  OUTPUT=/runs/roma-grpo \
  bash examples/models/qwen3_8_27b_roma/train/run_rl.sh

# Multi-node production preset (>=2 nodes / >=16x 80 GB GPUs via CONFIG_FILE=grpo_multinode_27b.env)
CONFIG_FILE=examples/models/qwen3_8_27b_roma/train/grpo_multinode_27b.env \
  MODEL=/runs/roma-sft/checkpoint-final \
  TRAIN_DATA=/shared/rl_train.parquet \
  VAL_DATA=/shared/rl_val.parquet \
  ROMA_SIM_URLS_FILE=/shared/sim_urls.json \
  OUTPUT=/shared/runs/roma-grpo \
  NNODES=8 \
  bash examples/models/qwen3_8_27b_roma/train/run_rl.sh
```

> **Smoke-testing on small datasets (e.g. the initial 100-task release of `roma-envs`)**: Both `run_rl.sh` and `grpo_multinode_27b.env` default to `TARGET_GROUPS=128` + `OVERSAMPLE_GROUPS=48` (`176` tasks/step). When training on a dataset with fewer than 176 tasks, override them so their **sum** `TARGET_GROUPS + OVERSAMPLE_GROUPS <= N_tasks` (e.g. `TARGET_GROUPS=16 OVERSAMPLE_GROUPS=8 ROLLOUT_N=8`) so `drop_last=True` does not drop every batch.

### Single-Node Defaults vs. Multi-Node Preset (`grpo_multinode_27b.env`)

| RL Setting | `run_rl.sh` Default (1 node) | `grpo_multinode_27b.env` (>=2 nodes) | Meaning |
| --- | --- | --- | --- |
| `NNODES` / `FSDP_SIZE` | `1` / `-1` | `8` / `16` | Hybrid Sharded Data Parallelism (HSDP): shards 27B weights across 16 GPUs and replicates across `NNODES*8/16` groups (`FSDP_SIZE` must divide `NNODES * NPROC_PER_NODE`) |
| `PARAM_OFFLOAD` / `REF_PARAM_OFFLOAD` | `True` / `True` | `False` / `False` | Keep actor & ref weights on GPU under 16-GPU HSDP (~3.4 GB/GPU/model) to avoid CPU offload thrashing while keeping `OPTIMIZER_OFFLOAD=True` |
| `ENFORCE_EAGER` / `VLLM_MEM` | `True` / `0.6` | `False` / `0.53` | Enables vLLM CUDA graphs for faster multi-turn decode with headroom for un-offloaded FSDP weights |
| `MAX_PROMPT` / `MAX_RESPONSE` | `12288` / `4096` | `10240` / `3072` | Per-turn token budgets (`MAX_MODEL_LEN` defaults to `MAX_PROMPT + MAX_RESPONSE`) |
| `LOGP_MAX_TOKEN_LEN` | `16384` | `24576` | Forward-only `old_log_prob` and ref-policy micro-batch token cap (reduces forward passes by ~33%) |
| `NUM_MINI_BATCHES` | `1` | `2` | Fixed PPO mini-batches per RL update step across all expanded turns |
| `KL_COEF` / `CLIP_RATIO_LOW,HIGH` | `0.001` / unset (`0.2`) | `0.004` / `0.20`, `0.28` | `low_var_kl` penalty against frozen SFT reference and asymmetric DAPO/GRPO clipping |
| `LR_WARMUP_STEPS` / `LR_SCHEDULER_TYPE` | unset | `2` / `constant` (`MIN_LR_RATIO=1.0`) | Short warmup followed by constant `LR=1e-6` |
| `GDN_PREFILL_BACKEND` / `MM_ENCODER_ATTN_BACKEND` / `HEAD_DTYPE` | `triton` / unset / unset | `triton` / `TORCH_SDPA` / `float32` | Qwen3.8-27B vLLM/FSDP numerical alignment: Gated DeltaNet (GDN) Triton prefill, PyTorch SDPA vision attention, and FP32 `lm_head` (pass `VAR=""` to disable any optional flag) |
| `REASONING_EFFORT` | `medium` | `medium` | Chat-template thinking effort passed to `apply_chat_template_kwargs` (set `REASONING_EFFORT=""` to omit) |
| `STEPS` / `SAVE_FREQ` / `TEST_FREQ` / `VAL_N` | `20` / `5` / `5` / `1` | `14` / `2` / `4` / `4` | Training schedule and validation rollouts per task |
| `ROLLOUT_LOG_DIR` / `VAL_LOG_DIR` | unset | `$OUTPUT/{rollout,val}_logs` | Optional directories for per-step rollout and validation JSONL logs |

Additional shared settings in `run_rl.sh`:
- `RAY_ADDRESS`: `auto` when `NNODES>1` (empty for `NNODES=1`); supports IPv6 `[host]:port`.
- `AGENT_WORKERS`: `8` (`NNODES=1`) or `2 * NNODES` (`NNODES>1`) Ray `AgentLoopWorker` actors.
- `ROMA_SIM_URL` / `ROMA_SIM_URLS_FILE`, `ROMA_SIM_AFFINITY=spec`, `ROMA_SIM_KEEPALIVE=60`: consistent-hash simulator routing, 429 backoff/failover, and background TTL heartbeats.
- `TARGET_GROUPS=128`, `OVERSAMPLE_GROUPS=48`, `FILTER_ZERO_VAR=True`, `ROLLOUT_N=16`: group oversampling and zero-variance filtering (`176 x 16 = 2,816` rollouts/step at full scale).
- `FREEZE_VISION_TOWER=True`, `TP=2`, `DISABLE_CUSTOM_ALL_REDUCE=True`: frozen ViT encoder and colocated vLLM tensor-parallel rollout defaults.

Extra arguments are forwarded to `verl.trainer.main_ppo` as Hydra overrides.

## Export Checkpoints

After RL finishes, merge an FSDP actor checkpoint to Hugging Face format:

```bash
bash scripts/export_checkpoint.sh /runs/roma-grpo/global_step_20 /models/RoMA-27B
```
