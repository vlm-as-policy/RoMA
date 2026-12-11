# Quick Start

This walkthrough covers:

1. Serving a RoMA checkpoint with vLLM and running a single-turn or closed-loop rollout
2. Validating data and launching Stage 1 supervised fine-tuning (SFT)
3. Launching Stage 2 closed-loop GRPO reinforcement learning (RL)
4. Exporting an FSDP RL checkpoint back to Hugging Face format

## 1. Serve and Run Inference

Start the vLLM OpenAI-compatible server for [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) on 2× H100 (`TP=2`, BF16; a single 80 GB GPU also holds the model with `TP=1`):

```bash
MODEL=h-siyuan/RoMA-27B TP=2 PORT=8000 \
  bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh
```

Send a single calibrated turn with ordered camera views (`front`, then `wrist`):

```bash
roma-infer \
  --base-url http://127.0.0.1:8000/v1 \
  --model h-siyuan/RoMA-27B \
  --system-file examples/data/sample_system.txt \
  --observation @examples/data/sample_observation.txt \
  --image examples/data/front_sample.jpg \
  --image examples/data/wrist_sample.jpg
```

Or run a full closed-loop episode against the built-in CPU reference simulator:

```bash
# Terminal 1: start reference tabletop simulator
python3 examples/simulators/tabletop_sim.py --port 8080

# Terminal 2: run closed-loop evaluation
SIM_URL=http://127.0.0.1:8080 \
  BASE_URL=http://127.0.0.1:8000/v1 \
  MODEL=h-siyuan/RoMA-27B \
  TASKS_FILE=examples/data/rl_tasks_sample.jsonl \
  bash examples/models/qwen3_8_27b_roma/deploy/run_client.sh
```

See [Deploying RoMA-27B](../../examples/models/qwen3_8_27b_roma/deploy/README.md) for server and decoding options (`temperature=0.3`, `top_p=1.0`, `max_tokens=4096`), [SAPIEN Environments (`roma-envs`)](../../examples/envs/sapien/README.md) for the standalone SAPIEN 3.0 simulator and verifiable environment suite, [LIBERO-Pro Evaluation](../../examples/eval/libero_pro/README.md) for the 3,000-episode zero-shot MuJoCo benchmark, and [RoboLab-120 Evaluation](../../examples/eval/robolab/README.md) for the 1,200-episode zero-shot Isaac Sim benchmark.

## 2. Stage 1: Supervised Fine-Tuning (SFT)

Validate your SFT JSONL file first (ensuring text appears before `<image>\n<image>` and every image path is readable):

```bash
python3 scripts/validate_sft_data.py examples/data/sft_sample.jsonl --check-robot-replies
```

Launch SFT from `Qwen3.8-27B` in the `ms-swift` environment:

```bash
MODEL=/models/Qwen3.8-27B \
  TRAIN_DATA=/data/train.jsonl \
  OUTPUT=/runs/roma-sft \
  NPROC_PER_NODE=8 \
  bash examples/models/qwen3_8_27b_roma/train/run_sft.sh
```

## 3. Stage 2: Reinforcement Learning (GRPO)

Prepare Parquet task manifests from your train and validation JSONL files:

```bash
python3 scripts/prepare_rl_data.py /data/rl_train.jsonl /data/rl_train.parquet
python3 scripts/prepare_rl_data.py /data/rl_val.jsonl /data/rl_val.parquet
```

Start a supervised HTTP simulator pool via [`start_sim_pool.sh`](../../examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh) (see [SAPIEN Environments](../../examples/envs/sapien/README.md) or [Training RoMA-27B](../../examples/models/qwen3_8_27b_roma/train/README.md) for `MODE=ray` setup), then launch multi-node GRPO on the Ray head with the `grpo_multinode_27b.env` preset:

```bash
CONFIG_FILE=examples/models/qwen3_8_27b_roma/train/grpo_multinode_27b.env \
  MODEL=/runs/roma-sft/checkpoint-final \
  TRAIN_DATA=/shared/rl_train.parquet \
  VAL_DATA=/shared/rl_val.parquet \
  ROMA_SIM_URLS_FILE=/shared/sim_urls.json \
  OUTPUT=/shared/runs/roma-grpo \
  NNODES=8 NPROC_PER_NODE=8 \
  bash examples/models/qwen3_8_27b_roma/train/run_rl.sh
```

For a single-node 8-GPU wiring check against the reference tabletop simulator (omitting `grpo_multinode_27b.env`; you can use `MODEL=h-siyuan/RoMA-27B` directly without running SFT first), reduce batch and rollout sizes via environment variables:

```bash
python3 scripts/prepare_rl_data.py examples/data/rl_tasks_sample.jsonl /tmp/sample_tasks.parquet

MODEL=h-siyuan/RoMA-27B \
  TRAIN_DATA=/tmp/sample_tasks.parquet \
  VAL_DATA=/tmp/sample_tasks.parquet \
  ROMA_SIM_URL=http://127.0.0.1:8080 \
  OUTPUT=/tmp/roma-grpo-smoke \
  NNODES=1 NPROC_PER_NODE=8 \
  TARGET_GROUPS=2 OVERSAMPLE_GROUPS=0 ROLLOUT_N=4 \
  STEPS=1 SAVE_FREQ=1 TEST_FREQ=-1 \
  bash examples/models/qwen3_8_27b_roma/train/run_rl.sh
```

## 4. Export a Trained Checkpoint

Merge an FSDP actor checkpoint into a standalone Hugging Face directory and serve it:

```bash
bash scripts/export_checkpoint.sh /runs/roma-grpo/global_step_20 /models/RoMA-27B
MODEL=/models/RoMA-27B TP=2 bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh
```

See [Training RoMA-27B](../../examples/models/qwen3_8_27b_roma/train/README.md) for all tunable variables and hyperparameters.
