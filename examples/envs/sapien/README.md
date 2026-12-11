# RoMA SAPIEN Environments (`roma-envs`)

This recipe runs the standalone **SAPIEN 3.0 + `mplib` 0.2.1** HTTP simulator (`roma-sapien-server`) over the [`h-siyuan/roma-envs`](https://huggingface.co/datasets/h-siyuan/roma-envs) verifiable environment suite (initial release: **100** curated environments — **50 Franka** + **50 PiPER + Pika**, **50 articulated fixture** tasks + **50 rigid tabletop/multi-object** tasks; designed to expand in future updates), implementing the standard [RoMA HTTP Simulator Contract](../../../docs/simulator.md) for both closed-loop evaluation and GRPO reinforcement learning.

## 1. Environment Requirements

Create a dedicated **Linux x86_64** Python 3.10–3.12 CPU environment for SAPIEN simulation (kept separate from the vLLM GPU environment; no GPU is required):

```bash
pip install "sapien==3.0.0b1" "mplib==0.2.1" "numpy>=1.26,<2" scipy Pillow huggingface_hub
pip install -e .
```

Headless CPU rendering uses Mesa's `lavapipe` software Vulkan driver (`lvp_icd.x86_64.json`):

```bash
# Debian / Ubuntu
sudo apt-get update && sudo apt-get install -y mesa-vulkan-drivers

# Or Conda (if you do not have root access)
conda install -c conda-forge mesalib
```

`roma.sim.sapien` automatically discovers standard system and active-interpreter/conda `lvp_icd.x86_64.json` paths and masks GPUs (`CUDA_VISIBLE_DEVICES=""`). If your system installs Mesa in a custom prefix, pass `VK_ICD_FILENAMES=/path/to/lvp_icd.x86_64.json`, `VULKAN_ICD=/path/to/lvp_icd.x86_64.json`, or `--vulkan-icd`.

## 2. Download `roma-envs` & Unpack Assets Once

```bash
bash examples/envs/sapien/download_envs.sh \
  ./data/roma-envs \
  ./data/roma-envs/assets_unpacked
```

Each environment directory `envs/<embodiment>/<env_id>/` contains:
- `task.py`: executable environment program (`INSTRUCTIONS`, `build()`, `goal()`, `counterexamples()`, `check()`).
- `episode_meta.json`: calibrated camera geometry, lighting/texture IDs, start state, and physics replay parameters (`dt=0.004s`, PD gains `[1000, 200]`, `384x384`, `ss=2` — rendered at `768x768` and downsampled 2x for anti-aliasing).

## 3. Audit Environments & Verify Live HTTP Contract

```bash
roma-sapien-verify \
  --repo-dir ./data/roma-envs \
  --assets-dir ./data/roma-envs/assets_unpacked \
  --out-dir ./runs/roma_envs_verify
```

(Equivalently: `python3 -m roma.sim.sapien.verify ...`.) This runs two checks and exits non-zero if any environment fails:
1. **Static dataset audit (all environments)**: verifies visual/collision meshes, articulated fixture URDFs, PBR textures, robot URDF/SRDF files, and `task.py` syntax across every environment in the downloaded dataset.
2. **Live SAPIEN + HTTP acceptance (2 representative tasks)**: boots one Franka drawer task and one PiPER + Pika task in SAPIEN 3.0 to confirm `check() == False` at reset, `goal() -> check() == True`, `384x384` `front` + `wrist` JPEGs, and the full HTTP flow (`/health`, `/reset`, `/keepalive`, `/step` with `SKIPPED` propagation on command failure, and idempotent `/close`).

## 4. Launch the Multi-Worker SAPIEN HTTP Server

Start a single multi-worker server (recommended for evaluation and single-node testing):

```bash
REPO_DIR=./data/roma-envs \
  ASSETS_DIR=./data/roma-envs/assets_unpacked \
  WORKERS=8 EPISODES_PER_WORKER=2 PORT=18962 \
  LOG_DIR=./runs/sapien_episode_logs \
  bash examples/envs/sapien/run_sim_server.sh
```

Optional server features:
- `--log-dir <dir>` (or `LOG_DIR`): writes per-episode JSONL interaction traces (`<dir>/<episode_id>.jsonl`, recording `/reset`, every `/step` reply/feedback/reward/outcome/latency, and `/close`).
- `--max-rss-gb <gb>` (default `8.0`) & `--rpc-timeout <sec>` (default `240.0`): recycle idle workers above the RSS ceiling and automatically recover hung workers.

For GRPO RL, launch a supervised simulator pool in a separate terminal/`tmux` with [`start_sim_pool.sh`](../../models/qwen3_8_27b_roma/train/start_sim_pool.sh). `roma-sapien-server` configures Mesa `lavapipe` CPU Vulkan automatically (`CPU_RENDER=0` is fine; `CPU_RENDER=1` is for OSMesa/MuJoCo). Always point `SIM_CMD` to the Python / `roma-sapien-server` binary inside your **SAPIEN CPU environment** (for `MODE=ray`, install `ray` in the controller/CPU node environment and join CPU nodes to the Ray cluster with `ray start --address=<head>:6379 --resources='{"sim_cpu": 1}'`):

```bash
# Option A: Single-node local pool (run from SAPIEN CPU env; use only with NNODES=1)
MODE=local NUM_SERVERS=4 URLS_FILE=./runs/sim_urls.json \
  SIM_CMD="/path/to/sapien-env/bin/python -m roma.sim.sapien.server --repo-dir ./data/roma-envs --assets-dir ./data/roma-envs/assets_unpacked --host {host} --port {port} --workers 8 --episodes-per-worker 2" \
  bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh

# Option B: Multi-node Ray pool (REQUIRED for NNODES>=2; run on a Ray node with `ray` installed and put URLS_FILE on shared storage)
# On each CPU simulator node first: ray start --address=<head-ip>:6379 --resources='{"sim_cpu": 1}'
MODE=ray RESOURCE=sim_cpu CPUS_PER_SERVER=16 URLS_FILE=/shared/sim_urls.json \
  SIM_CMD="/path/to/sapien-env/bin/python -m roma.sim.sapien.server --repo-dir /shared/roma-envs --assets-dir /shared/roma-envs/assets_unpacked --host {host} --port {port} --workers 8 --episodes-per-worker 2" \
  bash examples/models/qwen3_8_27b_roma/train/start_sim_pool.sh
```

## 5. Run Closed-Loop Evaluation or GRPO RL

- **Evaluation**: first serve [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) with vLLM ([`deploy/README.md`](../../models/qwen3_8_27b_roma/deploy/README.md)), then run `roma-eval` against the SAPIEN server:
  ```bash
  # Terminal 1 (GPU env): serve RoMA-27B on port 8000
  MODEL=h-siyuan/RoMA-27B TP=2 PORT=8000 \
    bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh

  # Terminal 2: run closed-loop evaluation over the downloaded SAPIEN environments
  mkdir -p ./runs/roma_envs_eval
  roma-eval \
    --sim-url http://127.0.0.1:18962 \
    --base-url http://127.0.0.1:8000/v1 \
    --model h-siyuan/RoMA-27B \
    --top-k -1 \
    --tasks-file ./data/roma-envs/manifests/rl_tasks.jsonl \
    --concurrency 8 \
    --output ./runs/roma_envs_eval/trajectories.jsonl \
    --summary-out ./runs/roma_envs_eval/summary.json
  ```

- **Closed-loop GRPO RL** using [`run_rl.sh`](../../models/qwen3_8_27b_roma/train/run_rl.sh). Keep the combined wave size `TARGET_GROUPS + OVERSAMPLE_GROUPS <= N_tasks` (e.g. `<= 100` on the initial 100-environment release of `roma-envs`; you can pass `MODEL=h-siyuan/RoMA-27B` for an end-to-end RL smoke test):
  ```bash
  # Single-node (NNODES=1, 8x 80 GB GPUs; omit grpo_multinode_27b.env so FSDP2 offload fits 8 GPUs)
  MODEL=h-siyuan/RoMA-27B \
    TRAIN_DATA=./data/roma-envs/manifests/rl_tasks.parquet \
    VAL_DATA=./data/roma-envs/manifests/rl_tasks.parquet \
    ROMA_SIM_URLS_FILE=./runs/sim_urls.json \
    OUTPUT=./runs/roma_envs_grpo_1node \
    NNODES=1 TARGET_GROUPS=16 OVERSAMPLE_GROUPS=8 ROLLOUT_N=8 \
    bash examples/models/qwen3_8_27b_roma/train/run_rl.sh

  # Multi-node (NNODES>=2 / >=16x 80 GB GPUs; uses grpo_multinode_27b.env + shared-FS Option B pool)
  CONFIG_FILE=examples/models/qwen3_8_27b_roma/train/grpo_multinode_27b.env \
    MODEL=h-siyuan/RoMA-27B \
    TRAIN_DATA=/shared/roma-envs/manifests/rl_tasks.parquet \
    VAL_DATA=/shared/roma-envs/manifests/rl_tasks.parquet \
    ROMA_SIM_URLS_FILE=/shared/sim_urls.json \
    OUTPUT=/shared/runs/roma_envs_grpo \
    NNODES=2 TARGET_GROUPS=16 OVERSAMPLE_GROUPS=8 ROLLOUT_N=8 \
    bash examples/models/qwen3_8_27b_roma/train/run_rl.sh
  ```
