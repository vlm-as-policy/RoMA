# RoboLab-120 Zero-Shot Evaluation

This recipe reproduces the zero-shot **RoboLab-120** (NVIDIA Isaac Sim / DROID Franka Panda + Robotiq 2F-85) evaluation of [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B): all **120** benchmark tasks across **3** difficulty tiers (`64` simple, `39` moderate, `17` complex) with **10** rollouts per task (**1,200 rollouts** total).

`RoMA-27B` is trained strictly on synthesized SAPIEN environments and evaluated here zero-shot across an unseen physics engine (Isaac Sim), unseen scenes and objects, and an unseen parallel-jaw gripper (Robotiq 2F-85).

## Reference Results (`h-siyuan/RoMA-27B`, Zero-Shot, 1,200 Rollouts)

| Model | Setting | Overall SR | Score | Simple (64 tasks) | Moderate (39 tasks) | Complex (17 tasks) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PEAR-27B (RL on LIBERO) | Zero-shot in Isaac Sim | 22.1% | 35.0 | 28.6% | 19.5% | 3.5% |
| PEAR-27B (RL on LIBERO + RoboDojo) | Trained in Isaac Sim | 37.3% | 51.3 | 44.6% | 35.8% | 13.2% |
| **`h-siyuan/RoMA-27B`** | **Zero-shot (SAPIEN only)** | **39.3%** (472/1,200) | **53.0** (0.530) | **44.2%** (283/640, Score 52.0) | **38.5%** (150/390, Score 54.1) | **22.9%** (39/170, Score 54.4) |

> **Release verification**: Running this released zero-hint evaluator with stock Isaac Lab `ContactSensor` stepping across all 120 tasks (`ep00`, `120 / 120` rollouts, `0` errors) achieves **42.5%** overall SR (`51/120`, Score `51.1`; **45.3%** Simple, **41.0%** Moderate, **35.3%** Complex).

## 1. Install the RoboLab / Isaac Sim Environment

> **Upstream licenses & requirements**: RoboLab simulation requires Linux x86_64 with NVIDIA GPUs and Vulkan/EGL drivers. Upstream [`NVlabs/RoboLab`](https://github.com/NVlabs/RoboLab) code is Apache-2.0, while its 3D USD benchmark assets and NVIDIA Isaac Sim are governed by separate upstream licenses and are not redistributed in this repository. The installer fetches them directly from upstream. See [`NOTICE`](../../../NOTICE) for third-party attributions (including the Apache-2.0 `MotionController` adapted from [`mit-han-lab/pear`](https://github.com/mit-han-lab/pear)).

Install `uv` and `git-lfs` on your simulation machine, then run:

```bash
bash examples/eval/robolab/install_robolab.sh
```

The installer:
1. Clones [`NVlabs/RoboLab`](https://github.com/NVlabs/RoboLab) at pinned commit `ad45d4f974725d020f82c2b0d77d78533aeba2b3` into `./3rdparty/robolab/src` and pulls its Git LFS files.
2. Creates a dedicated Python 3.11 environment (`./3rdparty/robolab/env`) via `uv sync --extra isaac50` (set `ROBOLAB_EXTRA=isaac51` for Isaac Sim 5.1).
3. Installs `roma` in editable mode (`--no-deps`) into that environment.

> **Offline / air-gapped clusters**: RoboLab scenes stream remote USD materials/textures on first load unless mirrored locally. Ensure outbound access to NVIDIA's Omniverse content endpoints or configure your local Omniverse asset cache before launching workers.

## 2. Serve `h-siyuan/RoMA-27B` with vLLM

On your model-serving GPU node (kept separate from the Isaac Sim environment):

```bash
MODEL=h-siyuan/RoMA-27B TP=2 PORT=8000 \
  bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh --reasoning-parser qwen3
```

The worker handles both `--reasoning-parser qwen3` (`reasoning_content`) and raw `<think>...</think>` completions.

## 3. Run Evaluation

### Quick 120-Episode Pass (1 Rollout per Task)

```bash
BASE_URL=http://127.0.0.1:8000/v1 \
  GPUS=0,1 WORKERS_PER_GPU=2 EPISODES=1 EPISODES_PER_JOB=1 \
  OUT_DIR=./runs/robolab_120 \
  bash examples/eval/robolab/run_eval.sh
```

### Full 1,200-Episode Benchmark (10 Rollouts per Task)

```bash
BASE_URL=http://127.0.0.1:8000/v1 \
  GPUS=0,1,2,3 WORKERS_PER_GPU=2 EPISODES=10 EPISODES_PER_JOB=2 \
  OUT_DIR=./runs/robolab_1200 \
  bash examples/eval/robolab/run_eval.sh
```

- Pass comma-separated vLLM endpoints in `BASE_URL` (for example `BASE_URL=http://host:8000/v1,http://host:8001/v1`) to spread load across multiple model replicas.
- Each worker sets `OMNI_KIT_ACCEPT_EULA=YES`, pins CUDA (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<gpu>`) and Vulkan (`--active-gpu <gpu>`), isolates its own Kit / shader cache under `OUT_DIR/cache/`, and recycles its Kit process cleanly every `MAX_JOBS_PER_WORKER` jobs (default `1`). If running inside a container that exposes only a subset of host GPUs, pass GPU indices relative to the container's visible devices.
- Jobs are claimed atomically via `OUT_DIR/claims/` and already-completed `result.json` episodes are skipped automatically, so interrupted runs resume cleanly by pointing `OUT_DIR` at the same directory (remove any stale directories under `OUT_DIR/claims/` from killed workers before resuming).

## 4. Evaluation Protocol Details

| Parameter | Value |
| --- | --- |
| Task suite | 120 RoboLab tasks (`64` simple, `39` moderate, `17` complex; `instruction_type="default"`) |
| Prompt | General Franka Panda + Robotiq 2F-85 embodiment contract (base-frame coordinates with over-shoulder viewer convention `'in front of' = -x` / `'behind' = +x`, reach envelope, camera calibration, primitive grammar); zero task-specific hints |
| Cameras | `over_shoulder_left_camera` (720×720 centre crop -> 384×384) + `wrist_cam` (960×720 wide crop -> 384×288 padded to 384×384 with 48 px top/bottom bands), base-frame intrinsics and extrinsics |
| Decoding | `temperature=0.0`, `max_tokens=16384`, `reasoning_effort=medium`, guided `<think>` format |
| Termination | Automatic on RoboLab `check()` success, task `max_episode_length`, or `5` consecutive invalid replies (`--max-bad 5`; no `done` command; safety turn cap `500`) |
| Controller | RoboLab `abs_ik` (`DroidIKActionCfg`) with waypoint controller (`MotionController`), fast non-descent waypoints (4 cm / 30° at 15 Hz, 0.60 m/s; gentle 2 cm / 10° on descents, 0.30 m/s — pass `--speed standard` for 0.30 m/s everywhere), 1.36 cm pre-close linkage draw-back compensation, small horizontal-move coalescing (`<= 3 cm`), and Franka joint-space PD homing on the `home` primitive (temporarily commanding joint position targets on the arm action term, equivalent to RoboLab's `jointpos` mode, so twisted 7-DoF configurations unwind cleanly) |
| Sensor stepping | Stock Isaac Lab `ContactSensor` per-substep updates (unmodified RoboLab physics and success evaluation) |

To re-summarize any saved run directory at any time:

```bash
python3 scripts/summarize_robolab.py ./runs/robolab_1200 \
  --expected-episodes-per-task 10 \
  --json-out ./runs/robolab_1200/robolab_report.json
```
