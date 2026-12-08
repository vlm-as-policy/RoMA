# LIBERO-Pro Zero-Shot Evaluation

This recipe reproduces the zero-shot **LIBERO-Pro** (MuJoCo / robosuite) evaluation of [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) following the 6-cell CaP-X protocol: three suites (`libero_spatial`, `libero_object`, `libero_goal`) crossed with object-position (`swap`) and task-instruction (`task`) perturbations, 10 tasks per cell, and all 50 official initial states per task (**3,000 rollouts** total).

## Reference Results (`h-siyuan/RoMA-27B`, Zero-Shot)

Verified end-to-end with this released pure-proprioceptive evaluator (`3,000 / 3,000` completed rollouts, `0` errors; paper reports `56.07%` overall / `70.8%` Spatial / `53.4%` Object / `44.0%` Goal):

| Suite | Position (`swap`) | Task (`task`) | Suite Overall (/1,000) |
| --- | ---: | ---: | ---: |
| `libero_spatial` | 71.4% (357/500) | 73.0% (365/500) | **72.2%** (722/1,000) |
| `libero_object` | 52.6% (263/500) | 54.4% (272/500) | **53.5%** (535/1,000) |
| `libero_goal` | 48.0% (240/500) | 42.6% (213/500) | **45.3%** (453/1,000) |
| **Overall (/3,000)** | **57.33%** (860/1,500) | **56.67%** (850/1,500) | **57.00%** (1,710/3,000) |

## 1. Install the LIBERO-Pro Simulator Environment

Create a dedicated Python 3.10–3.11 environment for MuJoCo / robosuite (kept separate from the vLLM GPU environment so `numpy<2` and `robosuite==1.4.1` stay isolated), then run:

```bash
bash examples/eval/libero_pro/install_libero_pro.sh
```

The installer:
1. Clones [`Zxy-MLlab/LIBERO-PRO`](https://github.com/Zxy-MLlab/LIBERO-PRO) (MIT License) at commit `eafdb809426b13153aa1e4c42d6601844217dfec`.
2. Downloads the 6 perturbed BDDL + `.pruned_init` task directories from [`zhouxueyang/LIBERO-Pro`](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro) (CC BY 4.0) at revision `c86fc3b8293185a6f373677018ff3e37f8391602`.
3. Installs `robosuite==1.4.1`, `mujoco`, `matplotlib`, CPU `torch`, and `roma` in editable mode, and writes a local `config.yaml` (auto-detected by `run_sim_server.sh` and `run_eval.sh`).

For headless CPU rendering (`MUJOCO_GL=osmesa`), install OSMesa on Linux (for example `apt-get install -y libosmesa6-dev libgl1-mesa-glx` or conda-forge `mesalib`), or set `MUJOCO_GL=egl` on a GPU node with EGL drivers.

## 2. Serve `h-siyuan/RoMA-27B` with vLLM

On your GPU environment:

```bash
MODEL=h-siyuan/RoMA-27B TP=2 PORT=8000 \
  bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh --reasoning-parser qwen3
```

## 3. Start the Multi-Worker LIBERO-Pro HTTP Simulator Server

In your LIBERO-Pro simulator environment:

```bash
export LIBERO_CONFIG_PATH=./3rdparty/libero_pro/etc/libero
export LIBERO_PRO_BDDL_ROOT=./3rdparty/libero_pro/src/libero/libero/bddl_files

WORKERS=8 EPISODES_PER_WORKER=2 PORT=8080 \
  bash examples/eval/libero_pro/run_sim_server.sh
```

The server exposes the standard [RoMA HTTP Simulator Contract](../../../docs/simulator.md) (`/health`, `/reset`, `/step`, `/keepalive`, `/close`), renders `agentview` (`front`) and `robot0_eye_in_hand` (`wrist`) at 2× supersampling downsampled to 384×384, loads each task's official `.pruned_init` state by `seed % 50`, and defaults to the paper's `c1_nodone_think` prompt variant.

## 4. Run Evaluation

### Quick 60-Task Smoke Evaluation (`seed=1`)

```bash
SIM_URL=http://127.0.0.1:8080 \
  BASE_URL=http://127.0.0.1:8000/v1 \
  SEEDS=1 CONCURRENCY=8 OUT_DIR=./runs/libero_pro_60 \
  bash examples/eval/libero_pro/run_eval.sh
```

### Full 3,000-Episode Benchmark (`seeds 1..50`)

```bash
SIM_URL=http://127.0.0.1:8080 \
  BASE_URL=http://127.0.0.1:8000/v1 \
  SEEDS=1..50 CONCURRENCY=16 OUT_DIR=./runs/libero_pro_3000 \
  bash examples/eval/libero_pro/run_eval.sh
```

For multi-GPU / multi-server throughput, pass comma-separated endpoints to `SIM_URL` and `BASE_URL` (for example `BASE_URL=http://host:8000/v1,http://host:8001/v1`). `run_eval.sh` enables `--resume` by default so interrupted runs continue from completed `(spec, seed)` rows in `episodes.jsonl`.

## 5. Evaluation Protocol Details

| Parameter | Value |
| --- | --- |
| Prompt variant | `c1_nodone_think` (thinking enabled, empty `NOTES`/`HISTORY` blocks omitted on turn 1, episode terminates automatically on `check()` success) |
| Sampling | `temperature=0.3`, `top_p=1.0`, `top_k=-1`, `max_tokens=4096`, `reasoning_effort=medium` |
| Controller & budget | Follows the 6-cell Guava / CaP-X primitive evaluation protocol: damped-least-squares IK + `JOINT_POSITION` (`kp=400`, `1 cm/step`) tracker, `max_turns=40`, up to 4 primitive commands per turn, 4,000 control steps (`horizon` uncapped so episodes are bounded by `max_turns` / `max_steps`). Note: baselines reported in the paper are each evaluated under their own official controller and step budget (e.g., PEAR-27B uses its native 20 Hz `OSC_POSE` controller with 220/280/300-step caps). |
| Initial states | Official `.pruned_init` per task (`init_states[seed % 50]`, `seed=1..50`) |
| Cameras | `front` (`agentview`) + `wrist` (`robot0_eye_in_hand`), 384×384 RGB (2× supersampled), base-frame intrinsics and extrinsics |

To re-summarize any saved trajectory file at any time:

```bash
python3 scripts/summarize_libero_pro.py ./runs/libero_pro_3000/episodes.jsonl \
  --tasks-file ./runs/libero_pro_3000/tasks.jsonl
```
