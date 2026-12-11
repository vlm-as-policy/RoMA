<h2 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/roma-icon-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/roma-icon-light.svg">
    <img src="docs/assets/roma-icon-light.svg" alt="" height="22">
  </picture>&nbsp;RoMA: VLM as Universal Robot Policy via Environment Scaling
</h2>

<p align="center">
  <a href="https://sy-h.com/">Siyuan Hu</a><sup>1</sup>,
  <a href="https://paranioar.github.io/">Haiwen Diao</a><sup>1</sup>,
  <a href="https://kairuihu.github.io/">Kairui Hu</a><sup>1</sup>,
  <a href="https://weichenfan.github.io/Weichen/">Weichen Fan</a><sup>1</sup>,
  <a href="https://liuziwei7.github.io/">Ziwei Liu</a><sup>1,†</sup>
</p>
<p align="center">
  <sup>1</sup>S-Lab, Nanyang Technological University<br>
  <sub>† Corresponding author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41797"><img src="https://img.shields.io/badge/arXiv-2611.41797-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2611.41797"><img src="https://img.shields.io/badge/%F0%9F%A4%97-HF_Paper-ffc107.svg" alt="Hugging Face Paper"></a>
  <a href="https://vlm-as-policy.github.io/RoMA/"><img src="https://img.shields.io/badge/Project-Page-7762b6.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/h-siyuan/roma"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Models-f59e0b.svg" alt="Model Weights"></a>
  <a href="https://huggingface.co/Qwen/Qwen3.8-27B"><img src="https://img.shields.io/badge/Base-Qwen3.8--27B-527da6.svg" alt="Base Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-519981.svg" alt="Apache-2.0 License"></a>
</p>

This is the official repository of **RoMA**.

### Real-World Demos (Zero-Shot, PiPER + Pika)

<table>
  <tr>
    <th width="33%">Tight-clearance insertion</th>
    <th width="33%">Upright stacking</th>
    <th width="33%">Two-stage nesting</th>
  </tr>
  <tr>
    <td width="33%"><a href="https://vlm-as-policy.github.io/RoMA/#real-robot"><img src="docs/assets/real-tape-over-can.gif" alt="Lower clear tape roll concentrically over upright Coca-Cola can" width="100%"></a></td>
    <td width="33%"><a href="https://vlm-as-policy.github.io/RoMA/#real-robot"><img src="docs/assets/real-stack-cans.gif" alt="Stack Sprite can upright on top of white can" width="100%"></a></td>
    <td width="33%"><a href="https://vlm-as-policy.github.io/RoMA/#real-robot"><img src="docs/assets/real-two-stage.gif" alt="Place clear tape roll into blue bowl, then tennis ball inside the tape roll" width="100%"></a></td>
  </tr>
  <tr>
    <td align="center"><i>"Put the clear tape roll over the Coca-Cola can, so that the can stands inside the hole of the tape roll."</i></td>
    <td align="center"><i>"Stack the Sprite can on top of the white can."</i></td>
    <td align="center"><i>"Put the clear tape roll into the blue bowl, then put the tennis ball into the hole of the tape roll."</i></td>
  </tr>
</table>

Each GIF is a time-lapse of a full run. All ten real tasks, plus a run in dim light, are on the [project page](https://vlm-as-policy.github.io/RoMA/#real-robot) at 5×.

## Overview

<p align="center">
  <img src="docs/assets/teaser.png" alt="Overview of RoMA: building on native world knowledge, coding, 2D grounding and mathematics, a VLM coding agent synthesizes 5,000 verifiable SAPIEN environments, and RoMA-27B, post-trained inside them with SFT and GRPO RL, transfers zero-shot to LIBERO-Pro (MuJoCo), RoboLab-120 (Isaac Sim) and a real PiPER + Pika arm" width="100%">
</p>

**RoMA turns the native capabilities of vision-language models into both an agentic world model and a zero-shot robot policy.** Everyday world knowledge, coding, 2D grounding and math already give VLMs the capabilities to model 3D physical scenes in code and infer 3D positions from RGB images. RoMA uses zero external robot data or human demonstrations.

- **VLM as agentic world model.** A VLM coding agent synthesizes **5,000** executable SAPIEN environments over **3,115** scanned objects and **105** articulated fixtures, for Franka and PiPER + Pika arms. Each task ships with an automatically verified `check()`.
- **VLM as robot policy.** `RoMA-27B`, post-trained from **Qwen3.8-27B**, locates objects with native 2D grounding and calibrated math over numerical camera and robot inputs, and plans primitive actions in a closed loop with no external perception tools.
- **Zero-shot transfer across unseen worlds.** All training environments are synthesized in SAPIEN and contain no LIBERO or RoboLab tasks or scenes. `RoMA-27B` transfers zero-shot to unseen simulators (MuJoCo, Isaac Sim), an unseen gripper (Robotiq) and real hardware (AgileX PiPER + Pika).
- **General capabilities preserved.** `RoMA-27B` keeps its multimodal and mathematical reasoning on seven general benchmarks.

## Method & Environment Scaling

<p align="center">
  <img src="docs/assets/method.png" alt="One verified check() drives environment acceptance (5,000 environments), SFT trajectory filtering (6,835 trajectories), and GRPO reinforcement learning rewards" width="100%">
</p>

Each synthesized program defines `build()`, `goal()`, near-miss `counterexamples()` and a `check()` that is graded on the goal, the start state and the near misses. Filtering coding-agent rollouts through the policy's own interface yields **6,835** SFT trajectories, and closed-loop **GRPO** then trains against the same binary `check()` reward.

<p align="center">
  <img src="docs/assets/scaling.png" alt="Scaling synthesized SAPIEN training environments from 100 to 5,000 lifts zero-shot LIBERO-Pro success from 11.07% to 56.07%, with Spatial reaching 70.8%" width="100%">
</p>

Scaling the synthesized pool from **100** to **5,000** environments lifts zero-shot LIBERO-Pro success from **11.07%** to **56.07%**.

## Key Results

| Benchmark | Setting | Reference | RoMA-27B (Zero-Shot) |
|---|---|---|---|
| **LIBERO-Pro** (MuJoCo) | 3,000 rollouts (Spatial / Object / Goal) | — | **57.00%** (**72.2%** Spatial) |
| **RoboLab-120** (Isaac Sim) | 1,200 rollouts, unseen Robotiq gripper | 37.3% (PEAR-27B, RL in Isaac Sim) | **39.3%** (**53.0** Score, **22.9%** Complex) |
| **Real PiPER + Pika** | 10 tasks × 3 trials, zero real-robot data | — | **23 / 30** |
| **Inference Latency** | 2× H100 (`TP=2`, `BS=1`), 60 LIBERO-Pro tasks | 42.23 s/turn (PEAR-27B) | **4.75 s/turn** (**8.9×** faster) |
| **General Benchmarks** | MATH-500 / RealWorldQA / MMMU (paired) | 98.0 / 83.4 / 79.9 (`Qwen3.8-27B` Base) | **98.6 / 83.5 / 79.6** |

Full tables are in the [paper](https://arxiv.org/abs/2611.41797). The released pure-proprioceptive [LIBERO-Pro evaluator](examples/eval/libero_pro/README.md) reproduces **57.00%** (1,710/3,000; **72.2%** Spatial, **53.5%** Object, **45.3%** Goal), compared with 56.07% reported in the paper.

## Release Plan

- [x] **Paper & Project Page**: [arXiv:2611.41797](https://arxiv.org/abs/2611.41797), [HF Paper](https://huggingface.co/papers/2611.41797), and [project page](https://vlm-as-policy.github.io/RoMA/)
- [x] **Model Weights**: [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) on [Hugging Face](https://huggingface.co/collections/h-siyuan/roma)
- [x] **Inference & Serving**: `vLLM` serving recipe ([`deploy/`](examples/models/qwen3_8_27b_roma/deploy/README.md)), OpenAI-compatible client, and closed-loop evaluation runner ([`roma/deploy`](roma/deploy))
- [x] **SFT Training**: multi-node `ms-swift` + DeepSpeed ZeRO-3 fine-tuning recipe on `Qwen3.8-27B` ([`run_sft.sh`](examples/models/qwen3_8_27b_roma/train/run_sft.sh))
- [x] **RL Training**: closed-loop multi-turn GRPO training on patched `veRL v0.8.0` ([`3rdparty/verl`](3rdparty/verl), [`roma/rl`](roma/rl), [`run_rl.sh`](examples/models/qwen3_8_27b_roma/train/run_rl.sh))
- [x] **Simulator Contract**: pluggable HTTP `/reset` / `/step` / `/close` interface ([`docs/simulator.md`](docs/simulator.md)) and CPU reference simulator ([`tabletop_sim.py`](examples/simulators/tabletop_sim.py))
- [x] **SAPIEN Environments & Server (`roma-envs`)**: standalone multi-worker SAPIEN 3.0 + `mplib` 0.2.1 HTTP simulator (`roma-sapien-server`) and curated verifiable tabletop/articulated environments across Franka and PiPER + Pika ([`h-siyuan/roma-envs`](https://huggingface.co/datasets/h-siyuan/roma-envs), initial release: 100 environments; [`examples/envs/sapien/`](examples/envs/sapien/README.md))
- [x] **LIBERO-Pro Evaluation**: multi-worker MuJoCo HTTP simulator, 6-cell / 3,000-episode manifest generator, and concurrent resumable evaluator ([`examples/eval/libero_pro/`](examples/eval/libero_pro/README.md))
- [x] **RoboLab-120 Evaluation**: multi-GPU Isaac Sim worker, DROID motion controller, 120-task / 1,200-episode job scheduler, and difficulty-stratified scorer ([`examples/eval/robolab/`](examples/eval/robolab/README.md))

## Getting Started

Install the lightweight client and run the CPU test suite:

```bash
git clone https://github.com/vlm-as-policy/RoMA.git && cd RoMA
bash scripts/install.sh client
bash scripts/install.sh check
```

Serve [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) with vLLM (`vllm>=0.27.1`) and run closed-loop rollouts against any simulator implementing the HTTP contract:

```bash
# Terminal 1 (GPU env): serve RoMA-27B (2x H100 TP=2; a single 80 GB GPU works with TP=1)
MODEL=h-siyuan/RoMA-27B TP=2 PORT=8000 \
  bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh

# Terminal 2: start the built-in CPU reference simulator
python3 examples/simulators/tabletop_sim.py --port 8080

# Terminal 3: run closed-loop evaluation
SIM_URL=http://127.0.0.1:8080 BASE_URL=http://127.0.0.1:8000/v1 \
  TASKS_FILE=examples/data/rl_tasks_sample.jsonl \
  bash examples/models/qwen3_8_27b_roma/deploy/run_client.sh
```

See the guides and recipes for full SFT, GRPO RL, and checkpoint export instructions:

- [Installation](docs/getting_started/installation.md) — client, vLLM server, SFT (`ms-swift`), and RL (`veRL v0.8.0`) setup
- [Quick Start](docs/getting_started/quickstart.md) — inference, SFT, closed-loop GRPO RL, and FSDP checkpoint export
- [Simulator Contract](docs/simulator.md) — HTTP endpoints, observation/calibration contract, and primitive action space
- [SAPIEN Environments (`roma-envs`)](examples/envs/sapien/README.md) — standalone SAPIEN 3.0 HTTP server (`roma-sapien-server`) and verifiable tabletop/articulated environments (initial release: 100 environments)
- [LIBERO-Pro Evaluation](examples/eval/libero_pro/README.md) — zero-shot 6-cell / 3,000-episode MuJoCo benchmark reproduction
- [RoboLab-120 Evaluation](examples/eval/robolab/README.md) — zero-shot 120-task / 1,200-episode Isaac Sim benchmark reproduction
- [Recipes](examples/README.md) — ready-to-run shell recipes for [`deploy`](examples/models/qwen3_8_27b_roma/deploy/README.md), [`envs`](examples/envs/sapien/README.md), [`eval`](examples/README.md), and [`train`](examples/models/qwen3_8_27b_roma/train/README.md)

<details>
<summary>Repository Layout</summary>

```text
3rdparty/verl/                          Pinned veRL v0.8.0 upstream revision, patches, and checkout verifier
docs/                                   Installation, quick start, simulator contract, and README visual assets
examples/
  data/                                 Sample SFT JSONL, RL task manifest, and 384x384 calibrated frames
  envs/
    sapien/                             SAPIEN environment downloader (`roma-envs`), verifier, and multi-worker HTTP launcher
  eval/
    libero_pro/                         LIBERO-Pro installer, multi-worker simulator launcher, and 3,000-ep eval recipe
    robolab/                            RoboLab-120 installer and multi-GPU Isaac Sim 1,200-ep eval recipe
  models/qwen3_8_27b_roma/
    qwen3_8_27b.sh                      Shared model and serving configuration
    deploy/                             vLLM serving and closed-loop client recipes
    train/                              ms-swift SFT, veRL GRPO RL, and multi-node 27B preset (`grpo_multinode_27b.env`)
  simulators/                           Lightweight CPU 3D tabletop reference HTTP simulator
roma/
  protocol/                             Primitive actions, reply parser, and unified prompt builder
  deploy/                               OpenAI-compatible vLLM client and concurrent episode evaluation runner
  sim/                                  HTTP simulator client, CPU/Ray pool supervisor, SAPIEN 3.0 (`sapien/`), LIBERO-Pro (MuJoCo), and RoboLab-120 (Isaac Sim) backends
  rl/                                   veRL AgentLoop, turn-batch GRPO assembly, and group filtering
  data/                                 RL Parquet builder and SFT JSONL validator
scripts/                                Installer, model downloader, checkpoint merger, data, LIBERO-Pro, and RoboLab CLIs
tests/                                  CPU unit, integration, and repository hygiene tests
```

</details>

## Citation

```bibtex
@misc{hu2026romavlmuniversalrobot,
      title={RoMA: VLM as Universal Robot Policy via Environment Scaling},
      author={Siyuan Hu and Haiwen Diao and Kairui Hu and Weichen Fan and Ziwei Liu},
      year={2026},
      eprint={2611.41797},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.41797},
}
```

## Acknowledgements and License

RoMA builds upon [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [SAPIEN](https://github.com/haosulab/SAPIEN), [veRL](https://github.com/verl-project/verl), [ms-swift](https://github.com/modelscope/ms-swift), [vLLM](https://github.com/vllm-project/vllm), and [Ray](https://github.com/ray-project/ray), and is evaluated on [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) and [RoboLab-120](https://github.com/NVlabs/RoboLab) (using the Apache-2.0 RoboLab motion controller adapted from [PEAR](https://github.com/mit-han-lab/pear)). We thank their authors.

This repository is released under the [Apache-2.0 License](LICENSE); see [NOTICE](NOTICE) for third-party attributions.
