# Recipes

Each recipe is a self-contained shell script with user-adjustable variables at the top. Extra command-line arguments are forwarded directly to the underlying engine (`vllm`, `swift sft`, or Hydra overrides for `verl.trainer.main_ppo`).

- **[models/qwen3_8_27b_roma](models/qwen3_8_27b_roma)** — Qwen3.8-27B / RoMA-27B recipes
  - **[deploy](models/qwen3_8_27b_roma/deploy/README.md)** — serve `h-siyuan/RoMA-27B` with vLLM (`TP=2`, BF16) and run single-turn or closed-loop evaluation
  - **[train](models/qwen3_8_27b_roma/train/README.md)** — Stage 1 SFT (`ms-swift` + DeepSpeed ZeRO-3) and Stage 2 closed-loop GRPO RL (`veRL v0.8.0` + `grpo_multinode_27b.env`)
- **[envs/sapien](envs/sapien/README.md)** — standalone SAPIEN 3.0 + `mplib` 0.2.1 HTTP server (`roma-sapien-server`) and curated verifiable environments ([`h-siyuan/roma-envs`](https://huggingface.co/datasets/h-siyuan/roma-envs), initial release: 100 environments)
- **[eval/libero_pro](eval/libero_pro/README.md)** — zero-shot LIBERO-Pro (MuJoCo) 6-cell / 3,000-episode benchmark server and concurrent evaluator
- **[eval/robolab](eval/robolab/README.md)** — zero-shot RoboLab-120 (Isaac Sim) 120-task / 1,200-episode multi-GPU evaluator and difficulty-stratified scorer
- **[simulators](simulators/README.md)** — lightweight CPU 3D tabletop kinematic HTTP simulator implementing the RoMA contract
- **[data](data)** — sample SFT JSONL, RL task manifest, and calibrated 384×384 sample frames
