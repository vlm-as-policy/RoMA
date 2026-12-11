# Installation

RoMA uses separate Python environments for lightweight client/simulator usage, vLLM serving, supervised fine-tuning (`ms-swift`), and reinforcement learning (`veRL v0.8.0`).

## Requirements

- **OS**: Linux (x86_64 or aarch64) for GPU training and serving; Linux or macOS for the CPU client, reference simulator, and unit tests
- **Python**: 3.10 or newer (3.12 recommended for GPU environments)
- **GPU**: NVIDIA H100 or H200 (80 GB+) for Qwen3.8-27B BF16 serving, SFT, and RL
- **Tools**: `bash`, `git`, `curl`, and CUDA-enabled PyTorch provisioned for your cluster

## 1. Client, Reference Simulator, and Data Tools (CPU)

```bash
git clone https://github.com/vlm-as-policy/RoMA.git && cd RoMA
bash scripts/install.sh client
bash scripts/install.sh check
```

## 2. Inference Server (vLLM)

In a dedicated Linux GPU environment with CUDA PyTorch, `vllm>=0.27.1`, and `transformers>=5.16.1`:

```bash
pip install "vllm>=0.27.1"
pip install -e .
```

Download [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) (for inference) or the base `Qwen/Qwen3.8-27B` checkpoint (for SFT):

```bash
# Released RoMA-27B weights
MODEL_REPO=h-siyuan/RoMA-27B MODEL_REVISION=main DEST=/models/RoMA-27B bash scripts/download_model.sh

# Base Qwen3.8-27B weights (for SFT from scratch)
DEST=/models/Qwen3.8-27B bash scripts/download_model.sh
```

## 3. Supervised Fine-Tuning Environment (ms-swift)

In a dedicated Linux GPU environment with CUDA PyTorch, FlashAttention, and Liger Kernel installed:

```bash
bash scripts/install.sh sft
```

This installs the pinned `ms-swift` commit (`e7119a6b954115eadeb0a975d745395aa912097c`), `deepspeed`, and the `roma` package.

## 4. Reinforcement Learning Environment (veRL v0.8.0)

In a dedicated Linux GPU environment with veRL v0.8.0's FSDP2, Ray, and vLLM dependencies installed:

```bash
bash scripts/install.sh rl
```

This runs [`3rdparty/verl/scripts/checkout_verl.sh`](../../3rdparty/verl/scripts/checkout_verl.sh) to clone veRL `v0.8.0` (`7aed6b230776`) into `3rdparty/verl/src/`, applies the five patches in `3rdparty/verl/patches/`, and installs both `verl` and `roma` in editable mode (preserving your existing `vllm`, `transformers`, and `numpy` versions; set `VERL_INSTALL_DEPS=1` to also install veRL's `setup.py` requirements):

| Patch | Purpose |
| --- | --- |
| `0001-agent-loop-multi-turn-episode-outputs.patch` | Allows an `AgentLoop` to return one independent `AgentLoopOutput` per episode turn and handles non-divisible worker chunking |
| `0002-trainer-turn-batch-grpo-and-minibatches.patch` | Enables episode-level GRPO advantages across per-turn rows, fixed `num_mini_batches` updates, and padding-clean metrics |
| `0003-fsdp-freeze-vision-tower.patch` | Wires `actor.freeze_vision_tower=True` into `FSDPEngine` (freezing ViT while keeping the vision-language aligner and LLM trainable) |
| `0004-vllm-optional-fused-moe-import.patch` | Keeps non-FP8 vLLM rollouts importable on `vllm>=0.27.1` where `vllm.model_executor.layers.fused_moe.layer.FusedMoE` was refactored |
| `0005-engine-workers-empty-cache-before-rollout-resume.patch` | Flushes the CUDA caching allocator and synchronizes ranks before waking colocated vLLM rollout weights and KV cache after FSDP2 updates |

To verify the patched checkout at any time (and automatically before every RL run):

```bash
bash 3rdparty/verl/scripts/checkout_verl.sh --check
```

Install the same `RoMA` tree and patched `veRL` checkout on every node of your Ray cluster.

## 5. SAPIEN Environments (`roma-envs`, CPU)

In a dedicated Linux x86_64 Python 3.10–3.12 CPU environment (with Mesa `lavapipe` Vulkan drivers installed via `apt-get install mesa-vulkan-drivers` or `conda install -c conda-forge mesalib`):

```bash
pip install "sapien==3.0.0b1" "mplib==0.2.1" "numpy>=1.26,<2" scipy Pillow huggingface_hub
pip install -e .
bash examples/envs/sapien/download_envs.sh ./data/roma-envs ./data/roma-envs/assets_unpacked
```

See [SAPIEN Environments (`roma-envs`)](../../examples/envs/sapien/README.md) for verification, multi-worker serving (`roma-sapien-server`), evaluation, and GRPO RL usage.

## 6. LIBERO-Pro Evaluation Environment (MuJoCo)

In a dedicated Python 3.10–3.11 environment (isolated from vLLM so `numpy<2` and `robosuite==1.4.1` stay clean):

```bash
bash examples/eval/libero_pro/install_libero_pro.sh
```

See [LIBERO-Pro Evaluation](../../examples/eval/libero_pro/README.md) for OSMesa/EGL setup, multi-worker serving, and 3,000-rollout reproduction.

## 7. RoboLab-120 Evaluation Environment (Isaac Sim)

On a Linux x86_64 GPU machine with NVIDIA Vulkan/EGL drivers, `git-lfs`, and `uv`:

```bash
bash examples/eval/robolab/install_robolab.sh
```

See [RoboLab-120 Evaluation](../../examples/eval/robolab/README.md) for upstream asset licensing notes, multi-GPU worker launch, and 1,200-rollout reproduction.

## Next Steps

- [Quick Start](quickstart.md)
- [SAPIEN Environments (`roma-envs`)](../../examples/envs/sapien/README.md)
- [LIBERO-Pro Evaluation](../../examples/eval/libero_pro/README.md)
- [RoboLab-120 Evaluation](../../examples/eval/robolab/README.md)
- [Simulator Contract](../simulator.md)
