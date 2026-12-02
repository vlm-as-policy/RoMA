# RoMA: VLM as Universal Robot Policy via Environment Scaling

Siyuan Hu, Haiwen Diao, Kairui Hu, Weichen Fan, Ziwei Liu<sup>†</sup>

S-Lab, Nanyang Technological University. <sup>†</sup>Corresponding author.

[Paper](https://arxiv.org/abs/2611.41797) | [Project Page](https://vlm-as-policy.github.io/RoMA/) | [Model](https://huggingface.co/collections/h-siyuan/roma)

Everyday world knowledge, coding, 2D grounding, and mathematics already give vision-language models (VLMs) the capabilities to model 3D physical scenes in code and infer 3D positions from RGB images. RoMA shows that VLMs can turn these native capabilities into both an agentic world model and an end-to-end robot policy.

- **VLM as agentic world model.** A VLM coding agent synthesizes 5,000 executable simulation environments, each with an automatically verified success check, so RoMA-27B trains with zero external robot data or human demonstrations.
- **VLM as robot policy.** Post-training Qwen3.8-27B inside these environments activates closed-loop physical reasoning, combining native 2D grounding, calibrated math over numerical camera and robot inputs, and iterative feedback to plan primitive actions without external perception tools, while preserving multimodal and mathematical reasoning on seven benchmarks.
- **Zero-shot transfer.** RoMA-27B transfers directly to unseen simulators, hardware setups, and the real world. Scaling the pool from 100 to 5,000 environments lifts LIBERO-Pro success from 11.07% to 56.07%, with Spatial reaching 70.8%. On RoboLab-120 in Isaac Sim, with a Robotiq gripper it never trained with, RoMA-27B reaches 39.3% and a 53.0 Score. In the real world, it succeeds in 76.7% of 30 trials on high-precision tasks including tight-clearance insertion, upright stacking, and multi-stage manipulation.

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
