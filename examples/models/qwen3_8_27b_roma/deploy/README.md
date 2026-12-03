# Deploying RoMA-27B

[`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) is served in BF16 through vLLM (`vllm>=0.27.1`). One 80 GB GPU holds the model; the paper latency benchmark uses two H100s (`TP=2`).

## 1. Start the Model Server

On a GPU node with 2× H100 / H200 (`TP=2`):

```bash
MODEL=h-siyuan/RoMA-27B TP=2 PORT=8000 \
  bash examples/models/qwen3_8_27b_roma/deploy/run_server.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL` | `h-siyuan/RoMA-27B` | Local checkpoint directory or Hugging Face repo ID |
| `SERVED_MODEL` | `h-siyuan/RoMA-27B` | Model name exposed on `/v1/chat/completions` |
| `TP` | `2` | Tensor parallelism degree |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | Bind address and port |
| `MAX_MODEL_LEN` | `32768` | Maximum context length |
| `GPU_MEM` | `0.88` | vLLM `gpu_memory_utilization` |
| `LIMIT_IMAGES` | `6` | Maximum images per prompt |

Extra arguments (for example `--reasoning-parser qwen3`) are forwarded directly to `vllm serve`.

## 2. Single-Turn Inference

```bash
roma-infer \
  --base-url http://127.0.0.1:8000/v1 \
  --model h-siyuan/RoMA-27B \
  --system-file examples/data/sample_system.txt \
  --observation @examples/data/sample_observation.txt \
  --image examples/data/front_sample.jpg \
  --image examples/data/wrist_sample.jpg
```

RoMA-27B runs in thinking mode with `reasoning_effort=medium`. The client defaults to `--temperature 0.3 --top-p 1.0 --max-tokens 4096` (matching the paper evaluation protocol); pass `--temperature 0` if you prefer deterministic greedy decoding.

## 3. Closed-Loop Episode & Batch Evaluation

Start any simulator implementing the [RoMA simulator contract](../../../../docs/simulator.md) (for example `python3 examples/simulators/tabletop_sim.py --port 8080`), then run:

```bash
# Single episode
SIM_URL=http://127.0.0.1:8080 SPEC=place_cube_on_plate SEED=1 \
  bash examples/models/qwen3_8_27b_roma/deploy/run_client.sh

# Task manifest with trajectory dump
SIM_URL=http://127.0.0.1:8080 \
  TASKS_FILE=examples/data/rl_tasks_sample.jsonl \
  OUTPUT=/tmp/eval_trajectories.jsonl \
  bash examples/models/qwen3_8_27b_roma/deploy/run_client.sh
```

Set `ROMA_API_KEY` if your server requires bearer authentication.
