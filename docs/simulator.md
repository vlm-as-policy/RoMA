# Simulator Contract & Policy Interface

RoMA decouples the VLM trainer and inference client from the physics backend through a JSON-over-HTTP contract. Any simulator (SAPIEN, MuJoCo, Isaac Sim, or a real-robot station server) that implements these five routes works out of the box with both `roma-eval` and veRL GRPO training.

## HTTP Endpoints

The simulator server must support concurrent episodes and assign a unique `episode_id` on every `/reset`.

| Method & Route | Request JSON | Response JSON |
| --- | --- | --- |
| `GET /health` | — | `{"status": "ok", ...}` |
| `POST /reset` | `{"spec": "<task_id>", "seed": 1, "max_turns": 40}` | `{"episode_id": "...", "system": "...", "user_text": "...", "images": ["<b64_jpeg>", ...]}` |
| `POST /step` | `{"episode_id": "...", "reply": "<model_reply>"}` | Continuing: `{"done": false, "user_text": "...", "images": [...]}`<br>Terminal: `{"done": true, "outcome": "success" \| "<failure_reason>", "reward": 1.0 \| 0.0}` (`reward` optional; RL computes binary reward from `outcome`) |
| `POST /keepalive` | `{"episode_id": "..."}` | `{}` or `{"ok": true}` (optional; refreshes idle TTL on multi-worker servers) |
| `POST /close` | `{"episode_id": "..."}` | `{}` (idempotent; releases episode resources if still active) |

- **Images**: Ordered list of base64-encoded JPEG strings (`front` view first, then `wrist` view). Each turn receives only the current views (no multi-turn frame stacking).
- **Reward semantics (RL)**: Terminal `outcome == "success"` receives binary reward `1.0`. Any other terminal outcome or reaching `max_turns` without success receives `0.0`.
- **Error semantics**: Direct single-endpoint calls propagate transport and HTTP 4xx/5xx errors directly so infrastructure failures are never silently mislabeled as task failures. When using the multi-server `SimulatorPoolClient` in RL, transient `HTTP 429`, `5xx`, or connection failures during `/reset` automatically fail over and back off before raising if retries/capacity wait are exhausted.

## Observation & Prompt Tokenization Parity

Every turn is formatted as a single-turn `[system, user]` chat request with text before ordered camera images separated by newlines:

```text
<user_text>\n<image>\n<image>
```

The system prompt describes the robot base frame, fixed front-camera calibration (`FRONT CAMERA CALIBRATION`), reply format, and command grammar. Each turn's user message bundles four structured sections (Paper Appendix A and the [`h-siyuan/RoMA-27B`](https://huggingface.co/h-siyuan/RoMA-27B) model card):

1. **Task & turn counter** (`TASK:`, `TURN k of N.`)
2. **Previous-turn command feedback** (`RESULT OF YOUR LAST COMMANDS:`, with `SKIPPED` on any commands after a kinematic/contact failure)
3. **Proprioception & wrist camera calibration** (`CURRENT STATE:` with fingertip position, approach and finger axes, and gripper opening; `WRIST CAMERA CALIBRATION (current pose):` with base-frame position, unit axes, focal length, principal point, and ray equation)
4. **Persistent memory & history** (`YOUR NOTES FROM PREVIOUS TURNS`, `HISTORY OF YOUR COMMANDS AND THEIR OUTCOMES:`)

Use [`roma/protocol/prompt.py`](../roma/protocol/prompt.py) (`build_system_prompt`, `format_observation_text`, `build_openai_messages`, `build_verl_messages`, `format_sft_user_content`) to keep inference, SFT, and RL tokenization identical. Concrete formatted examples are provided in [`examples/data/sample_system.txt`](../examples/data/sample_system.txt) and [`examples/data/sample_observation.txt`](../examples/data/sample_observation.txt).

## Structured Reply & Primitive Action Space

Each model reply contains three sections (`roma/protocol/reply.py`):

```text
<think>
2D pixel grounding, calibrated OpenCV-frame (+x right, +y down, +z forward) ray intersection
p_w = C_w + lambda * R_wc * K^-1 [u, v, 1]^T, and clearance checks.
</think>

NOTES:
Concise persistent target coordinates and subgoal progress carried to the next turn.
COMMANDS:
move 6.0 -10.0 -13.5
```

Commands execute sequentially (1 to 4 per turn). If any command fails due to inverse kinematics or workspace/contact limits, execution stops immediately and remaining commands are marked `SKIPPED`. All Cartesian displacements are in centimetres in the robot base frame (`+x` forward, `+y` left, `+z` up) and rotations in degrees (`roma/protocol/actions.py`):

| Command | Semantics | Arguments |
| --- | --- | --- |
| `move dx dy dz` | Translate fingertip by `(dx, dy, dz)` in the base frame | 3 floats (cm) |
| `move <axis> ±d` | Translate fingertip along a single axis (`x`, `y`, or `z`) | axis, float (cm) |
| `rotate <axis> ±θ` | Rotate wrist around `yaw`, `pitch`, or `roll` | axis, float (deg) |
| `point <preset>` | Set gripper pitch (`down`, `down15`, `down30`, `down45`, `down60`, `down75`, `forward`) | preset name |
| `gripper open\|close` | Open or close the parallel-jaw gripper (also accepts a float in `0..1`, `1 = open`) | `open`, `close`, or `0..1` |
| `home` | Return arm to neutral home posture | none |
| `wait` | Hold pose and re-observe to verify contact or settling | none |
| `done` | Declare task completion and end the episode | none |

## Multi-Turn Independent Rows in RL

During GRPO RL (`roma/rl/episode.py` and `roma/rl/turn_batch.py`):

- Each turn starts with a fresh prompt (system + current observation + current views) and a fresh per-turn response token budget.
- Every generated turn becomes an independent training row containing its exact prompt token IDs, image data, generated response token IDs, and optional behavior log probabilities.
- Terminal binary reward (`0` or `1`) is evaluated once per episode, group-normalized once per episode via upstream GRPO, and broadcast to all generated turns of that episode.
- Validation reports one outcome per episode. Training metrics log `roma/episode_success_rate`, `roma/episode_success_rate_all`, `roma/episode_count`, `roma/turn_count`, `roma/groups_total`, `roma/groups_with_signal`, and `roma/groups_selected`.

## Multi-Node CPU Simulator Pool Scheduling (RL)

During closed-loop GRPO RL (`roma/rl/episode.py`), `SimulatorLoop` routes each episode through `SimulatorPoolClient` (`roma/sim/pool.py`):

- **Multi-server routing & hot reload**: Point `ROMA_SIM_URL` to a single URL or comma-separated list (`http://node1:8080,http://node2:8080`), or set `ROMA_SIM_URLS_FILE=/shared/sim_urls.json` (re-read on every `/reset` so servers can be added or replaced without restarting training).
- **Consistent-hash affinity**: Episodes hash `ROMA_SIM_AFFINITY` (default `spec`) onto the server ring so rollouts in the same GRPO prompt group reuse compiled scenes and asset caches on the same node.
- **Backpressure, failover & keepalive**: On `HTTP 429` capacity limits, transient `5xx` / restarted-worker errors, or unreachable nodes, `async_reset` automatically fails over to the next server and backs off non-blockingly on the asyncio event loop (`ROMA_SIM_CAPACITY_WAIT`, default `600` s). Active episodes refresh idle TTLs via background `POST /keepalive` (`ROMA_SIM_KEEPALIVE`, default `60` s).
- **CPU-isolated pool supervision (`roma-sim-pool`)**:
  - **Local / colocated CPU mode (`--mode local`)**: Launches `N` CPU-isolated HTTP simulator server replicas (`CUDA_VISIBLE_DEVICES=""`, single-threaded BLAS/OpenMP, optional Linux `taskset -c` core pinning via `--cpu-cores`, optional OSMesa/llvmpipe via `--cpu-render`), restarts crashed servers, and atomically maintains `sim_urls.json`.
  - **Ray cluster CPU mode (`--mode ray`)**: Schedules CPU simulator server actors across a Ray cluster using custom resources (e.g., `--resource sim_cpu` with `ray start --resources='{"sim_cpu": 1}'`) or `--cpus-per-server`, automatically restarting failed actors/subprocesses and refreshing `sim_urls.json` — while keeping physics engines isolated behind the RoMA HTTP boundary and preserving stateful `O(T)` simulation (each turn steps the live episode once rather than replaying all prior turns).

## Reference & Benchmark Simulators

Start the lightweight CPU reference simulator to test the full protocol locally:

```bash
python3 examples/simulators/tabletop_sim.py --host 127.0.0.1 --port 8080
```

See [`examples/simulators/README.md`](../examples/simulators/README.md) for supported specs and usage, [`examples/envs/sapien/README.md`](../examples/envs/sapien/README.md) for the standalone SAPIEN 3.0 HTTP server (`roma-sapien-server`) and `roma-envs` suite, [`examples/models/qwen3_8_27b_roma/train/README.md`](../examples/models/qwen3_8_27b_roma/train/README.md) for local and Ray CPU simulator pool recipes, and [`examples/eval/libero_pro/README.md`](../examples/eval/libero_pro/README.md) for the multi-worker MuJoCo benchmark server (`roma-libero-pro-server`).
