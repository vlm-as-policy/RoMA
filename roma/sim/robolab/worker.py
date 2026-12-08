"""Headless Isaac Sim / RoboLab-120 zero-shot evaluation worker for RoMA.

Runs one Isaac Kit process that atomically claims ``<TaskClass> <ep_start> <ep_end>``
jobs from a shared job list, builds each RoboLab scene once per job, executes
closed-loop RoMA rollouts against an OpenAI-compatible vLLM server, and writes
per-episode ``result.json``, ``turns.jsonl``, ``system.txt``, and JPEG frames.

Defaults match the paper's zero-shot RoboLab-120 evaluation protocol:
  - 384x384 RGB frames (over-shoulder square crop + wide letterboxed wrist view)
  - ``temperature=0.0``, ``max_tokens=16384``, ``reasoning_effort=medium``
  - ``think_guide=True``, ``close_comp=True``, ``speed=fast``
  - no turn cap (terminated automatically by RoboLab success or step limit)

Example:
    CUDA_VISIBLE_DEVICES=0 roma-robolab-eval \\
      --device cuda:0 --active-gpu 0 \\
      --base-url http://127.0.0.1:8000/v1 \\
      --model h-siyuan/RoMA-27B \\
      --jobs ./runs/robolab/jobs.txt \\
      --out-dir ./runs/robolab
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from roma.protocol.prompt import build_openai_messages
from roma.sim.robolab.protocol import (
    IMAGE_SIZE,
    MAX_COMMANDS,
    MAX_MOVE_CM_DEFAULT,
    OPEN_CM_DEFAULT,
    OVER_SHOULDER_CROP,
    TABLE_MIN_ABOVE_CM,
    WRIST_WIDE_CROP,
    build_robolab_system_prompt,
    build_robolab_turn_prompt,
    history_line,
    load_robolab_jobs,
    merge_moves,
    validate_robolab_reply,
    wrist_description,
)

FRONT_KEY = "over_shoulder_left_camera"
WRIST_KEY = "wrist_cam"

JPEG_QUALITY = 92
SAFETY_TURNS = 500
WAIT_STEPS = 5
HELD_MAX_CM = 7.5
NOOP_CM = 0.5
OK_POS_CM = 1.0
OK_ROT_DEG = 5.0


def parse_base_urls(spec: str) -> list[str]:
    """Parse one or comma-separated OpenAI base URLs into ``.../chat/completions`` endpoints."""
    endpoints: list[str] = []
    for raw in spec.split(","):
        url = raw.strip().rstrip("/")
        if not url:
            continue
        if url.endswith("/chat/completions"):
            endpoints.append(url)
        elif url.endswith("/v1"):
            endpoints.append(url + "/chat/completions")
        else:
            endpoints.append(url + "/v1/chat/completions")
    if not endpoints:
        raise ValueError(f"Expected at least one model server URL, got {spec!r}")
    return endpoints


def extract_reply_text(
    message: Mapping[str, Any],
    *,
    thinking_enabled: bool,
    finish_reason: str | None = None,
) -> tuple[str, str]:
    """Extract ``(command_text, full_raw_text)`` from an OpenAI chat message.

    Supports both vLLM servers started with ``--reasoning-parser qwen3`` (where
    thinking is separated into ``reasoning_content``) and raw completions where
    ``<think>...</think>`` is embedded inside ``content``.
    """
    content = str(message.get("content") or "")
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        reasoning_str = str(reasoning).strip()
        raw = (
            f"<think>\n{reasoning_str}\n</think>\n{content}"
            if content
            else f"<think>\n{reasoning_str}\n</think>"
        )
        text = content.lstrip("\n") if thinking_enabled else raw
        return text, raw

    raw = content
    if thinking_enabled:
        if "</think>" in raw:
            text = raw.rsplit("</think>", 1)[1].lstrip("\n")
        elif finish_reason == "length":
            # Generation hit max_tokens inside an unclosed <think> block (no --reasoning-parser).
            text = ""
        else:
            text = raw
    else:
        text = raw
    return text, raw


def panda_fk_z(q7: Sequence[float]) -> tuple[float, float]:
    """Craig-DH wrist (link 5) and fingertip height z above the Panda root (m)."""
    dh = (
        (0.0, 0.333, 0.0),
        (0.0, 0.0, -math.pi / 2),
        (0.0, 0.316, math.pi / 2),
        (0.0825, 0.0, math.pi / 2),
        (-0.0825, 0.384, -math.pi / 2),
        (0.0, 0.0, math.pi / 2),
        (0.088, 0.0, math.pi / 2),
    )
    t_mat = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    wrist_z = 0.0
    for idx, ((a, d, al), th) in enumerate(zip(dh, q7), 1):
        ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
        m_mat = (
            (ct, -st, 0.0, a),
            (st * ca, ct * ca, -sa, -sa * d),
            (st * sa, ct * sa, ca, ca * d),
            (0.0, 0.0, 0.0, 1.0),
        )
        t_mat = [[sum(t_mat[r][k] * m_mat[k][c] for k in range(4)) for c in range(4)] for r in range(4)]
        if idx == 5:
            wrist_z = t_mat[2][3]
    tip_z = t_mat[2][2] * 0.25 + t_mat[2][3]
    return wrist_z, tip_z


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run headless Isaac Sim / RoboLab-120 evaluation rollouts for RoMA."
    )
    parser.add_argument("--jobs", type=Path, required=True, help="Job file ('<TaskClass> <ep_start> <ep_end>' per line)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for episodes, claims, and logs")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible vLLM base URL (comma-separated for multiple replicas)",
    )
    parser.add_argument("--model", default="h-siyuan/RoMA-27B", help="Served model name")
    parser.add_argument("--api-key", default=None, help="Optional bearer token (falls back to ROMA_API_KEY)")
    parser.add_argument("--device", default="cuda:0", help="Torch/Isaac Lab device string (default: cuda:0)")
    parser.add_argument(
        "--active-gpu",
        type=int,
        default=None,
        help="Physical GPU index for Vulkan rendering (--/renderer/activeGpu=N)",
    )
    parser.add_argument(
        "--kit-cache-dir",
        type=Path,
        default=None,
        help="Optional per-worker Kit portable root directory to isolate concurrent Isaac Sim caches",
    )
    parser.add_argument("--worker-id", default=str(os.getpid()), help="Worker identifier for logs and result metadata")
    parser.add_argument("--max-jobs", type=int, default=10**9, help="Maximum jobs to claim before exiting cleanly")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum attempts per job on simulator failure")

    # Decoding & prompt configuration (defaults match paper zero-shot protocol)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None, help="Optional top_k override (e.g. -1 to disable)")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--reasoning-effort",
        default="medium",
        choices=("off", "low", "medium", "high", "xhigh"),
        help="Thinking effort ('off' disables thinking)",
    )
    parser.add_argument(
        "--think-guide",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include guided geometric reasoning instructions inside <think> format",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=0,
        help="Optional per-episode turn cap (0 = unlimited; episode ends on success or RoboLab step limit)",
    )
    parser.add_argument(
        "--max-bad",
        type=int,
        default=5,
        help="Terminate an episode after this many consecutive invalid replies (0 disables)",
    )

    # Camera, controller, and simulator options
    parser.add_argument(
        "--wrist-wide",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use 960x720 wide wrist crop scaled to 384x288 with 48 px top/bottom padding",
    )
    parser.add_argument(
        "--wrist-x0",
        type=int,
        default=280,
        help="Left crop offset (0..560) for 720x720 square wrist crop when --no-wrist-wide is set",
    )
    parser.add_argument(
        "--speed",
        default="fast",
        choices=("fast", "standard"),
        help="Non-descent waypoint speed ('fast' = 4 cm / 30 deg; 'standard' = 2 cm / 10 deg)",
    )
    parser.add_argument(
        "--close-comp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-advance along the gripper axis before closing to compensate for Robotiq linkage draw-back",
    )
    parser.add_argument("--request-timeout", type=float, default=600.0, help="HTTP timeout per model turn (seconds)")
    parser.add_argument("--http-retries", type=int, default=10, help="Retries on transient model-server HTTP/network errors")
    return parser


class VLMClient:
    """Minimal OpenAI-compatible VLM client with multi-endpoint failover and retries."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float,
        top_p: float,
        top_k: int | None = None,
        max_tokens: int,
        reasoning_effort: str,
        api_key: str | None = None,
        timeout: float = 600.0,
        retries: int = 10,
        worker_id: str = "0",
    ) -> None:
        self.endpoints = parse_base_urls(base_url)
        self.model = model
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k) if top_k is not None else None
        self.max_tokens = int(max_tokens)
        self.thinking_enabled = reasoning_effort != "off"
        self.chat_template_kwargs: dict[str, Any] = (
            {"enable_thinking": True, "reasoning_effort": reasoning_effort}
            if self.thinking_enabled
            else {"enable_thinking": False}
        )
        key = api_key if api_key is not None else os.getenv("ROMA_API_KEY")
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.timeout = float(timeout)
        self.retries = max(1, int(retries))
        self.worker_id = worker_id
        self._rr = random.randrange(len(self.endpoints))

    def _post(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            endpoint = self.endpoints[(self._rr + attempt) % len(self.endpoints)]
            try:
                req = urllib.request.Request(endpoint, data=data, headers=self.headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    self._rr = (self._rr + 1) % len(self.endpoints)
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                last_exc = RuntimeError(f"HTTP {exc.code} from {endpoint}: {body[-2000:]}")
                if exc.code not in (429, 500, 502, 503, 504) or attempt + 1 >= self.retries:
                    raise last_exc from exc
                print(
                    f"[w{self.worker_id}] model HTTP {exc.code} ({endpoint}); retry {attempt + 1}/{self.retries}",
                    flush=True,
                )
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= self.retries:
                    raise
                print(
                    f"[w{self.worker_id}] model request failed ({exc!r}); retry {attempt + 1}/{self.retries}",
                    flush=True,
                )
            time.sleep(min(60.0, 3.0 * (attempt + 1)) + random.random())
        assert last_exc is not None
        raise last_exc

    def query(
        self, system_prompt: str, user_text: str, images_b64: Sequence[str]
    ) -> tuple[str, str, dict[str, Any]]:
        image_urls = [f"data:image/jpeg;base64,{b}" for b in images_b64]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": build_openai_messages(system_prompt, user_text, image_urls),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "chat_template_kwargs": self.chat_template_kwargs,
        }
        if self.top_k is not None:
            payload["top_k"] = self.top_k

        t0 = time.time()
        resp = self._post(payload)
        choices = resp.get("choices") or []
        if not choices or "message" not in choices[0]:
            raise RuntimeError(f"Malformed chat completion response: {resp!r}")
        finish_reason = choices[0].get("finish_reason")
        text, raw = extract_reply_text(
            choices[0]["message"],
            thinking_enabled=self.thinking_enabled,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
        )
        meta = {
            "finish_reason": finish_reason,
            "usage": resp.get("usage"),
            "s": round(time.time() - t0, 2),
        }
        return text, raw, meta


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _focal_px(k_mat: Any) -> float:
    return 0.5 * (float(k_mat[0, 0]) + float(k_mat[1, 1]))


def run_worker(args: argparse.Namespace) -> None:
    """Launch headless Isaac Kit and process RoboLab-120 evaluation jobs."""
    if not 0 <= args.wrist_x0 <= 560:
        raise ValueError(f"--wrist-x0 must be in [0, 560], got {args.wrist_x0}")

    client = VLMClient(
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        api_key=args.api_key,
        timeout=args.request_timeout,
        retries=args.http_retries,
        worker_id=args.worker_id,
    )

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    phys_dev = 0
    if ":" in str(args.device):
        try:
            phys_dev = int(str(args.device).split(":", 1)[1])
        except ValueError:
            phys_dev = 0

    kit_args = (
        "--/crashreporter/url= --/structuredLog/enable=false --/crashreporter/log=false "
        "--/app/hangDetector/enabled=false --/app/extensions/registryEnabled=false "
        "--/app/extensions/fsWatcherEnabled=false --/exts/omni.kit.renderer.core/present/enabled=false "
        "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 "
        f"--/physics/cudaDevice={phys_dev}"
    )
    if args.active_gpu is not None:
        kit_args += f" --/renderer/activeGpu={int(args.active_gpu)}"
    if args.kit_cache_dir is not None:
        kit_dir = args.kit_cache_dir.resolve()
        kit_dir.mkdir(parents=True, exist_ok=True)
        kit_args += f" --portable --portable-root {kit_dir}"

    t_kit = time.time()
    import cv2  # noqa: F401  # Must be imported before Isaac Lab's AppLauncher
    from isaaclab.app import AppLauncher

    kit_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(kit_parser)
    kit_cfg = kit_parser.parse_args([])
    kit_cfg.headless = True
    kit_cfg.enable_cameras = True
    kit_cfg.device = args.device
    kit_cfg.kit_args = kit_args
    app = AppLauncher(kit_cfg).app
    print(f"[w{args.worker_id}] Isaac Kit ready in {time.time() - t_kit:.0f}s on {args.device}", flush=True)

    import numpy as np
    from PIL import Image

    import robolab.constants
    from robolab.core.environments.runtime import create_env
    from robolab.core.logging.results import get_all_env_subtask_infos
    from robolab.core.world.world_state import get_world
    from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs

    from roma.sim.robolab.controller import MotionController as MC

    transforms = {
        FRONT_KEY: OVER_SHOULDER_CROP,
        WRIST_KEY: WRIST_WIDE_CROP if args.wrist_wide else (args.wrist_x0, 0, 720, 720, IMAGE_SIZE / 720, 0),
    }

    def rot_axis(axis: str, deg: float) -> Any:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        if axis == "x":
            return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        if axis == "y":
            return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def wait_assets(env: Any, quiet_s: float = 8.0, max_s: float = 240.0, min_s: float = 6.0) -> None:
        """Render until remote USD materials/textures stabilize in the fixed camera."""
        t0 = time.time()
        try:
            cam = env.scene[FRONT_KEY]
            last, t_change, checks, changes = None, time.time(), 0, 0
            while time.time() - t0 < max_s:
                for _ in range(10):
                    env.sim.render()
                cam.update(0.0, force_recompute=True)
                rgb = cam.data.output["rgb"][0, ..., :3].float()
                h, w_ = rgb.shape[0] // 32 * 32, rgb.shape[1] // 32 * 32
                small = rgb[:h, :w_].reshape(32, h // 32, 32, w_ // 32, 3).mean(dim=(1, 3))
                checks += 1
                if last is not None and float((small - last).abs().max()) > 6.0:
                    t_change = time.time()
                    changes += 1
                last = small
                if time.time() - t0 >= min_s and time.time() - t_change >= quiet_s:
                    break
            print(
                f"[w{args.worker_id}] assets ready in {time.time() - t0:.1f}s "
                f"({checks} checks, {changes} texture updates)",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[w{args.worker_id}] asset stability check fallback ({exc!r}); rendering 30s",
                flush=True,
            )
            while time.time() - t0 < 30.0:
                try:
                    env.sim.render()
                except Exception:
                    app.update()

    def build_env(task: str, out_dir: Path, job_tag: str) -> tuple[Any, Any]:
        # Scope RoboLab's internal artifact directory per job chunk so concurrent workers
        # evaluating different episodes of the same task never collide on shared files.
        robolab.constants.set_output_dir(str(out_dir / "robolab" / task / job_tag))
        auto_register_droid_abs_ik_envs(task=[task])
        env, cfg = create_env(
            task,
            device=args.device,
            num_envs=1,
            instruction_type="default",
            policy=args.model,
        )
        wait_assets(env)
        return env, cfg

    class RoboLabEpisode:
        def __init__(self, env: Any, cfg: Any, task: str, ep: int, ep_dir: Path, *, first: bool) -> None:
            self.task = task
            self.ep = ep
            self.dir = ep_dir
            (self.dir / "frames").mkdir(parents=True, exist_ok=True)
            self.env = env
            self.cfg = cfg

            if not first:
                self.env.reset_eval_state()
            self.env.reset()
            obs, _ = self.env.reset()

            # Static workspace tabletop calibration height only (no dynamic scene objects).
            corners, _ = get_world(self.env).get_bbox("table", env_id=0)
            robot = self.env.scene["robot"]
            root_z = float(robot.data.root_pos_w[0, 2] - self.env.scene.env_origins[0, 2])
            self.table_h = max(float(c[2]) for c in corners) - root_z

            self.ctrl = MC(self.env, obs, self.table_h)
            self.steps = 0
            orig_step = self.ctrl._step

            def _counted_step() -> bool:
                self.steps += 1
                return orig_step()

            self.ctrl._step = _counted_step
            self.home_pose = self.ctrl._measured_tool_pose()
            self.home_joints = self._arm().data.joint_pos[:, self.arm_idx].clone()

            body_names = list(robot.data.body_names)
            if body_names.count("base_link") != 1:
                raise RuntimeError(f"Expected unique base_link body, found: {[n for n in body_names if 'base' in n]}")
            self.link_idx = body_names.index("base_link")

            ocfg = self.env.scene[WRIST_KEY].cfg.offset
            if ocfg.convention != "opengl":
                raise RuntimeError(f"Expected opengl wrist camera offset convention, got {ocfg.convention!r}")
            self.cam_off_p = np.asarray(ocfg.pos, dtype=np.float64)
            self.cam_off_r = MC.quat_to_matrix(np.asarray(ocfg.rot, dtype=np.float64)) @ np.diag([1.0, -1.0, -1.0])

            cam = self.env.scene[WRIST_KEY]
            p_view = cam.data.pos_w[0].double().cpu().numpy()
            r_view = MC.quat_to_matrix(cam.data.quat_w_ros[0].double().cpu().numpy())
            p_ours, r_ours = self._wrist_world()
            err_p = float(np.linalg.norm(p_view - p_ours))
            err_r = float(np.abs(r_view - r_ours).max())
            if not (err_p < 0.005 and err_r < 0.02):
                raise RuntimeError(f"Wrist camera pose consistency check failed: {err_p:.4f} m, {err_r:.4f}")

            self.instruction = str(self.cfg.instruction)
            self.step_limit = int(self.env.max_episode_length)
            self.held = False
            self.end: str | None = None

        def _root(self) -> tuple[Any, Any]:
            r = self.env.scene["robot"].data
            return (
                r.root_pos_w[0].double().cpu().numpy(),
                MC.quat_to_matrix(r.root_quat_w[0].double().cpu().numpy()),
            )

        def state(self) -> dict[str, Any]:
            tp = self.ctrl._measured_tool_pose()
            rot = MC.quat_to_matrix(tp[3:])
            return {
                "pos": [round(100.0 * v, 1) for v in tp[:3]],
                "approach": [round(float(v), 2) for v in rot[:, 2]],
                "finger_axis": [round(float(v), 2) for v in rot[:, 1]],
                "opening": round(100.0 * self.ctrl._pad_gap(), 1),
            }

        def _wrist_world(self) -> tuple[Any, Any]:
            data = self.env.scene["robot"].data
            pl = data.body_pos_w[0, self.link_idx].double().cpu().numpy()
            rl = MC.quat_to_matrix(data.body_quat_w[0, self.link_idx].double().cpu().numpy())
            return pl + rl @ self.cam_off_p, rl @ self.cam_off_r

        def camera_pose(self, key: str) -> tuple[Any, ...]:
            cam = self.env.scene[key]
            p0, r0 = self._root()
            if key == WRIST_KEY:
                pw, rw = self._wrist_world()
            else:
                pw = cam.data.pos_w[0].double().cpu().numpy()
                rw = MC.quat_to_matrix(cam.data.quat_w_ros[0].double().cpu().numpy())
            rb = r0.T @ rw
            pos = 100.0 * (r0.T @ (pw - p0))
            k_mat = cam.data.intrinsic_matrices[0].double().cpu().numpy()
            h, w = cam.cfg.height, cam.cfg.width
            if (w, h) != (1280, 720):
                raise RuntimeError(f"Expected 1280x720 RoboLab camera {key!r}, got {w}x{h}")
            cx0, cy0, _cw, _ch, scale, pad_y = transforms[key]
            return (
                pos,
                rb[:, 0],
                rb[:, 1],
                rb[:, 2],
                _focal_px(k_mat) * scale,
                ((float(k_mat[0, 2]) - cx0) * scale, (float(k_mat[1, 2]) - cy0) * scale + pad_y),
                (IMAGE_SIZE, IMAGE_SIZE),
            )

        def images(self, turn: int) -> tuple[list[str], list[str]]:
            names: list[str] = []
            b64_list: list[str] = []
            for key, tag in ((FRONT_KEY, "shoulder"), (WRIST_KEY, "wrist")):
                arr = self.ctrl.observation["image_obs"][key][0].cpu().numpy()[..., :3]
                cx0, cy0, cw, ch, scale, pad_y = transforms[key]
                part = Image.fromarray(arr[cy0 : cy0 + ch, cx0 : cx0 + cw]).resize(
                    (round(cw * scale), round(ch * scale)), Image.BOX
                )
                im = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
                im.paste(part, (0, pad_y))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=JPEG_QUALITY)
                raw_bytes = buf.getvalue()
                rel_name = f"frames/turn{turn:03d}_{tag}.jpg"
                (self.dir / rel_name).write_bytes(raw_bytes)
                names.append(rel_name)
                b64_list.append(base64.b64encode(raw_bytes).decode("ascii"))
            return names, b64_list

        def system_prompt(self) -> str:
            fp = self.camera_pose(FRONT_KEY)
            if not float(fp[1][1]) < -0.5:
                raise RuntimeError(f"Unexpected over-shoulder image-right vector: {fp[1]!r}")
            tp = self.ctrl._measured_tool_pose()
            rot = MC.quat_to_matrix(tp[3:])
            if not float(rot[2, 2]) < -0.98:
                raise RuntimeError(f"Expected downward start gripper pose, got approach={rot[:, 2]!r}")

            wrist_pad_y = transforms[WRIST_KEY][5]
            wd = wrist_description(
                self.camera_pose(WRIST_KEY),
                (100.0 * float(tp[0]), 100.0 * float(tp[1]), 100.0 * float(tp[2])),
                rot[:, 2].tolist(),
                pad_y=wrist_pad_y,
            )
            return build_robolab_system_prompt(
                table_z_cm=100.0 * self.table_h,
                front_pose=fp,
                wrist_desc=wd,
                step_limit=self.step_limit,
                open_cm=OPEN_CM_DEFAULT,
                z_min_above_cm=TABLE_MIN_ABOVE_CM,
                thinking=client.thinking_enabled,
                think_guide=args.think_guide,
                close_comp=args.close_comp,
            )

        def _move(
            self,
            d_cm: Sequence[float] = (0.0, 0.0, 0.0),
            d_rpy: Sequence[float] = (0.0, 0.0, 0.0),
            width: float = 0.0,
            *,
            gentle: bool = False,
        ) -> str:
            if args.speed == "fast":
                down = bool(gentle) or (float(d_cm[2]) < -0.5)
                self.ctrl.STEP_M, self.ctrl.LEAD_M = (0.02, 0.04) if down else (0.04, 0.08)
                self.ctrl.STEP_RAD = self.ctrl.LEAD_RAD = math.radians(10 if down else 30)
            action = {
                "arm": dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), [float(v) for v in (*d_cm, *d_rpy)])),
                "gripper": {"width": float(width)},
            }
            return self.ctrl.move(action)

        def _arm(self) -> Any:
            robot = self.env.scene["robot"]
            if not hasattr(self, "arm_idx"):
                names = list(robot.data.joint_names)
                self.arm_idx = [i for i, n in enumerate(names) if n.startswith("panda_joint")]
                self.arm_names = [names[i] for i in self.arm_idx]
            return robot

        def joint_margins(self) -> dict[str, tuple[float, str]]:
            robot = self._arm()
            q = robot.data.joint_pos[0].cpu().numpy()
            lim = robot.data.soft_joint_pos_limits[0].cpu().numpy()
            return {
                name: (
                    float(np.degrees(min(q[i] - lim[i, 0], lim[i, 1] - q[i]))),
                    "low" if (q[i] - lim[i, 0]) < (lim[i, 1] - q[i]) else "high",
                )
                for name, i in zip(self.arm_names, self.arm_idx)
            }

        def limit_note(self) -> str:
            margins = self.joint_margins()
            twisted = [
                n
                for n in ("panda_joint1", "panda_joint3", "panda_joint5", "panda_joint7", "panda_joint2", "panda_joint6")
                if margins[n][0] < 3.0
            ]
            if twisted:
                return (
                    "an arm joint is at its limit (the arm is twisted): send 'home' to bring the arm back to its "
                    "start pose, then go on from there"
                )
            if margins["panda_joint4"][0] < 3.0:
                if margins["panda_joint4"][1] == "low":
                    return (
                        "the arm is folded as far as it goes: with this gripper orientation the point is too close to "
                        "the base; tilt the fingers back towards the robot ('rotate pitch +15' or '+30') and try again"
                    )
                return "the arm is stretched out: the point is out of reach with this gripper orientation"
            return ""

        def _joint_home(self) -> str:
            """Collision-aware PD joint homing back to the neutral Panda configuration."""
            is_held = bool(self.held)
            tp_start = self.ctrl._measured_tool_pose()
            self.ctrl.turn_target = list(tp_start[3:])
            h_above = float(tp_start[2]) - float(self.table_h)
            if h_above < 0.24:
                lift_cm = min(20.0, 100.0 * (0.26 - h_above))
                if lift_cm > 1.5:
                    out_lift = self._move((0.0, 0.0, lift_cm), gentle=(is_held or h_above < 0.12))
                    if out_lift in ("diverged", "done"):
                        return out_lift

            tp_now = self.ctrl._measured_tool_pose()
            h_now = float(tp_now[2]) - float(self.table_h)
            if h_now < 0.22 and float(tp_now[0]) > 0.52 and (float(tp_now[2]) - float(tp_start[2])) < 0.03:
                self.ctrl.turn_target = list(tp_now[3:])
                out_ret = self._move((-15.0, 0.0, 0.0), gentle=True)
                if out_ret in ("diverged", "done"):
                    return out_ret
                tp_now = self.ctrl._measured_tool_pose()
                self.ctrl.turn_target = list(tp_now[3:])
                out_up2 = self._move((0.0, 0.0, 18.0), gentle=is_held)
                if out_up2 in ("diverged", "done"):
                    return out_up2

            robot = self._arm()
            arm_term = self.env.unwrapped.action_manager.get_term(self.ctrl.ARM_ACTION)
            orig_apply = arm_term.apply_actions
            q_goal = robot.data.default_joint_pos[:, self.arm_idx].clone()
            q_wp = robot.data.joint_pos[:, self.arm_idx].clone()
            lim = robot.data.soft_joint_pos_limits[0, self.arm_idx].cpu().numpy()

            def _joint_apply() -> None:
                robot.set_joint_position_target(q_wp, joint_ids=self.arm_idx)

            def _run_joint_leg(
                q_tgt: Any,
                step_deg: float,
                tol_deg: float = 1.0,
                settle_deg: float = 2.0,
                stall_lim: int = 7,
                max_st: int = 50,
            ) -> str:
                nonlocal q_wp
                q_s = robot.data.joint_pos[:, self.arm_idx].clone()
                sq = math.radians(step_deg)
                lq = 2.0 * sq
                tq = math.radians(tol_deg)
                pq = math.radians(0.12)
                mdq = float((q_tgt - q_s).abs().max().item())
                wn = max(1, math.ceil(mdq / sq - 1e-9))
                wi = 0
                q_wp = q_s.clone()
                least_r, st = math.inf, 0
                for _ in range(max_st):
                    cq = robot.data.joint_pos[:, self.arm_idx]
                    if wi < wn and float((cq - q_wp).abs().max().item()) <= lq:
                        wi += 1
                        q_wp = q_s + (wi / wn) * (q_tgt - q_s)
                    if not self.ctrl._step():
                        return "diverged"
                    if self.env.all_terminated:
                        return "done"
                    if not self.ctrl._is_finite():
                        return "diverged"
                    r = float((robot.data.joint_pos[:, self.arm_idx] - q_tgt).abs().max().item())
                    if wi >= wn and r <= tq:
                        return "reached"
                    if r < least_r - pq:
                        least_r, st = r, 0
                    else:
                        st += 1
                        if st >= stall_lim:
                            return "reached" if r <= math.radians(settle_deg) else "stopped"
                r = float((robot.data.joint_pos[:, self.arm_idx] - q_tgt).abs().max().item())
                return "reached" if r <= math.radians(settle_deg) else "stopped"

            arm_term.apply_actions = _joint_apply
            try:
                h_now = float(self.ctrl._measured_tool_pose()[2]) - float(self.table_h)
                s_deg = 4.0 if is_held else 10.0
                settle_tol = 3.0 if is_held else 1.8
                if h_now < 0.22:
                    # Guarded FK vertical escape with base yaw (j1) locked before unwinding rolls.
                    cur = [float(v) for v in robot.data.joint_pos[0, self.arm_idx].cpu().tolist()]
                    gh = [float(v) for v in q_goal[0].cpu().tolist()]
                    eps_q, step_q = 1e-4, math.radians(10.0)
                    esc_wps: list[list[float]] = []
                    for _ in range(20):
                        wr_z, tp_z = panda_fk_z(cur)
                        if wr_z >= 0.58 and tp_z >= 0.34:
                            break
                        wt_t = 1.0 if tp_z < 0.32 else 0.35
                        wt_w = 0.4 if tp_z < 0.32 else 1.0
                        grad = [0.0] * 7
                        for j in (1, 2, 3, 4, 5):
                            qp = list(cur)
                            qp[j] += eps_q
                            wp_z, tpp_z = panda_fk_z(qp)
                            grad[j] = wt_t * (tpp_z - tp_z) / eps_q + wt_w * (wp_z - wr_z) / eps_q
                        mx = max(abs(v) for v in grad)
                        if mx < 1e-5:
                            break
                        for sc in (1.0, 0.5, 0.25):
                            cand = list(cur)
                            for j in (1, 2, 3, 4, 5):
                                lo, hi = float(lim[j, 0]) + 0.01, float(lim[j, 1]) - 0.01
                                cand[j] = min(hi, max(lo, cur[j] + sc * step_q * (grad[j] / mx)))
                            _, tn_z = panda_fk_z(cand)
                            if tn_z >= min(tp_z, 0.30) - 0.002:
                                cur = cand
                                break
                        else:
                            break
                    esc_wps.append(list(cur))
                    esc_wps.append([cur[0], min(cur[1], gh[1]), 0.0, max(cur[3], -1.45), 0.0, gh[5], gh[6]])
                    for wp_list in esc_wps:
                        q_mid = q_goal.clone()
                        for j_i, val in enumerate(wp_list):
                            q_mid[0, j_i] = val
                        res_m = _run_joint_leg(q_mid, step_deg=s_deg, tol_deg=2.5, settle_deg=3.5, stall_lim=6, max_st=28)
                        if res_m in ("diverged", "done"):
                            return res_m
                return _run_joint_leg(
                    q_goal,
                    step_deg=s_deg,
                    tol_deg=1.0 if is_held else 1.2,
                    settle_deg=settle_tol,
                    stall_lim=8 if is_held else 6,
                    max_st=75 if is_held else 45,
                )
            finally:
                arm_term.apply_actions = orig_apply
                if self.ctrl._is_finite():
                    self.ctrl.link_target = self.ctrl._measured_link_pose()
                    self.ctrl.turn_target = list(self.ctrl._measured_tool_pose()[3:])

        def _turn_to(self, target_m: Any, d_cm: Sequence[float] = (0.0, 0.0, 0.0)) -> str:
            cur = MC.matrix_to_rpy(MC.quat_to_matrix(self.ctrl._measured_tool_pose()[3:]))
            tgt = MC.matrix_to_rpy(target_m)
            return self._move(d_cm, [_wrap_angle(t - c) for t, c in zip(tgt, cur)])

        def _preset(self, name: str) -> Any:
            rot = MC.quat_to_matrix(self.ctrl._measured_tool_pose()[3:])
            f_cur = rot[:, 1]
            if name == "down":
                a = np.array([0.0, 0.0, -1.0])
                f = np.array([f_cur[0], f_cur[1], 0.0])
                norm_f = float(np.linalg.norm(f))
                f = f / norm_f if norm_f > 1e-3 else np.array([0.0, 1.0, 0.0])
            else:
                theta = math.radians(90 if name == "forward" else int(name[4:]))
                a = np.array([math.sin(theta), 0.0, -math.cos(theta)])
                f = np.array([0.0, 1.0, 0.0]) * (1.0 if f_cur[1] >= 0 else -1.0)
            x = np.cross(f, a)
            return np.stack([x, f, a], axis=1)

        def execute(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
            """Execute one parsed command and return feedback ``{command, ok, note, ...}``."""
            fb: dict[str, Any] = {"command": cmd["text"], "ok": False, "note": ""}
            op = cmd["op"]
            held_before = self.held
            tp0 = self.ctrl._measured_tool_pose()
            rot0 = MC.quat_to_matrix(tp0[3:])
            fb["tip0"] = [round(100.0 * float(v), 1) for v in tp0[:3]]
            fb["fa0"] = [round(float(v), 2) for v in rot0[:, 1]]
            fb["open0"] = round(100.0 * self.ctrl._pad_gap(), 1)

            goal_pos: Any = None
            goal_rot: Any = None
            out: str | None = None

            if op in ("move1", "move3"):
                if op == "move1":
                    if abs(float(cmd["cm"])) > MAX_MOVE_CM_DEFAULT:
                        fb["note"] = "|cm| must be <= 20; use 'move <dx> <dy> <dz>' for long moves"
                        return fb
                    d = [0.0, 0.0, 0.0]
                    d["xyz".index(cmd["axis"])] = float(cmd["cm"])
                else:
                    d = [float(v) for v in cmd["d"]]
                if float(np.linalg.norm(d)) <= NOOP_CM + 1e-9:
                    fb["ok"] = True
                    fb["note"] = "not executed: 0.5 cm or less is within the arm's positioning accuracy"
                    return fb
                goal_pos = np.asarray(tp0[:3]) + np.asarray(d) / 100.0
                out = self._move(d)
            elif op in ("rotate", "point"):
                if op == "rotate":
                    step = 15 * round(float(cmd["deg"]) / 15.0)
                    if step == 0 or abs(step) > 90 or abs(step - float(cmd["deg"])) > 1e-6:
                        fb["note"] = "deg must be a non-zero multiple of 15 up to 90"
                        return fb
                    goal_rot = rot_axis({"roll": "x", "pitch": "y", "yaw": "z"}[cmd["axis"]], step) @ rot0
                else:
                    goal_rot = self._preset(cmd["preset"])
                goal_pos = np.asarray(tp0[:3])
                out = self._turn_to(goal_rot)
            elif op == "home":
                out = self._joint_home()
                if out in ("reached", "done"):
                    fb["ok"] = True
                elif out != "diverged":
                    goal_pos = np.asarray(self.home_pose[:3])
                    goal_rot = MC.quat_to_matrix(self.home_pose[3:])
            elif op == "gripper":
                if args.close_comp and float(cmd["value"]) < 0.5 and self.ctrl.grip_command == 0.0:
                    # Robotiq 2F-85 parallel-jaw linkage kinematics draw the arm back by
                    # PAD_ADVANCE_M (1.36 cm) during closure; pre-advance along the approach
                    # axis (clamped above table clearance) so closure occurs at the commanded height.
                    axis = rot0[:, 2]
                    d_adv = MC.PAD_ADVANCE_M
                    if axis[2] < -1e-3:
                        d_adv = min(d_adv, max(0.0, (tp0[2] - (self.table_h + 0.019)) / -axis[2]))
                    if d_adv > 0.006:
                        out = self._move((100.0 * d_adv * axis).tolist())
                if out not in ("diverged", "done"):
                    out = self._move(width=1.0 if float(cmd["value"]) >= 0.5 else -1.0)
                if out != "diverged" and self.ctrl._is_finite():
                    opening_cm = self.ctrl._pad_gap() * 100.0
                    if float(cmd["value"]) >= 0.5:
                        fb["note"] = f"opened; opening {opening_cm:.1f} cm"
                    elif opening_cm < 1.0:
                        fb["note"] = (
                            f"closed; opening {opening_cm:.1f} cm - almost fully closed: nothing, or only something thin, "
                            "between the fingers; the wrist view tells which"
                        )
                    elif opening_cm > HELD_MAX_CM:
                        fb["note"] = (
                            f"the fingers did not close (opening {opening_cm:.1f} cm): they are blocked by something under "
                            "or between them, and NOTHING is held; the gripper is open again. Lift 3 cm and realign before "
                            "closing"
                        )
                        if out != "done":
                            self.ctrl.grip_command = 0.0
                            reopen_out = self._move()
                            if reopen_out in ("diverged", "done"):
                                out = reopen_out
                    else:
                        fb["note"] = f"closed; opening {opening_cm:.1f} cm - something is held between the fingers"
                    self.held = float(cmd["value"]) < 0.5 and 1.0 <= opening_cm <= HELD_MAX_CM
                    fb["ok"] = out != "diverged" and not (float(cmd["value"]) < 0.5 and opening_cm > HELD_MAX_CM)
                elif out != "diverged":
                    out = "diverged"
            elif op == "wait":
                for _ in range(WAIT_STEPS):
                    if not self.ctrl._step():
                        out = "diverged"
                        break
                    if self.env.all_terminated:
                        out = "done"
                        break
                    if not self.ctrl._is_finite():
                        out = "diverged"
                        break
                fb["ok"] = out != "diverged"

            if out == "diverged":
                fb["ok"] = False
                fb["note"] = "stopped: the simulation became unstable"
                self.end = "physics_diverged"
                return fb

            if goal_pos is not None:
                tp = self.ctrl._measured_tool_pose()
                pe = 100.0 * float(np.linalg.norm(np.asarray(tp[:3]) - goal_pos))
                re_deg = (
                    0.0
                    if goal_rot is None
                    else math.degrees(MC.quat_angle(tp[3:], MC.quat_normalize(MC.matrix_to_quat(goal_rot))))
                )
                if pe <= OK_POS_CM and re_deg <= OK_ROT_DEG:
                    fb["ok"] = True
                elif pe > OK_POS_CM:
                    fb["note"] = f"stopped {pe:.1f} cm short"
                else:
                    fb["note"] = (
                        f"stopped {re_deg:.0f} deg short of the orientation: the wrist cannot turn that far this way "
                        "(turn the other way, or 'home' first); the gripper keeps the orientation it reached"
                    )
                if not fb["ok"]:
                    ln = self.limit_note()
                    if ln:
                        fb["note"] += "; " + ln
                if goal_rot is not None and re_deg > OK_ROT_DEG:
                    # Sync held orientation target to the reachable orientation actually attained.
                    self.ctrl.turn_target = list(self.ctrl._measured_tool_pose()[3:])

            if out == "done":
                self.end = "env_terminated"

            if held_before and op != "gripper" and out != "diverged" and self.ctrl._is_finite():
                opening_cm = self.ctrl._pad_gap() * 100.0
                if opening_cm < 0.8:
                    self.held = False
                    prefix = (fb["note"] + "; ") if fb["note"] else ""
                    fb["note"] = prefix + (
                        f"the held object slipped out during this command (opening is now {opening_cm:.1f} cm): "
                        "nothing is held"
                    )
            return fb

        def judge(self) -> tuple[bool, bool, Any, Any]:
            done = bool(self.env.all_terminated)
            success = done and bool(self.env.get_env_results()[0]["success"])
            infos = get_all_env_subtask_infos(self.env)
            sub = infos[0] if infos else {}
            return success, done, sub.get("score"), sub.get("info")

        def run(self) -> dict[str, Any]:
            system = self.system_prompt()
            (self.dir / "system.txt").write_text(system, encoding="utf-8")
            notes = ""
            history: list[str] = []
            last_fb: list[dict[str, Any]] = []
            t_model = 0.0
            turn = 0
            consec_bad = 0
            turn_cap = args.max_turns or SAFETY_TURNS

            with (self.dir / "turns.jsonl").open("w", encoding="utf-8") as log_handle:
                for turn in range(1, turn_cap + 1):
                    s = self.state()
                    names, b64 = self.images(turn)
                    utext = build_robolab_turn_prompt(
                        self.instruction,
                        turn,
                        args.max_turns or None,
                        last_fb,
                        s,
                        self.steps,
                        self.camera_pose(WRIST_KEY),
                        notes,
                        history,
                        names,
                        step_limit=self.step_limit,
                    )
                    text, raw, meta = client.query(system, utext, b64)
                    t_model += float(meta["s"])
                    rep, why = validate_robolab_reply(text, max_commands=MAX_COMMANDS)
                    rec: dict[str, Any] = {
                        "turn": turn,
                        "user_text": utext,
                        "reply": text,
                        "raw_len": len(raw),
                        "raw": raw,
                        "meta": meta,
                        "steps_before": self.steps,
                    }

                    if rep is None:
                        consec_bad += 1
                        last_fb = [{"command": "(reply)", "ok": False, "note": why or "invalid reply"}]
                        rec["invalid"] = why
                        if args.max_bad > 0 and consec_bad >= args.max_bad:
                            self.end = "too_many_bad_replies"
                    else:
                        consec_bad = 0
                        notes = rep["notes"] or notes
                        last_fb = []
                        failed = False
                        for cmd in merge_moves(rep["parsed"]):
                            if failed or self.end:
                                last_fb.append({"command": cmd["text"], "ok": False, "note": "", "skipped": True})
                                continue
                            fb = self.execute(cmd)
                            last_fb.append(fb)
                            failed = not fb["ok"]

                    s_after = self.state() if (self.end != "physics_diverged" and self.ctrl._is_finite()) else s
                    history.append(history_line(turn, last_fb, s_after))
                    rec.update(feedback=last_fb, steps_after=self.steps, state_after=s_after)
                    log_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    log_handle.flush()
                    if self.end:
                        break

            if self.end is None:
                self.end = "max_turns" if args.max_turns else "safety_turns"
            if self.end == "physics_diverged":
                success, score, info = False, 0.0, "physics_diverged"
            else:
                success, _done, score, info = self.judge()
            if self.end == "env_terminated":
                self.end = "success" if success else "time_limit"
            return {
                "task": self.task,
                "ep": self.ep,
                "instruction": self.instruction,
                "success": success,
                "end": self.end,
                "subtask_score": score,
                "subtask_info": str(info) if info is not None else None,
                "turns": turn,
                "steps": self.steps,
                "model_s": round(t_model, 1),
            }

    jobs = load_robolab_jobs(args.jobs)
    out_dir = args.out_dir
    claims_dir = out_dir / "claims"
    claims_dir.mkdir(parents=True, exist_ok=True)

    jobs_run = 0
    for task, e0, e1 in jobs:
        if jobs_run >= args.max_jobs:
            print(f"[w{args.worker_id}] max-jobs ({args.max_jobs}) reached; exiting cleanly", flush=True)
            os._exit(0)

        job_id = f"{task}__{e0}-{e1}"
        claim_path = claims_dir / job_id
        # Skip jobs whose episodes are already complete without touching claims.
        pending_eps = [
            ep
            for ep in range(e0, e1 + 1)
            if not (out_dir / "episodes" / task / f"ep{ep:02d}" / "result.json").exists()
        ]
        if not pending_eps:
            continue

        try:
            claim_path.mkdir()
        except FileExistsError:
            continue

        jobs_run += 1
        t0 = time.time()
        env = None
        job_tag = f"ep{e0:02d}-{e1:02d}"
        try:
            env, cfg = build_env(task, out_dir, job_tag)
            build_s = round(time.time() - t0, 1)
            print(f"[w{args.worker_id}] built {task} in {build_s}s", flush=True)
        except Exception as exc:
            # Infrastructure / USD scene build failures may be retried up to --max-retries.
            tr = traceback.format_exc()
            att_path = claims_dir / f".attempts_{job_id}"
            prev_att = int(att_path.read_text(encoding="utf-8").strip()) if att_path.exists() else 0
            att = prev_att + 1
            att_path.write_text(str(att), encoding="utf-8")
            print(f"[w{args.worker_id}] BUILD FAILED {job_id} attempt {att}/{args.max_retries}: {exc!r}\n{tr[-1500:]}", flush=True)
            if att >= args.max_retries:
                for ep in range(e0, e1 + 1):
                    ep_dir = out_dir / "episodes" / task / f"ep{ep:02d}"
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    result_path = ep_dir / "result.json"
                    if not result_path.exists():
                        err_rec = {
                            "task": task,
                            "ep": ep,
                            "success": False,
                            "end": "build_error",
                            "subtask_score": 0.0,
                            "error": repr(exc),
                            "trace": tr[-4000:],
                            "worker": args.worker_id,
                        }
                        result_path.write_text(json.dumps(err_rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            else:
                try:
                    claim_path.rmdir()
                except OSError:
                    pass
            os._exit(3)

        ran_in_app = 0
        recycle_needed = False
        for idx, ep in enumerate(range(e0, e1 + 1)):
            ep_dir = out_dir / "episodes" / task / f"ep{ep:02d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            result_path = ep_dir / "result.json"
            if result_path.exists():
                continue
            t1 = time.time()
            try:
                episode = RoboLabEpisode(env, cfg, task, ep, ep_dir, first=(ran_in_app == 0))
                ran_in_app += 1
                res = episode.run()
                res.update(
                    build_s=build_s if idx == 0 else 0.0,
                    wall_s=round(time.time() - t1, 1),
                    worker=args.worker_id,
                    device=args.device,
                )
                result_path.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"[w{args.worker_id}] {json.dumps(res, ensure_ascii=False)}", flush=True)
            except Exception as exc:
                # In-episode failures are recorded immediately as 0.0 failures (never retried).
                tr = traceback.format_exc()
                print(f"[w{args.worker_id}] EPISODE ERROR {task} ep{ep:02d}: {exc!r}\n{tr[-1500:]}", flush=True)
                err_rec = {
                    "task": task,
                    "ep": ep,
                    "success": False,
                    "end": "episode_error",
                    "subtask_score": 0.0,
                    "error": repr(exc),
                    "trace": tr[-4000:],
                    "wall_s": round(time.time() - t1, 1),
                    "worker": args.worker_id,
                    "device": args.device,
                }
                result_path.write_text(json.dumps(err_rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                # Release claim only if later episodes in this chunk have not started yet,
                # so a fresh Kit process can execute the remaining untouched episodes.
                if any(
                    not (out_dir / "episodes" / task / f"ep{later:02d}" / "result.json").exists()
                    for later in range(ep + 1, e1 + 1)
                ):
                    try:
                        claim_path.rmdir()
                    except OSError:
                        pass
                recycle_needed = True
                break

        if env is not None:
            try:
                env.close()
            except Exception:
                traceback.print_exc()

        if recycle_needed:
            os._exit(3)

    print(f"[w{args.worker_id}] no more unclaimed jobs", flush=True)
    os._exit(0)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_worker(args)


if __name__ == "__main__":
    main()
