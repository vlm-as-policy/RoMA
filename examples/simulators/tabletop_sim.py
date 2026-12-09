#!/usr/bin/env python3
"""Lightweight 3D tabletop kinematic reference simulator for the RoMA HTTP contract.

Implements ``GET /health``, ``POST /reset``, ``POST /step``, and ``POST /close``
with calibrated front and wrist pinhole views, all eight Table 7 primitive
commands, persistent NOTES propagation, kinematic limit feedback, and a binary
physical ``check()`` grader.

Use this simulator to verify inference clients, closed-loop evaluation, and veRL
GRPO rollout wiring on CPU before connecting a full physics simulator (e.g.,
SAPIEN, MuJoCo, or Isaac Sim).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import socket
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from roma.protocol.actions import PrimitiveCommand, format_command
from roma.protocol.prompt import CameraCalibration, build_system_prompt, format_observation_text
from roma.protocol.reply import validate_reply

IMG_SIZE = 384
TABLE_Z_CM = 0.0
CUBE_HALF_CM = 2.5
GRASP_RADIUS_CM = 4.5
PLACE_RADIUS_CM = 5.5
WORKSPACE_BOUNDS_CM = ((15.0, 75.0), (-35.0, 35.0), (1.0, 45.0))
HOME_POS_CM = (36.0, 0.0, 26.0)

# Minimal valid 1x1 JPEG bytes used only if Pillow is unavailable.
_FALLBACK_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAx"
    "NDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy"
    "MjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAb/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QA"
    "FAEBAAAAAAAAAAAAAAAAAAAAAP/EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhEDEQA/AJ+AB//Z"
)

TASK_SPECS = {
    "place_cube_on_plate": "Pick up the red cube and place it on the blue plate.",
    "pick_cube_to_bin": "Grasp the red cube and drop it inside the green bin.",
}


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(_vec_dot(a, a))
    if mag < 1e-9:
        raise ValueError("Zero-length camera basis vector")
    return (a[0] / mag, a[1] / mag, a[2] / mag)


def _look_at_rotation(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Build camera-to-world rotation matrix R_wc with OpenCV axes (+X right, +Y down, +Z forward)."""
    fwd = _vec_norm(_vec_sub(target, eye))
    right = _vec_cross(fwd, up_hint)
    if math.sqrt(_vec_dot(right, right)) < 1e-6:
        right = _vec_cross(fwd, (1.0, 0.0, 0.0))
    right = _vec_norm(right)
    down = _vec_norm(_vec_cross(fwd, right))
    return (
        (right[0], down[0], fwd[0]),
        (right[1], down[1], fwd[1]),
        (right[2], down[2], fwd[2]),
    )


def project_point(cam: CameraCalibration, point_cm: tuple[float, float, float]) -> tuple[float, float, float] | None:
    """Project a 3D base-frame point (cm) to pinhole pixel coordinates (u, v, depth)."""
    rel = _vec_sub(point_cm, cam.position_cm)
    r = cam.rotation_wc
    # R_cw = R_wc^T
    xc = r[0][0] * rel[0] + r[1][0] * rel[1] + r[2][0] * rel[2]
    yc = r[0][1] * rel[0] + r[1][1] * rel[1] + r[2][1] * rel[2]
    zc = r[0][2] * rel[0] + r[1][2] * rel[1] + r[2][2] * rel[2]
    if zc <= 1.0:
        return None
    u = cam.fx * (xc / zc) + cam.cx
    v = cam.fy * (yc / zc) + cam.cy
    return (u, v, zc)


def _render_view_jpeg_bytes(
    cam: CameraCalibration,
    *,
    cube_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    fingertip_pos: tuple[float, float, float],
    gripper_open: bool,
    target_color: tuple[int, int, int],
) -> bytes:
    """Render a clean calibrated 384x384 tabletop image as JPEG bytes."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return base64.b64decode(_FALLBACK_JPEG_B64)

    img = Image.new("RGB", (cam.width, cam.height), (234, 236, 240))
    draw = ImageDraw.Draw(img)

    # Project tabletop boundary polygon.
    corners_3d = [
        (15.0, -35.0, TABLE_Z_CM),
        (75.0, -35.0, TABLE_Z_CM),
        (75.0, 35.0, TABLE_Z_CM),
        (15.0, 35.0, TABLE_Z_CM),
    ]
    poly = []
    for corner in corners_3d:
        proj = project_point(cam, corner)
        if proj is not None:
            poly.append((proj[0], proj[1]))
    if len(poly) >= 3:
        draw.polygon(poly, fill=(208, 198, 182), outline=(145, 134, 118))

    def _draw_disk(center_3d: tuple[float, float, float], radius_cm: float, fill: tuple[int, int, int], outline: tuple[int, int, int]) -> None:
        proj = project_point(cam, center_3d)
        if proj is None:
            return
        u, v, depth = proj
        px_r = max(4.0, cam.fx * radius_cm / depth)
        draw.ellipse((u - px_r, v - px_r, u + px_r, v + px_r), fill=fill, outline=outline, width=2)

    # Draw target plate/bin, cube, and (in fixed external views) fingertip marker.
    _draw_disk(target_pos, 6.0, target_color, (35, 65, 120))
    _draw_disk(cube_pos, CUBE_HALF_CM, (212, 58, 52), (120, 24, 20))
    if cam.name.lower() != "wrist":
        tip_color = (45, 48, 54) if gripper_open else (20, 140, 82)
        _draw_disk(fingertip_pos, 1.8, tip_color, (255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@dataclass
class TabletopEpisode:
    """State of one concurrent tabletop manipulation episode."""

    episode_id: str
    spec: str
    task_text: str
    seed: int
    max_turns: int
    cube_pos: list[float]
    target_pos: list[float]
    fingertip: list[float] = field(default_factory=lambda: list(HOME_POS_CM))
    pitch_preset: str = "down"
    yaw_deg: float = 0.0
    gripper_open: bool = True
    holding_cube: bool = False
    turn: int = 1
    notes: str = ""
    history: list[str] = field(default_factory=list)
    last_feedback: list[str] = field(default_factory=list)

    def cameras(self) -> list[CameraCalibration]:
        front_eye = (118.0, 0.0, 68.0)
        front_cam = CameraCalibration(
            name="front",
            width=IMG_SIZE,
            height=IMG_SIZE,
            fx=420.0,
            fy=420.0,
            cx=IMG_SIZE / 2.0,
            cy=IMG_SIZE / 2.0,
            position_cm=front_eye,
            rotation_wc=_look_at_rotation(front_eye, (45.0, 0.0, 4.0)),
        )
        wrist_eye = (self.fingertip[0] - 4.0, self.fingertip[1], self.fingertip[2] + 6.0)
        wrist_target = (self.fingertip[0], self.fingertip[1], max(TABLE_Z_CM, self.fingertip[2] - 18.0))
        wrist_cam = CameraCalibration(
            name="wrist",
            width=IMG_SIZE,
            height=IMG_SIZE,
            fx=280.0,
            fy=280.0,
            cx=IMG_SIZE / 2.0,
            cy=IMG_SIZE / 2.0,
            position_cm=wrist_eye,
            rotation_wc=_look_at_rotation(wrist_eye, wrist_target, up_hint=(1.0, 0.0, 0.0)),
        )
        return [front_cam, wrist_cam]

    def check_success(self) -> bool:
        """Binary physical success predicate: cube released and resting on target."""
        if self.holding_cube:
            return False
        dx = self.cube_pos[0] - self.target_pos[0]
        dy = self.cube_pos[1] - self.target_pos[1]
        horiz = math.hypot(dx, dy)
        return horiz <= PLACE_RADIUS_CM and self.cube_pos[2] <= TABLE_Z_CM + CUBE_HALF_CM + 1.5

    def render_observation(self, *, include_system: bool = False) -> dict[str, Any]:
        front_cam, wrist_cam = self.cameras()
        target_color = (72, 128, 214) if self.spec == "place_cube_on_plate" else (68, 168, 108)
        frames = [
            base64.b64encode(
                _render_view_jpeg_bytes(
                    cam,
                    cube_pos=tuple(self.cube_pos),
                    target_pos=tuple(self.target_pos),
                    fingertip_pos=tuple(self.fingertip),
                    gripper_open=self.gripper_open,
                    target_color=target_color,
                )
            ).decode("ascii")
            for cam in (front_cam, wrist_cam)
        ]
        yaw_rad = math.radians(self.yaw_deg)
        finger_axis = (-math.sin(yaw_rad), math.cos(yaw_rad), 0.0)
        opening = 8.0 if self.gripper_open else (5.0 if self.holding_cube else 0.2)
        user_text = format_observation_text(
            task=self.task_text,
            turn=self.turn,
            max_turns=self.max_turns,
            fingertip_cm=tuple(self.fingertip),
            gripper_opening_cm=opening,
            approach_preset=self.pitch_preset,
            finger_axis=finger_axis,
            cameras=[wrist_cam],
            feedback=self.last_feedback,
            history=self.history[-6:],
            notes=self.notes,
        )
        payload: dict[str, Any] = {
            "episode_id": self.episode_id,
            "turn": self.turn,
            "user_text": user_text,
            "images": frames,
            "image_names": ["front.jpg", "wrist.jpg"],
        }
        if include_system:
            payload["system"] = build_system_prompt(
                front_cam,
                table_z_cm=TABLE_Z_CM,
                robot_description="one single-arm 6-DoF tabletop manipulator with a parallel-jaw gripper (max opening 8.0 cm).",
            )
        return payload

    def _apply_move(self, dx: float, dy: float, dz: float) -> tuple[bool, str]:
        nx = self.fingertip[0] + dx
        ny = self.fingertip[1] + dy
        nz = self.fingertip[2] + dz
        (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = WORKSPACE_BOUNDS_CM
        if not (x_lo <= nx <= x_hi and y_lo <= ny <= y_hi and z_lo <= nz <= z_hi):
            return False, f"workspace_limit: target ({nx:.1f}, {ny:.1f}, {nz:.1f}) outside reachable bounds"
        self.fingertip = [nx, ny, nz]
        if self.holding_cube:
            self.cube_pos = [nx, ny, max(TABLE_Z_CM + CUBE_HALF_CM, nz - 1.0)]
        return True, f"ok -> fingertip=({nx:.1f}, {ny:.1f}, {nz:.1f})"

    def _execute_command(self, cmd: PrimitiveCommand) -> tuple[bool, str, bool]:
        if cmd.op == "move":
            ok, msg = self._apply_move(float(cmd.args[0]), float(cmd.args[1]), float(cmd.args[2]))
            return ok, msg, False
        if cmd.op == "move_axis":
            axis, dist = str(cmd.args[0]), float(cmd.args[1])
            delta = {"x": (dist, 0.0, 0.0), "y": (0.0, dist, 0.0), "z": (0.0, 0.0, dist)}[axis]
            ok, msg = self._apply_move(*delta)
            return ok, msg, False
        if cmd.op == "rotate":
            axis, angle = str(cmd.args[0]), float(cmd.args[1])
            if axis == "yaw":
                self.yaw_deg = (self.yaw_deg + angle) % 360.0
            return True, f"ok -> rotated {axis} {angle:+.1f} deg", False
        if cmd.op == "point":
            self.pitch_preset = str(cmd.args[0])
            return True, f"ok -> pitch={self.pitch_preset}", False
        if cmd.op == "gripper":
            action = cmd.args[0]
            closing = action == "close" or (isinstance(action, float) and action < 0.5)
            if closing:
                self.gripper_open = False
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(self.fingertip, self.cube_pos)))
                if dist <= GRASP_RADIUS_CM:
                    self.holding_cube = True
                    return True, "ok -> grasped cube (opening=5.0 cm)", False
                self.holding_cube = False
                return True, "ok -> closed empty (opening=0.2 cm)", False
            self.gripper_open = True
            if self.holding_cube:
                self.holding_cube = False
                self.cube_pos[2] = TABLE_Z_CM + CUBE_HALF_CM
                return True, f"ok -> released cube at ({self.cube_pos[0]:.1f}, {self.cube_pos[1]:.1f})", False
            return True, "ok -> gripper open (opening=8.0 cm)", False
        if cmd.op == "home":
            self.fingertip = list(HOME_POS_CM)
            self.pitch_preset = "down"
            if self.holding_cube:
                self.cube_pos = [self.fingertip[0], self.fingertip[1], self.fingertip[2] - 1.0]
            return True, "ok -> returned home", False
        if cmd.op == "wait":
            return True, "ok -> settled", False
        if cmd.op == "done":
            return True, "ok -> declared done", True
        return False, f"unsupported command: {cmd.op}", False

    def step(self, reply: str) -> dict[str, Any]:
        parsed, error = validate_reply(reply)
        if error is not None or parsed is None:
            self.last_feedback = [f"FORMAT_ERROR: {error}"]
            self.history.append(f"t{self.turn}: format_error")
            if self.turn >= self.max_turns:
                return {"done": True, "outcome": "failure", "info": {"error": error}}
            self.turn += 1
            obs = self.render_observation(include_system=False)
            obs["done"] = False
            return obs

        self.notes = parsed.notes
        feedback: list[str] = []
        declared_done = False
        stopped = False
        executed = []
        for cmd in parsed.commands:
            label = format_command(cmd)
            if stopped:
                feedback.append(f"SKIPPED ({label})")
                continue
            ok, msg, is_done = self._execute_command(cmd)
            status = "OK" if ok else "FAILED"
            feedback.append(f"{status} ({label}) - {msg}")
            executed.append(f"{label} -> {'ok' if ok else 'failed'}")
            if not ok:
                stopped = True
            if is_done:
                declared_done = True
                break

        opening = 8.0 if self.gripper_open else (5.0 if self.holding_cube else 0.2)
        self.last_feedback = feedback
        self.history.append(
            f"turn {self.turn}: "
            + "; ".join(executed)
            + f" | after: tip@({self.fingertip[0]:.0f}, {self.fingertip[1]:.0f}, {self.fingertip[2]:.0f}) "
            + f"opening {opening:.1f} cm"
        )

        if self.check_success():
            return {"done": True, "outcome": "success", "info": {"feedback": feedback}}
        if declared_done or self.turn >= self.max_turns:
            return {"done": True, "outcome": "failure", "info": {"feedback": feedback}}

        self.turn += 1
        obs = self.render_observation(include_system=False)
        obs["done"] = False
        return obs


class _EpisodeNotFoundError(KeyError):
    pass


class _CapacityFullError(RuntimeError):
    pass


class TabletopSimManager:
    """Thread-safe manager serving concurrent RoMA tabletop episodes."""

    def __init__(self, *, max_episodes: int = 0) -> None:
        self._episodes: dict[str, TabletopEpisode] = {}
        self._lock = Lock()
        self.max_episodes = max(0, int(max_episodes))

    def active_count(self) -> int:
        with self._lock:
            return len(self._episodes)

    def reset(self, body: dict[str, Any]) -> dict[str, Any]:
        spec = body.get("spec")
        if spec not in TASK_SPECS:
            raise ValueError(f"Unknown task spec {spec!r}; supported specs: {sorted(TASK_SPECS)}")
        seed = int(body["seed"])
        max_turns = int(body.get("max_turns", 40))
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")

        rng = random.Random(f"{spec}:{seed}")
        cube_x = round(rng.uniform(34.0, 54.0), 1)
        cube_y = round(rng.uniform(-16.0, -4.0), 1)
        target_x = round(rng.uniform(34.0, 54.0), 1)
        target_y = round(rng.uniform(6.0, 18.0), 1)

        ep_id = uuid4().hex
        episode = TabletopEpisode(
            episode_id=ep_id,
            spec=spec,
            task_text=TASK_SPECS[spec],
            seed=seed,
            max_turns=max_turns,
            cube_pos=[cube_x, cube_y, TABLE_Z_CM + CUBE_HALF_CM],
            target_pos=[target_x, target_y, TABLE_Z_CM],
        )
        with self._lock:
            if self.max_episodes > 0 and len(self._episodes) >= self.max_episodes:
                raise _CapacityFullError("Server at max_episodes capacity")
            self._episodes[ep_id] = episode
        return episode.render_observation(include_system=True)

    def step(self, body: dict[str, Any]) -> dict[str, Any]:
        ep_id = body["episode_id"]
        reply = body["reply"]
        with self._lock:
            episode = self._episodes.get(ep_id)
            if episode is None:
                raise _EpisodeNotFoundError(f"Unknown episode_id: {ep_id}")
            return episode.step(reply)

    def keepalive(self, body: dict[str, Any]) -> dict[str, Any]:
        ep_id = body["episode_id"]
        with self._lock:
            if ep_id not in self._episodes:
                raise _EpisodeNotFoundError(f"Unknown episode_id: {ep_id}")
        return {"ok": True}

    def close(self, body: dict[str, Any]) -> dict[str, Any]:
        ep_id = body["episode_id"]
        with self._lock:
            self._episodes.pop(ep_id, None)
        return {}


def make_handler(manager: TabletopSimManager) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {"status": "ok", "specs": sorted(TASK_SPECS), "active_episodes": manager.active_count()},
                )
                return
            self._send_json(404, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/reset":
                    result = manager.reset(body)
                elif self.path == "/step":
                    result = manager.step(body)
                elif self.path == "/keepalive":
                    result = manager.keepalive(body)
                elif self.path == "/close":
                    result = manager.close(body)
                else:
                    self._send_json(404, {"error": f"Unknown route: {self.path}"})
                    return
            except _CapacityFullError as exc:
                self._send_json(429, {"error": str(exc), "retryable": True})
                return
            except _EpisodeNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, result)

    return Handler


class _DualStackHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        super().__init__(server_address, handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RoMA reference HTTP tabletop simulator.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use '::' for dual-stack/IPv6)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-episodes", type=int, default=0, help="Maximum concurrent episodes (0 = unlimited)")
    parser.add_argument("--export-sample-images", type=Path, default=None, help="Write sample front/wrist JPEGs and exit")
    args = parser.parse_args()

    manager = TabletopSimManager(max_episodes=args.max_episodes)
    if args.export_sample_images is not None:
        obs = manager.reset({"spec": "place_cube_on_plate", "seed": 1, "max_turns": 20})
        args.export_sample_images.mkdir(parents=True, exist_ok=True)
        (args.export_sample_images / "front_sample.jpg").write_bytes(base64.b64decode(obs["images"][0]))
        (args.export_sample_images / "wrist_sample.jpg").write_bytes(base64.b64decode(obs["images"][1]))
        (args.export_sample_images / "sample_system.txt").write_text(obs["system"], encoding="utf-8")
        (args.export_sample_images / "sample_observation.txt").write_text(obs["user_text"] + "\n", encoding="utf-8")
        manager.close({"episode_id": obs["episode_id"]})
        print(f"Wrote sample images and prompt files to {args.export_sample_images}")
        return

    server = _DualStackHTTPServer((args.host, args.port), make_handler(manager))
    host_display = f"[{args.host}]" if ":" in args.host and not args.host.startswith("[") else args.host
    print(f"RoMA reference simulator listening on http://{host_display}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
