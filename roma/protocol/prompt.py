"""Unified prompt, observation, and multimodal message formatting for RoMA.

Every path (inference client, SFT dataset validation, and RL agent loop) uses
these helpers so image ordering and newline boundaries stay identical across
training and deployment: text first, followed by ordered camera views separated
by newlines (``<user_text>\\n<image>\\n<image>``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

DEFAULT_SYSTEM_PROMPT = """\
You are a closed-loop robotic manipulation policy operating in the robot base frame
(+x forward, +y left, +z up; displacements in cm, wrist rotations in degrees).

Each turn gives the task instruction, calibrated front and wrist RGB camera images
(384x384 px), robot proprioception (fingertip position, approach and finger axes,
and gripper opening), previous execution feedback, and your previous NOTES.

Ground target pixels (u, v) in the images and resolve 3D coordinates via calibrated
camera rays p = C + lambda * R * K^-1 [u, v, 1]^T intersected with support planes
or triangulated across views.

Reply with three sections:
<think>
Your visual grounding, calibrated ray arithmetic, clearance checks, and action plan.
</think>

NOTES:
Concise persistent state (target coordinates, verified outcomes, next subgoal).
COMMANDS:
One primitive command per line (1 to 4 commands executed sequentially):
- move dx dy dz
- move x|y|z d
- rotate yaw|pitch|roll angle
- point down|down15|down30|down45
- gripper open|close
- home
- wait
- done
"""

_PRESET_PITCH_DEG = {
    "down": 0.0,
    "down15": 15.0,
    "down30": 30.0,
    "down45": 45.0,
}


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole camera intrinsics and base-frame extrinsics for one view."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    position_cm: tuple[float, float, float]
    rotation_wc: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def approach_axis_from_preset(preset: str) -> tuple[float, float, float]:
    """Return a unit base-frame gripper approach vector for a pitch preset."""
    deg = _PRESET_PITCH_DEG.get(preset.lower(), 0.0)
    rad = math.radians(deg)
    return (math.sin(rad), 0.0, -math.cos(rad))


def format_camera_block(cam: CameraCalibration) -> str:
    """Render one camera calibration block matching the RoMA-27B text contract."""
    cx_w, cy_w, cz_w = cam.position_cm
    r0, r1, r2 = cam.rotation_wc
    right = (r0[0], r1[0], r2[0])
    down = (r0[1], r1[1], r2[1])
    view = (r0[2], r1[2], r2[2])
    focal = f"{cam.fx:.1f}" if abs(cam.fx - cam.fy) < 1e-3 else f"({cam.fx:.1f}, {cam.fy:.1f})"
    return (
        f"The camera is calibrated. Position: ({cx_w:.1f}, {cy_w:.1f}, {cz_w:.1f}) cm. "
        f"Axes as base-frame unit vectors: "
        f"image right (+u) = ({right[0]:.3f}, {right[1]:.3f}, {right[2]:.3f}), "
        f"image down (+v) = ({down[0]:.3f}, {down[1]:.3f}, {down[2]:.3f}), "
        f"viewing direction = ({view[0]:.3f}, {view[1]:.3f}, {view[2]:.3f}). "
        f"Intrinsics: focal length {focal} px, principal point ({cam.cx:.1f}, {cam.cy:.1f}); "
        f"the image is {cam.width}x{cam.height} px, u to the right and v down from the top-left corner. "
        f"The ray through pixel (u, v) has direction "
        f"viewing + (u - {cam.cx:.1f})/{cam.fx:.1f} * right + (v - {cam.cy:.1f})/{cam.fy:.1f} * down."
    )


def build_system_prompt(front_camera: CameraCalibration | None = None) -> str:
    """Build the RoMA system prompt, optionally embedding fixed front-camera calibration."""
    if front_camera is None:
        return DEFAULT_SYSTEM_PROMPT
    return (
        f"{DEFAULT_SYSTEM_PROMPT.rstrip()}\n\n"
        f"FRONT CAMERA CALIBRATION (fixed pose): {format_camera_block(front_camera)}\n"
    )


def format_observation_text(
    *,
    task: str,
    turn: int,
    max_turns: int,
    fingertip_cm: tuple[float, float, float],
    gripper_opening_cm: float,
    approach_preset: str = "down",
    approach_axis: tuple[float, float, float] | None = None,
    finger_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    cameras: Sequence[CameraCalibration] = (),
    feedback: Sequence[str] = (),
    history: Sequence[str] = (),
    notes: str = "",
) -> str:
    """Format a structured single-turn RoMA observation matching RoMA-27B's contract."""
    x, y, z = fingertip_cm
    ax, ay, az = approach_axis if approach_axis is not None else approach_axis_from_preset(approach_preset)
    fx, fy, fz = finger_axis

    blocks = [
        f"TASK: {task}",
        f"TURN {turn} of {max_turns}.",
    ]

    if feedback:
        fb_lines = ["RESULT OF YOUR LAST COMMANDS:"]
        for idx, item in enumerate(feedback, start=1):
            stripped = item.strip()
            if stripped.startswith("- "):
                fb_lines.append(stripped)
            else:
                fb_lines.append(f"- cmd {idx}: {stripped}")
        blocks.append("\n".join(fb_lines))

    blocks.append(
        "CURRENT STATE:\n"
        f"gripper position (fingertip centre) = ({x:.1f}, {y:.1f}, {z:.1f}) cm, "
        f"approach = ({ax:.2f}, {ay:.2f}, {az:.2f}), "
        f"finger axis = ({fx:.2f}, {fy:.2f}, {fz:.2f}), "
        f"opening = {gripper_opening_cm:.1f} cm"
    )

    for cam in cameras:
        if cam.name.lower() == "wrist":
            blocks.append(f"WRIST CAMERA CALIBRATION (current pose): {format_camera_block(cam)}")
        else:
            blocks.append(f"{cam.name.upper()} CAMERA CALIBRATION: {format_camera_block(cam)}")

    if notes.strip():
        blocks.append(
            "YOUR NOTES FROM PREVIOUS TURNS (you wrote these; rewrite them under NOTES):\n"
            + notes.strip()
        )

    if history:
        blocks.append("HISTORY OF YOUR COMMANDS AND THEIR OUTCOMES:\n" + "\n".join(history))

    return "\n\n".join(blocks)


def format_sft_user_content(user_text: str, num_images: int) -> str:
    """Format an ms-swift SFT user message with text before ordered ``<image>`` markers."""
    if num_images < 0:
        raise ValueError("num_images must be non-negative")
    if num_images == 0:
        return user_text
    return user_text + "\n" + "\n".join("<image>" for _ in range(num_images))


def build_openai_messages(system: str, user_text: str, image_urls: Sequence[str]) -> list[dict[str, Any]]:
    """Build OpenAI chat-completions messages matching training tokenization.

    Text appears first, followed by ``\\n`` before each ordered camera frame.
    """
    if not image_urls:
        user_content: Any = [{"type": "text", "text": user_text}]
    else:
        user_content = []
        for idx, url in enumerate(image_urls):
            user_content.append({"type": "text", "text": (user_text if idx == 0 else "") + "\n"})
            user_content.append({"type": "image_url", "image_url": {"url": url}})
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]


def build_verl_messages(system: str, user_text: str, base64_jpegs: Sequence[str]) -> list[dict[str, Any]]:
    """Build veRL multimodal messages with exact parity to ``build_openai_messages``."""
    if not base64_jpegs:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    else:
        user_content = []
        for idx, frame in enumerate(base64_jpegs):
            url = frame if frame.startswith("data:") else "data:image/jpeg;base64," + frame
            user_content.append({"type": "text", "text": (user_text if idx == 0 else "") + "\n"})
            user_content.append({"type": "image", "image": url})
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
