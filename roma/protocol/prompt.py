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

_PRESET_PITCH_DEG = {
    "down": 0.0,
    "down15": 15.0,
    "down30": 30.0,
    "down45": 45.0,
    "down60": 60.0,
    "down75": 75.0,
    "forward": 90.0,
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


def _nz(val: float) -> float:
    """Normalize negative zero so formatted coordinates never print ``-0.0``."""
    return 0.0 if abs(val) < 1e-12 else val


def format_camera_block(cam: CameraCalibration) -> str:
    """Render one camera calibration block matching the RoMA-27B text contract."""
    cx_w, cy_w, cz_w = (_nz(v) for v in cam.position_cm)
    r0, r1, r2 = cam.rotation_wc
    right = (_nz(r0[0]), _nz(r1[0]), _nz(r2[0]))
    down = (_nz(r0[1]), _nz(r1[1]), _nz(r2[1]))
    view = (_nz(r0[2]), _nz(r1[2]), _nz(r2[2]))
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


def build_system_prompt(
    front_camera: CameraCalibration | None = None,
    *,
    table_z_cm: float | None = None,
    robot_description: str | None = None,
    max_commands: int = 4,
    allow_done: bool = True,
) -> str:
    """Build the RoMA system prompt, optionally embedding fixed front-camera calibration."""
    if max_commands < 1:
        raise ValueError("max_commands must be >= 1")

    sections = [
        "You are a closed-loop robotic manipulation policy. You receive calibrated camera images "
        "and the robot state, and you reply with discrete commands that are executed in order. "
        "Then you get new images."
    ]

    if robot_description and robot_description.strip():
        sections.append(f"ROBOT: {robot_description.strip()}")

    coord_frame = (
        "COORDINATE FRAME: the robot's base frame, units are centimetres. "
        "The origin is the base of the arm; +x = forward, away from the robot; "
        "+y = to the robot's LEFT; +z = up. Words like left, right, in front of and behind "
        "in the task are meant from the ROBOT's point of view: left = +y, right = -y, "
        "in front of / farther = +x, behind / nearer = -x."
    )
    if table_z_cm is not None:
        coord_frame += (
            f" The table top is at z = {table_z_cm:.1f}. "
            f"Objects on the table have their base at z ~ {table_z_cm:.1f}."
        )
    sections.append(coord_frame)

    sections.append(
        "FAILURES: when a command FAILS, the remaining commands of that turn are NOT executed; "
        "their result lines say SKIPPED. Check the cause, then send the corrected commands next turn."
    )

    front_desc = (
        "a fixed camera in front of the robot looking back at it. Its calibration is below."
        if front_camera is not None
        else "a fixed camera in front of the robot looking back at it. Its calibration is provided when available."
    )
    cameras_block = (
        "CAMERAS:\n"
        f"- front: {front_desc}\n"
        "- wrist: a camera on the hand looking along the fingers. It moves with the hand; "
        "its calibration for the current pose is given every turn.\n"
        "Pixel coordinates: u = column from the left edge, v = row from the top edge. "
        "Relate what you see to 3D positions through the camera calibrations and the reported gripper position."
    )
    if front_camera is not None:
        cameras_block += f"\nFRONT CAMERA CALIBRATION: {format_camera_block(front_camera)}"
    sections.append(cameras_block)

    sections.append(
        "GRIPPER: 'gripper position' is the FINGERTIP CENTRE; every move/rotate acts on that point. "
        "'approach' is the unit vector the fingers point along, 'finger axis' is the direction the fingers "
        "close along. 'opening' is the distance between the fingers in cm (0 = closed)."
    )

    grammar_lines = [
        "Command grammar (one command per line):",
        "  move <dx> <dy> <dz>           move the fingertip centre in a straight line by that offset (cm, base frame), keeping the orientation.",
        "  move <x|y|z> <cm>             translate the fingertip centre along one axis (cm, base frame).",
        "  rotate <roll|pitch|yaw> <deg> rotate the gripper about a base axis (roll = x, pitch = y, yaw = z) through the fingertip centre (deg).",
        "  point down|down15|down30|down45|down60|down75|forward",
        "                                snap to a preset orientation: fingers straight down, tilted 15..75 deg forward (+x), or pointing +x.",
        "  gripper open|close            open or close the fingers (also accepts a number 0..1, 1 = open).",
        "  home                          move the arm joints back to the neutral start pose.",
        "  wait                          let physics settle for a moment.",
    ]
    if allow_done:
        grammar_lines.append("  done                          declare the task complete (or impossible) and stop.")
    sections.append("\n".join(grammar_lines))

    sections.append(
        "RESPONSE FORMAT: every turn, first think inside <think> and </think>, then write two sections:\n"
        "<think>\n"
        "<your visual grounding, calibrated ray arithmetic, clearance checks, and action plan>\n"
        "</think>\n"
        "NOTES:\n"
        "<concise persistent state carried to the next turn>\n"
        "COMMANDS:\n"
        f"<one command per line, 1 to {max_commands}, executed in order>\n"
        "No JSON. Each section header starts its own line."
    )

    return "\n\n".join(sections) + "\n"


DEFAULT_SYSTEM_PROMPT = build_system_prompt()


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
    x, y, z = (_nz(v) for v in fingertip_cm)
    ax, ay, az = (_nz(v) for v in (approach_axis if approach_axis is not None else approach_axis_from_preset(approach_preset)))
    fx, fy, fz = (_nz(v) for v in finger_axis)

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
