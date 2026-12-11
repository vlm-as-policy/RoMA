"""RoMA SAPIEN prompt formatting and camera calibration helpers.

Reuses the shared stdlib command grammar and reply parser from ``roma.protocol``
so ``PrimitiveCommand`` and ``ParsedReply`` have a single canonical definition
across inference, SFT, RL, and SAPIEN simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from roma.protocol.actions import (
    GRIPPER_STATES,
    MAX_COMMANDS_PER_TURN,
    POINT_PRESETS,
    ROTATION_AXES,
    TRANSLATION_AXES,
    PrimitiveCommand,
    format_command,
    parse_command,
    parse_commands,
)
from roma.protocol.reply import ParsedReply, parse_reply, split_think, validate_reply

MAX_MOVE_CM = 20.0

__all__ = [
    "MAX_COMMANDS_PER_TURN",
    "MAX_MOVE_CM",
    "TRANSLATION_AXES",
    "ROTATION_AXES",
    "POINT_PRESETS",
    "GRIPPER_STATES",
    "CameraCalibration",
    "PrimitiveCommand",
    "ParsedReply",
    "parse_command",
    "format_command",
    "parse_commands",
    "split_think",
    "parse_reply",
    "validate_reply",
    "format_camera_block",
    "build_system_prompt",
    "format_result_line",
    "format_history_line",
    "format_turn_prompt",
]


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
    right: tuple[float, float, float]
    down: tuple[float, float, float]
    viewing: tuple[float, float, float]


def _nz(val: float) -> float:
    return 0.0 if abs(float(val)) < 1e-12 else float(val)


def format_camera_block(cam: CameraCalibration) -> str:
    """Render one camera calibration block matching the RoMA-27B text contract."""
    cx_w, cy_w, cz_w = (_nz(v) for v in cam.position_cm)
    right = (_nz(cam.right[0]), _nz(cam.right[1]), _nz(cam.right[2]))
    down = (_nz(cam.down[0]), _nz(cam.down[1]), _nz(cam.down[2]))
    view = (_nz(cam.viewing[0]), _nz(cam.viewing[1]), _nz(cam.viewing[2]))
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


_ROBOT_LABELS = {
    "franka": (
        "one Franka Emika Panda arm (7-DoF, two-finger parallel gripper that opens to about {open_cm:.0f} cm)"
    ),
    "piper_pika": (
        "one AgileX PiPER arm with a Pika gripper (6-DoF, two-finger parallel gripper that opens to about {open_cm:.0f} cm)"
    ),
    "piper": (
        "one AgileX PiPER arm (6-DoF, two-finger parallel gripper that opens to about {open_cm:.0f} cm)"
    ),
}

_REACH_TABLE = {
    "franka": {
        "down": "15-75 cm at 2 cm above the table, 20-80 cm at 5 cm, 30-80 cm at 10 cm, 30-80 cm at 20 cm",
        "down45": "30-80 cm at 2 cm above the table, 30-80 cm at 5 cm, 30-85 cm at 10 cm, 35-85 cm at 20 cm",
        "forward": "10-45 cm at 2 cm above the table, 10-40 cm at 5 cm, 10-50 cm at 10 cm, 10-55 cm at 20 cm",
        "max": 90,
        "home_note": "fingers pointing down, about 31 cm in front of the base, 49 cm above the table",
        "orient": (
            "ORIENTATION BY DISTANCE (measured; fingertips 2-10 cm above the table; the reliable range):\n"
            "- down 30-75 cm, down15 40-80 cm, down30 30-80 cm, down45 30-80 cm, "
            "down60 10-85 cm for some directions only (~69%), down75 20-40 cm, forward 10-40 cm. "
            "Farther objects need more tilt.\n"
            "- 20 cm above the table: down 30-80 cm, down15 35-80 cm, down30 35-85 cm, down45 35-85 cm, "
            "down60 35-85 cm, down75 35-85 cm, forward 10-55 cm.\n"
            "- 'rotate yaw' (5 cm above the table): down up to +-150 deg (15-80 cm); down30 up to +-150 deg (10-70 cm); "
            "down45 up to +-150 deg (10-65 cm); down60 up to +-150 deg (10-60 cm); forward up to +-150 deg (10-50 cm).\n"
        ),
    },
    "piper_pika": {
        "down": "20-55 cm at 2-10 cm above the table, 20-58 cm at 20 cm",
        "down45": "22-68 cm at 2-10 cm above the table, 22-70 cm at 20 cm",
        "forward": "24-75 cm at 5-20 cm above the table",
        "max": 78,
        "home_note": "the arm folded, fingers level and pointing forward",
        "orient": (
            "ORIENTATION BY DISTANCE (fingertips 2-15 cm above the table):\n"
            "- Closer objects (20-50 cm): down, down15, down30, down45 are reliable; "
            "farther objects (50-72 cm) need more forward tilt (down45 to forward).\n"
        ),
    },
    "piper": {
        "down": "20-52 cm at 2-10 cm above the table, 20-55 cm at 20 cm",
        "down45": "22-62 cm at 2-10 cm above the table, 22-65 cm at 20 cm",
        "forward": "22-68 cm at 5-20 cm above the table",
        "max": 72,
        "home_note": "fingers tilted 45 deg forward, about 25 cm in front of the base, 20 cm above the table",
        "orient": "",
    },
}


def build_system_prompt(
    *,
    embodiment: str,
    open_cm: float,
    table_z_cm: float,
    front_camera: CameraCalibration | None,
    side_camera: CameraCalibration | None = None,
    max_commands: int = MAX_COMMANDS_PER_TURN,
    allow_done: bool = True,
) -> str:
    """Build the RoMA system prompt matching RoMA-27B's calibrated prompt contract."""
    robot_desc = _ROBOT_LABELS.get(
        embodiment,
        f"one robot arm (two-finger parallel gripper that opens to about {open_cm:.0f} cm)",
    ).format(open_cm=open_cm)
    reach = _REACH_TABLE.get(embodiment, _REACH_TABLE["franka"])
    z_min = float(table_z_cm) + 1.0

    sections = [
        "You are the controller of a robot in a physics simulator. You receive calibrated camera images "
        "and the robot state, and you reply with a few discrete commands that are executed in order. "
        "Then you get new images.",
        f"ROBOT: {robot_desc} mounted at the back edge of the table. It reaches forward over the table. "
        "It has ONE arm, so commands have no 'left'/'right' prefix.",
        (
            "COORDINATE FRAME: the robot's base frame, units are centimetres. "
            "The origin is the base of the arm; +x = forward, away from the robot; "
            "+y = to the robot's LEFT; +z = up. Words like left, right, in front of and behind "
            "in the task are meant from the ROBOT's point of view: left = +y, right = -y, "
            "in front of / farther = +x, behind / nearer = -x. "
            f"The table top is at z = {table_z_cm:.1f}. "
            f"Objects on the table have their base at z ~ {table_z_cm:.1f}."
        ),
        (
            "REACH (measured for this arm; horizontal distance of the fingertip centre from the base axis):\n"
            f"- fingers pointing down (point down): {reach['down']}\n"
            f"- fingers tilted 45 deg forward (point down45): {reach['down45']}\n"
            f"- fingers pointing forward (point forward): {reach['forward']}\n"
            f"{reach['orient']}Nothing is reachable farther than about {reach['max']:.0f} cm from the base axis. "
            "A motion whose target cannot be reached, or that stops before its target, FAILS and the result line "
            "gives the cause: 'out of reach (N cm beyond reach)', 'no joint solution for this gripper orientation' "
            "(turn the gripper with 'rotate yaw' and try again), 'no path (blocked by the table or the arm)', "
            "'would turn the wrist N deg', 'wrist joint limit (turn the other way, or home first)', or "
            "'stopped N cm short' (something was in the way; the images tell what)."
        ),
        (
            "FAILURES: when a command FAILS, the remaining commands of that turn are NOT executed; "
            "their result lines say SKIPPED. Check the cause, then send the corrected commands next turn."
        ),
    ]

    cam_lines = ["CAMERAS:"]
    if front_camera is not None:
        cam_lines.append(
            "- front: a fixed camera in front of the robot looking back at it, so the robot is near the TOP "
            "of the image, +x points roughly DOWN the image (towards the camera) and +y roughly RIGHT. "
            "Its calibration is below."
        )
    else:
        cam_lines.append("- front: a fixed camera in front of the robot looking back at it. Its calibration is provided when available.")
    if side_camera is not None:
        cam_lines.append("- side: a fixed camera to the side of the table. Its calibration is below.")
    cam_lines.append(
        "- wrist: a camera on the hand looking along the fingers. It moves with the hand; "
        "its calibration for the current pose is given every turn."
    )
    cam_lines.append(
        "The images carry no drawn aids: the gripper and the fingertip centre are not marked and there is no grid "
        "on the table. Pixel coordinates: u = column from the left edge, v = row from the top edge. "
        "Relate what you see to 3D positions through the camera calibrations and the reported gripper position."
    )
    if front_camera is not None:
        cam_lines.append(f"FRONT CAMERA CALIBRATION: {format_camera_block(front_camera)}")
    if side_camera is not None:
        cam_lines.append(f"SIDE CAMERA CALIBRATION: {format_camera_block(side_camera)}")
    sections.append("\n".join(cam_lines))

    sections.append(
        "GRIPPER: 'gripper position' is the FINGERTIP CENTRE; every move/rotate acts on that point. "
        "'approach' is the unit vector the fingers point along, 'finger axis' is the direction the fingers "
        f"close along. 'opening' is the distance between the fingers in cm (0 = closed, about {open_cm:.0f} = fully open). "
        "After a close, an opening below 0.3 cm means nothing or only something very thin is held - look at the "
        "wrist view to tell which; a larger opening is about the width of what is held."
    )

    grammar_lines = [
        "Command grammar (one command per line):",
        "  move <dx> <dy> <dz>           move the fingertip centre in a straight line by that offset (cm, base frame), keeping the orientation. Use it for long moves, e.g. move +12 -4 +0.",
        f"  move <x|y|z> <cm>             translate the fingertip centre along one axis, |cm| <= {MAX_MOVE_CM:.0f}. Use it for fine corrections.",
        "  rotate <roll|pitch|yaw> <deg> rotate the gripper about a base axis (roll = x, pitch = y, yaw = z) through the fingertip centre; <deg> is a signed multiple of 15 up to 90.",
        "  point down|down15|down30|down45|down60|down75|forward",
        "                                snap to a preset orientation: fingers straight down, tilted 15..75 deg forward (+x), or pointing +x. Then 'rotate yaw' spins the finger axis.",
        "  gripper open|close            open or close the fingers (also accepts a number 0..1, 1 = open).",
        f"  home                          move the arm joints back to their start angles ({reach['home_note']}); this also untwists a wrist that a rotation left at its joint limit.",
        "  wait                          let physics settle for a moment.",
    ]
    if allow_done:
        grammar_lines.append(
            "  done                          declare the task complete (or impossible) and stop."
        )
    sections.append("\n".join(grammar_lines))

    done_tip = (
        "- The episode ends automatically as soon as the task checker registers success, so as long as you keep "
        "receiving turns the task is NOT complete. Only send 'done' if you are sure nothing more can be done."
        if allow_done
        else "- The episode ends automatically as soon as the task is achieved; while it goes on the task is not achieved yet: keep working on what is missing."
    )
    sections.append(
        "\n".join(
            [
                "TIPS:",
                "- Plan: point the gripper down (or down45 for objects farther away), move to a point ~10 cm above the grasp point, align x/y in the front view and then in the wrist view, turn the finger axis across the narrow side of the object ('rotate yaw'), descend, close, check the result line, lift ~10 cm, carry at a safe height, descend over the target, open.",
                f"- Small objects are grasped with the fingertip centre 2-4 cm above the table top or at about the middle of the object's height; never send the fingertips below z = {z_min:.1f}.",
                f"- The gripper opens to only about {open_cm:.0f} cm: grasp objects across a side narrower than that.",
                "- Before closing, check the wrist view: the object must sit where the fingertip centre is in the wrist image, with its narrow side along the finger axis. After an empty close, open, lift 3 cm, re-align by the offset you see, and try again; never close twice at the same spot.",
                "- Keep sideways (x/y) moves at a safe height above other objects; sweeping low knocks things over.",
                "- Placing needs the same alignment as grasping: bring the HELD OBJECT over the exact target spot before opening, and lower it close to the support first; dropping from high tips objects over.",
                done_tip,
                "- Ground every decision in evidence: before moving to a new place, localize the target from the images through the camera calibration; before closing or releasing, look at the wrist view and say what you see there; after each command, judge its effect from the result line and the new images, not from what you intended.",
                "- When the images do not settle a question - which of several similar objects is the one the task names, an edge, exactly where an object meets the table - move the arm so that the wrist camera sees it from closer or from another side, instead of guessing.",
                "- Keep an explicit tally in NOTES of what you set out to do, whether the result lines and the images confirmed it, and what remains.",
            ]
        )
    )

    sections.append(
        "RESPONSE FORMAT: every turn, first think inside <think> and </think>, then write two sections:\n"
        "<think>\n"
        "<your reasoning for this turn>\n"
        "</think>\n"
        "NOTES:\n"
        "<rewrite your running notes: achieved, learned, remaining; under 120 words. They are shown to you next turn.>\n"
        "COMMANDS:\n"
        f"<one command per line, 1 to {max_commands}, executed in order>\n"
        "No JSON. Each section header starts its own line."
    )

    return "\n\n".join(sections) + "\n"


def format_result_line(index: int, fb: Mapping[str, Any]) -> str:
    if fb.get("skipped"):
        return f"- cmd {index}: SKIPPED ({fb['command']}; an earlier command failed)"
    if fb.get("ok"):
        note = fb.get("note")
        return f"- cmd {index}: OK ({fb['command']})" + (f" - {note}" if note else "")
    return f"- cmd {index}: FAILED: {fb.get('note', 'failed')} ({fb['command']})"


def format_history_line(turn: int, feedback: Sequence[Mapping[str, Any]], state_after: Mapping[str, Any]) -> str:
    parts = []
    for fb in feedback:
        if fb.get("skipped"):
            parts.append(f"{fb['command']} -> skipped")
        else:
            parts.append(f"{fb['command']} -> {'ok' if fb.get('ok') else 'FAILED'}")
    coords = ", ".join(str(round(float(v))) for v in state_after["pos"])
    opening = float(state_after["opening_cm"])
    return f"turn {int(turn)}: " + "; ".join(parts) + f" | after: tip@({coords}) opening {opening:.1f} cm"


def format_turn_prompt(
    *,
    task: str,
    turn: int,
    max_turns: int,
    state: Mapping[str, Any],
    steps_used: int,
    wrist_camera: CameraCalibration | None,
    last_feedback: Sequence[Mapping[str, Any]] = (),
    notes: str = "",
    history: Sequence[str] = (),
    image_labels: Sequence[str] = ("front", "wrist"),
) -> str:
    """Format one single-turn RoMA user prompt."""
    x, y, z = (_nz(v) for v in state["pos"])
    ax, ay, az = (_nz(v) for v in state["approach"])
    fx, fy, fz = (_nz(v) for v in state["finger_axis"])
    opening = _nz(state["opening_cm"])

    blocks = [
        f"TASK: {task}",
        f"TURN {int(turn)} of {int(max_turns)}.",
    ]
    if last_feedback:
        fb_lines = ["RESULT OF YOUR LAST COMMANDS:"]
        for idx, fb in enumerate(last_feedback, start=1):
            fb_lines.append(format_result_line(idx, fb))
        blocks.append("\n".join(fb_lines))

    blocks.append(
        "CURRENT STATE:\n"
        f"gripper position (fingertip centre) = ({x:.1f}, {y:.1f}, {z:.1f}) cm, "
        f"approach = ({ax:.2f}, {ay:.2f}, {az:.2f}), "
        f"finger axis = ({fx:.2f}, {fy:.2f}, {fz:.2f}), "
        f"opening = {opening:.1f} cm\n"
        f"steps used: {int(steps_used)}"
    )

    if wrist_camera is not None:
        blocks.append(
            f"WRIST CAMERA CALIBRATION (current pose): {format_camera_block(wrist_camera)}"
        )

    if notes.strip():
        blocks.append(
            "YOUR NOTES FROM PREVIOUS TURNS (you wrote these; rewrite them under NOTES):\n"
            + notes.strip()
        )

    if history:
        blocks.append(
            "HISTORY OF YOUR COMMANDS AND THEIR OUTCOMES:\n" + "\n".join(list(history)[-8:])
        )

    if image_labels:
        blocks.append("IMAGES (view every one of them before replying): " + "; ".join(image_labels))

    return "\n\n".join(blocks)
