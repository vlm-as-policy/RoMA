"""Pure-Python protocol, prompt builders, parser, and metrics for RoboLab-120 evaluation.

Implements the clean zero-shot RoboLab-120 (DROID Franka Panda + Robotiq 2F-85)
prompt contract, command grammar, move coalescing, task-table utilities, and
difficulty-stratified scoring — with zero runtime dependencies on Isaac Sim,
RoboLab, NumPy, or PyTorch.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from roma.protocol.reply import split_think

# (crop_x0, crop_y0, crop_w, crop_h, scale, pad_y) applied to 1280x720 RGB renders -> 384x384.
IMAGE_SIZE = 384
OVER_SHOULDER_CROP: tuple[int, int, int, int, float, int] = (280, 0, 720, 720, 384 / 720, 0)
WRIST_WIDE_CROP: tuple[int, int, int, int, float, int] = (254, 0, 960, 720, 0.4, 48)

MAX_COMMANDS = 4
OPEN_CM_DEFAULT = 8.5
EMPTY_CM_DEFAULT = 1.0
MAX_MOVE_CM_DEFAULT = 20.0
TABLE_MIN_ABOVE_CM = 2.0

PRESETS: tuple[str, ...] = ("down", "down15", "down30", "down45", "down60", "down75", "forward")
ROBOLAB_DIFFICULTIES: tuple[str, ...] = ("simple", "moderate", "complex")

_HEAD_RE = re.compile(r"^\s*(REASONING|NOTES|COMMANDS)\s*:\s*(.*)$", re.I)
_NUM_RE = r"([+-]?\d+(?:\.\d*)?|[+-]?\.\d+)"

SYSTEM_TEMPLATE = """You are the controller of a robot in a physics simulator. You receive camera images and the robot state, and you reply with a few discrete commands that are executed in order. Then you get new images.

ROBOT: one Franka Panda arm with a Robotiq 2F-85 gripper (7-DoF arm, two-finger parallel gripper that opens to about {open_cm:.1f} cm) mounted at the back edge of the table. It reaches forward over the table. It has ONE arm, so commands have no 'left'/'right' prefix.

COORDINATE FRAME: the robot's base frame, units are centimetres. The origin is the base of the arm; +x = forward, away from the robot; +y = to the robot's LEFT; +z = up. Words like left, right, in front of and behind in the task are meant from the ROBOT's point of view: left = +y, right = -y. 'In front of' an object means nearer the robot (-x); 'behind' an object means farther from the robot (+x). The table top is at z = {table_z:.1f}. Objects on the table have their base at z ~ {table_z:.1f}.

REACH (for this arm; horizontal distance of the fingertip centre from the base axis):
- fingers pointing down (point down): 30-79 cm from 2 to 5 cm above the table, 30-81 cm at 10 cm, 30-79 cm at 20 cm. Nearer than 30 cm the arm cannot fold far enough to bring straight-down fingers to the table (at 26 cm they stop 15 cm above it, at 22 cm 22 cm above it): there, tilt the fingers back towards the robot first ('rotate pitch +15' reaches the table from 22 cm outwards; '+30' also works)
- fingers tilted 45 deg forward (point down45): 18-85 cm from 2 to 20 cm above the table (14-85 cm at 10 cm)
- fingers pointing forward (point forward): 22-43 cm at 2 cm above the table, 22-85 cm from 5 to 20 cm
ORIENTATION BY DISTANCE (fingertips 2-10 cm above the table; the reliable range):
- down 30-80 cm; down15 and down30 30-85 cm; down45 to forward 30-85 cm. Nearer than 30 cm use 'point down' followed by 'rotate pitch +15' (fingers tilted back towards the robot).
- 20 cm above the table: down 30-80 cm; down15 / down30 20-85 cm; down45 to forward 30-85 cm.
- With the fingers pointing straight down, 'rotate yaw' turns the finger axis to any angle from 20 to 80 cm (not nearer). With a TILTED gripper, 'rotate yaw' also swings where the fingers point: down15 to down45 turn up to about +-90 deg from 30 to 70 cm and about +-30 deg beyond 80 cm; with down60 to forward only small turns (+-15 deg) are reliable everywhere.
Nothing is reachable farther than about 85 cm from the base axis. A motion whose target cannot be reached, or that stops before its target, FAILS and the result line gives the cause: 'stopped N cm short' (the fingertip centre stopped N cm before its target: something was in the way, or the target is out of reach; the images tell what) or 'stopped N deg short of the orientation' (the gripper could not turn as far as asked there: the arm cannot reach that orientation at this place).

FAILURES: when a command FAILS, the remaining commands of that turn are NOT executed; their result lines say SKIPPED. Check the cause, then send the corrected commands next turn.

CAMERAS:
- over_shoulder: {front_desc} Its calibration is below.
- wrist: {wrist_desc} It moves with the hand; its calibration for the current pose is given every turn.
The images carry no drawn aids: the gripper and the fingertip centre are not marked and there is no grid on the table. Pixel coordinates: u = column from the left edge, v = row from the top edge. Relate what you see to positions through the camera calibrations and the reported gripper position.
{front_cal}

GRIPPER: 'gripper position' is the FINGERTIP CENTRE: the centre between the finger pads, which is where an object is gripped. The ends of the fingers reach about 2 cm beyond it, so with the gripper pointing down they are about 2 cm BELOW the reported z; the reported z is already the gripping height and nothing has to be added to it. Every move/rotate acts on that point. 'approach' is the unit vector the fingers point along, 'finger axis' is the direction the fingers close along. 'opening' is the distance between the finger pads in cm (0 = closed, about {open_cm:.1f} = fully open). After a close, an opening below {empty_cm:.1f} cm means nothing or only something very thin is held - look at the wrist view to tell which; a larger opening is about the width of what is held. A close holds until an open; if the fingers are blocked and cannot close, the gripper reopens automatically. Closing also draws the gripper back along its axis: with the gripper pointing down the reported z rises by about 1.2 cm during 'gripper close', so the fingers grip about 1.2 cm higher than where the gripper position was before the close.

Command grammar (one command per string):
  move <dx> <dy> <dz>           move the fingertip centre in a straight line by that offset (cm, base frame), keeping the orientation. Use it for long moves, e.g. move +12 -4 +0.
  move <x|y|z> <cm>             translate the fingertip centre along one axis, |cm| <= {max_move:.0f}. Use it for fine corrections. The arm positions to within 0.5 cm: a move of 0.5 cm or less is not executed.
  rotate <roll|pitch|yaw> <deg> rotate the gripper about a base axis (roll = x, pitch = y, yaw = z) through the fingertip centre; <deg> is a signed multiple of 15 up to 90.
  point down|down15|down30|down45|down60|down75|forward
                                snap to a preset orientation: fingers straight down, tilted 15..75 deg forward (towards +x), or pointing +x. Then 'rotate yaw' spins the finger axis.
  gripper open|close            open or close the fingers (also accepts a number 0..1, 1 = open).
  home                          move the arm joints back to their start angles (gripper pointing down above the table, near the robot); this also untwists an arm that a move or a rotation left at a joint limit. The gripper keeps its current open/close state (if something is held it moves back with the arm; 'gripper open' first to release it).
  wait                          let physics settle for a moment (5 control steps).

TIPS:
- Plan: point the gripper down (or down45 for objects farther away), move to a point ~10 cm above the grasp point, align x/y in the over_shoulder view and then in the wrist view, turn the finger axis across the narrow side of the object ('rotate yaw'), descend, close, check the result line, lift ~10 cm, carry at a safe height, descend over the target, open.
- Grasp height (z of the gripper position before 'gripper close'; the close then lifts it about 1.2 cm): for an object up to 4 cm tall (e.g. a small block or low object) go down to z = {z_min:.1f}, the lowest allowed; for a taller or round object go to about 1 cm below the middle of its height. Never send the gripper position below z = {z_min:.1f}: there the ends of the fingers touch the table.
- The gripper opens to only about {open_cm:.1f} cm: grasp objects across a side narrower than that.
- Before closing, check the wrist view: the object must sit where the fingertip centre is in the wrist image, with its narrow side along the finger axis. After an empty close, open, lift 3 cm, re-align by the offset you see, and try again; never close twice at the same spot.
- Keep sideways (x/y) moves at a safe height above other objects; sweeping low knocks things over.
- Placing needs the same alignment as grasping: bring the HELD OBJECT over the exact target spot before opening, and lower it close to the support first; dropping from high tips objects over.
- The episode ends by itself as soon as the task is achieved; there is no command that ends it, and while it goes on the task is not achieved yet: keep working on what is missing. The task has a time limit of {step_limit} control steps; 'steps used' in the state counts them and every command spends some, so do not spend steps on moves the task does not need.
- Ground every decision in evidence: before moving to a new place, localize the target from the images through the camera calibration; before closing or releasing, describe where the object and the fingertips are in the wrist image; after each command, judge its effect from the result line and the new images, not from what you intended.
- When the images do not settle a question - which of several similar objects is the one the task names, an edge, exactly where an object meets the table - move the arm so that the wrist camera sees it from closer or from another side, instead of guessing.
- Keep an explicit tally in NOTES of what you set out to do, whether the result lines and the images confirmed it, and what remains.

{response_format}"""

RESPONSE_FORMAT_NOTHINK = """RESPONSE FORMAT: every turn, write three plain-text sections:
REASONING:
<your reasoning for this turn. Judge what your last commands did from the new images; if one failed or stopped short, start from its result line. Every number your commands depend on comes with its evidence, written out: (1) which image, which pixel (u, v), which point of the object, and the visible features that tell you which object it is or what state it is in; (2) for a position, the ray d = viewing + (u - cx)/f * right + (v - cy)/f * down with that camera's numbers, the height z of the plane you intersect and where that height comes from (the table top in the text, a height measured in the images, or an explicit assumption), t = (z - camera z) / d_z and the resulting point, about 3 significant figures; (3) for an alignment in the wrist view, the object point minus the reported fingertip position gives the move; (4) A value you choose (a lift, a carry or release height, a clearance, a retreat, a move made to see better) comes from what it has to clear or reveal: name it, give its height or size from the images or the state, and add a margin sized by how uncertain that number is, e.g. carry z = rim 7.6 + ball bottom 4.2 below the fingertips + 2 (rim height +-1 cm) = 13.8 -> 14. Check positions against other evidence (the other view, an earlier turn, the object's size). When the uncertainty of a value changes this turn's commands, give it once, with its number. Write as much as the evidence needs and nothing more.>
NOTES:
<rewrite your running notes: achieved, learned, remaining; under 120 words. They are shown to you next turn.>
COMMANDS:
<one command per line, 1 to 4, executed in order>
No JSON. Each section header starts its own line."""

RESPONSE_FORMAT_THINK = """RESPONSE FORMAT: every turn, first think inside <think> and </think>, then write two sections:
<think>
<your reasoning for this turn>
</think>
NOTES:
<rewrite your running notes: achieved, learned, remaining; under 120 words. They are shown to you next turn.>
COMMANDS:
<one command per line, 1 to 4, executed in order>
No JSON. Each section header starts its own line."""

RESPONSE_FORMAT_THINK_GUIDED = """RESPONSE FORMAT: every turn, first think inside <think> and </think>, then write two sections:
<think>
<your reasoning for this turn. Judge what your last commands did from the new images; if one failed or stopped short, start from its result line. Every number your commands depend on comes with its evidence, written out: (1) which image, which pixel (u, v), which point of the object, and the visible features that tell you which object it is or what state it is in; (2) for a position, the ray d = viewing + (u - cx)/f * right + (v - cy)/f * down with that camera's numbers, the height z of the plane you intersect and where that height comes from (the table top in the text, a height measured in the images, or an explicit assumption), t = (z - camera z) / d_z and the resulting point, about 3 significant figures; (3) for an alignment in the wrist view, the object point minus the reported fingertip position gives the move; (4) A value you choose (a lift, a carry or release height, a clearance, a retreat, a move made to see better) comes from what it has to clear or reveal: name it, give its height or size from the images or the state, and add a margin sized by how uncertain that number is, e.g. carry z = rim 7.6 + ball bottom 4.2 below the fingertips + 2 (rim height +-1 cm) = 13.8 -> 14. Check positions against other evidence (the other view, an earlier turn, the object's size). When the uncertainty of a value changes this turn's commands, give it once, with its number. Write as much as the evidence needs and nothing more.>
</think>
NOTES:
<rewrite your running notes: achieved, learned, remaining; under 120 words. They are shown to you next turn.>
COMMANDS:
<one command per line, 1 to 4, executed in order>
No JSON. Each section header starts its own line."""

_CLOSE_COMP_GRIPPER_OLD = (
    "Closing also draws the gripper back along its axis: with the gripper pointing down the reported z rises "
    "by about 1.2 cm during 'gripper close', so the fingers grip about 1.2 cm higher than where the gripper "
    "position was before the close."
)
_CLOSE_COMP_GRIPPER_NEW = (
    "A close grips at the height the gripper position has when 'gripper close' is sent (the arm makes up "
    "for the draw-back of the fingers' linkage itself); the reported z after a close is within about 0.5 cm "
    "of the z before it."
)

CameraPose = tuple[
    Sequence[float],  # pos_cm (x, y, z)
    Sequence[float],  # right unit vector (+u)
    Sequence[float],  # down unit vector (+v)
    Sequence[float],  # viewing direction unit vector
    float,            # focal length (px)
    tuple[float, float],  # principal point (cx, cy)
    tuple[int, int],      # image size (w, h)
]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])


def _sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))


def _add(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (float(a[0]) + float(b[0]), float(a[1]) + float(b[1]), float(a[2]) + float(b[2]))


def _scale(v: Sequence[float], s: float) -> tuple[float, float, float]:
    return (float(v[0]) * s, float(v[1]) * s, float(v[2]) * s)


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(_dot(v, v))


def vec3(x: Sequence[float]) -> str:
    return "(" + ", ".join(f"{float(v):.3f}" for v in x) + ")"


def calibration_text(label: str, pose: CameraPose) -> str:
    """Format one RoboLab camera calibration block."""
    pos, right, down, view, focal, (cx, cy), (w, h) = pose
    return (
        f"{label}: The camera is calibrated. Position: ({float(pos[0]):.1f}, {float(pos[1]):.1f}, {float(pos[2]):.1f}) cm. Axes as "
        f"base-frame unit vectors: image right (+u) = {vec3(right)}, image down (+v) = {vec3(down)}, viewing direction = "
        f"{vec3(view)}. Intrinsics: focal length {float(focal):.1f} px, principal point ({float(cx):.1f}, {float(cy):.1f}); the image is "
        f"{int(w)}x{int(h)} px, u to the right and v down from the top-left corner. The ray through pixel (u, v) has "
        f"direction viewing + (u - {float(cx):.1f})/{float(focal):.1f} * right + (v - {float(cy):.1f})/{float(focal):.1f} * down."
    )


def _img_dir(axis: Sequence[float], right: Sequence[float], down: Sequence[float]) -> str:
    """Describe where a base-frame axis points in the image plane."""
    u = _dot(axis, right)
    v = _dot(axis, down)
    words: list[str] = []
    scale = max(abs(u), abs(v))
    if abs(v) >= 0.35 * scale:
        words.append("DOWN" if v > 0 else "UP")
    if abs(u) >= 0.35 * scale:
        words.append("RIGHT" if u > 0 else "LEFT")
    return "-".join(words)


def project_point(pose: CameraPose, pt: Sequence[float]) -> tuple[float, float]:
    """Project a 3D base-frame point (cm) onto pixel coordinates ``(u, v)``."""
    pos, right, down, view, focal, (cx, cy), _ = pose
    d = _sub(pt, pos)
    z = _dot(d, view)
    return float(cx) + float(focal) * _dot(d, right) / z, float(cy) + float(focal) * _dot(d, down) / z


def front_description(pose: CameraPose, rows: tuple[int, int] | None = None) -> str:
    """Describe RoboLab's fixed over-shoulder camera from its base-frame calibration."""
    pos, right, down, _view, *_ = pose
    side = "LEFT" if float(pos[1]) > 0 else "RIGHT"
    return (
        f"a fixed camera on the robot's {side}, beside the arm and about {float(pos[2]):.0f} cm above its base, looking "
        f"forward and down across the table over the robot's {side.lower()} shoulder (it is NOT in front of the "
        f"robot: it sees the table from behind and from the side, and the arm reaches into the picture from the "
        f"{'right' if side == 'LEFT' else 'left'}); in the image +x points roughly "
        f"{_img_dir((1.0, 0.0, 0.0), right, down)}, +y roughly {_img_dir((0.0, 1.0, 0.0), right, down)} and +z roughly "
        f"{_img_dir((0.0, 0.0, 1.0), right, down)}."
        + (
            f" Its wide picture fills rows {rows[0]} to {rows[1]} of the image; the black bands above and below "
            f"are padding."
            if rows
            else ""
        )
    )


def wrist_description(
    pose: CameraPose,
    tip_cm: Sequence[float],
    approach: Sequence[float],
    *,
    pad_y: int = 0,
) -> str:
    """Describe the DROID wrist camera from its calibration at the start pose."""
    pos, right, down, view, _focal, (_cx, _cy), (w, h) = pose
    off = _sub(pos, tip_cm)
    behind = -_dot(off, approach)
    side = _add(off, _scale(approach, behind))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, _dot(view, approach)))))
    u0, v0 = project_point(pose, tip_cm)
    lines: list[str] = []
    for hgt in (5.0, 10.0, 20.0):
        u, v = project_point(pose, _add(tip_cm, _scale(approach, hgt)))
        lines.append(f"({u:.0f}, {v:.0f}) for a point {hgt:.0f} cm beyond the fingertip centre")
    u10, v10 = project_point(pose, _add(tip_cm, _scale(approach, 10.0)))
    if abs(u10 - w / 2) <= 15:
        side_w = "on the vertical centre line"
    elif u10 > w / 2:
        side_w = "right of the centre"
    else:
        side_w = "left of the centre"
    where = f"{side_w} (near pixel ({u10:.0f}, {v10:.0f}) from 10 cm above it)"
    desc = (
        f"a camera on the gripper, mounted behind the fingers and beside them, looking past them along the "
        f"direction they point (it does NOT look along the gripper's axis from between the fingers): it sits "
        f"{behind:.0f} cm behind the fingertip centre and {_norm(side):.0f} cm to the side of the "
        f"gripper's axis, and its viewing direction is tilted {tilt:.0f} deg from the direction the fingers "
        f"point. The fingers and the gripper body cover the lower part of the image. With the gripper pointing "
        f"down and the finger axis along y, +x points roughly {_img_dir((1.0, 0.0, 0.0), right, down)} in the image and "
        f"+y roughly {_img_dir((0.0, 1.0, 0.0), right, down)}. The fingertip centre is NOT at the image centre: in the "
        f"{int(w)}x{int(h)} image it is at about pixel ({u0:.0f}, {v0:.0f}), and the points straight beyond the fingers "
        f"(straight below them when the gripper points down) lie on a line from there: "
        + "; ".join(lines)
        + f". So an object straight below the fingers is {where} in the image, and nearer the "
        "fingertip centre pixel the lower the gripper is. An object that looks as if it were between the fingers can "
        "still be a few cm in front of or behind them: get its position from the calibration and compare it "
        "with the reported gripper position."
    )
    if pad_y:
        desc += (
            f" The wrist camera's wide picture fills rows {int(pad_y)} to {int(h) - int(pad_y)} of the image; "
            f"the black bands above and below are padding."
        )
    return desc


def build_robolab_system_prompt(
    *,
    table_z_cm: float,
    front_pose: CameraPose,
    wrist_desc: str,
    step_limit: int,
    open_cm: float = OPEN_CM_DEFAULT,
    empty_cm: float = EMPTY_CM_DEFAULT,
    max_move_cm: float = MAX_MOVE_CM_DEFAULT,
    z_min_above_cm: float = TABLE_MIN_ABOVE_CM,
    front_rows: tuple[int, int] | None = None,
    thinking: bool = True,
    think_guide: bool = True,
    close_comp: bool = True,
) -> str:
    """Build the RoboLab-120 system prompt for zero-shot evaluation."""
    if thinking:
        response_format = RESPONSE_FORMAT_THINK_GUIDED if think_guide else RESPONSE_FORMAT_THINK
    else:
        response_format = RESPONSE_FORMAT_NOTHINK

    z_min = float(table_z_cm) + float(z_min_above_cm)
    text = SYSTEM_TEMPLATE.format(
        open_cm=float(open_cm),
        table_z=float(table_z_cm),
        step_limit=int(step_limit),
        front_cal=calibration_text("OVER_SHOULDER CAMERA CALIBRATION", front_pose),
        front_desc=front_description(front_pose, front_rows),
        wrist_desc=wrist_desc,
        empty_cm=float(empty_cm),
        max_move=float(max_move_cm),
        z_min=z_min,
        response_format=response_format,
    )
    if close_comp:
        old_tip = (
            f"- Grasp height (z of the gripper position before 'gripper close'; the close then lifts it about 1.2 cm): "
            f"for an object up to 4 cm tall (e.g. a small block or low object) go down to z = {z_min:.1f}, the lowest "
            f"allowed; for a taller or round object go to about 1 cm below the middle of its height."
        )
        new_tip = (
            f"- Grasp height (z of the gripper position when 'gripper close' is sent): "
            f"for an object up to 4 cm tall (e.g. a small block or low object) go down to z = {z_min:.1f}, the lowest "
            f"allowed; for a taller or round object go to the middle of its height or slightly below it, never above."
        )
        for old_str, new_str in ((_CLOSE_COMP_GRIPPER_OLD, _CLOSE_COMP_GRIPPER_NEW), (old_tip, new_tip)):
            if text.count(old_str) != 1:
                raise ValueError(f"Expected close-compensation text exactly once: {old_str[:60]!r}")
            text = text.replace(old_str, new_str)
    return text


def result_line(index: int, fb: Mapping[str, Any]) -> str:
    if fb.get("skipped"):
        return f"- cmd {index}: SKIPPED ({fb['command']}; an earlier command failed)"
    if fb["ok"]:
        return f"- cmd {index}: OK ({fb['command']})" + (f" - {fb['note']}" if fb.get("note") else "")
    return f"- cmd {index}: FAILED: {fb['note']} ({fb['command']})"


def state_text(state: Mapping[str, Any], steps_used: int, step_limit: int | None = None) -> str:
    pos_s = "(" + ", ".join(f"{float(x):.1f}" for x in state["pos"]) + ")"
    app_s = "(" + ", ".join(f"{float(x):.2f}" for x in state["approach"]) + ")"
    fa_s = "(" + ", ".join(f"{float(x):.2f}" for x in state["finger_axis"]) + ")"
    return (
        f"gripper position (fingertip centre) = {pos_s} cm, approach = {app_s}, "
        f"finger axis = {fa_s}, opening = {float(state['opening']):.1f} cm\n"
        f"steps used: {int(steps_used)}"
        + (f" of {int(step_limit)}" if step_limit else "")
    )


def brief(state: Mapping[str, Any]) -> str:
    coords = ", ".join(str(round(float(v))) for v in state["pos"])
    return f"tip@({coords}) opening {float(state['opening']):.1f} cm"


def history_line(turn: int, feedback: Sequence[Mapping[str, Any]], state_after: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for fb in feedback:
        if fb.get("skipped"):
            parts.append(f"{fb['command']} -> skipped")
        else:
            parts.append(f"{fb['command']} -> {'ok' if fb['ok'] else 'FAILED'}")
    return f"turn {int(turn)}: " + "; ".join(parts) + f" | after: {brief(state_after)}"


def build_robolab_turn_prompt(
    task: str,
    turn: int,
    max_turns: int | None,
    last_feedback: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any],
    steps_used: int,
    wrist_pose: CameraPose,
    notes: str,
    history: Sequence[str],
    images: Sequence[str],
    *,
    step_limit: int | None = None,
) -> str:
    """Build one turn's user observation text matching the RoboLab-120 protocol."""
    lines = [
        f"TASK: {task}",
        "",
        f"TURN {int(turn)} of {int(max_turns)}." if max_turns else f"TURN {int(turn)}.",
        "",
    ]
    if last_feedback:
        lines += [
            "RESULT OF YOUR LAST COMMANDS:",
            *[result_line(k, fb) for k, fb in enumerate(last_feedback, 1)],
            "",
        ]
    lines += [
        "CURRENT STATE:",
        state_text(state, steps_used, step_limit),
        "",
        calibration_text("WRIST CAMERA CALIBRATION (current pose)", wrist_pose),
        "",
    ]
    if notes:
        lines += [
            "YOUR NOTES FROM PREVIOUS TURNS (you wrote these; rewrite them under NOTES):",
            notes,
            "",
        ]
    if history:
        lines += [
            "HISTORY OF YOUR COMMANDS AND THEIR OUTCOMES:",
            *list(history)[-8:],
            "",
        ]
    lines += ["IMAGES (view every one of them before replying): " + "; ".join(images)]
    return "\n".join(lines)


def parse_robolab_reply(text: str) -> dict[str, Any]:
    """Parse plain-text ``REASONING`` / ``NOTES`` / ``COMMANDS`` sections."""
    out: dict[str, list[str]] = {"reasoning": [], "notes": [], "commands": []}
    cur = "reasoning"
    for line in (text or "").splitlines():
        m = _HEAD_RE.match(line)
        if m:
            cur = m.group(1).lower()
            if m.group(2).strip():
                out[cur].append(m.group(2))
            continue
        out[cur].append(line)
    return {
        "reasoning": "\n".join(out["reasoning"]).strip(),
        "notes": "\n".join(out["notes"]).strip(),
        "commands": [c.strip() for c in out["commands"] if c.strip()],
    }


def parse_robolab_command(command: str) -> dict[str, Any] | None:
    """Parse one RoboLab command line (``done`` is intentionally disallowed)."""
    s = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", command.strip()).strip().strip("`").strip().lower()
    s = re.sub(r"\s+", " ", s)
    m = re.fullmatch(rf"move {_NUM_RE} {_NUM_RE} {_NUM_RE}", s)
    if m:
        return {"op": "move3", "d": [float(m.group(i)) for i in (1, 2, 3)], "text": s}
    m = re.fullmatch(rf"move ([xyz]) {_NUM_RE}", s)
    if m:
        return {"op": "move1", "axis": m.group(1), "cm": float(m.group(2)), "text": s}
    m = re.fullmatch(rf"rotate (roll|pitch|yaw) {_NUM_RE}", s)
    if m:
        return {"op": "rotate", "axis": m.group(1), "deg": float(m.group(2)), "text": s}
    m = re.fullmatch(r"point (down|down15|down30|down45|down60|down75|forward)", s)
    if m:
        return {"op": "point", "preset": m.group(1), "text": s}
    m = re.fullmatch(rf"gripper (open|close|{_NUM_RE})", s)
    if m:
        raw_val = m.group(1)
        val = 1.0 if raw_val == "open" else 0.0 if raw_val == "close" else float(raw_val)
        if not 0.0 <= val <= 1.0:
            return None
        return {"op": "gripper", "value": val, "text": s}
    if s in ("home", "wait"):
        return {"op": s, "text": s}
    return None


def validate_robolab_reply(text: str, *, max_commands: int = MAX_COMMANDS) -> tuple[dict[str, Any] | None, str | None]:
    """Validate a model reply against the RoboLab-120 command grammar."""
    if not isinstance(text, str) or not text.strip():
        return None, "the reply is empty; write the REASONING / NOTES / COMMANDS sections"
    _, visible_body = split_think(text)
    if not re.search(r"^\s*COMMANDS\s*:", visible_body, re.I | re.M):
        return (
            None,
            "no COMMANDS section (a line starting with 'COMMANDS:' outside <think>); "
            "put one robot command per line under it",
        )
    rep = parse_robolab_reply(visible_body)
    cmds = rep["commands"]
    if not 1 <= len(cmds) <= int(max_commands):
        return None, f"COMMANDS must hold 1 to {int(max_commands)} commands, one per line (found {len(cmds)})"
    parsed = [parse_robolab_command(c) for c in cmds]
    bad = [c for c, p in zip(cmds, parsed) if p is None]
    if bad:
        return None, f"not in the command grammar: {bad}"
    rep["parsed"] = parsed
    return rep, None


def merge_moves(cmds: Sequence[Mapping[str, Any]], *, small_cm: float = 3.0) -> list[dict[str, Any]]:
    """Coalesce a small horizontal move (``<= small_cm``) with an immediately following move.

    Avoids paying two controller settling tails on a fine x/y correction followed
    by a descent, while leaving lifts, carries, and rotations separate.
    """
    def _vec(cmd: Mapping[str, Any]) -> list[float]:
        if cmd["op"] == "move3":
            return [float(v) for v in cmd["d"]]
        v = [0.0, 0.0, 0.0]
        v["xyz".index(cmd["axis"])] = float(cmd["cm"])
        return v

    out: list[dict[str, Any]] = []
    i = 0
    n = len(cmds)
    while i < n:
        c = dict(cmds[i])
        if i + 1 < n and c["op"] in ("move1", "move3") and cmds[i + 1]["op"] in ("move1", "move3"):
            nxt = cmds[i + 1]
            a, b = _vec(c), _vec(nxt)
            ok_b = nxt["op"] == "move3" or abs(float(nxt["cm"])) <= MAX_MOVE_CM_DEFAULT
            if abs(a[2]) < 1e-9 and math.hypot(a[0], a[1]) <= small_cm and ok_b:
                d = [a[k] + b[k] for k in range(3)]
                out.append(
                    {
                        "op": "move3",
                        "d": d,
                        "text": f"{c['text']} + {nxt['text']} (as one move {d[0]:+.1f} {d[1]:+.1f} {d[2]:+.1f})",
                    }
                )
                i += 2
                continue
        out.append(c)
        i += 1
    return out


def default_task_table_path() -> Path:
    """Return the bundled 120-task RoboLab metadata CSV path."""
    return Path(__file__).resolve().parent / "tasks_120.csv"


def load_task_table(path: Path | None = None) -> list[dict[str, Any]]:
    """Load RoboLab-120 task metadata from the bundled CSV or an upstream ``task_table.csv``."""
    table_path = path if path is not None else default_task_table_path()
    rows: list[dict[str, Any]] = []
    with table_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_task = (row.get("task") or row.get("task_name") or "").strip()
            if not raw_task:
                continue
            task_class = raw_task.split()[0]
            difficulty = (row.get("difficulty_label") or "").strip().lower()
            episode_s = int(float(row["episode_s"])) if row.get("episode_s") else 60
            num_subtasks = int(float(row["num_subtasks"])) if row.get("num_subtasks") else 1
            rows.append(
                {
                    "task": task_class,
                    "difficulty_label": difficulty,
                    "episode_s": episode_s,
                    "num_subtasks": num_subtasks,
                }
            )
    if not rows:
        raise ValueError(f"No tasks found in task table: {table_path}")
    return rows


def collect_robolab_jobs(
    tasks: Sequence[Mapping[str, Any]],
    *,
    episodes: int = 10,
    start_episode: int = 0,
    episodes_per_job: int = 2,
    difficulties: Sequence[str] | None = None,
    task_filter: Sequence[str] | None = None,
    sort_by_duration: bool = True,
) -> list[tuple[str, int, int]]:
    """Build ``(task_class, ep_start, ep_end)`` job chunks for multi-worker evaluation."""
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    if episodes_per_job < 1:
        raise ValueError("episodes_per_job must be >= 1")

    diff_set = {d.strip().lower() for d in difficulties} if difficulties else None
    task_set = {t.strip() for t in task_filter} if task_filter else None

    selected = [
        dict(row)
        for row in tasks
        if (diff_set is None or str(row.get("difficulty_label", "")).lower() in diff_set)
        and (task_set is None or str(row["task"]) in task_set)
    ]
    if sort_by_duration:
        selected.sort(key=lambda r: (-int(r.get("episode_s", 0)), str(r["task"])))

    jobs: list[tuple[str, int, int]] = []
    end_excl = start_episode + episodes
    for chunk_start in range(start_episode, end_excl, episodes_per_job):
        chunk_end = min(chunk_start + episodes_per_job - 1, end_excl - 1)
        for row in selected:
            jobs.append((str(row["task"]), chunk_start, chunk_end))
    return jobs


def load_robolab_jobs(path: Path) -> list[tuple[str, int, int]]:
    """Load ``<TaskClass> <ep_start> <ep_end>`` (or ``<TaskClass> <ep>``) jobs from text."""
    jobs: list[tuple[str, int, int]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            task, ep = parts[0], int(parts[1])
            jobs.append((task, ep, ep))
        elif len(parts) == 3:
            task, e0, e1 = parts[0], int(parts[1]), int(parts[2])
            if e1 < e0:
                raise ValueError(f"{path}:{lineno}: end episode {e1} < start episode {e0}")
            jobs.append((task, e0, e1))
        else:
            raise ValueError(f"{path}:{lineno}: expected '<TaskClass> <ep_start> <ep_end>', got {raw!r}")
    return jobs


def load_robolab_results(source: Path) -> list[dict[str, Any]]:
    """Load RoboLab episode results from a run directory or JSONL file."""
    if source.is_file():
        records: list[dict[str, Any]] = []
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        return records

    episodes_root = source / "episodes" if (source / "episodes").is_dir() else source
    records = []
    for result_file in sorted(episodes_root.glob("*/*/result.json")):
        records.append(json.loads(result_file.read_text(encoding="utf-8")))
    return records


def _aggregate_bucket(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    successes = sum(1 for r in records if bool(r.get("success")))
    errors = sum(1 for r in records if r.get("error"))
    scores = [
        float(r["subtask_score"])
        for r in records
        if r.get("subtask_score") is not None and not r.get("error")
    ]
    # Missing, diverged, or errored episodes count as 0.0 in the denominator (never excluded).
    mean_score = (sum(scores) / total) if total else 0.0
    turns = [int(r["turns"]) for r in records if r.get("turns") is not None]
    steps = [int(r["steps"]) for r in records if r.get("steps") is not None]

    by_task_ok: dict[str, bool] = {}
    end_reasons: dict[str, int] = {}
    for r in records:
        task = str(r.get("task", ""))
        if task:
            by_task_ok[task] = by_task_ok.get(task, False) or bool(r.get("success"))
        reason = "error" if r.get("error") else str(r.get("end") or "unknown")
        end_reasons[reason] = end_reasons.get(reason, 0) + 1

    return {
        "episodes": total,
        "successes": successes,
        "success_rate": (successes / total) if total else 0.0,
        "score": mean_score,
        "score_pct": mean_score * 100.0,
        "scored_episodes": len(scores),
        "errors": errors,
        "tasks_seen": len(by_task_ok),
        "tasks_solved_at_least_once": sum(1 for ok in by_task_ok.values() if ok),
        "mean_turns": (sum(turns) / len(turns)) if turns else 0.0,
        "mean_steps": (sum(steps) / len(steps)) if steps else 0.0,
        "end_reasons": dict(sorted(end_reasons.items())),
    }


def summarize_robolab_results(
    records: Sequence[Mapping[str, Any]],
    task_table: Sequence[Mapping[str, Any]] | None = None,
    *,
    expected_episodes_per_task: int | None = None,
) -> dict[str, Any]:
    """Summarize RoboLab-120 rollouts overall, by difficulty, and per task."""
    table = list(task_table) if task_table is not None else load_task_table()
    diff_by_task = {str(row["task"]): str(row.get("difficulty_label", "unknown")).lower() for row in table}

    dedup: dict[tuple[str, int], Mapping[str, Any]] = {}
    for idx, rec in enumerate(records):
        task = str(rec.get("task", ""))
        ep = int(rec["ep"]) if rec.get("ep") is not None else idx
        dedup[(task, ep)] = rec
    unique_records = list(dedup.values())

    by_diff_buckets: dict[str, list[Mapping[str, Any]]] = {d: [] for d in ROBOLAB_DIFFICULTIES}
    by_task_buckets: dict[str, list[Mapping[str, Any]]] = {}
    for rec in unique_records:
        task = str(rec.get("task", ""))
        diff = diff_by_task.get(task, "unknown")
        by_diff_buckets.setdefault(diff, []).append(rec)
        by_task_buckets.setdefault(task, []).append(rec)

    by_difficulty: dict[str, dict[str, Any]] = {}
    for diff, bucket in by_diff_buckets.items():
        if not bucket and diff not in ROBOLAB_DIFFICULTIES:
            continue
        stats = _aggregate_bucket(bucket)
        stats["total_tasks_in_tier"] = sum(1 for v in diff_by_task.values() if v == diff)
        by_difficulty[diff] = stats

    by_task: dict[str, dict[str, Any]] = {}
    for task in sorted(by_task_buckets):
        bucket = by_task_buckets[task]
        st = _aggregate_bucket(bucket)
        by_task[task] = {
            "difficulty": diff_by_task.get(task, "unknown"),
            "episodes": st["episodes"],
            "successes": st["successes"],
            "success_rate": st["success_rate"],
            "score": st["score"],
            "errors": st["errors"],
        }

    summary: dict[str, Any] = {
        "overall": _aggregate_bucket(unique_records),
        "by_difficulty": by_difficulty,
        "by_task": by_task,
    }
    if expected_episodes_per_task is not None:
        exp_per_task = int(expected_episodes_per_task)
        expected_total = len(diff_by_task) * exp_per_task
        missing = sum(max(0, exp_per_task - len(by_task_buckets.get(t, ()))) for t in diff_by_task)
        unexpected_tasks = sorted(t for t in by_task_buckets if t not in diff_by_task)
        extra_episodes = sum(
            max(0, len(by_task_buckets.get(t, ())) - exp_per_task) for t in diff_by_task
        ) + sum(len(by_task_buckets[t]) for t in unexpected_tasks)
        summary["expected_episodes"] = expected_total
        summary["missing_episodes"] = missing
        summary["extra_episodes"] = extra_episodes
        if unexpected_tasks:
            summary["unexpected_tasks"] = unexpected_tasks
        summary["complete"] = missing == 0 and not unexpected_tasks
    return summary
