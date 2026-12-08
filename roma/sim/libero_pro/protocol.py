"""Pure-Python LIBERO-Pro protocol, prompt formatting, task discovery, and scoring.

Preserves exact prompt, command-grammar, and reply-validation parity with the
3,000-rollout LIBERO-Pro zero-shot evaluation reported in the RoMA paper
(CaP-X 6-cell protocol: Object / Goal / Spatial crossed with object-position
``swap`` and task-instruction ``task`` perturbations, 50 official init states
per task).
"""

from __future__ import annotations

import collections
import importlib.util
import os
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from roma.protocol.actions import MAX_COMMANDS_PER_TURN, POINT_PRESETS
from roma.protocol.reply import split_think

LIBERO_PRO_SUITES: tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
)
LIBERO_PRO_PERTURBATIONS: tuple[str, ...] = ("swap", "task")
LIBERO_PRO_CELLS: tuple[str, ...] = tuple(
    f"{suite}_{pert}" for suite in LIBERO_PRO_SUITES for pert in LIBERO_PRO_PERTURBATIONS
)

PROMPT_VARIANTS: tuple[str, ...] = ("v1", "c1", "c1_nodone", "c1_think", "c1_nodone_think")
DEFAULT_PROMPT_VARIANT = "c1_nodone_think"

OPEN_CM = 8.0
EMPTY_CLOSE_CM = 0.7
MAX_MOVE_CM = 20.0
Z_MIN_CM = 1.0
FRANKA_ROBOT_LABEL = "one Franka Emika Panda arm (7-DoF, two-finger parallel gripper that opens to about {open_cm:.0f} cm)"

# Measured Franka Panda reach envelopes in LIBERO / robosuite scenes (base frame, cm).
LIBERO_FRANKA_REACH: dict[str, dict[str, Any]] = {
    "table": {
        "down": "15-75 cm at 2 cm above the table, 20-80 cm at 5 cm, 30-80 cm at 10 cm, 30-80 cm at 20 cm",
        "down45": "30-80 cm at 2 cm above the table, 30-80 cm at 5 cm, 30-85 cm at 10 cm, 35-85 cm at 20 cm",
        "forward": "10-45 cm at 2 cm above the table, 10-40 cm at 5 cm, 10-50 cm at 10 cm, 10-55 cm at 20 cm",
        "max": 90,
        "orient": (
            "ORIENTATION BY DISTANCE (measured; fingertips 2-10 cm above the table; the reliable range):\n"
            "- down 30-75 cm, down15 40-80 cm, down30 30-80 cm, down45 30-80 cm, "
            "down60 10-85 cm for some directions only (~69%), down75 20-40 cm, forward 10-40 cm. "
            "Farther objects need more tilt.\n"
            "- 20 cm above the table: down 30-80 cm, down15 35-80 cm, down30 35-85 cm, down45 35-85 cm, "
            "down60 35-85 cm, down75 35-85 cm, forward 10-55 cm.\n"
            "- 'rotate yaw' (5 cm above the table; the largest turn reliable over that range): "
            "down up to +-150 deg (15-80 cm); down30 up to +-150 deg (10-70 cm); "
            "down45 up to +-150 deg (10-65 cm); down60 up to +-150 deg (10-60 cm); "
            "forward up to +-150 deg (10-50 cm). A larger turn may FAIL with "
            "'no joint solution for this gripper orientation'.\n"
        ),
    },
    "floor": {
        "down": "15-80 cm at 2 cm above the floor, 20-80 cm at 5 cm, 30-80 cm at 10 cm, 30-80 cm at 20 cm",
        "down45": "30-80 cm at 2 cm above the floor, 25-85 cm at 5 cm, 30-85 cm at 10 cm, 35-85 cm at 20 cm",
        "forward": "10-40 cm at 2 cm above the floor, 10-45 cm at 5 cm, 10-50 cm at 10 cm, 10-50 cm at 20 cm",
        "max": 90,
        "orient": (
            "ORIENTATION BY DISTANCE (measured; fingertips 2-10 cm above the floor; the reliable range):\n"
            "- down 30-80 cm, down15 35-80 cm, down30 30-80 cm, down45 30-80 cm, "
            "down60 10-85 cm for some directions only (~67%), down75 20-40 cm, forward 10-40 cm. "
            "Farther objects need more tilt.\n"
            "- 20 cm above the floor: down 30-80 cm, down15 35-80 cm, down30 35-85 cm, down45 35-85 cm, "
            "down60 35-85 cm, down75 35-85 cm, forward 10-50 cm.\n"
            "- 'rotate yaw' (5 cm above the floor; the largest turn reliable over that range): "
            "down up to +-150 deg (20-80 cm); down30 up to +-150 deg (10-70 cm); "
            "down45 up to +-150 deg (10-65 cm); down60 up to +-150 deg (10-60 cm); "
            "forward up to +-150 deg (10-50 cm). A larger turn may FAIL with "
            "'no joint solution for this gripper orientation'.\n"
        ),
    },
}

_REASONING_GUIDE = (
    "your reasoning for this turn. Start by judging your last commands from the result lines and the new images. "
    "Every number your commands depend on comes with its evidence, written out: "
    "(1) which image, which pixel (u, v), which point of the object, and the visible features that tell you which "
    "object it is or what state it is in; "
    "(2) for a position, the ray d = viewing + (u - cx)/f * right + (v - cy)/f * down with that camera's numbers, "
    "the height z of the plane you intersect and where that height comes from (the table top in the text, a height "
    "measured in the images, or an explicit assumption), t = (z - camera z) / d_z and the resulting point, about "
    "3 significant figures; "
    "(3) for an alignment in the wrist view, the object point minus the reported fingertip position gives the move; "
    "(4) a distance chosen from experience (a lift, a pull, a clearance) is said to be one. "
    "Check positions against other evidence (the other view, an earlier turn, the object's size); say what is "
    "uncertain and how you will resolve it. Write as much as the evidence needs and nothing more."
)

_SYSTEM_TEMPLATE = """You are the controller of a robot in a physics simulator. You receive camera images and the robot state, and you reply with a few discrete commands that are executed in order. Then you get new images.

ROBOT: {robot} mounted at the back edge of the table. It reaches forward over the table. It has ONE arm, so commands have no 'left'/'right' prefix.

COORDINATE FRAME: the robot's base frame, units are centimetres. The origin is the base of the arm; +x = forward, away from the robot; +y = to the robot's LEFT; +z = up. Words like left, right, in front of and behind in the task are meant from the ROBOT's point of view: left = +y, right = -y, in front of / farther = +x, behind / nearer = -x. The table top is at z = {table_z:.1f}. Objects on the table have their base at z ~ {table_z:.1f}.

REACH (measured for this arm; horizontal distance of the fingertip centre from the base axis):
- fingers pointing down (point down): {r_down}
- fingers tilted 45 deg forward (point down45): {r_tilt}
- fingers pointing forward (point forward): {r_fwd}
{orient}Nothing is reachable farther than about {r_max:.0f} cm from the base axis. A motion whose target cannot be reached, or that stops before its target, FAILS and the result line gives the cause: 'out of reach (N cm beyond reach)', 'no joint solution for this gripper orientation' (at the target: turn the gripper with 'rotate yaw' and try again), 'no path (blocked by the table or the arm)', 'would turn the wrist N deg' (a move never turns the gripper and rotate / point turn it only as far as asked: the target is reachable only with the fingers turned the other way round - turn them first with 'rotate yaw'), 'wrist joint limit (turn the other way, or home first)' (the asked rotation would turn the wrist past its range) or 'stopped N cm short' (something was in the way; the images tell what).

FAILURES: when a command FAILS, the remaining commands of that turn are NOT executed; their result lines say SKIPPED. Check the cause, then send the corrected commands next turn.

CAMERAS:
- front: a fixed camera in front of the robot looking back at it, so the robot is near the TOP of the image, +x points roughly DOWN the image (towards the camera) and +y roughly RIGHT. Its calibration is below.
{side_line}- wrist: a camera on the hand looking along the fingers. It moves with the hand; its calibration for the current pose is given every turn.
The images carry no drawn aids: the gripper and the fingertip centre are not marked and there is no grid on the table. Pixel coordinates: u = column from the left edge, v = row from the top edge. Relate what you see to positions through the camera calibrations and the reported gripper position.
{cals}

GRIPPER: 'gripper position' is the FINGERTIP CENTRE; every move/rotate acts on that point. 'approach' is the unit vector the fingers point along, 'finger axis' is the direction the fingers close along. 'opening' is the distance between the fingers in cm (0 = closed, about {open_cm:.0f} = fully open). After a close, an opening below {empty_cm:.1f} cm means nothing or only something very thin is held - look at the wrist view to tell which; a larger opening is about the width of what is held.

Command grammar (one command per string):
  move <dx> <dy> <dz>           move the fingertip centre in a straight line by that offset (cm, base frame), keeping the orientation. Use it for long moves, e.g. move +12 -4 +0.
  move <x|y|z> <cm>             translate the fingertip centre along one axis, |cm| <= {max_move:.0f}. Use it for fine corrections.
  rotate <roll|pitch|yaw> <deg> rotate the gripper about a base axis (roll = x, pitch = y, yaw = z) through the fingertip centre; <deg> is a signed multiple of 15 up to 90.
  point down|down15|down30|down45|down60|down75|forward
                                snap to a preset orientation: fingers straight down, tilted 15..75 deg forward (towards +x), or pointing +x. Then 'rotate yaw' spins the finger axis.
  gripper open|close            open or close the fingers (also accepts a number 0..1, 1 = open).
  home                          move the arm joints back to their start angles ({home_note}); this also untwists a wrist that a rotation left at its joint limit.
  wait                          let physics settle for a moment.
  done                          declare the task complete (or impossible) and stop.

TIPS:
- Plan: point the gripper down (or down45 for objects farther away), move to a point ~10 cm above the grasp point, align x/y in the front view and then in the wrist view, turn the finger axis across the narrow side of the object ('rotate yaw'), descend, close, check the result line, lift ~10 cm, carry at a safe height, descend over the target, open.
- Small objects are grasped with the fingertip centre 2-4 cm above the table top or at about the middle of the object's height; never send the fingertips below z = {z_min:.1f}.
- The gripper opens to only about {open_cm:.0f} cm: grasp objects across a side narrower than that.
- Before closing, check the wrist view: the object must sit where the fingertip centre is in the wrist image, with its narrow side along the finger axis. After an empty close, open, lift 3 cm, re-align by the offset you see, and try again; never close twice at the same spot.
- Keep sideways (x/y) moves at a safe height above other objects; sweeping low knocks things over.
- Placing needs the same alignment as grasping: bring the HELD OBJECT over the exact target spot before opening, and lower it close to the support first; dropping from high tips objects over.
- The episode ends automatically as soon as the task checker registers success, so as long as you keep receiving turns the task is NOT complete. Only send 'done' if you are sure nothing more can be done.
- Ground every decision in evidence: before moving to a new place, localize the target from the images through the camera calibration; before closing or releasing, look at the wrist view and say what you see there; after each command, judge its effect from the result line and the new images, not from what you intended.
- When the images do not settle a question - which of several similar objects is the one the task names, an edge, exactly where an object meets the table - move the arm so that the wrist camera sees it from closer or from another side, instead of guessing.
- Keep an explicit tally in NOTES of what you set out to do, whether the result lines and the images confirmed it, and what remains.

{response_format}"""

_TEXT_FORMAT = """RESPONSE FORMAT: every turn, write three sections:
REASONING:
<{guide}>
NOTES:
<rewrite your running notes: achieved, learned, remaining; under 120 words. They are shown to you next turn.>
COMMANDS:
<one command per line, 1 to {n}, executed in order>
No JSON. Each section header starts its own line."""

_THINK_FORMAT = """RESPONSE FORMAT: every turn, first think inside <think> and </think>, then write two sections:
<think>
<{guide}>
</think>
NOTES:
<rewrite your running notes: achieved, learned, remaining; under 120 words. They are shown to you next turn.>
COMMANDS:
<one command per line, 1 to {n}, executed in order>
No JSON. Each section header starts its own line."""

_DONE_GRAMMAR_LINE = "  done                          declare the task complete (or impossible) and stop.\n"
_DONE_TIP_SENTENCE = "Only send 'done' if you are sure nothing more can be done."

_NUM_RE = r"[-+]?\d+(?:\.\d+)?"
_CMD_RE = re.compile(
    rf"^(?:move\s+(?P<max>[xyz])\s+(?P<cm>{_NUM_RE})"
    rf"|move\s+(?P<rx>{_NUM_RE})\s+(?P<ry>{_NUM_RE})\s+(?P<rz>{_NUM_RE})"
    rf"|rotate\s+(?P<rax>roll|pitch|yaw)\s+(?P<deg>{_NUM_RE})"
    rf"|point\s+(?P<pt>{'|'.join(POINT_PRESETS)})"
    rf"|gripper\s+(?P<grip>open|close|{_NUM_RE})"
    rf"|(?P<home>home)|(?P<wait>wait)|(?P<done>done))$",
    re.IGNORECASE,
)
_SECTION_HEAD_RE = re.compile(r"^\s*(REASONING|NOTES|COMMANDS)\s*:\s*(.*)$", re.IGNORECASE)


def _fmt_signed(value: float) -> str:
    text = f"{float(value):+.1f}"
    return text[:-2] if text.endswith(".0") else text


def parse_libero_command(cmd: str) -> dict[str, Any] | None:
    """Parse one RoMA LIBERO-Pro primitive command string into a structured dict."""
    match = _CMD_RE.match(" ".join(str(cmd).strip().split()))
    if not match:
        return None
    groups = {k: v for k, v in match.groupdict().items() if v is not None}
    if "max" in groups:
        return {"op": "move", "axis": groups["max"].lower(), "cm": float(groups["cm"])}
    if "rx" in groups:
        return {"op": "rel", "d": [float(groups["rx"]), float(groups["ry"]), float(groups["rz"])]}
    if "rax" in groups:
        return {"op": "rotate", "axis": groups["rax"].lower(), "deg": float(groups["deg"])}
    if "pt" in groups:
        return {"op": "point", "preset": groups["pt"].lower()}
    if "grip" in groups:
        raw = groups["grip"].lower()
        val = 1.0 if raw == "open" else 0.0 if raw == "close" else float(raw)
        return None if not (0.0 <= val <= 1.0) else {"op": "gripper", "value": val}
    return {"op": next(k for k in ("home", "wait", "done") if k in groups)}


def format_libero_command(parsed: dict[str, Any]) -> str:
    """Format a parsed LIBERO-Pro command back into canonical signed text."""
    op = parsed["op"]
    if op == "move":
        return f"move {parsed['axis']} {_fmt_signed(parsed['cm'])}"
    if op == "rel":
        return "move " + " ".join(_fmt_signed(v) for v in parsed["d"])
    if op == "rotate":
        return f"rotate {parsed['axis']} {_fmt_signed(parsed['deg'])}"
    if op == "point":
        return f"point {parsed['preset']}"
    if op == "gripper":
        v = float(parsed["value"])
        if v >= 0.995:
            return "gripper open"
        if v <= 0.005:
            return "gripper close"
        return f"gripper {v:.2f}"
    return op


def canonical_libero_command(cmd: str) -> str | None:
    """Validate and canonicalize one command line, returning ``None`` if invalid."""
    parsed = parse_libero_command(cmd)
    return None if parsed is None else format_libero_command(parsed)


def parse_libero_reply(text: str) -> dict[str, Any]:
    """Split a model reply into ``reasoning``, ``notes``, and ``commands``."""
    think_text, visible_body = split_think(text)
    sections: dict[str, list[str]] = {"reasoning": [], "notes": [], "commands": []}
    if think_text:
        sections["reasoning"].append(think_text)

    current = "reasoning"
    for line in visible_body.splitlines():
        match = _SECTION_HEAD_RE.match(line)
        if match:
            current = match.group(1).lower()
            inline = match.group(2).strip()
            if inline:
                sections[current].append(inline)
            continue
        sections[current].append(line)

    return {
        "reasoning": "\n".join(sections["reasoning"]).strip(),
        "notes": "\n".join(sections["notes"]).strip(),
        "commands": [line.strip() for line in sections["commands"] if line.strip()],
    }


def validate_libero_reply(
    raw: str,
    *,
    max_commands: int = MAX_COMMANDS_PER_TURN,
    allow_done: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate a raw model reply against the LIBERO-Pro evaluation protocol."""
    if not isinstance(raw, str) or not raw.strip():
        return None, "the reply is empty; write the NOTES and COMMANDS sections"
    _, visible_body = split_think(raw)
    if not re.search(r"^\s*COMMANDS\s*:", visible_body, re.IGNORECASE | re.MULTILINE):
        return (
            None,
            "no COMMANDS section (a line starting with 'COMMANDS:' outside <think>); "
            "put one robot command per line under it",
        )
    rep = parse_libero_reply(raw)
    cmds = rep["commands"]
    if not (1 <= len(cmds) <= max_commands):
        return None, f"COMMANDS must hold 1 to {max_commands} commands, one per line (found {len(cmds)})"
    canon = [canonical_libero_command(c) for c in cmds]
    bad = [c for c, k in zip(cmds, canon) if k is None]
    if bad:
        return None, f"not in the command grammar: {bad}"
    if not allow_done and "done" in canon:
        return None, "'done' is not a valid command in this protocol"
    rep["commands"] = canon
    rep["memory"] = rep["notes"]
    return rep, None


def format_camera_calibration(
    label: str,
    pose: tuple[Any, Any, Any, Any, float, tuple[float, float], tuple[int, int]],
) -> str:
    """Format one camera calibration block from ``(pos_cm, right, down, view, focal, (cx, cy), (w, h))``."""
    pos, right, down, view, focal, (cx, cy), (w, h) = pose

    def _vec(values: Sequence[float]) -> str:
        return "(" + ", ".join(f"{float(v):.3f}" for v in values) + ")"

    return (
        f"{label}: The camera is calibrated. Position: ({float(pos[0]):.1f}, {float(pos[1]):.1f}, {float(pos[2]):.1f}) cm. "
        f"Axes as base-frame unit vectors: image right (+u) = {_vec(right)}, image down (+v) = {_vec(down)}, "
        f"viewing direction = {_vec(view)}. Intrinsics: focal length {float(focal):.1f} px, "
        f"principal point ({float(cx):.1f}, {float(cy):.1f}); the image is {int(w)}x{int(h)} px, "
        f"u to the right and v down from the top-left corner. "
        f"The ray through pixel (u, v) has direction "
        f"viewing + (u - {float(cx):.1f})/{float(focal):.1f} * right + "
        f"(v - {float(cy):.1f})/{float(focal):.1f} * down."
    )


def format_result_line(index: int, fb: dict[str, Any]) -> str:
    """Render one command outcome line for ``RESULT OF YOUR LAST COMMANDS``."""
    if fb.get("skipped"):
        return f"- cmd {index}: SKIPPED ({fb['command']}; an earlier command failed)"
    if fb["ok"]:
        note = fb.get("note") or ""
        return f"- cmd {index}: OK ({fb['command']})" + (f" - {note}" if note else "")
    return f"- cmd {index}: FAILED: {fb['note']} ({fb['command']})"


def build_libero_system_prompt(
    *,
    table_z_cm: float,
    home_note: str,
    front_cal: str,
    support: str = "table",
    prompt_variant: str = DEFAULT_PROMPT_VARIANT,
    max_commands: int = MAX_COMMANDS_PER_TURN,
    side_cal: str | None = None,
) -> str:
    """Build the exact LIBERO-Pro system prompt for a given scene surface and prompt variant."""
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"prompt_variant must be one of {PROMPT_VARIANTS}: {prompt_variant!r}")
    reach = LIBERO_FRANKA_REACH["floor" if support == "floor" else "table"]
    cals = [front_cal]
    side_line = ""
    if side_cal:
        side_line = (
            "- side: a fixed camera beside the robot looking across the table; "
            "it shows heights and the gap between the fingers and an object. Its calibration is below.\n"
        )
        cals.append(side_cal)

    use_think = prompt_variant in ("c1_think", "c1_nodone_think")
    use_nodone = prompt_variant in ("c1_nodone", "c1_nodone_think")
    fmt_tpl = _THINK_FORMAT if use_think else _TEXT_FORMAT
    response_format = fmt_tpl.format(guide=_REASONING_GUIDE, n=max_commands)

    text = _SYSTEM_TEMPLATE.format(
        open_cm=OPEN_CM,
        table_z=table_z_cm,
        r_down=reach["down"],
        r_tilt=reach["down45"],
        r_fwd=reach["forward"],
        r_max=reach["max"],
        orient=reach["orient"],
        robot=FRANKA_ROBOT_LABEL.format(open_cm=OPEN_CM),
        home_note=home_note,
        side_line=side_line,
        cals="\n".join(cals),
        empty_cm=EMPTY_CLOSE_CM,
        max_move=MAX_MOVE_CM,
        z_min=table_z_cm + Z_MIN_CM,
        response_format=response_format,
    )
    if support == "floor":
        text = (
            text.replace(
                "mounted at the back edge of the table. It reaches forward over the table.",
                "mounted behind the work area. There is no table: the objects stand on the floor in front of it.",
            )
            .replace("The table top is at z", "The floor is at z")
            .replace("Objects on the table", "Objects on the floor")
            .replace("above the table top", "above the floor")
            .replace("above the table", "above the floor")
            .replace("blocked by the table", "blocked by the floor")
        )
    if use_nodone:
        text = text.replace(_DONE_GRAMMAR_LINE, "").replace(_DONE_TIP_SENTENCE, "")
    return text


def build_libero_turn_prompt(
    *,
    task: str,
    turn: int,
    max_turns: int | None,
    state_text: str,
    wrist_cal: str,
    last_feedback: Sequence[dict[str, Any]],
    memory: str,
    history: Sequence[str],
    image_names: Sequence[str],
    omit_empty_blocks: bool = True,
) -> str:
    """Build one per-turn observation text matching the LIBERO-Pro evaluation protocol."""
    lines = [
        f"TASK: {task}",
        "",
        f"TURN {turn} of {max_turns}." if max_turns else f"TURN {turn}.",
        "",
    ]
    if last_feedback:
        lines.append("RESULT OF YOUR LAST COMMANDS:")
        lines.extend(format_result_line(idx, fb) for idx, fb in enumerate(last_feedback, start=1))
        lines.append("")

    lines.extend(["CURRENT STATE:", state_text, "", wrist_cal, ""])

    if memory or not omit_empty_blocks:
        lines.extend(
            [
                "YOUR NOTES FROM PREVIOUS TURNS (you wrote these; rewrite them under NOTES):",
                memory or "(empty - this is the first turn)",
                "",
            ]
        )
    if history or not omit_empty_blocks:
        lines.extend(
            [
                "HISTORY OF YOUR COMMANDS AND THEIR OUTCOMES:",
                *(list(history[-8:]) or ["(none yet)"]),
                "",
            ]
        )
    lines.append("IMAGES (view every one of them before replying): " + "; ".join(image_names))
    return "\n".join(lines)


def resolve_bddl_root(explicit_root: str | Path | None = None) -> Path:
    """Locate the LIBERO-Pro ``bddl_files`` directory from an argument, env var, or installed package."""
    candidates: list[Path] = []
    if explicit_root:
        p = Path(explicit_root).expanduser()
        candidates.extend([p, p / "bddl_files", p / "libero" / "libero" / "bddl_files", p / "liberopro" / "liberopro" / "bddl_files"])
    env_root = os.environ.get("LIBERO_PRO_BDDL_ROOT")
    if env_root:
        p = Path(env_root).expanduser()
        candidates.extend([p, p / "bddl_files"])

    for top_pkg, sub_pkg in (("liberopro", "liberopro.liberopro"), ("libero", "libero.libero")):
        if importlib.util.find_spec(top_pkg) is None:
            continue
        try:
            spec = importlib.util.find_spec(sub_pkg)
        except ModuleNotFoundError:
            continue
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                candidates.append(Path(loc) / "bddl_files")

    for cand in candidates:
        if cand.is_dir() and any((cand / cell).is_dir() for cell in LIBERO_PRO_CELLS):
            return cand.resolve()
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*/*.bddl")):
            return cand.resolve()

    raise FileNotFoundError(
        "Could not locate LIBERO-Pro bddl_files directory. Set --bddl-root or LIBERO_PRO_BDDL_ROOT, "
        "or install LIBERO-PRO (https://github.com/Zxy-MLlab/LIBERO-PRO) with its perturbed task files."
    )


def resolve_bddl_path(spec: str, *, bddl_root: Path | None = None) -> Path:
    """Resolve a relative ``<cell>/<task>.bddl`` or absolute ``.bddl`` spec to an existing file."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"spec must be a non-empty .bddl path, got {spec!r}")
    clean = spec.strip()
    path = Path(clean)
    if path.is_absolute():
        if path.suffix != ".bddl" or not path.is_file():
            raise FileNotFoundError(f"BDDL file not found: {path}")
        return path.resolve()

    root = bddl_root.resolve() if bddl_root is not None else resolve_bddl_root()
    resolved = (root / clean).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Relative BDDL spec escapes bddl_root: {spec!r}") from exc
    if resolved.suffix != ".bddl" or not resolved.is_file():
        raise FileNotFoundError(f"BDDL file not found under {root}: {clean}")
    return resolved


def resolve_init_file(bddl_path: Path) -> Path | None:
    """Return the companion ``.pruned_init`` file for a LIBERO / LIBERO-Pro BDDL path, if present."""
    parts = list(bddl_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "bddl_files":
            init_parts = parts[:idx] + ["init_files"] + parts[idx + 1 :]
            candidate = Path(*init_parts).with_suffix(".pruned_init")
            return candidate if candidate.is_file() else None
    return None


def collect_libero_pro_tasks(
    bddl_root: Path,
    *,
    cells: Sequence[str] = LIBERO_PRO_CELLS,
    seeds: Sequence[int] = tuple(range(1, 51)),
    max_turns: int = 40,
    relative_specs: bool = True,
) -> list[dict[str, Any]]:
    """Build a deterministic LIBERO-Pro task manifest over the selected cells and seeds."""
    root = Path(bddl_root).resolve()
    records: list[dict[str, Any]] = []
    for cell in cells:
        cell_dir = root / cell
        if not cell_dir.is_dir():
            raise FileNotFoundError(
                f"LIBERO-Pro cell directory missing: {cell_dir}. "
                "Ensure the perturbed BDDL files from zhouxueyang/LIBERO-Pro are installed."
            )
        bddls = sorted(cell_dir.glob("*.bddl"))
        if not bddls:
            raise FileNotFoundError(f"No .bddl files found in {cell_dir}")
        for seed in seeds:
            for bddl in bddls:
                spec = bddl.relative_to(root).as_posix() if relative_specs else str(bddl)
                records.append({"spec": spec, "seed": int(seed), "max_turns": int(max_turns), "cell": cell})
    return records


def _extract_cell(record: dict[str, Any]) -> str:
    cell = record.get("cell")
    if isinstance(cell, str) and cell:
        return cell
    spec = str(record.get("spec", ""))
    parent = Path(spec).parent.name
    return parent or "unknown"


def summarize_libero_pro_episodes(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate LIBERO-Pro evaluation results by cell, suite, perturbation type, and overall."""
    rows = list(records)
    by_cell: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_cell[_extract_cell(row)].append(row)

    def _stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(items)
        succ = sum(1 for item in items if bool(item.get("success")))
        solved_turns = [float(item["turns"]) for item in items if bool(item.get("success")) and "turns" in item]
        all_turns = [float(item["turns"]) for item in items if "turns" in item]
        return {
            "episodes": total,
            "successes": succ,
            "success_rate": (succ / total) if total else 0.0,
            "mean_turns": (sum(all_turns) / len(all_turns)) if all_turns else 0.0,
            "mean_solved_turns": (sum(solved_turns) / len(solved_turns)) if solved_turns else 0.0,
        }

    cell_summary = {cell: _stats(items) for cell, items in sorted(by_cell.items())}

    suite_summary: dict[str, dict[str, Any]] = {}
    for suite in LIBERO_PRO_SUITES:
        suite_items = [row for cell, items in by_cell.items() if cell.startswith(suite + "_") for row in items]
        if suite_items:
            suite_summary[suite] = _stats(suite_items)

    pert_summary: dict[str, dict[str, Any]] = {}
    for pert in LIBERO_PRO_PERTURBATIONS:
        pert_items = [row for cell, items in by_cell.items() if cell.endswith("_" + pert) for row in items]
        if pert_items:
            pert_summary[pert] = _stats(pert_items)

    return {
        "overall": _stats(rows),
        "by_suite": suite_summary,
        "by_perturbation": pert_summary,
        "by_cell": cell_summary,
    }
