"""Primitive action vocabulary for RoMA (Paper Appendix A, Table 7).

All Cartesian displacements are expressed in centimetres in the robot base frame
(+x forward, +y left, +z up) and all wrist rotations in degrees. Up to four
primitive commands may be issued in a single turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

MAX_COMMANDS_PER_TURN = 4
TRANSLATION_AXES = ("x", "y", "z")
ROTATION_AXES = ("yaw", "pitch", "roll")
POINT_PRESETS = ("down", "down15", "down30", "down45", "down60", "down75", "forward")
GRIPPER_STATES = ("open", "close")


@dataclass(frozen=True)
class PrimitiveCommand:
    """One parsed primitive command from the RoMA action vocabulary."""

    op: str
    args: tuple[str | float, ...] = ()

    def to_canonical(self) -> str:
        return format_command(self)


def _parse_finite_float(token: str, context: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(f"Expected numeric value for {context}, got {token!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value for {context}: {token!r}")
    return value


def parse_command(line: str, *, allow_done: bool = True) -> PrimitiveCommand:
    """Parse one primitive command line into a validated ``PrimitiveCommand``."""
    stripped = line.strip()
    if not stripped:
        raise ValueError("Empty command line")

    tokens = stripped.split()
    head = tokens[0].lower()

    if head == "move":
        if len(tokens) == 4:
            dx = _parse_finite_float(tokens[1], "move dx")
            dy = _parse_finite_float(tokens[2], "move dy")
            dz = _parse_finite_float(tokens[3], "move dz")
            return PrimitiveCommand("move", (dx, dy, dz))
        if len(tokens) == 3 and tokens[1].lower() in TRANSLATION_AXES:
            axis = tokens[1].lower()
            dist = _parse_finite_float(tokens[2], f"move {axis}")
            return PrimitiveCommand("move_axis", (axis, dist))
        raise ValueError(f"Invalid move command: {line!r} (expected 'move dx dy dz' or 'move x|y|z d')")

    if head == "rotate":
        if len(tokens) == 3 and tokens[1].lower() in ROTATION_AXES:
            axis = tokens[1].lower()
            angle = _parse_finite_float(tokens[2], f"rotate {axis}")
            return PrimitiveCommand("rotate", (axis, angle))
        raise ValueError(f"Invalid rotate command: {line!r} (expected 'rotate yaw|pitch|roll angle')")

    if head == "point":
        if len(tokens) == 2 and tokens[1].lower() in POINT_PRESETS:
            return PrimitiveCommand("point", (tokens[1].lower(),))
        raise ValueError(f"Invalid point command: {line!r} (expected one of {POINT_PRESETS})")

    if head == "gripper":
        if len(tokens) == 2:
            raw = tokens[1].lower()
            if raw in GRIPPER_STATES:
                return PrimitiveCommand("gripper", (raw,))
            try:
                opening = _parse_finite_float(tokens[1], "gripper opening")
            except ValueError:
                pass
            else:
                if 0.0 <= opening <= 1.0:
                    return PrimitiveCommand("gripper", (opening,))
        raise ValueError(
            f"Invalid gripper command: {line!r} (expected 'gripper open', 'gripper close', or 'gripper <0..1>')"
        )

    if head in ("home", "wait"):
        if len(tokens) != 1:
            raise ValueError(f"Command {head!r} takes no arguments: {line!r}")
        return PrimitiveCommand(head)

    if head == "done":
        if not allow_done:
            raise ValueError("'done' command is disabled by the environment")
        if len(tokens) != 1:
            raise ValueError(f"Command 'done' takes no arguments: {line!r}")
        return PrimitiveCommand("done")

    raise ValueError(f"Unknown primitive command: {line!r}")


def format_command(cmd: PrimitiveCommand) -> str:
    """Format a ``PrimitiveCommand`` into its canonical text representation."""
    if cmd.op == "move":
        dx, dy, dz = cmd.args
        return f"move {dx:g} {dy:g} {dz:g}"
    if cmd.op == "move_axis":
        axis, dist = cmd.args
        return f"move {axis} {dist:g}"
    if cmd.op == "rotate":
        axis, angle = cmd.args
        return f"rotate {axis} {angle:g}"
    if cmd.op == "point":
        return f"point {cmd.args[0]}"
    if cmd.op == "gripper":
        arg = cmd.args[0]
        return f"gripper {arg:g}" if isinstance(arg, float) else f"gripper {arg}"
    if cmd.op in ("home", "wait", "done"):
        return cmd.op
    raise ValueError(f"Unsupported command op: {cmd.op!r}")


def parse_commands(
    lines: Iterable[str],
    *,
    max_commands: int = MAX_COMMANDS_PER_TURN,
    allow_done: bool = True,
) -> list[PrimitiveCommand]:
    """Parse and validate a turn's list of primitive command lines."""
    if max_commands < 1:
        raise ValueError("max_commands must be >= 1")
    raw_lines = [line.strip() for line in lines if line and line.strip()]
    if not raw_lines:
        raise ValueError("COMMANDS section contains no commands")
    if len(raw_lines) > max_commands:
        raise ValueError(f"At most {max_commands} commands allowed per turn, got {len(raw_lines)}")
    return [parse_command(line, allow_done=allow_done) for line in raw_lines]
