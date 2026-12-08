"""RoboLab-120 (Isaac Sim / DROID) zero-shot evaluation backend for RoMA.

Pure-Python prompt formatting, command parsing, job manifest generation, and
result summarization live in :mod:`roma.sim.robolab.protocol` so CPU-only
installations and unit tests run without Isaac Sim or RoboLab installed.
"""

from roma.sim.robolab.protocol import (
    IMAGE_SIZE,
    MAX_COMMANDS,
    OVER_SHOULDER_CROP,
    PRESETS,
    ROBOLAB_DIFFICULTIES,
    WRIST_WIDE_CROP,
    brief,
    build_robolab_system_prompt,
    build_robolab_turn_prompt,
    calibration_text,
    collect_robolab_jobs,
    default_task_table_path,
    front_description,
    history_line,
    load_robolab_jobs,
    load_robolab_results,
    load_task_table,
    merge_moves,
    parse_robolab_command,
    parse_robolab_reply,
    project_point,
    result_line,
    state_text,
    summarize_robolab_results,
    validate_robolab_reply,
    wrist_description,
)

__all__ = [
    "IMAGE_SIZE",
    "MAX_COMMANDS",
    "OVER_SHOULDER_CROP",
    "PRESETS",
    "ROBOLAB_DIFFICULTIES",
    "WRIST_WIDE_CROP",
    "brief",
    "build_robolab_system_prompt",
    "build_robolab_turn_prompt",
    "calibration_text",
    "collect_robolab_jobs",
    "default_task_table_path",
    "front_description",
    "history_line",
    "load_robolab_jobs",
    "load_robolab_results",
    "load_task_table",
    "merge_moves",
    "parse_robolab_command",
    "parse_robolab_reply",
    "project_point",
    "result_line",
    "state_text",
    "summarize_robolab_results",
    "validate_robolab_reply",
    "wrist_description",
]
