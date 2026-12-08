"""LIBERO-Pro (MuJoCo / robosuite) simulator backend for zero-shot RoMA evaluation.

Heavy simulation dependencies (``mujoco``, ``robosuite``, ``libero``/``liberopro``,
``numpy``, ``scipy``, ``torch``) are imported lazily inside :mod:`roma.sim.libero_pro.world`
so lightweight CPU client installations can use the protocol, manifest, and summary
utilities without installing MuJoCo.
"""

from roma.sim.libero_pro.protocol import (
    DEFAULT_PROMPT_VARIANT,
    LIBERO_PRO_CELLS,
    LIBERO_PRO_SUITES,
    PROMPT_VARIANTS,
    build_libero_system_prompt,
    build_libero_turn_prompt,
    canonical_libero_command,
    collect_libero_pro_tasks,
    format_camera_calibration,
    format_libero_command,
    format_result_line,
    parse_libero_command,
    parse_libero_reply,
    resolve_bddl_path,
    resolve_bddl_root,
    resolve_init_file,
    summarize_libero_pro_episodes,
    validate_libero_reply,
)

__all__ = [
    "DEFAULT_PROMPT_VARIANT",
    "LIBERO_PRO_CELLS",
    "LIBERO_PRO_SUITES",
    "PROMPT_VARIANTS",
    "build_libero_system_prompt",
    "build_libero_turn_prompt",
    "canonical_libero_command",
    "collect_libero_pro_tasks",
    "format_camera_calibration",
    "format_libero_command",
    "format_result_line",
    "parse_libero_command",
    "parse_libero_reply",
    "resolve_bddl_path",
    "resolve_bddl_root",
    "resolve_init_file",
    "summarize_libero_pro_episodes",
    "validate_libero_reply",
]
