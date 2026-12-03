"""Public RoMA observation, reply, and primitive action protocol."""

from roma.protocol.actions import (
    MAX_COMMANDS_PER_TURN,
    POINT_PRESETS,
    PrimitiveCommand,
    format_command,
    parse_command,
    parse_commands,
)
from roma.protocol.prompt import (
    DEFAULT_SYSTEM_PROMPT,
    CameraCalibration,
    approach_axis_from_preset,
    build_openai_messages,
    build_system_prompt,
    build_verl_messages,
    format_camera_block,
    format_observation_text,
    format_sft_user_content,
)
from roma.protocol.reply import ParsedReply, parse_reply, split_think, validate_reply

__all__ = [
    "CameraCalibration",
    "DEFAULT_SYSTEM_PROMPT",
    "MAX_COMMANDS_PER_TURN",
    "POINT_PRESETS",
    "ParsedReply",
    "PrimitiveCommand",
    "approach_axis_from_preset",
    "build_openai_messages",
    "build_system_prompt",
    "build_verl_messages",
    "format_camera_block",
    "format_command",
    "format_observation_text",
    "format_sft_user_content",
    "parse_command",
    "parse_commands",
    "parse_reply",
    "split_think",
    "validate_reply",
]
