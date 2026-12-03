"""Parser and validator for RoMA structured replies (<think>, NOTES, COMMANDS)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from roma.protocol.actions import MAX_COMMANDS_PER_TURN, PrimitiveCommand, parse_commands

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_SECTION_HEADER_RE = re.compile(r"^\s*(REASONING|NOTES|COMMANDS)\s*:\s*(.*)$", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedReply:
    """Structured sections extracted from a single RoMA policy reply."""

    thinking: str
    notes: str
    raw_commands: tuple[str, ...]
    commands: tuple[PrimitiveCommand, ...] = ()


def split_think(text: str) -> tuple[str, str]:
    """Separate reasoning inside ``<think>...</think>`` from the visible body.

    Also handles replies generated when the prompt template already opened
    ``<think>`` (so only a closing ``</think>`` appears in the completion), as
    well as truncated unclosed ``<think>`` blocks.
    """
    source = text or ""
    think_parts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            think_parts.append(inner)
        return ""

    body = _THINK_BLOCK_RE.sub(_collect, source)
    if "<think>" in body:
        prefix, tail = body.split("<think>", 1)
        if tail.strip():
            think_parts.append(tail.strip())
        body = prefix
    elif "</think>" in body:
        prefix, tail = body.rsplit("</think>", 1)
        if prefix.strip():
            think_parts.append(prefix.strip())
        body = tail
    return "\n".join(think_parts).strip(), body


def parse_reply(text: str) -> ParsedReply:
    """Extract thinking, NOTES, and raw COMMANDS lines without enforcing command syntax."""
    thinking_prefix, visible_body = split_think(text)
    sections: dict[str, list[str]] = {"reasoning": [], "notes": [], "commands": []}
    if thinking_prefix:
        sections["reasoning"].append(thinking_prefix)

    current = "reasoning"
    for line in visible_body.splitlines():
        match = _SECTION_HEADER_RE.match(line)
        if match:
            current = match.group(1).lower()
            inline = match.group(2).strip()
            if inline:
                sections[current].append(inline)
            continue
        sections[current].append(line)

    raw_commands = tuple(line.strip() for line in sections["commands"] if line.strip())
    return ParsedReply(
        thinking="\n".join(sections["reasoning"]).strip(),
        notes="\n".join(sections["notes"]).strip(),
        raw_commands=raw_commands,
    )


def validate_reply(
    text: str,
    *,
    max_commands: int = MAX_COMMANDS_PER_TURN,
    allow_done: bool = True,
) -> tuple[ParsedReply | None, str | None]:
    """Validate a model reply against the RoMA output contract.

    Returns ``(ParsedReply, None)`` when valid or ``(None, error_reason)`` when
    malformed.
    """
    if not isinstance(text, str) or not text.strip():
        return None, "Empty reply; expected <think>...</think>, NOTES:, and COMMANDS: sections"

    _, visible_body = split_think(text)
    if not re.search(r"^\s*COMMANDS\s*:", visible_body, re.IGNORECASE | re.MULTILINE):
        return None, "Missing COMMANDS: section outside <think>"

    parsed = parse_reply(text)
    try:
        commands = parse_commands(parsed.raw_commands, max_commands=max_commands, allow_done=allow_done)
    except ValueError as exc:
        return None, str(exc)

    return (
        ParsedReply(
            thinking=parsed.thinking,
            notes=parsed.notes,
            raw_commands=parsed.raw_commands,
            commands=tuple(commands),
        ),
        None,
    )
