"""Validate ms-swift SFT JSONL files for RoMA training parity."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from roma.protocol.reply import validate_reply


@dataclass
class SFTValidationReport:
    """Summary of an SFT JSONL validation pass."""

    rows: int = 0
    vision_rows: int = 0
    text_only_rows: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_sft_jsonl(
    path: Path,
    *,
    image_root: Path | None = None,
    check_files: bool = True,
    check_robot_replies: bool = False,
) -> SFTValidationReport:
    """Validate an ms-swift JSONL file against RoMA's multimodal SFT schema."""
    report = SFTValidationReport()
    base_dir = image_root if image_root is not None else path.parent

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            report.rows += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                report.errors.append(f"line {line_no}: invalid JSON ({exc})")
                continue

            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                report.errors.append(f"line {line_no}: 'messages' must contain at least user and assistant turns")
                continue

            roles = [m.get("role") for m in messages if isinstance(m, dict)]
            if len(roles) != len(messages) or roles[-1] != "assistant":
                report.errors.append(f"line {line_no}: final message must have role 'assistant'")
                continue

            images = row.get("images") or []
            if not isinstance(images, list) or not all(isinstance(p, str) and p for p in images):
                report.errors.append(f"line {line_no}: 'images' must be a list of non-empty path strings")
                continue

            placeholder_count = sum(str(m.get("content", "")).count("<image>") for m in messages)
            if placeholder_count != len(images):
                report.errors.append(
                    f"line {line_no}: found {placeholder_count} <image> markers but {len(images)} image paths"
                )

            if images:
                report.vision_rows += 1
                user_texts = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
                for ut in user_texts:
                    if "<image>" in ut:
                        prefix = ut.split("<image>", 1)[0].strip()
                        if not prefix:
                            report.warnings.append(
                                f"line {line_no}: <image> appears before user text; RoMA expects text before images"
                            )
                if check_files:
                    for rel_path in images:
                        img_path = Path(rel_path)
                        if not img_path.is_absolute():
                            img_path = base_dir / img_path
                        if not img_path.is_file():
                            report.errors.append(f"line {line_no}: missing image file {img_path}")
            else:
                report.text_only_rows += 1

            if check_robot_replies:
                assistant_text = str(messages[-1].get("content", ""))
                _, err = validate_reply(assistant_text)
                if err is not None:
                    report.errors.append(f"line {line_no}: invalid assistant reply ({err})")

    if report.rows == 0:
        report.errors.append(f"SFT file is empty: {path}")
    return report
