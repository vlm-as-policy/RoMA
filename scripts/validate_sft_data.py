#!/usr/bin/env python3
"""Validate an ms-swift SFT JSONL dataset against RoMA's multimodal format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from roma.data.sft import validate_sft_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to SFT JSONL file")
    parser.add_argument("--image-root", type=Path, default=None, help="Root directory for relative image paths")
    parser.add_argument("--no-check-files", action="store_true", help="Skip checking whether image files exist on disk")
    parser.add_argument(
        "--check-robot-replies",
        action="store_true",
        help="Also validate every assistant reply against the RoMA NOTES:/COMMANDS: schema",
    )
    args = parser.parse_args()

    report = validate_sft_jsonl(
        args.dataset,
        image_root=args.image_root,
        check_files=not args.no_check_files,
        check_robot_replies=args.check_robot_replies,
    )
    print(
        f"Validated {args.dataset}: rows={report.rows}, vision={report.vision_rows}, "
        f"text_only={report.text_only_rows}, warnings={len(report.warnings)}, errors={len(report.errors)}"
    )
    for warn in report.warnings[:10]:
        print(f"WARN: {warn}", file=sys.stderr)
    for err in report.errors[:20]:
        print(f"ERROR: {err}", file=sys.stderr)
    if not report.ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
