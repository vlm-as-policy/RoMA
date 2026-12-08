#!/usr/bin/env python3
"""Summarize LIBERO-Pro evaluation trajectories into 6-cell, 3-suite, and overall metrics.

Example:
  python3 scripts/summarize_libero_pro.py /tmp/libero_pro_episodes.jsonl \
    --tasks-file /tmp/libero_pro_3000.jsonl \
    --json-out /tmp/libero_pro_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from roma.deploy.runner import load_task_manifest
from roma.sim.libero_pro.protocol import summarize_libero_pro_episodes


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.2f}%"


def _render_markdown(summary: dict[str, Any], *, expected: int | None = None, missing: int = 0) -> str:
    ov = summary["overall"]
    lines = [
        "### LIBERO-Pro Summary",
        "",
        f"- **Overall**: **{ov['successes']}/{ov['episodes']} ({_fmt_pct(ov['success_rate'])})**, "
        f"mean turns = {ov['mean_turns']:.2f} (solved = {ov['mean_solved_turns']:.2f})",
    ]
    if expected is not None:
        lines.append(f"- **Completeness**: {ov['episodes']}/{expected} unique episodes ({missing} missing)")

    if summary["by_suite"]:
        lines.extend(["", "| Suite | Solved | Success Rate | Mean Turns (All / Solved) |", "| --- | ---: | ---: | ---: |"])
        for suite, st in summary["by_suite"].items():
            lines.append(
                f"| `{suite}` | {st['successes']}/{st['episodes']} | {_fmt_pct(st['success_rate'])} "
                f"| {st['mean_turns']:.2f} / {st['mean_solved_turns']:.2f} |"
            )

    if summary["by_perturbation"]:
        lines.extend(["", "| Perturbation | Solved | Success Rate | Mean Turns (All / Solved) |", "| --- | ---: | ---: | ---: |"])
        for pert, st in summary["by_perturbation"].items():
            lines.append(
                f"| `{pert}` | {st['successes']}/{st['episodes']} | {_fmt_pct(st['success_rate'])} "
                f"| {st['mean_turns']:.2f} / {st['mean_solved_turns']:.2f} |"
            )

    if summary["by_cell"]:
        lines.extend(["", "| Cell | Solved | Success Rate | Mean Turns (All / Solved) |", "| --- | ---: | ---: | ---: |"])
        for cell, st in summary["by_cell"].items():
            lines.append(
                f"| `{cell}` | {st['successes']}/{st['episodes']} | {_fmt_pct(st['success_rate'])} "
                f"| {st['mean_turns']:.2f} / {st['mean_solved_turns']:.2f} |"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize LIBERO-Pro episode JSONL results.")
    parser.add_argument("episodes_jsonl", type=Path, help="Episode JSONL produced by roma-eval")
    parser.add_argument("--tasks-file", type=Path, default=None, help="Optional manifest to verify completeness")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON summary")
    args = parser.parse_args()

    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    with args.episodes_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            dedup[(str(row["spec"]), int(row["seed"]))] = row

    records = list(dedup.values())
    summary = summarize_libero_pro_episodes(records)

    expected: int | None = None
    missing = 0
    if args.tasks_file is not None:
        manifest = load_task_manifest(args.tasks_file)
        expected_keys = {(t["spec"], int(t["seed"])) for t in manifest}
        expected = len(expected_keys)
        missing = len(expected_keys - set(dedup))
        summary["expected"] = expected
        summary["missing"] = missing
        summary["complete"] = missing == 0

    print(_render_markdown(summary, expected=expected, missing=missing))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
