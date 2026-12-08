#!/usr/bin/env python3
"""Summarize RoboLab-120 evaluation results into overall and per-difficulty tables.

Examples:
  python3 scripts/summarize_robolab.py ./runs/robolab_1200 --expected-episodes-per-task 10
  python3 scripts/summarize_robolab.py ./runs/robolab_1200 --json-out ./runs/robolab_1200/robolab_report.json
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

from roma.sim.robolab.protocol import load_robolab_results, load_task_table, summarize_robolab_results


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.1f}%"


def _render_markdown(summary: dict[str, Any]) -> str:
    ov = summary["overall"]
    lines = [
        "### RoboLab-120 Summary",
        "",
        f"- **Overall**: **{ov['successes']}/{ov['episodes']} ({_fmt_pct(ov['success_rate'])})**, "
        f"Score = **{ov['score_pct']:.1f}** ({ov['score']:.3f}), "
        f"solved tasks = {ov['tasks_solved_at_least_once']}/{ov['tasks_seen']}, "
        f"mean turns = {ov['mean_turns']:.1f}, mean steps = {ov['mean_steps']:.0f}",
    ]
    if "expected_episodes" in summary:
        extra_note = f", {summary['extra_episodes']} extra" if summary.get("extra_episodes") else ""
        lines.append(
            f"- **Completeness**: {ov['episodes']}/{summary['expected_episodes']} episodes "
            f"({summary['missing_episodes']} missing{extra_note}, {ov['errors']} errors)"
        )
    elif ov["errors"]:
        lines.append(f"- **Errors**: {ov['errors']}")
    if ov["scored_episodes"] < ov["episodes"]:
        lines.append(
            f"- **Scored episodes**: {ov['scored_episodes']}/{ov['episodes']} "
            f"(missing/diverged/errored episodes counted as 0.0 in Score)"
        )

    if ov["end_reasons"]:
        reasons = ", ".join(f"{k}={v}" for k, v in ov["end_reasons"].items())
        lines.append(f"- **Termination reasons**: {reasons}")

    if summary["by_difficulty"]:
        lines.extend(
            [
                "",
                "| Difficulty | Tasks Solved | Episodes | Success Rate | Score (/100) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for diff, st in summary["by_difficulty"].items():
            total_t = st.get("total_tasks_in_tier") or st["tasks_seen"]
            lines.append(
                f"| `{diff}` | {st['tasks_solved_at_least_once']}/{total_t} | "
                f"{st['successes']}/{st['episodes']} | {_fmt_pct(st['success_rate'])} | {st['score_pct']:.1f} |"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RoboLab-120 evaluation outputs.")
    parser.add_argument(
        "source",
        type=Path,
        help="Run directory containing episodes/<Task>/epXX/result.json (or a JSONL result file)",
    )
    parser.add_argument(
        "--task-table",
        type=Path,
        default=None,
        help="Optional task table CSV (defaults to bundled roma/sim/robolab/tasks_120.csv)",
    )
    parser.add_argument(
        "--expected-episodes-per-task",
        type=int,
        default=None,
        help="Expected episodes per task for completeness reporting (e.g. 10 for 1,200 rollouts)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON report")
    args = parser.parse_args()

    table = load_task_table(args.task_table)
    records = load_robolab_results(args.source)
    summary = summarize_robolab_results(
        records,
        table,
        expected_episodes_per_task=args.expected_episodes_per_task,
    )

    print(_render_markdown(summary))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
