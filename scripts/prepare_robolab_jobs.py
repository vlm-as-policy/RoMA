#!/usr/bin/env python3
"""Generate a portable RoboLab-120 evaluation job manifest.

Each line has the format ``<TaskClass> <ep_start> <ep_end>`` (inclusive), allowing
one Isaac Sim process to build a task scene once and roll out a small batch of
episodes before releasing the job.

Examples:
  # Full 1,200-episode benchmark (120 tasks x 10 episodes, 2 episodes per job)
  python3 scripts/prepare_robolab_jobs.py --output ./runs/robolab/jobs.txt

  # Fast 120-episode pass (1 episode per task)
  python3 scripts/prepare_robolab_jobs.py --episodes 1 --episodes-per-job 1 --output ./runs/robolab/jobs_120.txt

  # Complex tier only (17 tasks x 10 episodes = 170 rollouts)
  python3 scripts/prepare_robolab_jobs.py --difficulties complex --output ./runs/robolab/jobs_complex.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from roma.sim.robolab.protocol import ROBOLAB_DIFFICULTIES, collect_robolab_jobs, load_task_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a RoboLab-120 job list for multi-GPU workers.")
    parser.add_argument(
        "--task-table",
        type=Path,
        default=None,
        help="Optional CSV path (defaults to bundled roma/sim/robolab/tasks_120.csv)",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per task (default: 10 -> 1,200 rollouts)")
    parser.add_argument("--start-episode", type=int, default=0, help="Starting episode index (default: 0)")
    parser.add_argument(
        "--episodes-per-job",
        type=int,
        default=2,
        help="Episodes grouped into one scene build job (default: 2)",
    )
    parser.add_argument(
        "--difficulties",
        nargs="+",
        choices=ROBOLAB_DIFFICULTIES,
        default=None,
        help="Optional subset of difficulty tiers to include",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Optional explicit list of RoboLab task class names",
    )
    parser.add_argument(
        "--no-sort-by-duration",
        action="store_true",
        help="Keep task-table order instead of scheduling longer-horizon tasks first",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination job file path")
    args = parser.parse_args()

    tasks = load_task_table(args.task_table)
    jobs = collect_robolab_jobs(
        tasks,
        episodes=args.episodes,
        start_episode=args.start_episode,
        episodes_per_job=args.episodes_per_job,
        difficulties=args.difficulties,
        task_filter=args.tasks,
        sort_by_duration=not args.no_sort_by_duration,
    )
    if not jobs:
        raise SystemExit("No jobs matched the selected filters.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{task} {e0} {e1}\n" for task, e0, e1 in jobs]
    args.output.write_text("".join(lines), encoding="utf-8")

    total_eps = sum(e1 - e0 + 1 for _, e0, e1 in jobs)
    unique_tasks = len({task for task, _, _ in jobs})
    print(f"Wrote {len(jobs)} jobs ({unique_tasks} tasks, {total_eps} episodes) -> {args.output}")


if __name__ == "__main__":
    main()
