#!/usr/bin/env python3
"""Generate a portable JSONL task manifest for LIBERO-Pro zero-shot evaluation.

By default, generates the full 3,000-episode CaP-X 6-cell protocol:
  3 suites (libero_spatial, libero_object, libero_goal)
  x 2 perturbations (swap, task)
  x 10 tasks per cell
  x 50 official initial states (seeds 1..50).

Example:
  # Full 3,000-episode manifest
  python3 scripts/prepare_libero_pro_tasks.py --output /tmp/libero_pro_3000.jsonl

  # Fast 60-episode smoke manifest (seed 1 across all 60 tasks)
  python3 scripts/prepare_libero_pro_tasks.py --seeds 1 --output /tmp/libero_pro_60.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from roma.sim.libero_pro.protocol import LIBERO_PRO_CELLS, collect_libero_pro_tasks, resolve_bddl_root


def parse_seeds(spec: str) -> list[int]:
    """Parse a seed specification like ``1..50``, ``1-10``, or ``1,2,3``."""
    seeds: list[int] = []
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if ".." in token:
            lo_s, hi_s = token.split("..", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid seed range: {token!r}")
            seeds.extend(range(lo, hi + 1))
        elif "-" in token and not token.startswith("-"):
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid seed range: {token!r}")
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(token))
    if not seeds:
        raise ValueError(f"Seed specification yielded no seeds: {spec!r}")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a portable JSONL task manifest for LIBERO-Pro evaluation.")
    parser.add_argument("--bddl-root", type=Path, default=None, help="Path to LIBERO-Pro bddl_files directory")
    parser.add_argument(
        "--cells",
        nargs="+",
        default=list(LIBERO_PRO_CELLS),
        help="LIBERO-Pro cells to include (default: all 6 CaP-X cells)",
    )
    parser.add_argument("--seeds", default="1..50", help="Seed list/range (e.g. '1..50', '1..10', '1')")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--absolute-specs", action="store_true", help="Write absolute BDDL paths instead of relative specs")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSONL manifest path")
    args = parser.parse_args()

    bddl_root = resolve_bddl_root(args.bddl_root)
    seeds = parse_seeds(args.seeds)
    records = collect_libero_pro_tasks(
        bddl_root,
        cells=args.cells,
        seeds=seeds,
        max_turns=args.max_turns,
        relative_specs=not args.absolute_specs,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Wrote {len(records)} tasks ({len(args.cells)} cells x {len(seeds)} seeds) "
        f"from {bddl_root} -> {args.output}"
    )


if __name__ == "__main__":
    main()
