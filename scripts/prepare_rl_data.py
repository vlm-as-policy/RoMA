#!/usr/bin/env python3
"""Convert a RoMA RL task JSONL manifest into a veRL-compatible Parquet file."""

from __future__ import annotations

import argparse
from pathlib import Path

from roma.data.rl import write_rl_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Input JSONL task manifest")
    parser.add_argument("destination", type=Path, help="Output Parquet path")
    args = parser.parse_args()
    count = write_rl_parquet(args.source, args.destination)
    print(f"Wrote {count} task rows to {args.destination}")


if __name__ == "__main__":
    main()
