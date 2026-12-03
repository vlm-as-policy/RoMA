"""Convert RoMA simulator task manifests (JSONL) into veRL Parquet datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_tasks(path: Path) -> list[dict[str, Any]]:
    """Load and validate task rows from a JSONL manifest."""
    tasks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            spec = item.get("spec")
            if not isinstance(spec, str) or not spec.strip():
                raise ValueError(f"{path}:{line_no}: 'spec' must be a non-empty string")
            if "seed" not in item or isinstance(item["seed"], bool):
                raise ValueError(f"{path}:{line_no}: 'seed' must be an integer")
            seed = int(item["seed"])
            max_turns = int(item.get("max_turns", 40))
            if max_turns < 1:
                raise ValueError(f"{path}:{line_no}: 'max_turns' must be >= 1, got {max_turns}")
            data_source = str(item.get("data_source") or "roma")
            tasks.append({"spec": spec, "seed": seed, "max_turns": max_turns, "data_source": data_source})
    if not tasks:
        raise ValueError(f"Task manifest is empty: {path}")
    return tasks


def build_rl_records(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build veRL RLHFDataset-compatible row dicts from validated task entries."""
    records: list[dict[str, Any]] = []
    for index, task in enumerate(tasks):
        info = {
            "index": index,
            "spec": task["spec"],
            "seed": int(task["seed"]),
            "max_turns": int(task["max_turns"]),
        }
        records.append(
            {
                "data_source": task["data_source"],
                "prompt": [{"role": "user", "content": task["spec"]}],
                "extra_info": info,
                "reward_model": {"style": "rule", "ground_truth": ""},
            }
        )
    return records


def write_rl_parquet(source: Path, destination: Path) -> int:
    """Convert a JSONL task manifest to Parquet and return the number of written rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    records = build_rl_records(load_tasks(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), destination)
    return len(records)
