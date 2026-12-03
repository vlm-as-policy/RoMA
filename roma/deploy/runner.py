"""Closed-loop episode and batch evaluation runner for RoMA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from roma.deploy.client import predict
from roma.sim.http_client import SimulatorClient


def _to_data_urls(frames: list[str] | None) -> list[str]:
    urls = []
    for frame in frames or []:
        urls.append(frame if frame.startswith("data:") else "data:image/jpeg;base64," + frame)
    return urls


def run_episode(
    sim_url: str,
    base_url: str,
    model: str,
    spec: str,
    seed: int,
    max_turns: int,
    *,
    temperature: float = 0.3,
    top_p: float = 1.0,
    max_tokens: int = 4096,
    enable_thinking: bool = True,
    reasoning_effort: str | None = "medium",
    record_turns: bool = False,
) -> dict[str, Any]:
    """Execute one closed-loop episode between a RoMA HTTP simulator and a vLLM server."""
    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    sim = SimulatorClient(sim_url)
    t_start = time.monotonic()
    obs = sim.reset(spec=spec, seed=seed, max_turns=max_turns)
    episode_id = obs["episode_id"]
    system = obs["system"]
    turn_log: list[dict[str, Any]] = []
    llm_seconds = 0.0

    try:
        for turn in range(1, max_turns + 1):
            images = _to_data_urls(obs.get("images"))
            t_llm = time.monotonic()
            reply = predict(
                base_url,
                model,
                obs.get("system", system),
                obs["user_text"],
                images,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            llm_dt = time.monotonic() - t_llm
            llm_seconds += llm_dt
            step_obs = sim.step(episode_id=episode_id, reply=reply)
            if record_turns:
                turn_log.append(
                    {
                        "turn": turn,
                        "user_text": obs["user_text"],
                        "reply": reply,
                        "done": bool(step_obs["done"]),
                        "outcome": step_obs.get("outcome"),
                        "llm_seconds": round(llm_dt, 3),
                    }
                )
            obs = step_obs
            if obs["done"]:
                result: dict[str, Any] = {
                    "spec": spec,
                    "seed": int(seed),
                    "outcome": obs["outcome"],
                    "success": obs["outcome"] == "success",
                    "turns": turn,
                    "llm_seconds": round(llm_seconds, 3),
                    "total_seconds": round(time.monotonic() - t_start, 3),
                }
                if record_turns:
                    result["trajectory"] = turn_log
                return result

        result = {
            "spec": spec,
            "seed": int(seed),
            "outcome": "turn_limit",
            "success": False,
            "turns": max_turns,
            "llm_seconds": round(llm_seconds, 3),
            "total_seconds": round(time.monotonic() - t_start, 3),
        }
        if record_turns:
            result["trajectory"] = turn_log
        return result
    finally:
        try:
            sim.close(episode_id=episode_id)
        except Exception:
            pass


def evaluate_tasks(
    tasks_path: Path,
    sim_url: str,
    base_url: str,
    model: str,
    *,
    temperature: float = 0.3,
    top_p: float = 1.0,
    max_tokens: int = 4096,
    enable_thinking: bool = True,
    reasoning_effort: str | None = "medium",
    output_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run all tasks in a JSONL manifest and return summary metrics."""
    results: list[dict[str, Any]] = []
    with tasks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            task = json.loads(line)
            res = run_episode(
                sim_url,
                base_url,
                model,
                spec=task["spec"],
                seed=int(task["seed"]),
                max_turns=int(task.get("max_turns", 40)),
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                record_turns=output_jsonl is not None,
            )
            results.append(res)

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl.open("w", encoding="utf-8") as out:
            for res in results:
                out.write(json.dumps(res, ensure_ascii=False) + "\n")

    n = len(results)
    n_ok = sum(1 for r in results if r["success"])
    return {
        "episodes": n,
        "successes": n_ok,
        "success_rate": (n_ok / n) if n else 0.0,
        "mean_turns": (sum(r["turns"] for r in results) / n) if n else 0.0,
        "results": [{k: v for k, v in r.items() if k != "trajectory"} for r in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop RoMA episode(s) against an HTTP simulator.")
    parser.add_argument("--sim-url", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--spec", help="Single task spec identifier")
    group.add_argument("--tasks-file", type=Path, help="JSONL manifest of tasks to evaluate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSONL path to record trajectories")
    args = parser.parse_args()

    thinking = not args.no_thinking
    effort = None if args.no_thinking else args.reasoning_effort

    if args.tasks_file is not None:
        summary = evaluate_tasks(
            args.tasks_file,
            args.sim_url,
            args.base_url,
            args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            enable_thinking=thinking,
            reasoning_effort=effort,
            output_jsonl=args.output,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        result = run_episode(
            args.sim_url,
            args.base_url,
            args.model,
            args.spec,
            args.seed,
            args.max_turns,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            enable_thinking=thinking,
            reasoning_effort=effort,
            record_turns=args.output is not None,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "trajectory"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
