"""Closed-loop episode and concurrent batch evaluation runner for RoMA."""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator, Sequence

from roma.deploy.client import predict
from roma.sim.http_client import SimulatorClient, SimulatorHTTPError
from roma.sim.libero_pro.protocol import summarize_libero_pro_episodes


def _to_data_urls(frames: list[str] | None) -> list[str]:
    urls = []
    for frame in frames or []:
        urls.append(frame if frame.startswith("data:") else "data:image/jpeg;base64," + frame)
    return urls


def _split_urls(url_spec: str | Sequence[str]) -> list[str]:
    if isinstance(url_spec, str):
        urls = [u.strip().rstrip("/") for u in url_spec.split(",") if u.strip()]
    else:
        urls = [str(u).strip().rstrip("/") for u in url_spec if str(u).strip()]
    if not urls:
        raise ValueError("Expected at least one non-empty URL")
    return urls


class _ReplicaPool:
    """Thread-safe least-loaded selector across one or more OpenAI-compatible model URLs."""

    def __init__(self, base_urls: str | Sequence[str]) -> None:
        self._lock = threading.Lock()
        self._load: dict[str, int] = {u: 0 for u in _split_urls(base_urls)}

    @contextlib.contextmanager
    def acquire(self) -> Iterator[str]:
        with self._lock:
            url = min(self._load, key=lambda k: (self._load[k], random.random()))
            self._load[url] += 1
        try:
            yield url
        finally:
            with self._lock:
                self._load[url] -= 1


@contextlib.contextmanager
def _keepalive_lease(sim: SimulatorClient, episode_id: str, interval_s: float = 60.0) -> Iterator[None]:
    """Keep a long-running simulator episode alive while waiting for model inference."""
    stopped = threading.Event()

    def _beat() -> None:
        while not stopped.wait(interval_s):
            try:
                sim.keepalive(episode_id=episode_id)
            except SimulatorHTTPError as exc:
                if exc.status == 404:
                    return
            except Exception:  # noqa: BLE001
                pass

    thread = threading.Thread(target=_beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()


def _reset_with_capacity_wait(
    sim_urls: list[str],
    *,
    spec: str,
    seed: int,
    max_turns: int,
    reset_extra: dict[str, Any] | None = None,
    timeout: float = 300.0,
    capacity_wait_s: float = 600.0,
) -> tuple[SimulatorClient, dict[str, Any]]:
    deadline = time.monotonic() + max(1.0, float(capacity_wait_s))
    delay = 0.5
    while True:
        busy_seen = False
        last_exc: Exception | None = None
        for url in random.sample(sim_urls, len(sim_urls)):
            client = SimulatorClient(url, timeout=timeout)
            try:
                obs = client.reset(spec=spec, seed=seed, max_turns=max_turns, extra=reset_extra)
                return client, obs
            except SimulatorHTTPError as exc:
                if exc.status == 429:
                    busy_seen = True
                    last_exc = exc
                    continue
                if len(sim_urls) > 1 and _is_retryable_sim_error(exc):
                    last_exc = exc
                    continue
                raise
            except OSError as exc:
                last_exc = exc
                if len(sim_urls) == 1:
                    raise
        if not busy_seen or time.monotonic() >= deadline:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError(f"Timed out waiting for simulator capacity for {spec} seed={seed}")
        time.sleep(delay + random.random() * 0.25)
        delay = min(delay * 2.0, 10.0)


def _is_retryable_sim_error(exc: Exception) -> bool:
    if isinstance(exc, OSError):
        return True
    if isinstance(exc, SimulatorHTTPError):
        if exc.status in (429, 502, 503, 504):
            return True
        if exc.status == 500:
            body_l = exc.body.lower()
            return '"retryable": true' in body_l or "worker died" in body_l or "unknown episode" in body_l
    return False


def load_task_manifest(tasks_path: Path, *, default_max_turns: int = 40) -> list[dict[str, Any]]:
    """Load tasks from either JSONL (``{"spec", "seed", "max_turns"?}``) or text (``<spec> <seed>``)."""
    tasks: list[dict[str, Any]] = []
    with tasks_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("{"):
                item = json.loads(line)
                if "spec" not in item:
                    raise ValueError(f"{tasks_path}:{line_no}: JSONL task missing 'spec'")
                tasks.append(
                    {
                        **item,
                        "spec": str(item["spec"]),
                        "seed": int(item.get("seed", 0)),
                        "max_turns": int(item.get("max_turns", default_max_turns)),
                    }
                )
            else:
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"{tasks_path}:{line_no}: expected '<spec> <seed>', got {line!r}")
                tasks.append(
                    {
                        "spec": parts[0],
                        "seed": int(parts[1]),
                        "max_turns": int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else int(default_max_turns),
                    }
                )
    return tasks


def run_episode(
    sim_url: str | Sequence[str],
    base_url: str | Sequence[str],
    model: str,
    spec: str,
    seed: int,
    max_turns: int,
    *,
    temperature: float = 0.3,
    top_p: float = 1.0,
    top_k: int | None = None,
    max_tokens: int = 4096,
    enable_thinking: bool = True,
    reasoning_effort: str | None = "medium",
    record_turns: bool = False,
    reset_extra: dict[str, Any] | None = None,
    env_attempts: int = 1,
    llm_retries: int = 1,
    llm_timeout: float = 300.0,
    sim_timeout: float = 300.0,
    _replicas: _ReplicaPool | None = None,
) -> dict[str, Any]:
    """Execute one closed-loop episode between a RoMA HTTP simulator and a vLLM server."""
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    sim_urls = _split_urls(sim_url)
    replicas = _replicas or _ReplicaPool(base_url)
    attempts = max(1, int(env_attempts))

    for attempt in range(attempts):
        t_start = time.monotonic()
        sim: SimulatorClient | None = None
        episode_id: str | None = None
        turn_log: list[dict[str, Any]] = []
        llm_seconds = 0.0

        try:
            sim, obs = _reset_with_capacity_wait(
                sim_urls,
                spec=spec,
                seed=seed,
                max_turns=max_turns,
                reset_extra=reset_extra,
                timeout=sim_timeout,
            )
            episode_id = obs["episode_id"]
            system = obs["system"]
            with _keepalive_lease(sim, episode_id):
                valid_turns = 0
                max_loop_iters = max_turns + 25
                for _ in range(max_loop_iters):
                    turn_num = int(obs.get("turn", valid_turns + 1))
                    images = _to_data_urls(obs.get("images"))
                    t_llm = time.monotonic()
                    with replicas.acquire() as model_url:
                        reply = predict(
                            model_url,
                            model,
                            obs.get("system", system),
                            obs["user_text"],
                            images,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_tokens=max_tokens,
                            enable_thinking=enable_thinking,
                            reasoning_effort=reasoning_effort,
                            timeout=llm_timeout,
                            retries=llm_retries,
                        )
                    llm_dt = time.monotonic() - t_llm
                    llm_seconds += llm_dt
                    step_obs = sim.step(episode_id=episode_id, reply=reply)
                    step_info = step_obs.get("info") if isinstance(step_obs.get("info"), dict) else {}
                    is_valid = bool(step_info.get("valid", True))
                    if is_valid:
                        valid_turns += 1
                    if record_turns:
                        turn_log.append(
                            {
                                "turn": turn_num,
                                "valid": is_valid,
                                "user_text": obs["user_text"],
                                "reply": reply,
                                "done": bool(step_obs["done"]),
                                "outcome": step_obs.get("outcome"),
                                "llm_seconds": round(llm_dt, 3),
                            }
                        )
                    obs = step_obs
                    if obs["done"]:
                        reported_turns = int(step_info["turn"]) if (is_valid and "turn" in step_info) else valid_turns
                        result: dict[str, Any] = {
                            "spec": spec,
                            "seed": int(seed),
                            "outcome": obs["outcome"],
                            "success": obs["outcome"] == "success",
                            "turns": reported_turns,
                            "llm_seconds": round(llm_seconds, 3),
                            "total_seconds": round(time.monotonic() - t_start, 3),
                        }
                        if record_turns:
                            result["trajectory"] = turn_log
                        return result
                    if valid_turns >= max_turns:
                        break

                result = {
                    "spec": spec,
                    "seed": int(seed),
                    "outcome": "turn_limit",
                    "success": False,
                    "turns": valid_turns,
                    "llm_seconds": round(llm_seconds, 3),
                    "total_seconds": round(time.monotonic() - t_start, 3),
                }
                if record_turns:
                    result["trajectory"] = turn_log
                return result
        except Exception as exc:
            if attempt + 1 < attempts and _is_retryable_sim_error(exc):
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
                continue
            raise
        finally:
            if sim is not None and episode_id is not None:
                try:
                    sim.close(episode_id=episode_id)
                except Exception:  # noqa: BLE001
                    pass

    raise RuntimeError(f"Exhausted {attempts} attempts for {spec} seed={seed}")


def evaluate_tasks(
    tasks_path: Path,
    sim_url: str | Sequence[str],
    base_url: str | Sequence[str],
    model: str,
    *,
    temperature: float = 0.3,
    top_p: float = 1.0,
    top_k: int | None = None,
    max_tokens: int = 4096,
    default_max_turns: int = 40,
    enable_thinking: bool = True,
    reasoning_effort: str | None = "medium",
    output_jsonl: Path | None = None,
    concurrency: int = 1,
    resume: bool = False,
    reset_extra: dict[str, Any] | None = None,
    env_attempts: int = 3,
    llm_retries: int = 3,
    llm_timeout: float = 300.0,
    sim_timeout: float = 300.0,
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """Run tasks from a JSONL or plain-text manifest with optional concurrency and resume."""
    tasks = load_task_manifest(tasks_path, default_max_turns=default_max_turns)
    existing_results: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int]] = set()

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if resume and output_jsonl.is_file():
            with output_jsonl.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = (str(row["spec"]), int(row["seed"]))
                    if key not in done_keys:
                        done_keys.add(key)
                        existing_results.append(row)
        elif not resume:
            output_jsonl.write_text("", encoding="utf-8")

    pending = [task for task in tasks if (task["spec"], int(task["seed"])) not in done_keys]
    replicas = _ReplicaPool(base_url)
    write_lock = threading.Lock()
    new_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    t_batch = time.monotonic()

    def _run_one(task: dict[str, Any]) -> None:
        try:
            res = run_episode(
                sim_url,
                base_url,
                model,
                spec=task["spec"],
                seed=int(task["seed"]),
                max_turns=int(task.get("max_turns", default_max_turns)),
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                record_turns=output_jsonl is not None,
                reset_extra=reset_extra,
                env_attempts=env_attempts,
                llm_retries=llm_retries,
                llm_timeout=llm_timeout,
                sim_timeout=sim_timeout,
                _replicas=replicas,
            )
            if "cell" in task and "cell" not in res:
                res["cell"] = task["cell"]
        except Exception as exc:  # noqa: BLE001
            if concurrency <= 1:
                raise
            with write_lock:
                errors.append({"spec": task["spec"], "seed": int(task["seed"]), "error": f"{type(exc).__name__}: {exc}"})
            return

        with write_lock:
            new_results.append(res)
            if output_jsonl is not None:
                with output_jsonl.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(res, ensure_ascii=False) + "\n")
            if concurrency > 1:
                done_now = len(existing_results) + len(new_results)
                print(
                    f"[{done_now}/{len(tasks)} {time.monotonic() - t_batch:.0f}s] "
                    f"{res['outcome']} turns={res['turns']} {res['spec']} seed={res['seed']}",
                    flush=True,
                )

    max_workers = max(1, int(concurrency))
    if max_workers == 1:
        for task in pending:
            _run_one(task)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(_run_one, pending))

    all_results = existing_results + new_results
    n = len(all_results)
    n_ok = sum(1 for r in all_results if r["success"])
    summary: dict[str, Any] = {
        "episodes": n,
        "expected": len(tasks),
        "successes": n_ok,
        "success_rate": (n_ok / n) if n else 0.0,
        "mean_turns": (sum(r["turns"] for r in all_results) / n) if n else 0.0,
        "errors": len(errors),
        "results": [{k: v for k, v in r.items() if k != "trajectory"} for r in all_results],
    }
    if any(str(r.get("spec", "")).endswith(".bddl") for r in all_results):
        summary["libero_pro"] = summarize_libero_pro_episodes(all_results)
    if errors:
        summary["error_details"] = errors

    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop RoMA episode(s) against an HTTP simulator.")
    parser.add_argument("--sim-url", required=True, help="Simulator base URL (or comma-separated list of URLs)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="Model API URL (or comma-separated list)")
    parser.add_argument("--model", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--spec", help="Single task spec identifier")
    group.add_argument("--tasks-file", type=Path, help="JSONL or '<spec> <seed>' text manifest of tasks to evaluate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel episode workers for --tasks-file")
    parser.add_argument("--resume", action="store_true", help="Skip (spec, seed) rows already present in --output")
    parser.add_argument("--prompt-variant", default=None, help="Optional simulator prompt variant forwarded in /reset")
    parser.add_argument("--env-attempts", type=int, default=3, help="Whole-episode retries on transient simulator errors")
    parser.add_argument("--llm-retries", type=int, default=3, help="Retries per turn on transient model HTTP errors")
    parser.add_argument("--llm-timeout", type=float, default=300.0)
    parser.add_argument("--sim-timeout", type=float, default=300.0)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSONL path to record trajectories")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional JSON path to write summary metrics")
    args = parser.parse_args()

    thinking = not args.no_thinking
    effort = None if args.no_thinking else args.reasoning_effort
    reset_extra = {"variant": {"prompt": args.prompt_variant}} if args.prompt_variant else None

    if args.tasks_file is not None:
        summary = evaluate_tasks(
            args.tasks_file,
            args.sim_url,
            args.base_url,
            args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            default_max_turns=args.max_turns,
            enable_thinking=thinking,
            reasoning_effort=effort,
            output_jsonl=args.output,
            concurrency=args.concurrency,
            resume=args.resume,
            reset_extra=reset_extra,
            env_attempts=args.env_attempts,
            llm_retries=args.llm_retries,
            llm_timeout=args.llm_timeout,
            sim_timeout=args.sim_timeout,
            summary_out=args.summary_out,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if summary.get("errors", 0) > 0:
            raise SystemExit(1)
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
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            enable_thinking=thinking,
            reasoning_effort=effort,
            record_turns=args.output is not None,
            reset_extra=reset_extra,
            env_attempts=args.env_attempts,
            llm_retries=args.llm_retries,
            llm_timeout=args.llm_timeout,
            sim_timeout=args.sim_timeout,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "trajectory"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
