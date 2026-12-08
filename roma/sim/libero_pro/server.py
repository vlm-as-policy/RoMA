"""Multi-worker HTTP simulator server for LIBERO-Pro implementing the RoMA contract.

Endpoints:
  GET  /health     -> {"status": "ok", "benchmark": "libero_pro", "workers": ..., "capacity": ...}
  POST /reset      -> {"episode_id", "turn", "system", "user_text", "images", "variant", "reset_s"}
  POST /step       -> {"episode_id", "done", "outcome", "reward", "info", ...next obs if not done}
  POST /keepalive  -> {} (refreshes idle TTL for a long-running episode)
  POST /close      -> {} (releases the episode and caches its world for reuse)

Example:
  python3 -m roma.sim.libero_pro.server --host 127.0.0.1 --port 8080 --workers 4
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import multiprocessing as mp
import os
import socket
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from roma.sim.libero_pro.protocol import (
    DEFAULT_PROMPT_VARIANT,
    PROMPT_VARIANTS,
    resolve_bddl_path,
    resolve_bddl_root,
)

IDLE_TTL_SECONDS = 900.0


def _encode_jpeg_b64(frame: Any) -> str:
    if isinstance(frame, str):
        return frame
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rss_gb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (2**20)
    except OSError:
        pass
    return 0.0


def parse_variant(raw: Any, *, default_prompt: str = DEFAULT_PROMPT_VARIANT) -> str:
    """Validate optional ``variant`` dict from ``POST /reset`` -> ``prompt_variant``."""
    data = raw or {}
    if not isinstance(data, dict):
        raise ValueError(f"variant must be a JSON object, got {raw!r}")
    extra = set(data) - {"view", "prompt"}
    if extra:
        raise ValueError(f"Unsupported variant keys: {sorted(extra)}")
    view = data.get("view", "libero")
    if view != "libero":
        raise ValueError(f"Only view='libero' is supported by the LIBERO-Pro server, got {view!r}")
    prompt = data.get("prompt", default_prompt)
    if prompt not in PROMPT_VARIANTS:
        raise ValueError(f"variant.prompt must be one of {PROMPT_VARIANTS}, got {prompt!r}")
    return prompt


def _default_episode_factory(
    *,
    spec: str,
    seed: int,
    bddl_root: Path | None,
    max_turns: int,
    prompt_variant: str,
    world: Any,
) -> Any:
    from roma.sim.libero_pro.world import LiberoProEpisode

    return LiberoProEpisode(
        spec,
        seed,
        bddl_root=bddl_root,
        max_turns=max_turns,
        prompt_variant=prompt_variant,
        world=world,
    )


class EpisodeWorkerState:
    """In-process episode manager and idle world cache for one worker process."""

    def __init__(
        self,
        *,
        bddl_root: Path | None = None,
        cache_size: int = 1,
        default_prompt: str = DEFAULT_PROMPT_VARIANT,
        max_rss_gb: float = 8.0,
        log_dir: Path | None = None,
        episode_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.bddl_root = bddl_root
        self.cache_size = max(0, int(cache_size))
        self.default_prompt = default_prompt
        self.max_rss_gb = float(max_rss_gb)
        self.log_dir = log_dir
        self.episode_factory = episode_factory or _default_episode_factory
        self._episodes: dict[str, tuple[Any, str]] = {}
        self._idle_worlds: list[tuple[str, Any]] = []

    def _drop_world(self, world: Any) -> None:
        try:
            world.close()
        except Exception:  # noqa: BLE001
            pass

    def _take_world(self, key: str) -> Any:
        for idx, (cached_key, world) in enumerate(self._idle_worlds):
            if cached_key == key:
                return self._idle_worlds.pop(idx)[1]
        return None

    def _finish(self, eid: str, *, keep_world: bool = True) -> None:
        ep, key = self._episodes.pop(eid)
        if keep_world and self.cache_size > 0:
            self._idle_worlds.append((key, ep.world))
            while len(self._idle_worlds) > self.cache_size:
                self._drop_world(self._idle_worlds.pop(0)[1])
        else:
            self._drop_world(ep.world)

        if not self._episodes and self.max_rss_gb > 0 and _rss_gb() > self.max_rss_gb:
            while self._idle_worlds:
                self._drop_world(self._idle_worlds.pop()[1])
            import gc

            gc.collect()

    def _log(self, eid: str, record: dict[str, Any]) -> None:
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / f"{eid}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")

    @staticmethod
    def _serialize_obs(eid: str, obs: dict[str, Any]) -> dict[str, Any]:
        payload = dict(obs)
        if "images" in payload:
            payload["images"] = [_encode_jpeg_b64(frame) for frame in payload["images"]]
        payload["episode_id"] = eid
        return payload

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req["op"]
        eid = req.get("episode_id", "")
        try:
            if op == "reset":
                t0 = time.monotonic()
                spec = req["spec"]
                seed = int(req.get("seed", 1))
                max_turns = int(req.get("max_turns") or 40)
                if max_turns < 1:
                    raise ValueError("max_turns must be >= 1")
                prompt_variant = parse_variant(req.get("variant"), default_prompt=self.default_prompt)
                cache_key = (
                    str(resolve_bddl_path(spec, bddl_root=self.bddl_root))
                    if self.episode_factory is _default_episode_factory
                    else str(spec)
                )
                cached_world = self._take_world(cache_key)
                try:
                    ep = self.episode_factory(
                        spec=spec,
                        seed=seed,
                        bddl_root=self.bddl_root,
                        max_turns=max_turns,
                        prompt_variant=prompt_variant,
                        world=cached_world,
                    )
                except Exception:
                    if cached_world is not None:
                        self._drop_world(cached_world)
                    raise

                self._episodes[eid] = (ep, cache_key)
                out = self._serialize_obs(eid, ep.obs())
                out["variant"] = {"view": "libero", "prompt": prompt_variant}
                out["reset_s"] = round(time.monotonic() - t0, 2)
                out["world"] = "reused" if cached_world is not None else "built"
                self._log(
                    eid,
                    {
                        "event": "reset",
                        "spec": spec,
                        "seed": seed,
                        "task": getattr(ep, "task", None),
                        "max_turns": max_turns,
                        "variant": out["variant"],
                        "reset_s": out["reset_s"],
                        "world": out["world"],
                    },
                )
                return {"ok": True, "out": out}

            if op == "step":
                t0 = time.monotonic()
                ep, _ = self._episodes[eid]
                reply = req.get("reply", "")
                if not isinstance(reply, str):
                    raise ValueError("reply must be a string")
                out = self._serialize_obs(eid, ep.step(reply))
                out["step_s"] = round(time.monotonic() - t0, 2)
                self._log(
                    eid,
                    {
                        "event": "step",
                        "reply": reply,
                        "reward": out.get("reward"),
                        "done": out.get("done"),
                        "outcome": out.get("outcome"),
                        "info": out.get("info"),
                        "step_s": out["step_s"],
                    },
                )
                if out.get("done"):
                    self._finish(eid, keep_world=True)
                return {"ok": True, "out": out}

            if op == "close":
                if eid in self._episodes:
                    self._finish(eid, keep_world=True)
                return {"ok": True, "out": {}}

            return {"ok": False, "error": f"unknown op {op!r}"}
        except Exception as exc:  # noqa: BLE001
            if eid in self._episodes and op in ("reset", "step"):
                self._finish(eid, keep_world=False)
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-2000:],
            }


def _worker_process_main(
    conn: Any,
    bddl_root_str: str | None,
    cache_size: int,
    default_prompt: str,
    max_rss_gb: float,
    log_dir_str: str | None,
) -> None:
    state = EpisodeWorkerState(
        bddl_root=Path(bddl_root_str) if bddl_root_str else None,
        cache_size=cache_size,
        default_prompt=default_prompt,
        max_rss_gb=max_rss_gb,
        log_dir=Path(log_dir_str) if log_dir_str else None,
    )
    while True:
        try:
            req = conn.recv()
        except (EOFError, OSError):
            return
        conn.send(state.handle(req))


class LiberoProServerPool:
    """Thread-safe pool managing multi-process (or in-process for tests) LIBERO-Pro workers."""

    def __init__(
        self,
        *,
        workers: int = 4,
        episodes_per_worker: int = 2,
        cache_size: int = 1,
        bddl_root: Path | None = None,
        default_prompt: str = DEFAULT_PROMPT_VARIANT,
        max_rss_gb: float = 8.0,
        log_dir: Path | None = None,
        idle_ttl_s: float = IDLE_TTL_SECONDS,
        in_process_factory: Callable[..., Any] | None = None,
    ) -> None:
        if workers < 1 or episodes_per_worker < 1:
            raise ValueError("workers and episodes_per_worker must be >= 1")
        self.workers_count = int(workers)
        self.episodes_per_worker = int(episodes_per_worker)
        self.cache_size = int(cache_size)
        self.bddl_root = bddl_root
        self.default_prompt = default_prompt
        self.max_rss_gb = float(max_rss_gb)
        self.log_dir = log_dir
        self.idle_ttl_s = float(idle_ttl_s)
        self._in_process_factory = in_process_factory

        self._lock = threading.Lock()
        self._owner: dict[str, int] = {}
        self._seen: dict[str, float] = {}
        self._workers: list[dict[str, Any]] = []
        self._mp_ctx = None if in_process_factory is not None else mp.get_context("spawn")
        self._closed = threading.Event()

        for _ in range(self.workers_count):
            self._spawn_worker()

        self._reaper = threading.Thread(target=self._reap_loop, daemon=True)
        self._reaper.start()

    def _spawn_worker(self, idx: int | None = None) -> None:
        if self._in_process_factory is not None:
            state = EpisodeWorkerState(
                bddl_root=self.bddl_root,
                cache_size=self.cache_size,
                default_prompt=self.default_prompt,
                max_rss_gb=self.max_rss_gb,
                log_dir=self.log_dir,
                episode_factory=self._in_process_factory,
            )
            slot: dict[str, Any] = {"state": state, "lock": threading.Lock(), "eps": set()}
        else:
            assert self._mp_ctx is not None
            parent_conn, child_conn = self._mp_ctx.Pipe()
            proc = self._mp_ctx.Process(
                target=_worker_process_main,
                args=(
                    child_conn,
                    str(self.bddl_root) if self.bddl_root else None,
                    self.cache_size,
                    self.default_prompt,
                    self.max_rss_gb,
                    str(self.log_dir) if self.log_dir else None,
                ),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            slot = {"conn": parent_conn, "proc": proc, "lock": threading.Lock(), "eps": set()}

        if idx is None:
            self._workers.append(slot)
        else:
            self._workers[idx] = slot

    def _worker_alive(self, slot: dict[str, Any]) -> bool:
        if "state" in slot:
            return True
        return bool(slot["proc"].is_alive())

    def _call_worker(self, idx: int, req: dict[str, Any]) -> dict[str, Any]:
        slot = self._workers[idx]
        with slot["lock"]:
            if "state" in slot:
                return slot["state"].handle(req)
            if not slot["proc"].is_alive():
                return {"ok": False, "error": "worker died", "retryable": True}
            try:
                slot["conn"].send(req)
                return slot["conn"].recv()
            except (EOFError, OSError, BrokenPipeError):
                return {"ok": False, "error": "worker died", "retryable": True}

    def _drop(self, eid: str) -> int | None:
        with self._lock:
            idx = self._owner.pop(eid, None)
            self._seen.pop(eid, None)
            if idx is not None:
                self._workers[idx]["eps"].discard(eid)
        return idx

    def _reap_loop(self) -> None:
        while not self._closed.wait(30.0):
            now = time.monotonic()
            with self._lock:
                stale = [eid for eid, ts in self._seen.items() if now - ts > self.idle_ttl_s]
            for eid in stale:
                idx = self._drop(eid)
                if idx is not None:
                    self._call_worker(idx, {"op": "close", "episode_id": eid})

    def health(self) -> tuple[int, dict[str, Any]]:
        alive = sum(1 for w in self._workers if self._worker_alive(w))
        with self._lock:
            active = len(self._owner)
        code = 200 if alive else 503
        return code, {
            "status": "ok" if alive == len(self._workers) else "degraded",
            "benchmark": "libero_pro",
            "default_prompt": self.default_prompt,
            "workers": len(self._workers),
            "alive": alive,
            "active": active,
            "capacity": len(self._workers) * self.episodes_per_worker,
        }

    def reset(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            for idx, slot in enumerate(self._workers):
                if not self._worker_alive(slot):
                    for dead_eid in list(slot["eps"]):
                        self._owner.pop(dead_eid, None)
                        self._seen.pop(dead_eid, None)
                    self._spawn_worker(idx)
            free = [idx for idx, slot in enumerate(self._workers) if len(slot["eps"]) < self.episodes_per_worker]
            if not free:
                return 429, {"error": "all workers full", "retryable": True}
            idx = min(free, key=lambda i: len(self._workers[i]["eps"]))
            eid = uuid.uuid4().hex
            self._owner[eid] = idx
            self._seen[eid] = time.monotonic()
            self._workers[idx]["eps"].add(eid)

        resp = self._call_worker(idx, {**req, "op": "reset", "episode_id": eid})
        if not resp["ok"]:
            self._drop(eid)
            return 500, {
                "error": resp["error"],
                "retryable": bool(resp.get("retryable", False)),
                "trace": resp.get("trace"),
            }
        return 200, resp["out"]

    def keepalive(self, eid: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if eid not in self._owner:
                return 404, {"error": f"unknown episode {eid}", "retryable": True}
            self._seen[eid] = time.monotonic()
        return 200, {}

    def step_or_close(self, op: str, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        eid = req.get("episode_id")
        with self._lock:
            idx = self._owner.get(eid) if isinstance(eid, str) else None
            if idx is None:
                return 404, {"error": f"unknown episode {eid}", "retryable": True}
            self._seen[eid] = time.monotonic()

        resp = self._call_worker(idx, {**req, "op": op})
        if not resp["ok"]:
            if resp.get("retryable") or op == "close":
                self._drop(eid)
            return 500, {
                "error": resp["error"],
                "retryable": bool(resp.get("retryable", False)),
                "trace": resp.get("trace"),
            }
        if op == "close" or resp["out"].get("done"):
            self._drop(eid)
        return 200, resp["out"]

    def shutdown(self) -> None:
        self._closed.set()
        for slot in self._workers:
            if "conn" in slot:
                try:
                    slot["conn"].close()
                except Exception:  # noqa: BLE001
                    pass
            if "proc" in slot and slot["proc"].is_alive():
                slot["proc"].terminate()
                slot["proc"].join(timeout=5.0)


def make_handler(pool: LiberoProServerPool) -> type[BaseHTTPRequestHandler]:
    class LiberoProHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/health":
                self._send_json(404, {"error": "not found"})
                return
            code, body = pool.health()
            self._send_json(code, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                self._send_json(400, {"error": f"bad json: {exc}"})
                return

            path = self.path.rstrip("/")
            if path == "/reset":
                code, body = pool.reset(req)
                self._send_json(code, body)
                return
            if path == "/keepalive":
                code, body = pool.keepalive(str(req.get("episode_id", "")))
                self._send_json(code, body)
                return
            if path in ("/step", "/close"):
                code, body = pool.step_or_close(path[1:], req)
                self._send_json(code, body)
                return
            self._send_json(404, {"error": "not found"})

    return LiberoProHTTPHandler


class _DualStackHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        super().__init__(server_address, handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the multi-worker LIBERO-Pro RoMA HTTP simulator server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use '::' for dual-stack/IPv6)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--workers", type=int, default=4, help="Number of simulator worker processes")
    parser.add_argument("--episodes-per-worker", type=int, default=2, help="Max concurrent episodes per worker")
    parser.add_argument("--cache", type=int, default=1, help="Idle MuJoCo worlds cached per worker for fast reseed")
    parser.add_argument("--bddl-root", type=Path, default=None, help="Path to LIBERO-Pro bddl_files directory")
    parser.add_argument("--default-prompt", default=DEFAULT_PROMPT_VARIANT, choices=list(PROMPT_VARIANTS))
    parser.add_argument("--max-rss-gb", type=float, default=8.0, help="Drop idle cached worlds when worker RSS exceeds this")
    parser.add_argument("--log-dir", type=Path, default=None, help="Optional directory for per-episode JSONL logs")
    parser.add_argument("--mujoco-gl", default=None, choices=["osmesa", "egl", "glfw"], help="Override MUJOCO_GL backend")
    args = parser.parse_args()

    if args.mujoco_gl:
        os.environ["MUJOCO_GL"] = args.mujoco_gl
    else:
        os.environ.setdefault("MUJOCO_GL", "osmesa")
    if os.environ.get("MUJOCO_GL") == "osmesa":
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

    # Fail fast with a clear message if LIBERO-Pro BDDL files cannot be located.
    bddl_root = resolve_bddl_root(args.bddl_root)
    pool = LiberoProServerPool(
        workers=args.workers,
        episodes_per_worker=args.episodes_per_worker,
        cache_size=args.cache,
        bddl_root=bddl_root,
        default_prompt=args.default_prompt,
        max_rss_gb=args.max_rss_gb,
        log_dir=args.log_dir,
    )
    server = _DualStackHTTPServer((args.host, args.port), make_handler(pool))
    print(
        f"LIBERO-Pro RoMA simulator listening on http://{args.host}:{args.port} "
        f"(workers={args.workers}x{args.episodes_per_worker}, cache={args.cache}, "
        f"prompt={args.default_prompt}, bddl_root={bddl_root})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        pool.shutdown()


if __name__ == "__main__":
    main()
