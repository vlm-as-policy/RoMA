"""Multi-worker HTTP SAPIEN simulator server implementing the RoMA contract.

Endpoints:
  GET  /health     -> {"status": "ok", "benchmark": "roma_sapien", "workers": ..., "capacity": ...}
  POST /reset      -> {"episode_id", "turn", "system", "user_text", "images", "image_names", ...}
  POST /step       -> {"episode_id", "done", "outcome", "reward", "info", ...next obs if not done}
  POST /keepalive  -> {} (refreshes idle TTL for a long-running episode)
  POST /close      -> {} (idempotent; releases the episode)

Example:
  python3 -m roma.sim.sapien.server --repo-dir ./data/roma-envs --host :: --port 18962 --workers 8
"""

from __future__ import annotations

import argparse
import base64
import gc
import importlib.util
import io
import json
import multiprocessing as mp
import os
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from roma.sim.sapien.assets import AssetRepository, configure_headless_lavapipe

IDLE_TTL_SECONDS = 900.0
MAX_REQUEST_BYTES = 16 * 1024 * 1024
DEFAULT_RPC_TIMEOUT_S = 240.0
DEFAULT_MAX_RSS_GB = 8.0


def _encode_jpeg_b64(frame: Any) -> str:
    if isinstance(frame, str):
        return frame
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _bind_linux_parent_death_signal(expected_ppid: int | None = None) -> None:
    """Exit automatically if the supervising parent process dies unexpectedly (Linux only)."""
    if sys.platform != "linux":
        return
    if expected_ppid is None:
        raw_ppid = os.environ.get("ROMA_SIM_PARENT_PID")
        if not raw_ppid:
            return
        try:
            expected_ppid = int(raw_ppid)
        except ValueError:
            return
    if expected_ppid <= 1:
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        return
    # Race guard: handle the case where expected_ppid exited before prctl(), without
    # false-killing legitimate wrapper launchers (e.g. conda run / uv run / bash -c).
    if os.getppid() == 1:
        sys.exit(1)
    try:
        os.kill(expected_ppid, 0)
    except ProcessLookupError:
        sys.exit(1)
    except PermissionError:
        pass


def _worker_rss_gb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as handle:
            pages = int(handle.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / float(1024**3)
    except Exception:  # noqa: BLE001
        return 0.0


def _worker_process_main(conn: Any, cfg: dict[str, Any]) -> None:
    _bind_linux_parent_death_signal(cfg.get("parent_pid"))
    configure_headless_lavapipe(cfg.get("vulkan_icd"))
    from roma.sim.sapien.world import SapienEpisode

    repo = AssetRepository(cfg["repo_dir"], cfg.get("assets_dir"))
    episodes: dict[str, SapienEpisode] = {}
    max_rss_gb = float(cfg.get("max_rss_gb") or 0.0)

    def serialize_obs(eid: str, obs: dict[str, Any]) -> dict[str, Any]:
        payload = dict(obs)
        if "images" in payload:
            payload["images"] = [_encode_jpeg_b64(f) for f in payload["images"]]
        payload["episode_id"] = eid
        return payload

    def drop_ep(eid: str) -> None:
        ep = episodes.pop(eid, None)
        if ep is not None:
            try:
                ep.close()
            except Exception:  # noqa: BLE001
                pass
            gc.collect()

    try:
        while True:
            try:
                req = conn.recv()
            except (EOFError, OSError):
                return
            op = req["op"]
            eid = req.get("episode_id", "")
            try:
                if op == "reset":
                    t0 = time.monotonic()
                    spec = req["spec"]
                    seed = req.get("seed")
                    seed_int = None if seed is None else int(seed)
                    raw_max_turns = req.get("max_turns")
                    max_turns = int(cfg["default_max_turns"]) if raw_max_turns is None else int(raw_max_turns)
                    ep = SapienEpisode(
                        repo,
                        spec=spec,
                        seed=seed_int,
                        max_turns=max_turns,
                        max_bad=int(cfg["max_bad"]),
                        allow_done=bool(cfg["allow_done"]),
                        supersample=int(cfg["supersample"]),
                        image_size=int(cfg["image_size"]),
                        include_side=bool(cfg["include_side"]),
                        visit_random=bool(cfg["visit_random"]),
                        timestep_override=cfg.get("timestep"),
                    )
                    episodes[eid] = ep
                    out = serialize_obs(eid, ep.obs())
                    out["reset_s"] = round(time.monotonic() - t0, 2)
                    conn.send({"ok": True, "out": out})
                elif op == "step":
                    t0 = time.monotonic()
                    ep = episodes.get(eid)
                    if ep is None:
                        conn.send({"ok": False, "status": 404, "error": f"unknown episode {eid}", "retryable": True})
                        continue
                    reply = req.get("reply", "")
                    if not isinstance(reply, str):
                        conn.send({"ok": False, "status": 400, "error": "reply must be a string", "keep_ep": True})
                        continue
                    out = serialize_obs(eid, ep.step(reply))
                    out["step_s"] = round(time.monotonic() - t0, 2)
                    if out.get("done"):
                        drop_ep(eid)
                    recycle = not episodes and max_rss_gb > 0.0 and _worker_rss_gb() > max_rss_gb
                    conn.send({"ok": True, "out": out, "recycle": recycle})
                    if recycle:
                        return
                elif op == "close":
                    drop_ep(eid)
                    recycle = not episodes and max_rss_gb > 0.0 and _worker_rss_gb() > max_rss_gb
                    conn.send({"ok": True, "out": {}, "recycle": recycle})
                    if recycle:
                        return
                else:
                    conn.send({"ok": False, "status": 400, "error": f"unknown op {op!r}", "keep_ep": True})
            except Exception as exc:  # noqa: BLE001
                if op in ("reset", "step"):
                    drop_ep(eid)
                print(f"[roma-sapien-worker] {op} error: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}", file=sys.stderr, flush=True)
                status = 400 if isinstance(exc, (KeyError, ValueError, FileNotFoundError)) and op == "reset" else 500
                conn.send(
                    {
                        "ok": False,
                        "status": status,
                        "error": f"{type(exc).__name__}: {exc}",
                        "retryable": False,
                    }
                )
    finally:
        for eid in list(episodes):
            drop_ep(eid)
        repo.close()


class SapienServerPool:
    """Thread-safe multi-process worker pool for SAPIEN RL episodes."""

    def __init__(
        self,
        *,
        repo_dir: str | Path,
        assets_dir: str | Path | None = None,
        workers: int = 4,
        episodes_per_worker: int = 2,
        default_max_turns: int = 25,
        max_bad: int = 5,
        allow_done: bool = True,
        supersample: int = 2,
        image_size: int = 384,
        include_side: bool = False,
        visit_random: bool = False,
        timestep: float | None = None,
        vulkan_icd: str | None = None,
        log_dir: str | Path | None = None,
        idle_ttl_s: float = IDLE_TTL_SECONDS,
        rpc_timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        max_rss_gb: float = DEFAULT_MAX_RSS_GB,
    ) -> None:
        if workers < 1 or episodes_per_worker < 1:
            raise ValueError("workers and episodes_per_worker must be >= 1")
        self.workers_count = int(workers)
        self.episodes_per_worker = int(episodes_per_worker)
        self.idle_ttl_s = float(idle_ttl_s)
        self.rpc_timeout_s = max(5.0, float(rpc_timeout_s))
        self.log_dir: Path | None = Path(log_dir).resolve() if log_dir else None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_lock = threading.Lock()
        # Validate repository layout upfront once before spawning workers.
        AssetRepository(repo_dir, assets_dir).close()
        self.worker_cfg: dict[str, Any] = {
            "repo_dir": str(Path(repo_dir).resolve()),
            "assets_dir": str(Path(assets_dir).resolve()) if assets_dir else None,
            "default_max_turns": int(default_max_turns),
            "max_bad": int(max_bad),
            "allow_done": bool(allow_done),
            "supersample": int(supersample),
            "image_size": int(image_size),
            "include_side": bool(include_side),
            "visit_random": bool(visit_random),
            "timestep": timestep,
            "vulkan_icd": vulkan_icd,
            "max_rss_gb": float(max_rss_gb),
            "parent_pid": os.getpid(),
        }

        self._lock = threading.Lock()
        self._respawn_lock = threading.Lock()
        self._owner: dict[str, dict[str, Any]] = {}
        self._seen: dict[str, float] = {}
        self._workers: list[dict[str, Any]] = []
        self._respawns = 0
        self._mp_ctx = mp.get_context("spawn")
        self._closed = threading.Event()

        for _ in range(self.workers_count):
            self._workers.append(self._make_slot())

        self._reaper = threading.Thread(target=self._reap_loop, daemon=True)
        self._reaper.start()

    def _make_slot(self) -> dict[str, Any]:
        parent_conn, child_conn = self._mp_ctx.Pipe()
        proc = self._mp_ctx.Process(
            target=_worker_process_main,
            args=(child_conn, self.worker_cfg),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        return {
            "conn": parent_conn,
            "proc": proc,
            "lock": threading.Lock(),
            "eps": set(),
            "busy_since": None,
            "dead": False,
        }

    @staticmethod
    def _cleanup_slot(slot: dict[str, Any], *, force_kill: bool = False) -> None:
        slot["dead"] = True
        try:
            slot["conn"].close()
        except Exception:  # noqa: BLE001
            pass
        proc = slot.get("proc")
        if proc is not None:
            try:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0 if force_kill else 5.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)
                else:
                    proc.join(timeout=0.5)
            except Exception:  # noqa: BLE001
                pass

    def _slot_healthy(self, slot: dict[str, Any], now: float | None = None) -> bool:
        if slot.get("dead"):
            return False
        proc = slot.get("proc")
        if proc is None or not proc.is_alive():
            return False
        busy_since = slot.get("busy_since")
        if busy_since is not None:
            t = time.monotonic() if now is None else now
            if t - busy_since > self.rpc_timeout_s:
                return False
        return True

    def _call_worker(
        self,
        slot: dict[str, Any],
        req: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        deadline_s = self.rpc_timeout_s if timeout_s is None else float(timeout_s)
        with slot["lock"]:
            if slot.get("dead") or not slot["proc"].is_alive():
                slot["dead"] = True
                return {"ok": False, "error": "worker died", "retryable": True}
            slot["busy_since"] = time.monotonic()
            try:
                slot["conn"].send(req)
                if not slot["conn"].poll(deadline_s):
                    self._cleanup_slot(slot, force_kill=True)
                    return {"ok": False, "error": f"worker rpc timeout after {deadline_s:.1f}s", "retryable": True}
                resp = slot["conn"].recv()
                if isinstance(resp, dict) and resp.get("recycle"):
                    slot["dead"] = True
                return resp
            except (EOFError, OSError, BrokenPipeError):
                slot["dead"] = True
                return {"ok": False, "error": "worker died", "retryable": True}
            finally:
                slot["busy_since"] = None

    def _drop(self, eid: str) -> dict[str, Any] | None:
        with self._lock:
            slot = self._owner.pop(eid, None)
            self._seen.pop(eid, None)
            if slot is not None:
                slot["eps"].discard(eid)
        return slot

    def _respawn_dead_workers(self) -> None:
        if self._closed.is_set():
            return
        with self._respawn_lock:
            if self._closed.is_set():
                return
            now = time.monotonic()
            with self._lock:
                dead_indices = [
                    idx
                    for idx, slot in enumerate(self._workers)
                    if not self._slot_healthy(slot, now)
                ]
            for idx in dead_indices:
                if self._closed.is_set():
                    return
                new_slot = self._make_slot()
                old_slot: dict[str, Any] | None = None
                with self._lock:
                    if self._closed.is_set():
                        old_slot = new_slot
                    else:
                        cur = self._workers[idx]
                        if not self._slot_healthy(cur):
                            old_slot = cur
                            for dead_eid in list(cur["eps"]):
                                if self._owner.get(dead_eid) is cur:
                                    self._owner.pop(dead_eid, None)
                                    self._seen.pop(dead_eid, None)
                            cur["eps"].clear()
                            self._workers[idx] = new_slot
                            self._respawns += 1
                        else:
                            old_slot = new_slot
                if old_slot is not None:
                    self._cleanup_slot(old_slot)

    def _reap_loop(self) -> None:
        while not self._closed.wait(10.0):
            now = time.monotonic()
            with self._lock:
                stale = [eid for eid, ts in self._seen.items() if now - ts > self.idle_ttl_s]
            for eid in stale:
                slot = self._drop(eid)
                if slot is not None and not slot.get("dead"):
                    self._call_worker(slot, {"op": "close", "episode_id": eid}, timeout_s=10.0)
            self._respawn_dead_workers()

    def _write_log(self, eid: str, record: dict[str, Any]) -> None:
        if self.log_dir is None:
            return
        safe_eid = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in eid) or "episode"
        line = json.dumps({"ts": round(time.time(), 3), "episode_id": eid, **record}, default=str, ensure_ascii=False)
        try:
            with self._log_lock:
                with (self.log_dir / f"{safe_eid}.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError as exc:
            print(f"[roma-sapien-server] warning: failed writing episode log for {safe_eid}: {exc}", file=sys.stderr, flush=True)

    def health(self) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            workers_snap = list(self._workers)
            active = len(self._owner)
        alive = sum(1 for w in workers_snap if self._slot_healthy(w, now))
        code = 200 if alive else 503
        return code, {
            "status": "ok" if alive == len(workers_snap) else "degraded",
            "benchmark": "roma_sapien",
            "workers": len(workers_snap),
            "alive": alive,
            "active": active,
            "capacity": len(workers_snap) * self.episodes_per_worker,
            "respawns": self._respawns,
            "allow_done": self.worker_cfg["allow_done"],
            "visit_random": self.worker_cfg["visit_random"],
            "logging_enabled": self.log_dir is not None,
        }

    def reset(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        spec = req.get("spec")
        if not isinstance(spec, str) or not spec.strip():
            return 400, {"error": "spec must be a non-empty string", "retryable": False}
        seed = req.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            try:
                if isinstance(seed, bool):
                    raise ValueError("bool is not a valid seed")
                int(seed)
            except (TypeError, ValueError):
                return 400, {"error": "seed must be an integer", "retryable": False}
        raw_max_turns = req.get("max_turns")
        if raw_max_turns is not None:
            try:
                if isinstance(raw_max_turns, bool) or int(raw_max_turns) < 1:
                    raise ValueError("max_turns must be >= 1")
            except (TypeError, ValueError):
                return 400, {"error": "max_turns must be an integer >= 1", "retryable": False}

        self._respawn_dead_workers()
        with self._lock:
            free = [
                slot
                for slot in self._workers
                if self._slot_healthy(slot) and len(slot["eps"]) < self.episodes_per_worker
            ]
            if not free:
                return 429, {"error": "all workers full", "retryable": True}
            slot = min(free, key=lambda s: len(s["eps"]))
            eid = uuid.uuid4().hex
            self._owner[eid] = slot
            self._seen[eid] = time.monotonic()
            slot["eps"].add(eid)

        try:
            resp = self._call_worker(slot, {**req, "op": "reset", "episode_id": eid})
        except Exception:
            self._drop(eid)
            raise
        if not resp["ok"]:
            self._drop(eid)
            self._write_log(eid, {"op": "reset", "ok": False, "spec": spec, "seed": seed, "error": resp["error"]})
            status = int(resp.get("status") or 500)
            return status, {
                "error": resp["error"],
                "retryable": bool(resp.get("retryable", False)),
            }
        out = resp["out"]
        self._write_log(
            eid,
            {
                "op": "reset",
                "ok": True,
                "spec": spec,
                "seed": seed,
                "max_turns": raw_max_turns,
                "turn": out.get("turn"),
                "image_names": out.get("image_names"),
                "num_images": len(out.get("images") or []),
                "reset_s": out.get("reset_s"),
                "user_text": out.get("user_text"),
            },
        )
        return 200, out

    def keepalive(self, eid: str) -> tuple[int, dict[str, Any]]:
        if not isinstance(eid, str) or not eid:
            return 400, {"error": "episode_id must be a non-empty string", "retryable": False}
        with self._lock:
            slot = self._owner.get(eid)
            if slot is None or not self._slot_healthy(slot):
                return 404, {"error": f"unknown episode {eid}", "retryable": True}
            self._seen[eid] = time.monotonic()
        return 200, {}

    def step_or_close(self, op: str, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        eid = req.get("episode_id")
        if not isinstance(eid, str) or not eid:
            return 400, {"error": "episode_id must be a non-empty string", "retryable": False}
        if op == "step":
            reply = req.get("reply")
            if not isinstance(reply, str):
                return 400, {"error": "reply must be a string", "retryable": False}

        with self._lock:
            slot = self._owner.get(eid)
            if slot is None:
                if op == "close":
                    return 200, {}
                return 404, {"error": f"unknown episode {eid}", "retryable": True}
            self._seen[eid] = time.monotonic()

        t0 = time.monotonic()
        try:
            resp = self._call_worker(slot, {**req, "op": op})
        except Exception:
            self._drop(eid)
            raise
        elapsed_s = round(time.monotonic() - t0, 3)
        if not resp["ok"]:
            if not resp.get("keep_ep"):
                self._drop(eid)
            self._write_log(eid, {"op": op, "ok": False, "elapsed_s": elapsed_s, "error": resp["error"]})
            if op == "close" and resp.get("retryable"):
                return 200, {}
            status = int(resp.get("status") or 500)
            return status, {
                "error": resp["error"],
                "retryable": bool(resp.get("retryable", False)),
            }
        out = resp["out"]
        if op == "close" or out.get("done"):
            self._drop(eid)
        if op == "step":
            self._write_log(
                eid,
                {
                    "op": "step",
                    "ok": True,
                    "elapsed_s": elapsed_s,
                    "turn": out.get("turn"),
                    "reply": req.get("reply"),
                    "done": out.get("done"),
                    "reward": out.get("reward"),
                    "outcome": out.get("outcome"),
                    "info": out.get("info"),
                    "num_images": len(out.get("images") or []),
                },
            )
        elif op == "close":
            self._write_log(eid, {"op": "close", "ok": True, "elapsed_s": elapsed_s})
        return 200, out

    def shutdown(self) -> None:
        self._closed.set()
        if self._reaper.is_alive():
            self._reaper.join(timeout=2.0)
        with self._respawn_lock:
            with self._lock:
                slots = list(self._workers)
                self._owner.clear()
                self._seen.clear()
            for slot in slots:
                self._cleanup_slot(slot)


def make_handler(pool: SapienServerPool) -> type[BaseHTTPRequestHandler]:
    class SapienHTTPHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(300.0)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> bool:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/health":
                self._send_json(404, {"error": "not found"})
                return
            code, body = pool.health()
            self._send_json(code, body)

        def do_POST(self) -> None:  # noqa: N802
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                self._send_json(411, {"error": "chunked transfer encoding is not supported; send Content-Length"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(413 if length > MAX_REQUEST_BYTES else 400, {"error": "request body size out of bounds"})
                return
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                self._send_json(400, {"error": f"bad json: {exc}"})
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return

            path = self.path.rstrip("/")
            if path == "/reset":
                code, body = pool.reset(req)
                sent = self._send_json(code, body)
                if not sent and code == 200 and isinstance(body.get("episode_id"), str):
                    pool.step_or_close("close", {"episode_id": body["episode_id"]})
                return
            if path == "/keepalive":
                code, body = pool.keepalive(req.get("episode_id", ""))
                self._send_json(code, body)
                return
            if path in ("/step", "/close"):
                code, body = pool.step_or_close(path[1:], req)
                self._send_json(code, body)
                return
            self._send_json(404, {"error": "not found"})

    return SapienHTTPHandler


class _DualStackHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        super().__init__(server_address, handler_cls)

    def server_bind(self) -> None:
        if self.address_family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
            try:
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            except OSError:
                pass
        super().server_bind()


def main() -> None:
    _bind_linux_parent_death_signal()
    ap = argparse.ArgumentParser(description="Standalone SAPIEN HTTP RL simulator server for RoMA SAPIEN environments.")
    ap.add_argument("--repo-dir", type=Path, required=True, help="Path to the RoMA SAPIEN environment directory (e.g. roma-envs)")
    ap.add_argument("--assets-dir", type=Path, default=None, help="Unpacked assets directory (default: <repo-dir>/assets_unpacked)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (use '::' for dual-stack/IPv6)")
    ap.add_argument("--port", type=int, default=18962)
    ap.add_argument("--workers", type=int, default=4, help="Number of SAPIEN worker processes")
    ap.add_argument("--episodes-per-worker", type=int, default=2, help="Max concurrent episodes per worker")
    ap.add_argument("--default-max-turns", type=int, default=25)
    ap.add_argument("--no-done", action="store_true", help="Disable the 'done' command (auto-terminate on check())")
    ap.add_argument("--include-side", action="store_true", help="Include the optional 3rd side camera when present")
    ap.add_argument("--visit-random", action="store_true", help="Jitter free tabletop objects when seed != appearance.seed")
    ap.add_argument("--ss", type=int, default=2, help="Supersampling factor (default: 2 -> 768x768 downsampled to 384x384)")
    ap.add_argument("--image-size", type=int, default=384, help="Output JPEG size (default: 384)")
    ap.add_argument("--timestep", type=float, default=None, help="Optional physics dt override (default: per-episode replay.timestep)")
    ap.add_argument("--vulkan-icd", default=None, help="Explicit path to Mesa lavapipe lvp_icd.x86_64.json")
    ap.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT_S, help="Per-worker IPC timeout in seconds before killing a hung worker")
    ap.add_argument("--max-rss-gb", type=float, default=DEFAULT_MAX_RSS_GB, help="Recycle an idle worker when RSS exceeds this limit (0 disables)")
    ap.add_argument("--log-dir", type=Path, default=None, help="Optional directory for per-episode JSONL interaction logs (<log-dir>/<episode_id>.jsonl)")
    args = ap.parse_args()

    missing = [pkg for pkg in ("sapien", "mplib") if importlib.util.find_spec(pkg) is None]
    if missing:
        raise SystemExit(
            f"ERROR: roma-sapien-server requires {', '.join(missing)} in the active Python environment ({sys.executable}).\n"
            "Launch from your dedicated SAPIEN CPU environment, or set SIM_CMD to "
            "'/path/to/sapien-env/bin/python -m roma.sim.sapien.server ...'."
        )

    pool = SapienServerPool(
        repo_dir=args.repo_dir,
        assets_dir=args.assets_dir,
        workers=args.workers,
        episodes_per_worker=args.episodes_per_worker,
        default_max_turns=args.default_max_turns,
        allow_done=not args.no_done,
        supersample=args.ss,
        image_size=args.image_size,
        include_side=args.include_side,
        visit_random=args.visit_random,
        timestep=args.timestep,
        vulkan_icd=args.vulkan_icd,
        log_dir=args.log_dir,
        rpc_timeout_s=args.rpc_timeout,
        max_rss_gb=args.max_rss_gb,
    )
    server = _DualStackHTTPServer((args.host, args.port), make_handler(pool))
    host_disp = f"[{args.host}]" if ":" in args.host else args.host
    print(
        f"ROMA SAPIEN simulator ready on http://{host_disp}:{args.port} "
        f"(workers={args.workers}x{args.episodes_per_worker}, ss={args.ss}, "
        f"size={args.image_size}, allow_done={not args.no_done}, repo={args.repo_dir})",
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
