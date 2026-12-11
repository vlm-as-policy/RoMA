"""Multi-node HTTP simulator pool routing and CPU-isolated pool supervision.

This module closes the operational gap between RoMA's decoupled HTTP simulator
contract and multi-node RL training:

1. ``SimulatorPoolClient`` (pure stdlib):
   - Resolves one or many simulator URLs from ``ROMA_SIM_URLS_FILE`` (hot-reloaded
     on every ``/reset``) or comma-separated ``ROMA_SIM_URL``.
   - Routes episodes with consistent-hash affinity (for example by ``spec`` so all
     GRPO rollouts of a prompt group reuse compiled worlds / asset caches on the
     same host).
   - Automatically fails over across healthy servers on ``HTTP 429`` capacity
     limits, transient ``5xx`` / restarted-worker responses, or unreachable nodes,
     with non-blocking jittered exponential backoff in ``async_reset``.
   - Maintains an async ``/keepalive`` heartbeat during long model decode turns.

2. CPU-isolated simulator pool supervisors (``LocalSimulatorPool`` and optional
   ``RaySimulatorPool``, plus the ``roma-sim-pool`` CLI):
   - Launch and supervise standard RoMA HTTP simulator servers on isolated CPU
     cores (``CUDA_VISIBLE_DEVICES=""``, single-threaded BLAS/OpenMP, optional
     software rendering and Linux ``taskset`` core pinning), automatically
     restarting crashed servers and atomically refreshing ``urls_file`` for
     ``ROMA_SIM_URLS_FILE``.
   - ``RaySimulatorPool`` schedules CPU simulator server actors across a Ray
     cluster (using custom Ray resources such as ``sim_cpu`` or ``num_cpus``)
     while preserving RoMA's HTTP isolation and ``O(T)`` stateful simulators.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import random
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from roma.sim.http_client import SimulatorClient, SimulatorHTTPError

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_CAPACITY_WAIT_S = 600.0
DEFAULT_KEEPALIVE_S = 60.0
DEFAULT_INITIAL_BACKOFF_S = 0.5
DEFAULT_MAX_BACKOFF_S = 15.0


def _dedupe_urls(raw_urls: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_urls:
        url = str(item).strip().rstrip("/")
        if not url or url in seen:
            continue
        seen.add(url)
        cleaned.append(url)
    return cleaned


def _split_url_string(spec: str) -> list[str]:
    tokens: list[str] = []
    for chunk in spec.replace("\n", ",").split(","):
        for part in chunk.split():
            if part.strip():
                tokens.append(part.strip())
    return _dedupe_urls(tokens)


def load_simulator_urls(
    urls: str | Sequence[str] | None = None,
    *,
    urls_file: str | Path | None = None,
    benchmark: str | None = None,
    env: dict[str, str] | None = None,
) -> list[str]:
    """Load and normalize one or more RoMA simulator base URLs.

    Resolution order:
    1. ``urls_file`` (or ``ROMA_SIM_URLS_FILE`` when both ``urls`` and ``urls_file``
       are omitted): JSON list of URLs, JSON dict (``{"urls": [...]}`` or keyed by
       benchmark name), or newline/comma-separated plain text with ``#`` comments.
    2. ``urls`` (or ``ROMA_SIM_URL``): single URL or comma/whitespace-separated URLs.
    """
    environ = os.environ if env is None else env
    bench = benchmark if benchmark is not None else (environ.get("ROMA_SIM_BENCHMARK") or None)

    file_source = urls_file
    if file_source is None and urls is None:
        env_file = environ.get("ROMA_SIM_URLS_FILE", "").strip()
        if env_file:
            file_source = env_file

    if file_source is not None:
        path = Path(file_source)
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            raise ValueError(f"Simulator URLs file is empty: {path}")
        if raw[0] in "[{":
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                resolved = _dedupe_urls(parsed)
            elif isinstance(parsed, dict):
                if bench and bench in parsed:
                    val = parsed[bench]
                    resolved = _dedupe_urls([val] if isinstance(val, str) else list(val))
                elif "urls" in parsed and isinstance(parsed["urls"], list):
                    resolved = _dedupe_urls(parsed["urls"])
                else:
                    flattened: list[str] = []
                    for key in sorted(parsed):
                        val = parsed[key]
                        if isinstance(val, list):
                            flattened.extend(str(item) for item in val)
                        elif isinstance(val, str) and val.startswith(("http://", "https://")):
                            flattened.append(val)
                    resolved = _dedupe_urls(flattened)
            else:
                raise ValueError(f"Unsupported JSON structure in {path}: expected list or object")
        else:
            lines = [line.split("#", 1)[0].strip() for line in raw.splitlines()]
            resolved = _split_url_string("\n".join(line for line in lines if line))
        if not resolved:
            raise ValueError(f"No simulator URLs found in {path}")
        return resolved

    url_source = urls
    if url_source is None:
        url_source = environ.get("ROMA_SIM_URL", "").strip()

    if isinstance(url_source, str):
        resolved = _split_url_string(url_source)
    elif url_source is not None:
        resolved = _dedupe_urls(list(url_source))
    else:
        resolved = []

    if not resolved:
        raise ValueError("Set ROMA_SIM_URL or ROMA_SIM_URLS_FILE to at least one simulator URL")
    return resolved


def ordered_urls_for_affinity(urls: Sequence[str], affinity_key: str | None = None) -> list[str]:
    """Order simulator URLs by consistent-hash affinity (or random shuffle if unset)."""
    pool = list(urls)
    if len(pool) <= 1:
        return pool
    if not affinity_key:
        random.shuffle(pool)
        return pool
    start = zlib.crc32(affinity_key.encode("utf-8")) % len(pool)
    return pool[start:] + pool[:start]


def is_retryable_reset_error(exc: Exception) -> bool:
    """Return True if a ``/reset`` failure is a capacity or transient server error."""
    if isinstance(exc, (OSError, TimeoutError)):
        return True
    if isinstance(exc, SimulatorHTTPError):
        if exc.status in (429, 502, 503, 504):
            return True
        if exc.status == 500:
            body_l = exc.body.lower()
            return '"retryable": true' in body_l or "worker died" in body_l or "unknown episode" in body_l
    return False


class SimulatorPoolClient:
    """Multi-server HTTP simulator router with affinity, failover, and capacity backoff."""

    def __init__(
        self,
        urls: str | Sequence[str] | None = None,
        *,
        urls_file: str | Path | None = None,
        benchmark: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        capacity_wait_s: float = DEFAULT_CAPACITY_WAIT_S,
        initial_backoff_s: float = DEFAULT_INITIAL_BACKOFF_S,
        max_backoff_s: float = DEFAULT_MAX_BACKOFF_S,
    ) -> None:
        self.urls = urls
        self.urls_file = Path(urls_file) if urls_file is not None else None
        self.benchmark = benchmark
        self.timeout = float(timeout)
        self.capacity_wait_s = max(0.0, float(capacity_wait_s))
        self.initial_backoff_s = max(0.01, float(initial_backoff_s))
        self.max_backoff_s = max(self.initial_backoff_s, float(max_backoff_s))
        self._last_urls: list[str] = []

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> SimulatorPoolClient:
        environ = os.environ if env is None else env
        urls_file = environ.get("ROMA_SIM_URLS_FILE", "").strip() or None
        urls = environ.get("ROMA_SIM_URL", "").strip() or None
        if urls_file is None and urls is None:
            raise KeyError("Set ROMA_SIM_URL or ROMA_SIM_URLS_FILE")
        return cls(
            urls=None if urls_file is not None else urls,
            urls_file=urls_file,
            benchmark=environ.get("ROMA_SIM_BENCHMARK", "").strip() or None,
            timeout=float(environ.get("ROMA_SIM_TIMEOUT", str(DEFAULT_TIMEOUT_S))),
            capacity_wait_s=float(environ.get("ROMA_SIM_CAPACITY_WAIT", str(DEFAULT_CAPACITY_WAIT_S))),
        )

    def current_urls(self) -> list[str]:
        try:
            loaded = load_simulator_urls(self.urls, urls_file=self.urls_file, benchmark=self.benchmark)
            self._last_urls = loaded
            return loaded
        except (OSError, ValueError):
            if self._last_urls:
                return list(self._last_urls)
            raise

    def reset(
        self,
        *,
        spec: str,
        seed: int,
        max_turns: int,
        extra: dict[str, Any] | None = None,
        affinity_key: str | None = None,
    ) -> tuple[SimulatorClient, dict[str, Any]]:
        """Synchronously acquire a simulator episode across the pool."""
        deadline = time.monotonic() + self.capacity_wait_s
        delay = self.initial_backoff_s

        while True:
            last_exc: Exception | None = None
            retryable_seen = False
            try:
                candidates = ordered_urls_for_affinity(self.current_urls(), affinity_key)
            except (OSError, ValueError) as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                last_exc = exc
                candidates = []
                retryable_seen = True
            for url in candidates:
                client = SimulatorClient(url, timeout=self.timeout)
                try:
                    obs = client.reset(spec=spec, seed=seed, max_turns=max_turns, extra=extra)
                    return client, obs
                except Exception as exc:
                    if not is_retryable_reset_error(exc):
                        raise
                    retryable_seen = True
                    last_exc = exc

            remaining = deadline - time.monotonic()
            if not retryable_seen or remaining <= 0.0:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError(f"No simulator server available for spec={spec!r} seed={seed}")
            sleep_s = min(remaining, delay + random.random() * min(delay, 1.0))
            time.sleep(sleep_s)
            delay = min(delay * 2.0, self.max_backoff_s)

    async def async_reset(
        self,
        *,
        spec: str,
        seed: int,
        max_turns: int,
        extra: dict[str, Any] | None = None,
        affinity_key: str | None = None,
    ) -> tuple[SimulatorClient, dict[str, Any]]:
        """Asynchronously acquire a simulator episode without blocking worker threads during backoff."""
        deadline = time.monotonic() + self.capacity_wait_s
        delay = self.initial_backoff_s

        while True:
            last_exc: Exception | None = None
            retryable_seen = False
            try:
                candidates = ordered_urls_for_affinity(self.current_urls(), affinity_key)
            except (OSError, ValueError) as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                last_exc = exc
                candidates = []
                retryable_seen = True

            for url in candidates:
                client = SimulatorClient(url, timeout=self.timeout)
                try:
                    obs = await asyncio.to_thread(
                        client.reset,
                        spec=spec,
                        seed=seed,
                        max_turns=max_turns,
                        extra=extra,
                    )
                    return client, obs
                except Exception as exc:
                    if not is_retryable_reset_error(exc):
                        raise
                    retryable_seen = True
                    last_exc = exc

            remaining = deadline - time.monotonic()
            if not retryable_seen or remaining <= 0.0:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError(f"No simulator server available for spec={spec!r} seed={seed}")
            sleep_s = min(remaining, delay + random.random() * min(delay, 1.0))
            await asyncio.sleep(sleep_s)
            delay = min(delay * 2.0, self.max_backoff_s)


@contextlib.asynccontextmanager
async def async_keepalive_lease(
    client: SimulatorClient,
    episode_id: str,
    *,
    interval_s: float = DEFAULT_KEEPALIVE_S,
) -> AsyncIterator[None]:
    """Periodically send ``POST /keepalive`` while an async rollout episode is active."""
    if interval_s <= 0:
        yield
        return

    stopped = asyncio.Event()

    async def _beat() -> None:
        while not stopped.is_set():
            try:
                await asyncio.wait_for(stopped.wait(), timeout=interval_s)
                return
            except asyncio.TimeoutError:
                pass
            try:
                await asyncio.to_thread(client.keepalive, episode_id=episode_id)
            except SimulatorHTTPError as exc:
                if exc.status == 404:
                    return
            except Exception:  # noqa: BLE001
                pass

    task = asyncio.create_task(_beat())
    try:
        yield
    finally:
        stopped.set()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# ---------------------------------------------------------------------------
# CPU isolation, process supervision, and multi-node Ray simulator pool
# ---------------------------------------------------------------------------


def parse_cpu_cores(core_spec: str) -> list[int]:
    """Parse a Linux CPU list (for example ``'0-7,16-23'``) into sorted core indices."""
    cores: set[int] = set()
    for part in core_spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid CPU core range: {token!r}")
            cores.update(range(lo, hi + 1))
        else:
            idx = int(token)
            if idx < 0:
                raise ValueError(f"Invalid CPU core index: {token!r}")
            cores.add(idx)
    if not cores:
        raise ValueError(f"Empty CPU core specification: {core_spec!r}")
    return sorted(cores)


def format_cpu_cores(cores: Sequence[int]) -> str:
    """Compress sorted CPU core indices back into compact ``taskset -c`` range syntax."""
    ordered = sorted(set(int(c) for c in cores))
    if not ordered:
        raise ValueError("Cannot format an empty CPU core list")
    ranges: list[str] = []
    start = prev = ordered[0]
    for core in ordered[1:]:
        if core == prev + 1:
            prev = core
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = core
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def slice_cpu_cores(core_spec: str, num_slices: int) -> list[str]:
    """Split a CPU core set evenly across ``num_slices`` simulator server replicas."""
    if num_slices < 1:
        raise ValueError("num_slices must be >= 1")
    cores = parse_cpu_cores(core_spec)
    if len(cores) < num_slices:
        # More replicas than listed cores: let every replica share the full core mask.
        mask = format_cpu_cores(cores)
        return [mask for _ in range(num_slices)]
    base, extra = divmod(len(cores), num_slices)
    slices: list[str] = []
    cursor = 0
    for idx in range(num_slices):
        width = base + (1 if idx < extra else 0)
        slices.append(format_cpu_cores(cores[cursor : cursor + width]))
        cursor += width
    return slices


def build_cpu_sim_env(
    base_env: dict[str, str] | None = None,
    *,
    cpu_render: bool = False,
    threads_per_worker: int = 1,
    hide_gpus: bool = True,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build an isolated environment for CPU-hosted physics simulator workers."""
    env = dict(os.environ if base_env is None else base_env)
    threads = str(max(1, int(threads_per_worker)))
    env["OMP_NUM_THREADS"] = threads
    env["MKL_NUM_THREADS"] = threads
    env["OPENBLAS_NUM_THREADS"] = threads
    env["NUMEXPR_NUM_THREADS"] = threads
    if hide_gpus:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["NVIDIA_VISIBLE_DEVICES"] = ""
    if cpu_render:
        env.setdefault("MUJOCO_GL", "osmesa")
        env.setdefault("PYOPENGL_PLATFORM", "osmesa")
        env.setdefault("GALLIUM_DRIVER", "llvmpipe")
        env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    if extra_env:
        env.update(extra_env)
    return env


def build_pinned_command(command: Sequence[str], cpu_cores: str | None = None) -> list[str]:
    """Prefix a simulator command with ``taskset -c <cpu_cores>`` when available."""
    cmd = list(command)
    if not cpu_cores:
        return cmd
    normalized = format_cpu_cores(parse_cpu_cores(cpu_cores))
    taskset = shutil.which("taskset")
    if taskset is None:
        logger.warning("taskset not found on PATH; running simulator without CPU core pinning (%s)", normalized)
        return cmd
    return [taskset, "-c", normalized, *cmd]


def find_free_port(host: str = "127.0.0.1") -> int:
    """Allocate an available TCP port on ``host``."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def format_http_url(host: str, port: int) -> str:
    """Format an HTTP base URL, bracketing IPv6 literals automatically."""
    bracketed = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"http://{bracketed}:{int(port)}"


def render_sim_command(cmd_template: str | Sequence[str], *, host: str, port: int) -> list[str]:
    """Expand ``{host}`` and ``{port}`` placeholders in a simulator server command."""
    tokens = shlex.split(cmd_template) if isinstance(cmd_template, str) else list(cmd_template)
    if not tokens:
        raise ValueError("Simulator command template cannot be empty")
    if not any("{port}" in token for token in tokens):
        raise ValueError("Simulator command template must contain a '{port}' placeholder")
    return [token.replace("{host}", host).replace("{port}", str(int(port))) for token in tokens]


def write_urls_file_atomic(path: Path, urls: Sequence[str]) -> None:
    """Atomically write the active simulator URL list as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(list(urls), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class ManagedSimServerConfig:
    """Launch and health-check configuration for one supervised simulator server."""

    cmd_template: str | Sequence[str]
    bind_host: str = "127.0.0.1"
    advertise_host: str | None = None
    port: int = 0
    cpu_cores: str | None = None
    cpu_render: bool = False
    threads_per_worker: int = 1
    hide_gpus: bool = True
    extra_env: dict[str, str] | None = None
    cwd: str | Path | None = None
    log_path: Path | None = None
    startup_timeout_s: float = 120.0
    health_timeout_s: float = 5.0


class ManagedSimServer:
    """Supervises one RoMA HTTP simulator subprocess with clean process-group teardown."""

    def __init__(self, config: ManagedSimServerConfig, *, name: str = "sim") -> None:
        self.config = config
        self.name = name
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self._port: int | None = None
        self.restarts: int = 0

    @property
    def port(self) -> int | None:
        return self._port

    @property
    def url(self) -> str | None:
        if self._port is None:
            return None
        adv = self.config.advertise_host
        if not adv:
            adv = "127.0.0.1" if self.config.bind_host in ("0.0.0.0", "::", "") else self.config.bind_host
        return format_http_url(adv, self._port)

    def _local_health_url(self) -> str:
        assert self._port is not None
        probe_host = "127.0.0.1" if self.config.bind_host in ("0.0.0.0", "") else (
            "::1" if self.config.bind_host == "::" else self.config.bind_host
        )
        return format_http_url(probe_host, self._port)

    def start(self) -> str:
        """Start the simulator subprocess and wait until ``GET /health`` responds OK."""
        with self._lock:
            self._stop_locked()
            port = int(self.config.port) if int(self.config.port) > 0 else find_free_port(self.config.bind_host)
            cmd = render_sim_command(self.config.cmd_template, host=self.config.bind_host, port=port)
            cmd = build_pinned_command(cmd, cpu_cores=self.config.cpu_cores)
            extra = dict(self.config.extra_env or {})
            extra.setdefault("ROMA_SIM_PARENT_PID", str(os.getpid()))
            env = build_cpu_sim_env(
                cpu_render=self.config.cpu_render,
                threads_per_worker=self.config.threads_per_worker,
                hide_gpus=self.config.hide_gpus,
                extra_env=extra,
            )

            stdout_target: Any = subprocess.DEVNULL
            if self.config.log_path is not None:
                self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_handle = self.config.log_path.open("ab")
                stdout_target = self._log_handle

            self._port = port
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.config.cwd) if self.config.cwd is not None else None,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_target,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        self._wait_until_healthy()
        assert self.url is not None
        return self.url

    def _wait_until_healthy(self) -> None:
        deadline = time.monotonic() + max(1.0, float(self.config.startup_timeout_s))
        probe = SimulatorClient(self._local_health_url(), timeout=self.config.health_timeout_s)
        last_error: str | None = None
        while time.monotonic() < deadline:
            proc = self._proc
            if proc is None:
                raise RuntimeError(f"Simulator {self.name} was stopped during startup")
            rc = proc.poll()
            if rc is not None:
                self.stop()
                tail = ""
                if self.config.log_path is not None and self.config.log_path.is_file():
                    with contextlib.suppress(OSError):
                        snippet = self.config.log_path.read_text(encoding="utf-8", errors="replace").strip()
                        if snippet:
                            tail = f"\n{snippet[-600:]}"
                raise RuntimeError(
                    f"Simulator {self.name} exited with code {rc} before becoming healthy"
                    + (f" (see {self.config.log_path})" if self.config.log_path else "")
                    + tail
                )
            try:
                probe.health()
                return
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.2)

        self.stop()
        raise TimeoutError(
            f"Simulator {self.name} did not pass /health within {self.config.startup_timeout_s:.1f}s "
            f"(last error: {last_error})"
        )

    def check_health(self) -> bool:
        """Return True if the subprocess is alive and responds to ``GET /health``."""
        proc = self._proc
        if proc is None or proc.poll() is not None or self._port is None:
            return False
        try:
            SimulatorClient(self._local_health_url(), timeout=self.config.health_timeout_s).health()
            return True
        except Exception:  # noqa: BLE001
            return False

    def restart(self) -> str:
        """Terminate and relaunch the simulator subprocess."""
        self.stop()
        url = self.start()
        self.restarts += 1
        return url

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5.0)
        if self._log_handle is not None:
            with contextlib.suppress(Exception):
                self._log_handle.close()
            self._log_handle = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()


class LocalSimulatorPool:
    """Supervises ``N`` CPU-isolated HTTP simulator server replicas on the local host."""

    def __init__(
        self,
        cmd_template: str | Sequence[str],
        *,
        num_servers: int = 1,
        bind_host: str = "127.0.0.1",
        advertise_host: str | None = None,
        base_port: int = 0,
        cpu_cores: str | None = None,
        cpu_render: bool = False,
        threads_per_worker: int = 1,
        hide_gpus: bool = True,
        extra_env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        urls_file: Path | None = None,
        log_dir: Path | None = None,
        startup_timeout_s: float = 120.0,
        health_interval_s: float = 5.0,
        max_health_failures: int = 2,
    ) -> None:
        if num_servers < 1:
            raise ValueError("num_servers must be >= 1")
        self.cmd_template = cmd_template
        self.num_servers = int(num_servers)
        self.bind_host = bind_host
        self.advertise_host = advertise_host
        self.base_port = int(base_port)
        self.cpu_cores = cpu_cores
        self.cpu_render = cpu_render
        self.threads_per_worker = int(threads_per_worker)
        self.hide_gpus = hide_gpus
        self.extra_env = dict(extra_env or {})
        self.cwd = cwd
        self.urls_file = Path(urls_file) if urls_file is not None else None
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.startup_timeout_s = float(startup_timeout_s)
        self.health_interval_s = float(health_interval_s)
        self.max_health_failures = max(1, int(max_health_failures))

        self.servers: list[ManagedSimServer] = []
        self._healthy: list[bool] = []
        self._fail_counts: list[int] = []
        self._stop_event = threading.Event()
        self._watchdog: threading.Thread | None = None

    @property
    def urls(self) -> list[str]:
        return [
            srv.url
            for srv, ok in zip(self.servers, self._healthy)
            if ok and srv.url is not None
        ]

    def _sync_urls_file(self) -> None:
        if self.urls_file is not None:
            write_urls_file_atomic(self.urls_file, self.urls)

    def start(self) -> list[str]:
        core_slices = slice_cpu_cores(self.cpu_cores, self.num_servers) if self.cpu_cores else [None] * self.num_servers
        self.servers = []
        self._healthy = []
        self._fail_counts = []
        self._stop_event.clear()

        try:
            for idx in range(self.num_servers):
                port = (self.base_port + idx) if self.base_port > 0 else 0
                log_path = (self.log_dir / f"sim_{idx:02d}.log") if self.log_dir is not None else None
                cfg = ManagedSimServerConfig(
                    cmd_template=self.cmd_template,
                    bind_host=self.bind_host,
                    advertise_host=self.advertise_host,
                    port=port,
                    cpu_cores=core_slices[idx],
                    cpu_render=self.cpu_render,
                    threads_per_worker=self.threads_per_worker,
                    hide_gpus=self.hide_gpus,
                    extra_env=self.extra_env,
                    cwd=self.cwd,
                    log_path=log_path,
                    startup_timeout_s=self.startup_timeout_s,
                )
                srv = ManagedSimServer(cfg, name=f"sim_{idx:02d}")
                srv.start()
                self.servers.append(srv)
                self._healthy.append(True)
                self._fail_counts.append(0)
        except Exception:
            self.stop()
            raise

        self._sync_urls_file()
        if self.health_interval_s > 0:
            self._watchdog = threading.Thread(target=self._watch_loop, daemon=True, name="roma-sim-pool-watch")
            self._watchdog.start()
        return self.urls

    def _watch_loop(self) -> None:
        while not self._stop_event.wait(self.health_interval_s):
            for idx, srv in enumerate(self.servers):
                if self._stop_event.is_set():
                    return
                if srv.check_health():
                    self._fail_counts[idx] = 0
                    if not self._healthy[idx]:
                        self._healthy[idx] = True
                        self._sync_urls_file()
                    continue

                self._fail_counts[idx] += 1
                if self._fail_counts[idx] < self.max_health_failures:
                    continue

                if self._healthy[idx]:
                    self._healthy[idx] = False
                    self._sync_urls_file()

                logger.warning("Simulator %s unhealthy; restarting...", srv.name)
                try:
                    srv.restart()
                    if self._stop_event.is_set():
                        srv.stop()
                        return
                    self._healthy[idx] = True
                    self._fail_counts[idx] = 0
                    self._sync_urls_file()
                except Exception as exc:  # noqa: BLE001
                    logger.error("Failed to restart simulator %s: %s", srv.name, exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._watchdog is not None and self._watchdog.is_alive():
            self._watchdog.join(timeout=5.0)
        self._watchdog = None
        for srv in self.servers:
            srv.stop()
        self._healthy = [False for _ in self.servers]
        self._sync_urls_file()

    def __enter__(self) -> LocalSimulatorPool:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


class _RaySimServerActorImpl:
    """Top-level actor implementation wrapped with ``ray.remote`` by ``RaySimulatorPool``."""

    def __init__(
        self,
        index: int,
        *,
        cmd_template: str | Sequence[str],
        cpu_cores: str | None = None,
        cpu_render: bool = False,
        threads_per_worker: int = 1,
        hide_gpus: bool = True,
        extra_env: dict[str, str] | None = None,
        cwd: str | None = None,
        log_dir: str | None = None,
        startup_timeout_s: float = 180.0,
        advertise_host: str | None = None,
    ) -> None:
        if advertise_host:
            node_ip = advertise_host
        else:
            import ray  # type: ignore[import-not-found]

            node_ip = ray.util.get_node_ip_address()
        bind_host = "::" if ":" in node_ip else "0.0.0.0"
        log_path = (
            Path(log_dir) / f"{socket.gethostname()}-sim_{index:02d}.log"
            if log_dir is not None
            else None
        )
        cfg = ManagedSimServerConfig(
            cmd_template=cmd_template,
            bind_host=bind_host,
            advertise_host=node_ip,
            port=0,
            cpu_cores=cpu_cores,
            cpu_render=cpu_render,
            threads_per_worker=threads_per_worker,
            hide_gpus=hide_gpus,
            extra_env=dict(extra_env or {}),
            cwd=cwd,
            log_path=log_path,
            startup_timeout_s=startup_timeout_s,
        )
        self._server = ManagedSimServer(cfg, name=f"ray_sim_{index:02d}")
        self._url = self._server.start()
        self._health_failures = 0
        self._max_health_failures = 3

    def url(self) -> str:
        return self._url

    def ensure_healthy(self) -> str:
        if self._server.check_health():
            self._health_failures = 0
            return self._url
        self._health_failures += 1
        if self._health_failures >= self._max_health_failures:
            self._health_failures = 0
            self._url = self._server.restart()
        return self._url

    def shutdown(self) -> None:
        self._server.stop()


class RaySimulatorPool:
    """Supervises CPU-isolated RoMA HTTP simulator servers across a Ray cluster.

    Each Ray actor runs a ``ManagedSimServer`` subprocess on its scheduled node,
    automatically restarts crashed subprocesses, and exposes its reachable HTTP
    URL. The pool maintains ``urls_file`` atomically so ``ROMA_SIM_URLS_FILE`` in
    veRL's ``SimulatorLoop`` picks up live servers and node recoveries dynamically.
    """

    def __init__(
        self,
        cmd_template: str | Sequence[str],
        *,
        num_servers: int = 0,
        cpus_per_server: float = 1.0,
        gpus_per_server: float = 0.0,
        resource_name: str | None = None,
        resource_qty: float = 1.0,
        ray_address: str = "auto",
        cpu_cores: str | None = None,
        cpu_render: bool = False,
        threads_per_worker: int = 1,
        extra_env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        urls_file: Path | None = None,
        log_dir: Path | None = None,
        startup_timeout_s: float = 180.0,
        health_interval_s: float = 10.0,
        _ray_module: Any = None,
    ) -> None:
        self.cmd_template = cmd_template
        self.num_servers = int(num_servers)
        self.cpus_per_server = float(cpus_per_server)
        self.gpus_per_server = float(gpus_per_server)
        self.resource_name = resource_name
        self.resource_qty = float(resource_qty)
        self.ray_address = ray_address
        self.cpu_cores = cpu_cores
        self.cpu_render = cpu_render
        self.threads_per_worker = int(threads_per_worker)
        self.extra_env = dict(extra_env or {})
        self.cwd = str(cwd) if cwd is not None else None
        self.urls_file = Path(urls_file) if urls_file is not None else None
        self.log_dir = str(log_dir) if log_dir is not None else None
        self.startup_timeout_s = float(startup_timeout_s)
        self.health_interval_s = float(health_interval_s)
        self._ray_override = _ray_module

        self._ray: Any = None
        self._actors: list[Any] = []
        self._urls: list[str | None] = []
        self._stop_event = threading.Event()
        self._watchdog: threading.Thread | None = None

    def _import_ray(self) -> Any:
        if self._ray_override is not None:
            return self._ray_override
        try:
            import ray  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "RaySimulatorPool requires 'ray'. Install Ray (e.g. `pip install 'ray[default]'`) "
                "or run `roma-sim-pool --mode local` for local CPU pool supervision."
            ) from exc
        return ray

    @staticmethod
    def resolve_server_count(
        cluster_resources: dict[str, float],
        *,
        num_servers: int,
        cpus_per_server: float,
        resource_name: str | None,
        resource_qty: float,
    ) -> int:
        if num_servers > 0:
            return int(num_servers)
        if resource_name:
            avail = float(cluster_resources.get(resource_name, 0.0))
            count = int(avail // max(resource_qty, 1e-9))
            if count < 1:
                raise RuntimeError(
                    f"No Ray cluster node offers custom resource {resource_name!r} "
                    f"(available={avail}, required={resource_qty}). "
                    f"Start Ray nodes with `--resources='{json.dumps({resource_name: 1})}'` "
                    "or pass --num-servers explicitly."
                )
            return count
        avail_cpu = float(cluster_resources.get("CPU", 0.0))
        if cpus_per_server <= 0:
            raise ValueError("cpus_per_server must be > 0 when auto-sizing without --resource")
        count = int(avail_cpu // cpus_per_server)
        if count < 1:
            raise RuntimeError(
                f"Insufficient Ray cluster CPUs ({avail_cpu}) for cpus_per_server={cpus_per_server}"
            )
        return count

    @property
    def urls(self) -> list[str]:
        return [u for u in self._urls if u]

    def _sync_urls_file(self) -> None:
        if self.urls_file is not None:
            write_urls_file_atomic(self.urls_file, self.urls)

    def start(self) -> list[str]:
        ray = self._import_ray()
        self._ray = ray
        if not ray.is_initialized():
            init_kwargs: dict[str, Any] = {"address": self.ray_address, "ignore_reinit_error": True}
            pythonpath = self.extra_env.get("PYTHONPATH") or os.environ.get("PYTHONPATH")
            if pythonpath:
                init_kwargs["runtime_env"] = {"env_vars": {"PYTHONPATH": pythonpath}}
            ray.init(**init_kwargs)

        count = self.resolve_server_count(
            ray.cluster_resources(),
            num_servers=self.num_servers,
            cpus_per_server=self.cpus_per_server,
            resource_name=self.resource_name,
            resource_qty=self.resource_qty,
        )

        actor_opts: dict[str, Any] = {
            "num_cpus": self.cpus_per_server,
            "num_gpus": self.gpus_per_server,
            "max_restarts": -1,
            "max_task_retries": 0,
        }
        if self.resource_name:
            actor_opts["resources"] = {self.resource_name: self.resource_qty}

        actor_cls = ray.remote(**actor_opts)(_RaySimServerActorImpl)
        actor_kwargs = {
            "cmd_template": self.cmd_template,
            "cpu_cores": self.cpu_cores,
            "cpu_render": self.cpu_render,
            "threads_per_worker": self.threads_per_worker,
            "hide_gpus": self.gpus_per_server <= 0,
            "extra_env": dict(self.extra_env),
            "cwd": self.cwd,
            "log_dir": self.log_dir,
            "startup_timeout_s": self.startup_timeout_s,
        }
        self._actors = [actor_cls.remote(idx, **actor_kwargs) for idx in range(count)]
        try:
            self._urls = list(
                ray.get([actor.url.remote() for actor in self._actors], timeout=self.startup_timeout_s)
            )
        except Exception:
            self.stop()
            raise

        self._sync_urls_file()
        self._stop_event.clear()
        if self.health_interval_s > 0:
            self._watchdog = threading.Thread(target=self._watch_loop, daemon=True, name="roma-ray-sim-pool-watch")
            self._watchdog.start()
        return self.urls

    def _watch_loop(self) -> None:
        ray = self._ray
        while not self._stop_event.wait(self.health_interval_s):
            for idx, actor in enumerate(self._actors):
                if self._stop_event.is_set():
                    return
                try:
                    live_url = ray.get(actor.ensure_healthy.remote(), timeout=max(30.0, self.startup_timeout_s))
                    if self._urls[idx] != live_url:
                        self._urls[idx] = live_url
                        self._sync_urls_file()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Ray simulator actor %d unavailable (%s); waiting for recovery", idx, exc)
                    if self._urls[idx] is not None:
                        self._urls[idx] = None
                        self._sync_urls_file()

    def stop(self) -> None:
        self._stop_event.set()
        if self._watchdog is not None and self._watchdog.is_alive():
            self._watchdog.join(timeout=5.0)
        self._watchdog = None
        if self._ray is not None:
            for actor in self._actors:
                with contextlib.suppress(Exception):
                    self._ray.get(actor.shutdown.remote(), timeout=10.0)
                with contextlib.suppress(Exception):
                    self._ray.kill(actor, no_restart=True)
        self._actors = []
        self._urls = []
        self._sync_urls_file()

    def __enter__(self) -> RaySimulatorPool:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Launch and supervise a local or Ray-scheduled CPU pool of RoMA HTTP simulator servers."
    )
    parser.add_argument("--mode", choices=("local", "ray"), default="local", help="Pool supervision mode")
    parser.add_argument(
        "--cmd",
        required=True,
        help="Simulator server command template containing '{port}' (and optional '{host}').",
    )
    parser.add_argument(
        "--num-servers",
        type=int,
        default=0,
        help="Number of HTTP server replicas (local default: 1; ray default 0: auto-size from cluster resources).",
    )
    parser.add_argument("--bind-host", default="127.0.0.1", help="Local bind host (local mode)")
    parser.add_argument("--advertise-host", default=None, help="Advertised host in urls_file (local mode)")
    parser.add_argument("--base-port", type=int, default=0, help="Starting TCP port in local mode (0 = auto)")
    parser.add_argument("--cpus-per-server", type=float, default=1.0, help="Ray CPU request per server actor")
    parser.add_argument("--gpus-per-server", type=float, default=0.0, help="Ray GPU request per server actor")
    parser.add_argument("--resource", default=None, help="Optional Ray custom resource name (e.g. sim_cpu)")
    parser.add_argument("--resource-qty", type=float, default=1.0, help="Ray custom resource units per server actor")
    parser.add_argument("--ray-address", default="auto", help="Ray cluster address (ray mode)")
    parser.add_argument("--cpu-cores", default=None, help="Linux CPU core list for taskset pinning (e.g. 0-95)")
    parser.add_argument("--cpu-render", action="store_true", help="Enable OSMesa/llvmpipe software rendering env vars")
    parser.add_argument("--threads-per-worker", type=int, default=1, help="OMP/MKL/OpenBLAS threads per process")
    parser.add_argument("--urls-file", type=Path, required=True, help="JSON file updated atomically with live URLs")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for per-server logs")
    parser.add_argument("--cwd", type=Path, default=None, help="Working directory for simulator subprocesses")
    parser.add_argument("--startup-timeout", type=float, default=120.0, help="Seconds to wait for /health on startup")
    parser.add_argument("--health-interval", type=float, default=10.0, help="Health-check interval in seconds")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.mode == "local":
        pool: LocalSimulatorPool | RaySimulatorPool = LocalSimulatorPool(
            args.cmd,
            num_servers=args.num_servers if args.num_servers > 0 else 1,
            bind_host=args.bind_host,
            advertise_host=args.advertise_host,
            base_port=args.base_port,
            cpu_cores=args.cpu_cores,
            cpu_render=args.cpu_render,
            threads_per_worker=args.threads_per_worker,
            cwd=args.cwd,
            urls_file=args.urls_file,
            log_dir=args.log_dir,
            startup_timeout_s=args.startup_timeout,
            health_interval_s=args.health_interval,
        )
    else:
        pool = RaySimulatorPool(
            args.cmd,
            num_servers=args.num_servers,
            cpus_per_server=args.cpus_per_server,
            gpus_per_server=args.gpus_per_server,
            resource_name=args.resource,
            resource_qty=args.resource_qty,
            ray_address=args.ray_address,
            cpu_cores=args.cpu_cores,
            cpu_render=args.cpu_render,
            threads_per_worker=args.threads_per_worker,
            cwd=args.cwd,
            urls_file=args.urls_file,
            log_dir=args.log_dir,
            startup_timeout_s=args.startup_timeout,
            health_interval_s=args.health_interval,
        )

    stop_event = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    urls = pool.start()
    print(json.dumps({"mode": args.mode, "urls_file": str(args.urls_file), "urls": urls}, indent=2), flush=True)
    try:
        while not stop_event.wait(0.5):
            pass
    finally:
        pool.stop()


if __name__ == "__main__":
    main()
