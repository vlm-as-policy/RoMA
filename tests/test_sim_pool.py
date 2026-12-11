import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from roma.sim.http_client import SimulatorClient
from roma.sim.pool import (
    LocalSimulatorPool,
    RaySimulatorPool,
    _RaySimServerActorImpl,
    build_cpu_sim_env,
    build_pinned_command,
    format_cpu_cores,
    load_simulator_urls,
    ordered_urls_for_affinity,
    parse_cpu_cores,
    render_sim_command,
    slice_cpu_cores,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLETOP_SIM = REPO_ROOT / "examples" / "simulators" / "tabletop_sim.py"


class _FakeObjectRef:
    def __init__(self, value=None, exc=None):
        self.value = value
        self.exc = exc


class _FakeRemoteMethod:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        try:
            return _FakeObjectRef(value=self._fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001
            return _FakeObjectRef(exc=exc)


class _FakeActorHandle:
    def __init__(self, instance):
        self._instance = instance
        self.killed = False

    def __getattr__(self, name):
        return _FakeRemoteMethod(getattr(self._instance, name))


class _FakeRayModule:
    """In-process stand-in for Ray to test RaySimulatorPool without installing Ray."""

    def __init__(self, cluster_resources):
        self._resources = dict(cluster_resources)
        self.initialized = False
        self.remote_calls = []
        self.handles = []

        class _Util:
            @staticmethod
            def get_node_ip_address():
                return "127.0.0.1"

        self.util = _Util()

    def is_initialized(self):
        return self.initialized

    def init(self, **kwargs):
        self.initialized = True
        self.init_kwargs = kwargs

    def cluster_resources(self):
        return dict(self._resources)

    def remote(self, **opts):
        self.remote_calls.append(opts)
        ray_mod = self

        def _decorate(cls):
            class _RemoteClass:
                @staticmethod
                def remote(*args, **kwargs):
                    kwargs = dict(kwargs)
                    kwargs.setdefault("advertise_host", "127.0.0.1")
                    handle = _FakeActorHandle(cls(*args, **kwargs))
                    ray_mod.handles.append(handle)
                    return handle

            return _RemoteClass

        return _decorate

    def get(self, obj, timeout=None):
        if isinstance(obj, list):
            return [self.get(item, timeout=timeout) for item in obj]
        if isinstance(obj, _FakeObjectRef):
            if obj.exc is not None:
                raise obj.exc
            return obj.value
        return obj

    def kill(self, handle, no_restart=True):
        handle.killed = True


class SimulatorPoolUnitTests(unittest.TestCase):
    def test_load_simulator_urls_formats_and_deduplication(self):
        urls = load_simulator_urls("http://a:8080/, http://b:8080\nhttp://a:8080")
        self.assertEqual(urls, ["http://a:8080", "http://b:8080"])

        with tempfile.TemporaryDirectory() as tmp:
            p_list = Path(tmp) / "list.json"
            p_list.write_text('["http://n1:8080/", "http://n2:8080"]', encoding="utf-8")
            self.assertEqual(load_simulator_urls(urls_file=p_list), ["http://n1:8080", "http://n2:8080"])

            p_dict = Path(tmp) / "dict.json"
            p_dict.write_text(
                json.dumps({"libero": ["http://l1:8080/"], "roma_sapien": ["http://e1:8080", "http://e2:8080"]}),
                encoding="utf-8",
            )
            self.assertEqual(
                load_simulator_urls(urls_file=p_dict, benchmark="roma_sapien"),
                ["http://e1:8080", "http://e2:8080"],
            )
            self.assertEqual(
                load_simulator_urls(urls_file=p_dict),
                ["http://l1:8080", "http://e1:8080", "http://e2:8080"],
            )

            p_txt = Path(tmp) / "urls.txt"
            p_txt.write_text("# comment\nhttp://t1:8080/\nhttp://t2:8080 # inline\n", encoding="utf-8")
            self.assertEqual(load_simulator_urls(urls_file=p_txt), ["http://t1:8080", "http://t2:8080"])

        with self.assertRaises(ValueError):
            load_simulator_urls("", env={})

    def test_consistent_hash_affinity_rotation(self):
        pool = ["http://n0:8080", "http://n1:8080", "http://n2:8080", "http://n3:8080"]
        o1 = ordered_urls_for_affinity(pool, "task_alpha")
        o2 = ordered_urls_for_affinity(pool, "task_alpha")
        self.assertEqual(o1, o2)
        self.assertEqual(sorted(o1), sorted(pool))
        # Rotation preserves ring order
        idx = pool.index(o1[0])
        self.assertEqual(o1, pool[idx:] + pool[:idx])

    def test_cpu_core_parsing_slicing_and_env(self):
        self.assertEqual(parse_cpu_cores("0-3,8-9,12"), [0, 1, 2, 3, 8, 9, 12])
        self.assertEqual(format_cpu_cores([0, 1, 2, 5, 6, 9]), "0-2,5-6,9")
        self.assertEqual(slice_cpu_cores("0-15", 4), ["0-3", "4-7", "8-11", "12-15"])
        self.assertEqual(slice_cpu_cores("0-2", 5), ["0-2"] * 5)

        env = build_cpu_sim_env({"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "0,1"}, cpu_render=True, threads_per_worker=2)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["NVIDIA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["OMP_NUM_THREADS"], "2")
        self.assertEqual(env["MKL_NUM_THREADS"], "2")
        self.assertEqual(env["MUJOCO_GL"], "osmesa")
        self.assertEqual(env["GALLIUM_DRIVER"], "llvmpipe")

        with patch("roma.sim.pool.shutil.which", return_value="/usr/bin/taskset"):
            self.assertEqual(build_pinned_command(["python3", "srv.py"], "0-7"), ["/usr/bin/taskset", "-c", "0-7", "python3", "srv.py"])
        with patch("roma.sim.pool.shutil.which", return_value=None):
            self.assertEqual(build_pinned_command(["python3", "srv.py"], "0-7"), ["python3", "srv.py"])

        with self.assertRaises(ValueError):
            render_sim_command(["python3", "srv.py"], host="127.0.0.1", port=8080)

    def test_local_simulator_pool_end_to_end_and_crash_recovery(self):
        cmd = [sys.executable, str(TABLETOP_SIM), "--host", "{host}", "--port", "{port}", "--max-episodes", "2"]
        with tempfile.TemporaryDirectory() as tmp:
            urls_file = Path(tmp) / "sim_urls.json"
            log_dir = Path(tmp) / "logs"
            pool = LocalSimulatorPool(
                cmd,
                num_servers=2,
                cpu_cores="0-3",
                extra_env={"PYTHONPATH": str(REPO_ROOT)},
                urls_file=urls_file,
                log_dir=log_dir,
                startup_timeout_s=15.0,
                health_interval_s=0.2,
                max_health_failures=1,
            )
            with pool:
                urls = pool.urls
                self.assertEqual(len(urls), 2)
                self.assertEqual(json.loads(urls_file.read_text(encoding="utf-8")), urls)
                for url in urls:
                    self.assertEqual(SimulatorClient(url).health()["status"], "ok")

                # Force-kill server 0 and verify the watchdog restarts it automatically.
                dead_pid = pool.servers[0]._proc.pid
                os.killpg(dead_pid, signal.SIGKILL)

                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if (
                        pool.servers[0].restarts >= 1
                        and pool.servers[0].check_health()
                        and len(json.loads(urls_file.read_text(encoding="utf-8"))) == 2
                    ):
                        break
                    time.sleep(0.15)
                self.assertGreaterEqual(pool.servers[0].restarts, 1)
                self.assertTrue(pool.servers[0].check_health())
                self.assertEqual(len(json.loads(urls_file.read_text(encoding="utf-8"))), 2)

            # After exit, urls_file is cleared and subprocesses are terminated.
            self.assertEqual(json.loads(urls_file.read_text(encoding="utf-8")), [])
            for srv in pool.servers:
                self.assertFalse(srv.check_health())

    def test_ray_simulator_pool_sizing_lifecycle_and_recovery(self):
        self.assertEqual(
            RaySimulatorPool.resolve_server_count(
                {"CPU": 64.0, "sim_cpu": 4.0},
                num_servers=0,
                cpus_per_server=16.0,
                resource_name="sim_cpu",
                resource_qty=1.0,
            ),
            4,
        )
        self.assertEqual(
            RaySimulatorPool.resolve_server_count(
                {"CPU": 32.0},
                num_servers=0,
                cpus_per_server=8.0,
                resource_name=None,
                resource_qty=1.0,
            ),
            4,
        )
        with self.assertRaises(RuntimeError):
            RaySimulatorPool.resolve_server_count(
                {"CPU": 32.0},
                num_servers=0,
                cpus_per_server=8.0,
                resource_name="sim_cpu",
                resource_qty=1.0,
            )

        fake_ray = _FakeRayModule({"CPU": 16.0, "sim_cpu": 2.0})
        cmd = [sys.executable, str(TABLETOP_SIM), "--host", "{host}", "--port", "{port}", "--max-episodes", "2"]
        with tempfile.TemporaryDirectory() as tmp:
            urls_file = Path(tmp) / "ray_urls.json"
            pool = RaySimulatorPool(
                cmd,
                num_servers=0,
                cpus_per_server=4.0,
                gpus_per_server=0.0,
                resource_name="sim_cpu",
                resource_qty=1.0,
                extra_env={"PYTHONPATH": str(REPO_ROOT)},
                urls_file=urls_file,
                log_dir=Path(tmp) / "logs",
                startup_timeout_s=15.0,
                health_interval_s=0.2,
                _ray_module=fake_ray,
            )
            with pool:
                self.assertTrue(fake_ray.initialized)
                self.assertEqual(
                    fake_ray.init_kwargs.get("runtime_env"),
                    {"env_vars": {"PYTHONPATH": str(REPO_ROOT)}},
                )
                self.assertEqual(
                    fake_ray.remote_calls[-1],
                    {
                        "num_cpus": 4.0,
                        "num_gpus": 0.0,
                        "max_restarts": -1,
                        "max_task_retries": 0,
                        "resources": {"sim_cpu": 1.0},
                    },
                )
                self.assertEqual(len(pool.urls), 2)
                self.assertEqual(json.loads(urls_file.read_text(encoding="utf-8")), pool.urls)
                for url in pool.urls:
                    self.assertEqual(SimulatorClient(url).health()["status"], "ok")

                # Kill one underlying simulator process inside actor 0 and verify actor self-heals.
                actor0: _RaySimServerActorImpl = fake_ray.handles[0]._instance
                os.killpg(actor0._server._proc.pid, signal.SIGKILL)
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if actor0._server.restarts >= 1 and actor0._server.check_health():
                        break
                    time.sleep(0.15)
                self.assertGreaterEqual(actor0._server.restarts, 1)
                self.assertTrue(actor0._server.check_health())

            self.assertTrue(all(h.killed for h in fake_ray.handles))
            self.assertEqual(json.loads(urls_file.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
