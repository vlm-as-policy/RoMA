"""CPU-only unit tests for roma.sim.sapien, server hardening, and protocol confinement."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from roma.protocol.actions import PrimitiveCommand as CorePrimitiveCommand
from roma.protocol.reply import ParsedReply as CoreParsedReply
from roma.rl.episode import EpisodeRunner
from roma.sim.libero_pro.protocol import resolve_bddl_path
from roma.sim.libero_pro.server import LiberoProServerPool
from roma.sim.sapien import AssetRepository, SapienServerPool
from roma.sim.sapien.assets import _get_private_temp_dir
from roma.sim.sapien.protocol import (
    CameraCalibration,
    ParsedReply,
    PrimitiveCommand,
    build_system_prompt,
    format_turn_prompt,
    parse_reply,
    validate_reply,
)

try:
    from roma.sim.sapien.task_dsl import CompiledTask, GoalRecorder, b2w, build_task_snapshot, w2b

    HAS_NUMPY_SCIPY = True
except ModuleNotFoundError:
    HAS_NUMPY_SCIPY = False


class SapienProtocolTests(unittest.TestCase):
    def _dummy_cam(self, name: str = "front") -> CameraCalibration:
        return CameraCalibration(
            name=name,
            width=384,
            height=384,
            fx=320.0,
            fy=320.0,
            cx=192.0,
            cy=192.0,
            position_cm=(100.0, 0.0, 60.0),
            right=(0.0, -1.0, 0.0),
            down=(0.0, 0.0, -1.0),
            viewing=(-1.0, 0.0, 0.0),
        )

    def test_protocol_types_match_core_roma_protocol(self):
        self.assertIs(PrimitiveCommand, CorePrimitiveCommand)
        self.assertIs(ParsedReply, CoreParsedReply)

    def test_system_prompt_includes_reach_and_tips_for_both_embodiments(self):
        for emb, open_cm in (("franka", 8.0), ("piper_pika", 9.0)):
            sys_prompt = build_system_prompt(
                embodiment=emb,
                open_cm=open_cm,
                table_z_cm=0.0,
                front_camera=self._dummy_cam("front"),
                allow_done=True,
            )
            self.assertIn("REACH", sys_prompt)
            self.assertIn("TIPS", sys_prompt)
            self.assertIn("FRONT CAMERA CALIBRATION", sys_prompt)
            self.assertIn("<think>", sys_prompt)
            self.assertIn("COMMANDS:", sys_prompt)

    def test_parse_and_validate_reply(self):
        reply = (
            "<think>\nLocate drawer handle and pull back.\n</think>\n"
            "NOTES:\nHandle at x=42, y=0, z=12.\n"
            "COMMANDS:\nmove 5.0 0.0 -3.0\ngripper close\nwait\n"
        )
        parsed = parse_reply(reply)
        self.assertIn("Locate drawer handle", parsed.thinking)
        self.assertIn("Handle at", parsed.notes)
        validated, err = validate_reply(reply, allow_done=True)
        self.assertIsNone(err)
        self.assertIsNotNone(validated)
        assert validated is not None
        self.assertEqual(len(validated.commands), 3)
        self.assertEqual(validated.commands[0].op, "move")
        self.assertEqual(validated.commands[1].op, "gripper")
        self.assertEqual(validated.commands[2].op, "wait")

    def test_format_turn_prompt(self):
        text = format_turn_prompt(
            task="Open the top drawer.",
            turn=1,
            max_turns=25,
            state={
                "pos": (35.0, 0.0, 28.0),
                "approach": (0.0, 0.0, -1.0),
                "finger_axis": (0.0, 1.0, 0.0),
                "opening_cm": 8.0,
            },
            steps_used=0,
            wrist_camera=self._dummy_cam("wrist"),
            last_feedback=[],
            history=[],
            notes="",
        )
        self.assertIn("TASK: Open the top drawer.", text)
        self.assertIn("TURN 1 of 25.", text)
        self.assertIn("WRIST CAMERA CALIBRATION", text)


@unittest.skipUnless(HAS_NUMPY_SCIPY, "numpy/scipy not installed in lightweight CPU environment")
class SapienTaskDSLTests(unittest.TestCase):
    def test_base_world_frame_roundtrip(self):
        p_w = [0.12, -0.05, 0.85]
        p_b = w2b(p_w)
        p_w2 = b2w(p_b)
        for a, b in zip(p_w, p_w2):
            self.assertAlmostEqual(a, float(b), places=5)

    def test_compiled_task_and_goal_recorder(self):
        src = (
            "INSTRUCTIONS = ['Put the cup on the mat.']\n"
            "def build(B):\n"
            "    pass\n"
            "def goal(B, S):\n"
            "    B.place('cup_1', 42.0, 5.0, 4.0)\n"
            "def check(S):\n"
            "    return S.pos('cup_1')[0] > 40.0\n"
        )
        compiled = CompiledTask(src)
        snap = build_task_snapshot(
            {
                "cup_1": {
                    "category": "cup",
                    "color": "red",
                    "pos": [0.42, 0.05, 0.04],
                    "aabb": [[0.40, 0.03, 0.0], [0.44, 0.07, 0.08]],
                    "up": [0.0, 0.0, 1.0],
                    "yaw": 0.0,
                    "lin_speed": 0.0,
                    "rest_s": 0.6,
                    "hold_s": 0.0,
                    "touch": {"table"},
                }
            },
            gripper={"pos": [35.0, 0.0, 25.0], "opening_cm": 8.0},
            table_top_b_m=0.0,
        )
        ops = compiled.goal_ops(snap)
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0]["op"], "place")
        self.assertEqual(ops[0]["name"], "cup_1")
        self.assertTrue(compiled.check(snap))

        rec = GoalRecorder({"cup_1"})
        rec.place("cup_1", 42.0, 5.0, 4.0)
        self.assertEqual(len(rec.ops), 1)
        with self.assertRaises(KeyError):
            rec.place("unknown_obj", 0.0, 0.0)


class ServerAndSecurityHardeningTests(unittest.TestCase):
    @staticmethod
    def _make_stub_slot() -> dict[str, Any]:
        class _AliveProc:
            def is_alive(self) -> bool:
                return True

        return {
            "proc": _AliveProc(),
            "lock": threading.Lock(),
            "eps": set(),
            "busy_since": None,
            "dead": False,
        }

    def test_private_temp_dir_has_0700_permissions(self):
        d = _get_private_temp_dir("unit_test")
        self.assertTrue(d.is_dir())
        mode = stat.S_IMODE(os.stat(d).st_mode)
        self.assertEqual(mode, 0o700)

    def test_sapien_pool_close_and_validation(self):
        pool = object.__new__(SapienServerPool)
        pool._lock = threading.Lock()
        pool._owner = {}
        pool._seen = {}
        pool._workers = []
        pool.log_dir = None
        pool._log_lock = threading.Lock()
        pool.rpc_timeout_s = 60.0

        code, body = pool.step_or_close("close", {"episode_id": "already_closed"})
        self.assertEqual(code, 200)
        self.assertEqual(body, {})
        code_step, _ = pool.step_or_close("step", {"episode_id": "already_closed", "reply": ""})
        self.assertEqual(code_step, 404)

        # Strict HTTP 400 validation before touching workers
        code_no_spec, _ = pool.reset({})
        self.assertEqual(code_no_spec, 400)
        code_zero_turns, _ = pool.reset({"spec": "franka_001", "max_turns": 0})
        self.assertEqual(code_zero_turns, 400)
        code_bool_seed, _ = pool.reset({"spec": "franka_001", "seed": True})
        self.assertEqual(code_bool_seed, 400)

        # Bad reply type on active episode returns 400 and does NOT drop the episode
        slot = self._make_stub_slot()
        slot["eps"].add("ep_live")
        pool._owner["ep_live"] = slot
        pool._seen["ep_live"] = 0.0
        code_bad_reply, _ = pool.step_or_close("step", {"episode_id": "ep_live", "reply": 123})
        self.assertEqual(code_bad_reply, 400)
        self.assertIn("ep_live", pool._owner)

    def test_sapien_pool_drops_slot_on_worker_step_error(self):
        slot = self._make_stub_slot()
        slot["eps"].add("ep1")
        pool = object.__new__(SapienServerPool)
        pool._lock = threading.Lock()
        pool._owner = {"ep1": slot}
        pool._seen = {"ep1": 0.0}
        pool._workers = [slot]
        pool.log_dir = None
        pool._log_lock = threading.Lock()
        pool.rpc_timeout_s = 60.0
        pool._call_worker = lambda s, req: {"ok": False, "error": "RuntimeError: sim failed", "retryable": False}  # type: ignore[method-assign]
        code, body = pool.step_or_close("step", {"episode_id": "ep1", "reply": "NOTES:\na\nCOMMANDS:\nwait\n"})
        self.assertEqual(code, 500)
        self.assertFalse(body["retryable"])
        self.assertNotIn("trace", body)
        self.assertNotIn("ep1", pool._owner)
        self.assertNotIn("ep1", slot["eps"])

    def test_sapien_pool_reset_ignores_client_episode_id(self):
        slot = self._make_stub_slot()
        pool = object.__new__(SapienServerPool)
        pool._lock = threading.Lock()
        pool._owner = {}
        pool._seen = {}
        pool._workers = [slot]
        pool.episodes_per_worker = 2
        pool.log_dir = None
        pool._log_lock = threading.Lock()
        pool.rpc_timeout_s = 60.0
        pool._respawn_dead_workers = lambda: None  # type: ignore[method-assign]
        pool._call_worker = lambda s, req: {"ok": True, "out": {"episode_id": req["episode_id"], "turn": 1}}  # type: ignore[method-assign]
        code, out = pool.reset({"spec": "franka_001", "episode_id": "attacker_chosen"})
        self.assertEqual(code, 200)
        self.assertNotEqual(out["episode_id"], "attacker_chosen")
        self.assertIn(out["episode_id"], pool._owner)
        self.assertIs(pool._owner[out["episode_id"]], slot)

    def test_sapien_pool_episode_log_writer(self):
        with tempfile.TemporaryDirectory() as td:
            pool = object.__new__(SapienServerPool)
            pool._lock = threading.Lock()
            pool._log_lock = threading.Lock()
            pool.log_dir = Path(td)
            pool._write_log("ep_test_01", {"event": "reset", "spec": "franka_001"})
            pool._write_log("ep_test_01", {"event": "close"})
            log_path = Path(td) / "ep_test_01.jsonl"
            self.assertTrue(log_path.is_file())
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["event"] for r in rows], ["reset", "close"])

    def test_asset_repository_confinement_and_two_level_embodiment_inference(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            outside = parent / "outside_env"
            outside.mkdir(parents=True)
            (outside / "episode_meta.json").write_text("{}", encoding="utf-8")
            (outside / "task.py").write_text("raise RuntimeError('should never load')\n", encoding="utf-8")

            root = parent / "repo"
            (root / "assets").mkdir(parents=True)
            (root / "envs" / "piper_pika" / "piper_pika_001").mkdir(parents=True)
            # Omit "emb" to verify 2-level directory inference resolves "piper_pika" (not "envs").
            (root / "envs" / "piper_pika" / "piper_pika_001" / "episode_meta.json").write_text("{}", encoding="utf-8")
            (root / "envs" / "piper_pika" / "piper_pika_001" / "task.py").write_text("INSTRUCTIONS = ['hi']\n", encoding="utf-8")
            (root / "environments.jsonl").write_text("", encoding="utf-8")
            (root / "scene_conventions.json").write_text(
                json.dumps({"embodiments": {"franka": {}, "piper_pika": {}}}),
                encoding="utf-8",
            )
            repo = AssetRepository(root, root / "assets")
            try:
                eid, _, _, env_row = repo.load_episode_files("piper_pika/piper_pika_001")
                self.assertEqual(eid, "piper_pika_001")
                self.assertEqual(env_row["embodiment"], "piper_pika")

                # Path traversal (relative or absolute) outside repo_dir MUST be rejected.
                with self.assertRaises(KeyError):
                    repo.resolve_env("../outside_env")
                with self.assertRaises(KeyError):
                    repo.resolve_env(str(outside))

                # Asset path traversal outside assets_dir MUST be rejected.
                with self.assertRaises(ValueError):
                    repo._confine_asset_path("../../outside_env/episode_meta.json")
            finally:
                repo.close()

    def test_libero_pro_resolve_bddl_confines_absolute_paths(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            bddl_root = parent / "bddl_files"
            (bddl_root / "libero_spatial_swap").mkdir(parents=True)
            inside = bddl_root / "libero_spatial_swap" / "task_0.bddl"
            inside.write_text("(define (problem p))", encoding="utf-8")
            outside = parent / "evil.bddl"
            outside.write_text("(define (problem evil))", encoding="utf-8")

            self.assertEqual(resolve_bddl_path(str(inside), bddl_root=bddl_root), inside.resolve())
            self.assertEqual(resolve_bddl_path("libero_spatial_swap/task_0.bddl", bddl_root=bddl_root), inside.resolve())
            with self.assertRaises(ValueError):
                resolve_bddl_path(str(outside), bddl_root=bddl_root)
            with self.assertRaises(ValueError):
                resolve_bddl_path("../evil.bddl", bddl_root=bddl_root)

    def test_rl_episode_runner_does_not_burn_valid_turns_on_rejected_reply(self):
        class _FakeTokenizer:
            eos_token = "<|im_end|>"

            def decode(self, token_ids, skip_special_tokens=False):
                return "bad" if token_ids == [1] else "NOTES:\nok\nCOMMANDS:\nwait\n"

        class _FakeServerManager:
            def __init__(self):
                self.calls = 0

            async def generate(self, **kwargs):
                self.calls += 1
                toks = [1] if self.calls == 1 else [2]
                return SimpleNamespace(token_ids=toks, log_probs=[-0.1])

        class _FakeRunner(EpisodeRunner):
            def __init__(self):
                self.rollout_config = SimpleNamespace(response_length=16)
                self.tokenizer = _FakeTokenizer()
                self.server_manager = _FakeServerManager()

            async def process_multi_modal_info(self, messages):
                return {"images": []}

            async def apply_chat_template(self, messages, images=None):
                return [10, 11]

        class _FakeClient:
            def __init__(self):
                self.steps = 0

            def step(self, *, episode_id: str, reply: str):
                self.steps += 1
                if self.steps == 1:
                    return {
                        "done": False,
                        "user_text": "Retry",
                        "images": [],
                        "info": {"valid": False, "error": "Missing COMMANDS"},
                    }
                return {
                    "done": True,
                    "outcome": "success",
                    "info": {"valid": True},
                }

        runner = _FakeRunner()
        client = _FakeClient()
        obs0 = {"system": "sys", "user_text": "u0", "images": []}
        rows = asyncio.run(runner.play(client, "ep1", obs0, limit=1, sampling_params={"logprobs": True}))
        # limit=1 valid turn: turn 1 rejected (valid=False), turn 2 succeeds -> must reach success!
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["reward_score"] for r in rows], [1.0, 1.0])

    def test_multinode_grpo_env_config_loads_and_validates_preflight(self):
        repo_root = Path(__file__).resolve().parent.parent
        env_file = repo_root / "examples" / "models" / "qwen3_8_27b_roma" / "train" / "grpo_multinode_27b.env"
        rl_script = repo_root / "examples" / "models" / "qwen3_8_27b_roma" / "train" / "run_rl.sh"
        self.assertTrue(env_file.is_file())
        proc = subprocess.run(["bash", "-n", str(env_file)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f"set -euo pipefail; OUTPUT=/tmp/demo_out; source '{env_file}'; "
                'printf "%s|%s|%s|%s|%s|%s|%s|%s|%s|%s" '
                '"$FSDP_SIZE" "$PARAM_OFFLOAD" "$REF_PARAM_OFFLOAD" "$ENFORCE_EAGER" '
                '"$KL_COEF" "$CLIP_RATIO_LOW" "$CLIP_RATIO_HIGH" "$MM_ENCODER_ATTN_BACKEND" "$HEAD_DTYPE" "$MAX_MODEL_LEN"',
            ],
            text=True,
        )
        self.assertEqual(out, "16|False|False|False|0.004|0.20|0.28|TORCH_SDPA|float32|13312")

        out_empty = subprocess.check_output(
            [
                "bash",
                "-c",
                f"set -euo pipefail; OUTPUT=/tmp/demo_out; HEAD_DTYPE='' ROLLOUT_LOG_DIR='' MAX_RESPONSE=4096; source '{env_file}'; "
                'printf "%s|%s|%s" "$HEAD_DTYPE" "$ROLLOUT_LOG_DIR" "$MAX_MODEL_LEN"',
            ],
            text=True,
        )
        self.assertEqual(out_empty, "||14336")

        fail_proc = subprocess.run(
            ["bash", str(rl_script)],
            env={
                "PATH": "/usr/bin:/bin",
                "CONFIG_FILE": str(env_file),
                "MODEL": "/tmp/m",
                "TRAIN_DATA": "/tmp/t.parquet",
                "VAL_DATA": "/tmp/v.parquet",
                "ROMA_SIM_URL": "http://127.0.0.1:18962",
                "OUTPUT": "/tmp/o",
                "NNODES": "1",
                "NPROC_PER_NODE": "8",
                "SKIP_VERL_CHECK": "1",
            },
            capture_output=True,
            text=True,
        )
        self.assertEqual(fail_proc.returncode, 2)
        self.assertIn("FSDP_SIZE", fail_proc.stderr)

    def test_libero_pro_pool_close_and_step_error_cleanup(self):
        slot = self._make_stub_slot()
        slot["eps"].add("ep_err")
        pool = object.__new__(LiberoProServerPool)
        pool._lock = threading.Lock()
        pool._owner = {"ep_err": slot}
        pool._seen = {"ep_err": 0.0}
        pool._workers = [slot]
        pool.rpc_timeout_s = 60.0
        pool._call_worker = lambda s, req: {"ok": False, "error": "RuntimeError: boom", "retryable": False}  # type: ignore[method-assign]
        code, body = pool.step_or_close("close", {"episode_id": "already_closed"})
        self.assertEqual(code, 200)
        self.assertEqual(body, {})
        code_step, _ = pool.step_or_close("step", {"episode_id": "already_closed", "reply": ""})
        self.assertEqual(code_step, 404)
        code_err, err_body = pool.step_or_close("step", {"episode_id": "ep_err", "reply": ""})
        self.assertEqual(code_err, 500)
        self.assertNotIn("trace", err_body)
        self.assertNotIn("ep_err", pool._owner)
        self.assertNotIn("ep_err", slot["eps"])

    def test_configure_headless_lavapipe_reads_vulkan_icd_and_sys_prefix(self):
        from unittest import mock

        from roma.sim.sapien.assets import configure_headless_lavapipe

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_sys = root / "sapien_env"
            fake_conda = root / "rl_env"
            sys_icd = fake_sys / "share/vulkan/icd.d/lvp_icd.x86_64.json"
            conda_icd = fake_conda / "share/vulkan/icd.d/lvp_icd.x86_64.json"
            custom_icd = root / "custom_lvp.json"
            for p in (sys_icd, conda_icd, custom_icd):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}", encoding="utf-8")

            with mock.patch.dict(os.environ, {"VULKAN_ICD": str(custom_icd)}, clear=False):
                os.environ.pop("VK_ICD_FILENAMES", None)
                applied = configure_headless_lavapipe()
                self.assertEqual(applied.get("VK_ICD_FILENAMES"), str(custom_icd))

            with (
                mock.patch.dict(os.environ, {"CONDA_PREFIX": str(fake_conda)}, clear=False),
                mock.patch("roma.sim.sapien.assets.sys.prefix", str(fake_sys)),
            ):
                os.environ.pop("VK_ICD_FILENAMES", None)
                os.environ.pop("VULKAN_ICD", None)
                applied = configure_headless_lavapipe()
                self.assertEqual(applied.get("VK_ICD_FILENAMES"), str(sys_icd))

    def test_sapien_pool_rss_recycle_close_idempotency_and_shutdown_guard(self):
        class _FakeConn:
            def send(self, req):
                self.last_req = req

            def poll(self, timeout):
                return True

            def recv(self):
                return {"ok": True, "out": {}, "recycle": True}

            def close(self):
                pass

        slot = self._make_stub_slot()
        slot["conn"] = _FakeConn()
        pool = object.__new__(SapienServerPool)
        pool._lock = threading.Lock()
        pool._respawn_lock = threading.Lock()
        pool._closed = threading.Event()
        pool._owner = {}
        pool._seen = {}
        pool._workers = [slot]
        pool._respawns = 0
        pool.rpc_timeout_s = 60.0
        pool.log_dir = None

        resp = pool._call_worker(slot, {"op": "close", "episode_id": "e1"})
        self.assertTrue(resp["ok"])
        self.assertTrue(slot["dead"])

        # Once closed, _respawn_dead_workers must never spawn new workers.
        spawned = []
        pool._make_slot = lambda: spawned.append(1) or self._make_stub_slot()  # type: ignore[method-assign]
        pool._closed.set()
        pool._respawn_dead_workers()
        self.assertEqual(spawned, [])

        # Closing an episode whose worker died returns idempotent 200 {} instead of 500.
        dead_slot = self._make_stub_slot()
        dead_slot["dead"] = True
        dead_slot["eps"].add("ep_dead")
        pool._owner = {"ep_dead": dead_slot}
        pool._seen = {"ep_dead": 0.0}
        code, body = pool.step_or_close("close", {"episode_id": "ep_dead"})
        self.assertEqual(code, 200)
        self.assertEqual(body, {})
        self.assertNotIn("ep_dead", pool._owner)

    def test_verify_cli_exits_nonzero_on_failed_audit_and_escaping_paths(self):
        from roma.sim.sapien.assets import AssetRepository
        from roma.sim.sapien.verify import audit_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets_unpacked"
            (assets / "robots/franka").mkdir(parents=True)
            (assets / "robots/franka/panda.urdf").write_text("<robot/>", encoding="utf-8")
            (assets / "robots/franka/panda.srdf").write_text("<robot/>", encoding="utf-8")
            (root / "assets").mkdir()
            (root / "assets/catalog_objects.jsonl").write_text(
                json.dumps({"asset_id": "bad.obj", "visual": "../../etc/passwd", "collision": ["../../etc/passwd"]}) + "\n",
                encoding="utf-8",
            )
            (root / "scene_conventions.json").write_text(
                json.dumps(
                    {
                        "embodiments": {
                            "franka": {
                                "urdf": "robots/franka/panda.urdf",
                                "srdf": "robots/franka/panda.srdf",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            env_dir = root / "envs/franka/franka_001"
            env_dir.mkdir(parents=True)
            (env_dir / "task.py").write_text("INSTRUCTIONS = ['x']\ndef build(w): pass\ndef check(w): return False\n", encoding="utf-8")
            (env_dir / "episode_meta.json").write_text(
                json.dumps({"spec": {"objects": {"box": {"asset": "bad.obj"}}}}),
                encoding="utf-8",
            )
            (root / "environments.jsonl").write_text(
                json.dumps(
                    {
                        "env_id": "franka_001",
                        "embodiment": "franka",
                        "rel_dir": "envs/franka/franka_001",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            repo = AssetRepository(root, assets)
            try:
                res = audit_dataset(repo)
                self.assertEqual(res["failed"], 1)
                errs = res["sample_failures"][0]["errors"]
                self.assertTrue(any("invalid_visual_path" in e for e in errs), errs)
            finally:
                repo.close()

            repo_root = Path(__file__).resolve().parent.parent
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "roma.sim.sapien.verify",
                    "--repo-dir",
                    str(root),
                    "--assets-dir",
                    str(assets),
                    "--out-dir",
                    str(root / "verify_out"),
                    "--skip-acceptance",
                ],
                env={**os.environ, "PYTHONPATH": str(repo_root)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1, msg=proc.stderr)

    def test_runner_retries_retryable_reset_failure_under_env_attempts(self):
        from unittest import mock

        from roma.deploy.runner import run_episode
        from roma.sim.http_client import SimulatorHTTPError

        class _FakeSim:
            def __init__(self):
                self.closed = []

            def keepalive(self, *, episode_id: str):
                return {}

            def step(self, *, episode_id: str, reply: str):
                return {"done": True, "outcome": "success", "info": {"valid": True, "turn": 1}}

            def close(self, *, episode_id: str):
                self.closed.append(episode_id)
                return {}

        sim = _FakeSim()
        calls = {"n": 0}

        def _flaky_reset(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise SimulatorHTTPError("http://127.0.0.1:18962/reset", 500, '{"error": "worker died", "retryable": true}')
            return sim, {"episode_id": "ep_retry_ok", "system": "sys", "user_text": "u0", "images": []}

        with (
            mock.patch("roma.deploy.runner._reset_with_capacity_wait", side_effect=_flaky_reset),
            mock.patch("roma.deploy.runner.predict", return_value="COMMANDS:\ndone"),
            mock.patch("roma.deploy.runner.time.sleep", return_value=None),
        ):
            res = run_episode(
                "http://127.0.0.1:18962",
                "http://127.0.0.1:8000/v1",
                "test-model",
                "franka_001",
                1,
                5,
                env_attempts=2,
            )
        self.assertTrue(res["success"])
        self.assertEqual(calls["n"], 2)
        self.assertEqual(sim.closed, ["ep_retry_ok"])


if __name__ == "__main__":
    unittest.main()
