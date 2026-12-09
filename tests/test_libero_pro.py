import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from roma.deploy.runner import evaluate_tasks, load_task_manifest
from roma.protocol.prompt import build_system_prompt
from roma.sim.http_client import SimulatorClient, SimulatorHTTPError
from roma.sim.libero_pro.protocol import (
    DEFAULT_PROMPT_VARIANT,
    LIBERO_PRO_CELLS,
    build_libero_system_prompt,
    build_libero_turn_prompt,
    canonical_libero_command,
    collect_libero_pro_tasks,
    format_camera_calibration,
    parse_libero_command,
    resolve_bddl_path,
    resolve_bddl_root,
    resolve_init_file,
    summarize_libero_pro_episodes,
    validate_libero_reply,
)
from roma.sim.libero_pro.server import LiberoProServerPool, make_handler, parse_variant

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_repo_script(module_name: str):
    path = REPO_ROOT / "scripts" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"roma_scripts_{module_name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prepare_libero_pro_tasks = _load_repo_script("prepare_libero_pro_tasks")
summarize_libero_pro = _load_repo_script("summarize_libero_pro")


class FakeLiberoWorld:
    def __init__(self, spec: str, seed: int) -> None:
        self.spec = spec
        self.seed = seed
        self.closed = False
        self.reseed_calls = 0

    def reseed(self, seed: int) -> None:
        self.seed = seed
        self.reseed_calls += 1

    def close(self) -> None:
        self.closed = True


class FakeLiberoEpisode:
    """In-memory stand-in for LiberoProEpisode to test server pooling and concurrent eval on CPU."""

    def __init__(
        self,
        *,
        spec: str,
        seed: int,
        max_turns: int,
        prompt_variant: str,
        bddl_root=None,
        world=None,
    ) -> None:
        self.spec = spec
        self.seed = seed
        self.max_turns = max_turns
        self.prompt_variant = prompt_variant
        if world is None:
            self.world = FakeLiberoWorld(spec, seed)
        else:
            world.reseed(seed)
            self.world = world
        self.task = f"solve {Path(spec).stem}"
        self.turn = 1
        self.allow_done = prompt_variant not in ("c1_nodone", "c1_nodone_think")
        self.system = build_libero_system_prompt(
            table_z_cm=-1.2,
            home_note="fingers pointing down, about 31 cm in front of the base, 49 cm above the table top",
            front_cal="FRONT CAMERA CALIBRATION: fake",
            support="floor" if "libero_object" in spec else "table",
            prompt_variant=prompt_variant,
        )

    def obs(self) -> dict:
        return {
            "turn": self.turn,
            "system": self.system,
            "user_text": f"TASK: {self.task}\n\nTURN {self.turn} of {self.max_turns}.",
            "image_names": [f"frames/turn{self.turn:03d}_front.jpg", f"frames/turn{self.turn:03d}_wrist.jpg"],
            "images": ["YQ==", "Yg=="],
        }

    def step(self, reply: str) -> dict:
        parsed, err = validate_libero_reply(reply, allow_done=self.allow_done)
        if err is not None or parsed is None:
            return {
                "reward": -1.0,
                "done": False,
                "outcome": None,
                "info": {"valid": False, "error": err, "success": False, "turn": self.turn},
                **self.obs(),
            }
        # Succeed when the model issues gripper close, else continue up to max_turns.
        cmds = parsed["commands"]
        if "gripper close" in cmds:
            return {
                "reward": 1.0,
                "done": True,
                "outcome": "success",
                "info": {"valid": True, "error": None, "success": True, "turn": self.turn},
            }
        if self.turn >= self.max_turns:
            return {
                "reward": 0.0,
                "done": True,
                "outcome": "turn_budget",
                "info": {"valid": True, "error": None, "success": False, "turn": self.turn},
            }
        self.turn += 1
        return {
            "reward": 0.0,
            "done": False,
            "outcome": None,
            "info": {"valid": True, "error": None, "success": False, "turn": self.turn - 1},
            **self.obs(),
        }


class LiberoProProtocolTests(unittest.TestCase):
    def test_command_grammar_and_canonical_formatting(self):
        self.assertEqual(canonical_libero_command("move 3 -1.5 0"), "move +3 -1.5 +0")
        self.assertEqual(canonical_libero_command("move z -4.0"), "move z -4")
        self.assertEqual(canonical_libero_command("rotate yaw 90"), "rotate yaw +90")
        self.assertEqual(canonical_libero_command("point down45"), "point down45")
        self.assertEqual(canonical_libero_command("gripper open"), "gripper open")
        self.assertEqual(canonical_libero_command("gripper close"), "gripper close")
        self.assertEqual(canonical_libero_command("gripper 0.5"), "gripper 0.50")
        self.assertEqual(canonical_libero_command("home"), "home")
        self.assertEqual(canonical_libero_command("wait"), "wait")
        self.assertEqual(canonical_libero_command("done"), "done")
        self.assertIsNone(canonical_libero_command("goto 10 20 30"))
        self.assertIsNone(canonical_libero_command("gripper 1.5"))
        self.assertEqual(parse_libero_command("move +2 -3.5 0")["op"], "rel")

    def test_reply_validation_nodone_and_think_extraction(self):
        reply_ok = "<think>\nray math\n</think>\n\nNOTES:\naligned\nCOMMANDS:\nmove +2 -1 +0\ngripper close"
        parsed, err = validate_libero_reply(reply_ok, allow_done=False)
        self.assertIsNone(err)
        assert parsed is not None
        self.assertEqual(parsed["commands"], ["move +2 -1 +0", "gripper close"])
        self.assertEqual(parsed["memory"], "aligned")

        reply_done = "<think>finished</think>\nNOTES:\ndone\nCOMMANDS:\ndone"
        parsed_done, err_done = validate_libero_reply(reply_done, allow_done=False)
        self.assertIsNone(parsed_done)
        self.assertEqual(err_done, "'done' is not a valid command in this protocol")

        parsed_done_ok, err_done_ok = validate_libero_reply(reply_done, allow_done=True)
        self.assertIsNone(err_done_ok)
        assert parsed_done_ok is not None
        self.assertEqual(parsed_done_ok["commands"], ["done"])

        trapped = "<think>COMMANDS:\nwait</think>\nNOTES:\nforgot commands"
        self.assertIsNotNone(validate_libero_reply(trapped, allow_done=False)[1])

        _, empty_err = validate_libero_reply("   ", allow_done=False)
        self.assertIsNotNone(empty_err)
        self.assertNotIn("reply file", empty_err or "")

    def test_system_prompt_variants_and_floor_substitution(self):
        cal = format_camera_calibration(
            "FRONT CAMERA CALIBRATION",
            ([85.0, 0.0, 65.0], [0.0, 1.0, 0.0], [0.6, 0.0, -0.8], [-0.8, 0.0, -0.6], 350.0, (192.0, 192.0), (384, 384)),
        )
        table_sys = build_libero_system_prompt(
            table_z_cm=-1.2,
            home_note="fingers pointing down, about 31 cm in front of the base, 49 cm above the table top",
            front_cal=cal,
            support="table",
            prompt_variant=DEFAULT_PROMPT_VARIANT,
        )
        self.assertIn("The table top is at z = -1.2.", table_sys)
        self.assertIn("<think>", table_sys)
        self.assertNotIn("declare the task complete (or impossible) and stop.", table_sys)
        self.assertNotIn("Only send 'done'", table_sys)
        self.assertNotIn("set it moving fast", table_sys)

        # Verify no privileged/oracle or scene-object contact leaks remain in LIBERO-Pro server or world
        with self.assertRaises(ValueError):
            parse_variant({"oracle": True})
        world_src = (Path(__file__).resolve().parent.parent / "roma" / "sim" / "libero_pro" / "world.py").read_text(encoding="utf-8")
        for forbidden in (
            "def privileged(",
            "privileged_contact",
            "objects_dict",
            "obj_body_id",
            "d.contact",
            "_ContactHit",
        ):
            self.assertNotIn(forbidden, world_src)

        floor_sys = build_libero_system_prompt(
            table_z_cm=-0.5,
            home_note="fingers pointing down, about 31 cm in front of the base, 49 cm above the floor",
            front_cal=cal,
            support="floor",
            prompt_variant="c1_think",
        )
        self.assertIn("The floor is at z = -0.5.", floor_sys)
        self.assertIn("Objects on the floor", floor_sys)
        self.assertIn("declare the task complete (or impossible) and stop.", floor_sys)

        # Also check core roma.protocol.prompt allow_done toggle.
        core_with_done = build_system_prompt(allow_done=True)
        core_no_done = build_system_prompt(allow_done=False)
        self.assertIn("  done ", core_with_done)
        self.assertNotIn("  done ", core_no_done)

    def test_turn_prompt_c1_omits_empty_blocks(self):
        t1 = build_libero_turn_prompt(
            task="pick up the bowl",
            turn=1,
            max_turns=40,
            state_text="gripper position (fingertip centre) = (31.0, 0.0, 48.0) cm\nsteps used: 0",
            wrist_cal="WRIST CAMERA CALIBRATION (current pose): ...",
            last_feedback=[],
            memory="",
            history=[],
            image_names=["frames/turn001_front.jpg", "frames/turn001_wrist.jpg"],
            omit_empty_blocks=True,
        )
        self.assertNotIn("YOUR NOTES FROM PREVIOUS TURNS", t1)
        self.assertNotIn("HISTORY OF YOUR COMMANDS", t1)
        self.assertIn("IMAGES (view every one of them before replying): frames/turn001_front.jpg; frames/turn001_wrist.jpg", t1)

        t2 = build_libero_turn_prompt(
            task="pick up the bowl",
            turn=2,
            max_turns=40,
            state_text="gripper position (fingertip centre) = (35.0, 0.0, 30.0) cm\nsteps used: 40",
            wrist_cal="WRIST CAMERA CALIBRATION (current pose): ...",
            last_feedback=[
                {"command": "move +4 +0 -18", "ok": False, "note": "stopped 2.0 cm short (contact)"},
                {"command": "gripper close", "ok": False, "skipped": True, "note": "an earlier command failed"},
            ],
            memory="bowl at (40, 2, 3)",
            history=["turn 1: move +4 +0 -18 -> FAILED; gripper close -> SKIPPED | after: tip@(35, 0, 30) opening 8.0 cm"],
            image_names=["frames/turn002_front.jpg", "frames/turn002_wrist.jpg"],
            omit_empty_blocks=True,
        )
        self.assertIn("RESULT OF YOUR LAST COMMANDS:", t2)
        self.assertIn("SKIPPED (gripper close; an earlier command failed)", t2)
        self.assertIn("YOUR NOTES FROM PREVIOUS TURNS (you wrote these; rewrite them under NOTES):", t2)
        self.assertIn("HISTORY OF YOUR COMMANDS AND THEIR OUTCOMES:", t2)

    def test_manifest_generation_and_summary_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "libero_pkg"
            bddl_root = root / "bddl_files"
            init_root = root / "init_files"
            for cell in LIBERO_PRO_CELLS:
                (bddl_root / cell).mkdir(parents=True)
                (init_root / cell).mkdir(parents=True)
                for idx in range(2):
                    (bddl_root / cell / f"task_{idx}.bddl").write_text("(define (problem test))\n", encoding="utf-8")
                    (init_root / cell / f"task_{idx}.pruned_init").write_bytes(b"stub")

            self.assertEqual(resolve_bddl_root(root), bddl_root.resolve())
            resolved = resolve_bddl_path("libero_spatial_swap/task_0.bddl", bddl_root=bddl_root)
            self.assertEqual(resolved, (bddl_root / "libero_spatial_swap" / "task_0.bddl").resolve())
            self.assertEqual(resolve_init_file(resolved), (init_root / "libero_spatial_swap" / "task_0.pruned_init").resolve())
            with self.assertRaises(ValueError):
                resolve_bddl_path("../escape.bddl", bddl_root=bddl_root)

            tasks = collect_libero_pro_tasks(bddl_root, seeds=range(1, 6), max_turns=40)
            self.assertEqual(len(tasks), 6 * 2 * 5)
            self.assertEqual(prepare_libero_pro_tasks.parse_seeds("1..3,5-6"), [1, 2, 3, 5, 6])

            # Test CLI manifest writer + summarizer end-to-end
            manifest_path = Path(tmp) / "tasks.jsonl"
            with patch.object(
                sys,
                "argv",
                ["prepare_libero_pro_tasks.py", "--bddl-root", str(bddl_root), "--seeds", "1..2", "--output", str(manifest_path)],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    prepare_libero_pro_tasks.main()
            loaded = load_task_manifest(manifest_path)
            self.assertEqual(len(loaded), 6 * 2 * 2)

            episodes_path = Path(tmp) / "episodes.jsonl"
            ep_rows = []
            for i, task in enumerate(loaded):
                ep_rows.append(
                    {
                        "spec": task["spec"],
                        "seed": task["seed"],
                        "success": (i % 2 == 0),
                        "turns": 10 if (i % 2 == 0) else 40,
                    }
                )
            episodes_path.write_text("\n".join(json.dumps(r) for r in ep_rows) + "\n", encoding="utf-8")
            summary = summarize_libero_pro_episodes(ep_rows)
            self.assertEqual(summary["overall"]["episodes"], 24)
            self.assertEqual(summary["overall"]["successes"], 12)
            self.assertAlmostEqual(summary["overall"]["success_rate"], 0.5)
            self.assertEqual(set(summary["by_suite"]), {"libero_spatial", "libero_object", "libero_goal"})
            self.assertEqual(set(summary["by_perturbation"]), {"swap", "task"})

            json_out = Path(tmp) / "summary.json"
            with patch.object(
                sys,
                "argv",
                ["summarize_libero_pro.py", str(episodes_path), "--tasks-file", str(manifest_path), "--json-out", str(json_out)],
            ):
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    summarize_libero_pro.main()
            self.assertIn("LIBERO-Pro Summary", buf2.getvalue())
            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(report["complete"])
            self.assertEqual(report["missing"], 0)


class LiberoProServerAndConcurrentEvalTests(unittest.TestCase):
    def setUp(self):
        self.pool = LiberoProServerPool(
            workers=2,
            episodes_per_worker=1,
            cache_size=2,
            default_prompt=DEFAULT_PROMPT_VARIANT,
            in_process_factory=FakeLiberoEpisode,
        )
        self.addCleanup(self.pool.shutdown)

        sim_handler = make_handler(self.pool)
        test_case = self
        self.llm_lock = threading.Lock()
        self.llm_calls = []

        class CombinedHandler(sim_handler):
            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    return super().do_POST()
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with test_case.llm_lock:
                    test_case.llm_calls.append(payload)
                time.sleep(0.02)
                user_text = payload["messages"][1]["content"][0]["text"]
                if "task_0" in user_text:
                    reply = "NOTES:\nclosing\nCOMMANDS:\ngripper close"
                else:
                    reply = "NOTES:\nwaiting\nCOMMANDS:\nwait"
                body = json.dumps({"choices": [{"message": {"reasoning_content": "plan", "content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), CombinedHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_server_capacity_429_keepalive_and_world_reuse(self):
        sim = SimulatorClient(self.url)
        health = sim.health()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["benchmark"], "libero_pro")
        self.assertEqual(health["capacity"], 2)

        ep1 = sim.reset(spec="libero_spatial_swap/task_0.bddl", seed=1, max_turns=2)
        ep2 = sim.reset(spec="libero_spatial_swap/task_1.bddl", seed=1, max_turns=2)
        self.assertEqual(ep1["world"], "built")
        self.assertEqual(ep1["variant"]["prompt"], DEFAULT_PROMPT_VARIANT)
        self.assertEqual(sim.keepalive(episode_id=ep1["episode_id"]), {})

        with self.assertRaises(SimulatorHTTPError) as ctx:
            sim.reset(spec="libero_spatial_swap/task_0.bddl", seed=2, max_turns=2)
        self.assertEqual(ctx.exception.status, 429)

        sim.close(episode_id=ep1["episode_id"])
        sim.close(episode_id=ep2["episode_id"])

        ep3 = sim.reset(spec="libero_spatial_swap/task_0.bddl", seed=2, max_turns=2)
        self.assertEqual(ep3["world"], "reused")
        sim.close(episode_id=ep3["episode_id"])

    def test_concurrent_eval_with_capacity_wait_resume_and_top_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Plain-text task list format (<spec> <seed>) with 6 episodes across capacity-2 server.
            tasks_file = Path(tmp) / "tasks.txt"
            tasks_file.write_text(
                "\n".join(
                    [
                        "libero_spatial_swap/task_0.bddl 1",
                        "libero_spatial_swap/task_0.bddl 2",
                        "libero_spatial_task/task_1.bddl 1",
                        "libero_object_swap/task_0.bddl 1",
                        "libero_object_task/task_1.bddl 1",
                        "libero_goal_swap/task_0.bddl 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            out_jsonl = Path(tmp) / "episodes.jsonl"
            summary_json = Path(tmp) / "summary.json"

            summary1 = evaluate_tasks(
                tasks_file,
                self.url,
                self.url + "/v1",
                "h-siyuan/RoMA-27B",
                top_k=-1,
                default_max_turns=2,
                output_jsonl=out_jsonl,
                concurrency=4,
                resume=False,
                summary_out=summary_json,
            )
            self.assertEqual(summary1["episodes"], 6)
            self.assertEqual(summary1["successes"], 4)
            self.assertEqual(summary1["errors"], 0)
            self.assertIn("libero_pro", summary1)
            self.assertEqual(summary1["libero_pro"]["by_suite"]["libero_spatial"]["successes"], 2)
            self.assertTrue(summary_json.is_file())
            self.assertTrue(all(call.get("top_k") == -1 for call in self.llm_calls))

            # Resume run should make zero new LLM calls and return the exact same counts.
            calls_before = len(self.llm_calls)
            summary2 = evaluate_tasks(
                tasks_file,
                self.url,
                self.url + "/v1",
                "h-siyuan/RoMA-27B",
                top_k=-1,
                default_max_turns=2,
                output_jsonl=out_jsonl,
                concurrency=4,
                resume=True,
            )
            self.assertEqual(len(self.llm_calls), calls_before)
            self.assertEqual(summary2["episodes"], 6)
            self.assertEqual(summary2["successes"], 4)

    def test_rejected_reply_does_not_burn_valid_turn_budget(self):
        # max_turns=1: first reply is invalid (empty), second reply succeeds -> must succeed on turn 1.
        from roma.deploy.runner import run_episode

        replies = ["", "NOTES:\nclosing\nCOMMANDS:\ngripper close"]

        def _fake_predict(*args, **kwargs):
            return replies.pop(0)

        with patch("roma.deploy.runner.predict", side_effect=_fake_predict):
            res = run_episode(
                self.url,
                self.url + "/v1",
                "h-siyuan/RoMA-27B",
                "libero_spatial_swap/task_0.bddl",
                1,
                max_turns=1,
                record_turns=True,
            )
        self.assertTrue(res["success"])
        self.assertEqual(res["turns"], 1)
        self.assertEqual(len(res["trajectory"]), 2)
        self.assertFalse(res["trajectory"][0]["valid"])
        self.assertTrue(res["trajectory"][1]["valid"])


if __name__ == "__main__":
    unittest.main()
