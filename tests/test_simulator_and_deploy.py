import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from examples.simulators.tabletop_sim import TabletopSimManager, make_handler
from roma.deploy import client as deploy_client
from roma.deploy.client import normalize_model_reply, predict
from roma.deploy.runner import evaluate_tasks, run_episode
from roma.sim.http_client import SimulatorClient

REPO_ROOT = Path(__file__).resolve().parent.parent


class SimulatorAndDeployTests(unittest.TestCase):
    def setUp(self):
        self.manager = TabletopSimManager()
        sim_handler = make_handler(self.manager)
        test_case = self
        self.captured_payloads = []
        self.scripted_replies = []
        self.server_mode = "reasoning_parser"

        class CombinedHandler(sim_handler):
            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    return super().do_POST()
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                test_case.captured_payloads.append(payload)
                reasoning, content = test_case.scripted_replies.pop(0)
                if test_case.server_mode == "reasoning_parser":
                    msg = {"reasoning_content": reasoning, "content": content}
                else:
                    msg = {"content": f"{reasoning}\n</think>\n\n{content}"}
                body = json.dumps({"choices": [{"message": msg}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), CombinedHandler)
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_health_and_workspace_limit_skip_semantics(self):
        sim = SimulatorClient(self.url)
        health = sim.health()
        self.assertEqual(health["status"], "ok")
        self.assertIn("place_cube_on_plate", health["specs"])

        obs = sim.reset(spec="place_cube_on_plate", seed=1, max_turns=5)
        ep_id = obs["episode_id"]
        try:
            self.assertEqual(len(obs["images"]), 2)
            bad_move = "<think>test</think>\nNOTES:\ncheck limits\nCOMMANDS:\nmove 200 0 0\ngripper close"
            step = sim.step(episode_id=ep_id, reply=bad_move)
            self.assertFalse(step["done"])
            self.assertIn("workspace_limit", step["user_text"])
            self.assertIn("SKIPPED (gripper close)", step["user_text"])
            self.assertIn("check limits", step["user_text"])
        finally:
            sim.close(episode_id=ep_id)
        self.assertEqual(self.manager.active_count(), 0)

    def test_predict_handles_both_reasoning_parser_and_raw_modes(self):
        frames = ["data:image/jpeg;base64,YQ==", "data:image/jpeg;base64,Yg=="]
        self.scripted_replies = [("ground pixel", "NOTES:\nok\nCOMMANDS:\nwait")]
        self.server_mode = "reasoning_parser"
        reply = predict(self.url + "/v1", "roma-27b", "sys", "obs", frames)
        self.assertEqual(reply, "<think>\nground pixel\n</think>\n\nNOTES:\nok\nCOMMANDS:\nwait")

        user_parts = self.captured_payloads[-1]["messages"][1]["content"]
        self.assertEqual(user_parts[0], {"type": "text", "text": "obs\n"})
        self.assertEqual(user_parts[1]["image_url"]["url"], frames[0])
        self.assertEqual(user_parts[2], {"type": "text", "text": "\n"})
        self.assertEqual(user_parts[3]["image_url"]["url"], frames[1])

        self.scripted_replies = [("raw think", "NOTES:\nok\nCOMMANDS:\nwait")]
        self.server_mode = "raw"
        reply_raw = predict(self.url + "/v1", "roma-27b", "sys", "obs", frames)
        self.assertTrue(reply_raw.startswith("<think>\nraw think\n</think>"))
        self.assertIn("COMMANDS:\nwait", reply_raw)

        # Direct helper check (including empty-reply pass-through for closed-loop retries)
        self.assertEqual(
            normalize_model_reply({"reasoning": "abc", "content": "NOTES:\nx\nCOMMANDS:\nwait"}),
            "<think>\nabc\n</think>\n\nNOTES:\nx\nCOMMANDS:\nwait",
        )
        self.assertEqual(normalize_model_reply({"content": ""}), "")

    def test_full_closed_loop_pick_and_place_success(self):
        # Compute exact cube and target positions for seed=1 via a probe reset.
        probe = self.manager.reset({"spec": "place_cube_on_plate", "seed": 1, "max_turns": 10})
        ep = self.manager._episodes[probe["episode_id"]]
        cx, cy, cz = ep.cube_pos
        tx, ty, _ = ep.target_pos
        self.manager.close({"episode_id": probe["episode_id"]})

        # Home is (36, 0, 26)
        dx1, dy1, dz1 = cx - 36.0, cy - 0.0, cz - 26.0
        dx2, dy2 = tx - cx, ty - cy
        self.scripted_replies = [
            ("move to cube and grasp", f"NOTES:\ngrasping cube\nCOMMANDS:\nmove {dx1:.1f} {dy1:.1f} {dz1:.1f}\ngripper close\nmove z 12"),
            ("transport and release", f"NOTES:\nplacing on plate\nCOMMANDS:\nmove {dx2:.1f} {dy2:.1f} 0\nmove z -10\ngripper open"),
        ]
        result = run_episode(self.url, self.url + "/v1", "roma-27b", "place_cube_on_plate", 1, 10, record_turns=True)
        self.assertTrue(result["success"])
        self.assertEqual(result["outcome"], "success")
        self.assertEqual(result["turns"], 2)
        self.assertEqual(len(result["trajectory"]), 2)
        self.assertEqual(self.manager.active_count(), 0)

    def test_evaluate_tasks_writes_jsonl_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks_file = Path(tmp) / "tasks.jsonl"
            out_file = Path(tmp) / "out.jsonl"
            tasks_file.write_text('{"spec": "pick_cube_to_bin", "seed": 1, "max_turns": 1}\n', encoding="utf-8")
            self.scripted_replies = [("wait only", "NOTES:\nnone\nCOMMANDS:\nwait")]
            summary = evaluate_tasks(tasks_file, self.url, self.url + "/v1", "roma-27b", output_jsonl=out_file)
            self.assertEqual(summary["episodes"], 1)
            self.assertEqual(summary["successes"], 0)
            self.assertTrue(out_file.is_file())
            self.assertEqual(self.manager.active_count(), 0)

    def test_cli_with_sample_prompt_and_observation_files(self):
        data_dir = REPO_ROOT / "examples" / "data"
        self.scripted_replies = [("grounding", "NOTES:\nready\nCOMMANDS:\npoint down60\ngripper 0.5")]
        argv = [
            "roma-infer",
            "--base-url",
            self.url + "/v1",
            "--model",
            "h-siyuan/RoMA-27B",
            "--system-file",
            str(data_dir / "sample_system.txt"),
            "--observation",
            "@" + str(data_dir / "sample_observation.txt"),
            "--image",
            str(data_dir / "front_sample.jpg"),
            "--image",
            str(data_dir / "wrist_sample.jpg"),
        ]
        buf = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(buf):
            deploy_client.main()
        self.assertIn("point down60", buf.getvalue())
        payload = self.captured_payloads[-1]
        self.assertIn("FRONT CAMERA CALIBRATION: The camera is calibrated.", payload["messages"][0]["content"])
        user_parts = payload["messages"][1]["content"]
        self.assertTrue(user_parts[0]["text"].endswith("\n"))
        self.assertFalse(user_parts[0]["text"].endswith("\n\n"))
        self.assertEqual(user_parts[1]["type"], "image_url")
        self.assertEqual(user_parts[2], {"type": "text", "text": "\n"})
        self.assertEqual(user_parts[3]["type"], "image_url")
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "medium"})


if __name__ == "__main__":
    unittest.main()
