import asyncio
import json
import os
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from examples.simulators.tabletop_sim import TabletopSimManager, make_handler
from roma.rl.episode import EpisodeRunner, strip_trailing_eos
from roma.sim.http_client import SimulatorClient, SimulatorHTTPError
from roma.sim.pool import find_free_port


class MockRunner(EpisodeRunner):
    def __init__(self, reply_map, *, fail_on_turn=None, delay_s=0.0):
        self.reply_map = reply_map
        self.fail_on_turn = fail_on_turn
        self.delay_s = float(delay_s)
        self.calls = []
        self.turn = 0
        self.rollout_config = SimpleNamespace(response_length=16)
        self.tokenizer = SimpleNamespace(
            decode=lambda tokens, **kw: self.reply_map[tokens[0]],
            eos_token="<|im_end|>",
        )
        self.server_manager = self

    async def process_multi_modal_info(self, messages):
        images = [part["image"] for part in messages[1]["content"] if part["type"] == "image"]
        return {"images": images}

    async def apply_chat_template(self, messages, **kwargs):
        assert [m["role"] for m in messages] == ["system", "user"]
        self.turn += 1
        return [100 + self.turn]

    async def generate(self, **kwargs):
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        self.calls.append(kwargs)
        if self.fail_on_turn is not None and len(self.calls) == self.fail_on_turn:
            raise RuntimeError("simulated vLLM failure")
        idx = len(self.calls)
        return SimpleNamespace(token_ids=[idx], log_probs=[-0.25])


class RLEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.manager = TabletopSimManager()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.manager))
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_strip_trailing_eos(self):
        self.assertEqual(strip_trailing_eos("COMMANDS:\nwait<|im_end|>", "<|im_end|>"), "COMMANDS:\nwait")
        self.assertEqual(strip_trailing_eos("COMMANDS:\nwait<|endoftext|><|im_end|>", "<|im_end|>"), "COMMANDS:\nwait")

    def test_multiturn_independent_rows_and_terminal_credit(self):
        probe = self.manager.reset({"spec": "place_cube_on_plate", "seed": 2, "max_turns": 10})
        ep = self.manager._episodes[probe["episode_id"]]
        cx, cy, cz = ep.cube_pos
        tx, ty, _ = ep.target_pos
        self.manager.close({"episode_id": probe["episode_id"]})

        dx1, dy1, dz1 = cx - 36.0, cy - 0.0, cz - 26.0
        dx2, dy2 = tx - cx, ty - cy
        replies = {
            1: f"move to cube</think>\nNOTES:\ngrasp\nCOMMANDS:\nmove {dx1:.1f} {dy1:.1f} {dz1:.1f}\ngripper close\nmove z 12<|im_end|>",
            2: f"place cube</think>\nNOTES:\nplace\nCOMMANDS:\nmove {dx2:.1f} {dy2:.1f} 0\nmove z -10\ngripper open<|im_end|>",
        }
        runner = MockRunner(replies)
        with patch.dict(os.environ, {"ROMA_SIM_URL": self.url}):
            rows = asyncio.run(
                runner.run(
                    {"logprobs": True},
                    extra_info={"spec": "place_cube_on_plate", "seed": 2, "max_turns": 4},
                )
            )
        self.assertEqual(len(rows), 2)
        self.assertEqual([c["sampling_params"]["max_tokens"] for c in runner.calls], [16, 16])
        self.assertEqual([len(c["image_data"]) for c in runner.calls], [2, 2])
        self.assertEqual([r["reward_score"] for r in rows], [1.0, 1.0])
        self.assertEqual([r["response_logprobs"] for r in rows], [[-0.25], [-0.25]])
        self.assertEqual([r["response_mask"] for r in rows], [[1], [1]])
        self.assertEqual(self.manager.active_count(), 0)

    def test_simulator_episode_closed_even_when_generation_fails(self):
        runner = MockRunner({1: "COMMANDS:\nwait"}, fail_on_turn=1)
        with patch.dict(os.environ, {"ROMA_SIM_URL": self.url}):
            with self.assertRaises(RuntimeError):
                asyncio.run(
                    runner.run(
                        {"logprobs": True},
                        extra_info={"spec": "place_cube_on_plate", "seed": 1, "max_turns": 2},
                    )
                )
        self.assertEqual(self.manager.active_count(), 0)

    def test_multi_url_failover_and_429_async_backoff(self):
        mgr_a = TabletopSimManager(max_episodes=1)
        mgr_b = TabletopSimManager(max_episodes=1)
        srv_a = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mgr_a))
        srv_b = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mgr_b))
        Thread(target=srv_a.serve_forever, daemon=True).start()
        Thread(target=srv_b.serve_forever, daemon=True).start()
        self.addCleanup(srv_a.server_close)
        self.addCleanup(srv_a.shutdown)
        self.addCleanup(srv_b.server_close)
        self.addCleanup(srv_b.shutdown)
        url_a = f"http://127.0.0.1:{srv_a.server_port}"
        url_b = f"http://127.0.0.1:{srv_b.server_port}"

        # Fill server A's single slot so a reset routed to A must fail over to B.
        blocker = SimulatorClient(url_a).reset(spec="place_cube_on_plate", seed=9, max_turns=2)
        try:
            runner = MockRunner({1: "COMMANDS:\nwait"})
            with patch.dict(os.environ, {"ROMA_SIM_URL": f"{url_a},{url_b}", "ROMA_SIM_CAPACITY_WAIT": "5"}):
                rows = asyncio.run(
                    runner.run(
                        {"logprobs": True},
                        extra_info={"spec": "place_cube_on_plate", "seed": 1, "max_turns": 1},
                    )
                )
            self.assertEqual(len(rows), 1)
            self.assertEqual(mgr_b.active_count(), 0)
        finally:
            SimulatorClient(url_a).close(episode_id=blocker["episode_id"])

        # Two concurrent episodes competing for 1 slot on server A: the second backs off on 429 and succeeds.
        async def _run_two():
            r1 = MockRunner({1: "COMMANDS:\nwait"}, delay_s=0.15)
            r2 = MockRunner({1: "COMMANDS:\nwait"}, delay_s=0.05)
            return await asyncio.gather(
                r1.run({"logprobs": True}, extra_info={"spec": "place_cube_on_plate", "seed": 1, "max_turns": 1}),
                r2.run({"logprobs": True}, extra_info={"spec": "place_cube_on_plate", "seed": 2, "max_turns": 1}),
            )

        with patch.dict(os.environ, {"ROMA_SIM_URL": url_a, "ROMA_SIM_CAPACITY_WAIT": "10"}):
            out1, out2 = asyncio.run(_run_two())
        self.assertEqual((len(out1), len(out2)), (1, 1))
        self.assertEqual(mgr_a.active_count(), 0)

    def test_hot_reload_urls_file_keepalive_and_fast_fail_400(self):
        keepalive_hits = []
        orig_keepalive = self.manager.keepalive

        def _counting_keepalive(body):
            keepalive_hits.append(body["episode_id"])
            return orig_keepalive(body)

        self.manager.keepalive = _counting_keepalive
        dead_port = find_free_port("127.0.0.1")
        dead_url = f"http://127.0.0.1:{dead_port}"

        with tempfile.TemporaryDirectory() as tmp:
            urls_file = Path(tmp) / "sim_urls.json"
            urls_file.write_text(json.dumps([dead_url]), encoding="utf-8")

            async def _run_with_hot_swap():
                async def _swap_later():
                    await asyncio.sleep(0.15)
                    urls_file.write_text(json.dumps([self.url]), encoding="utf-8")

                runner = MockRunner({1: "COMMANDS:\nwait"}, delay_s=0.18)
                swapper = asyncio.create_task(_swap_later())
                try:
                    return await runner.run(
                        {"logprobs": True},
                        extra_info={"spec": "place_cube_on_plate", "seed": 1, "max_turns": 1},
                    )
                finally:
                    await swapper

            env = {
                "ROMA_SIM_URLS_FILE": str(urls_file),
                "ROMA_SIM_CAPACITY_WAIT": "10",
                "ROMA_SIM_KEEPALIVE": "0.04",
            }
            with patch.dict(os.environ, env):
                rows = asyncio.run(_run_with_hot_swap())

            self.assertEqual(len(rows), 1)
            self.assertGreaterEqual(len(keepalive_hits), 1)
            self.assertEqual(self.manager.active_count(), 0)

            # Non-retryable 400 fails immediately instead of waiting for capacity_wait_s.
            runner_bad = MockRunner({1: "COMMANDS:\nwait"})
            with patch.dict(os.environ, {"ROMA_SIM_URLS_FILE": str(urls_file), "ROMA_SIM_CAPACITY_WAIT": "30"}):
                with self.assertRaises(SimulatorHTTPError) as ctx:
                    asyncio.run(
                        runner_bad.run(
                            {"logprobs": True},
                            extra_info={"spec": "nonexistent_spec", "seed": 1, "max_turns": 1},
                        )
                    )
            self.assertEqual(ctx.exception.status, 400)


if __name__ == "__main__":
    unittest.main()
