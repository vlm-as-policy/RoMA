import asyncio
import os
import unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from examples.simulators.tabletop_sim import TabletopSimManager, make_handler
from roma.rl.episode import EpisodeRunner, strip_trailing_eos


class MockRunner(EpisodeRunner):
    def __init__(self, reply_map, *, fail_on_turn=None):
        self.reply_map = reply_map
        self.fail_on_turn = fail_on_turn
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


if __name__ == "__main__":
    unittest.main()
