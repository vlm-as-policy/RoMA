import unittest

from roma.protocol.actions import parse_command, parse_commands
from roma.protocol.prompt import (
    DEFAULT_SYSTEM_PROMPT,
    CameraCalibration,
    build_openai_messages,
    build_system_prompt,
    build_verl_messages,
    format_observation_text,
    format_sft_user_content,
)
from roma.protocol.reply import parse_reply, split_think, validate_reply


class ProtocolTests(unittest.TestCase):
    def test_all_table7_primitives_roundtrip(self):
        lines = [
            "move 6.5 -10 2.25",
            "move z -8.5",
            "rotate yaw 15",
            "point down30",
        ]
        cmds = parse_commands(lines)
        self.assertEqual(
            [c.to_canonical() for c in cmds],
            ["move 6.5 -10 2.25", "move z -8.5", "rotate yaw 15", "point down30"],
        )

        more = ["gripper close", "gripper open", "gripper 0.5", "home"]
        self.assertEqual([c.to_canonical() for c in parse_commands(more)], more)
        self.assertEqual(parse_command("wait").to_canonical(), "wait")
        self.assertEqual(parse_command("done").to_canonical(), "done")
        for preset in ("down", "down15", "down30", "down45", "down60", "down75", "forward"):
            self.assertEqual(parse_command(f"point {preset}").to_canonical(), f"point {preset}")

    def test_command_validation_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            parse_commands(["wait", "wait", "wait", "wait", "wait"])
        with self.assertRaises(ValueError):
            parse_command("move nan 0 0")
        with self.assertRaises(ValueError):
            parse_command("point down90")
        with self.assertRaises(ValueError):
            parse_command("gripper 1.5")
        with self.assertRaises(ValueError):
            parse_command("gripper -0.1")
        with self.assertRaises(ValueError):
            parse_command("gripper half")
        with self.assertRaises(ValueError):
            parse_command("done", allow_done=False)
        with self.assertRaises(ValueError):
            parse_command("teleport 1 2 3")

    def test_reply_parsing_with_and_without_opening_think(self):
        full = "<think>\nRay math.\n</think>\n\nNOTES:\nCube at (40, -8).\nCOMMANDS:\nmove 4 -8 -10\ngripper close"
        parsed, err = validate_reply(full)
        self.assertIsNone(err)
        self.assertEqual(parsed.thinking, "Ray math.")
        self.assertEqual(parsed.notes, "Cube at (40, -8).")
        self.assertEqual(len(parsed.commands), 2)

        # Prompt-opened thinking (no leading <think>, only </think>)
        prompt_opened = "Estimate cube.\n</think>\n\nNOTES:\nHover.\nCOMMANDS:\nmove z -5"
        thinking, body = split_think(prompt_opened)
        self.assertEqual(thinking, "Estimate cube.")
        self.assertIn("COMMANDS:", body)
        parsed2, err2 = validate_reply(prompt_opened)
        self.assertIsNone(err2)
        self.assertEqual(parsed2.commands[0].to_canonical(), "move z -5")

    def test_reply_rejects_commands_trapped_in_think(self):
        trapped = "<think>\nCOMMANDS:\nwait\n</think>\nNOTES:\nforgot commands"
        parsed, err = validate_reply(trapped)
        self.assertIsNone(parsed)
        self.assertIn("COMMANDS:", err)

    def test_multimodal_prompt_parity_across_sft_rl_and_inference(self):
        text = "TASK: Place cube."
        openai_msgs = build_openai_messages(DEFAULT_SYSTEM_PROMPT, text, ["data:image/jpeg;base64,AA", "data:image/jpeg;base64,BB"])
        verl_msgs = build_verl_messages(DEFAULT_SYSTEM_PROMPT, text, ["AA", "BB"])
        sft_content = format_sft_user_content(text, 2)

        self.assertEqual(sft_content, "TASK: Place cube.\n<image>\n<image>")
        self.assertEqual(openai_msgs[1]["content"][0], {"type": "text", "text": "TASK: Place cube.\n"})
        self.assertEqual(openai_msgs[1]["content"][1]["type"], "image_url")
        self.assertEqual(openai_msgs[1]["content"][2], {"type": "text", "text": "\n"})
        self.assertEqual(openai_msgs[1]["content"][3]["type"], "image_url")

        self.assertEqual(verl_msgs[1]["content"][0], {"type": "text", "text": "TASK: Place cube.\n"})
        self.assertEqual(verl_msgs[1]["content"][1], {"type": "image", "image": "data:image/jpeg;base64,AA"})
        self.assertEqual(verl_msgs[1]["content"][2], {"type": "text", "text": "\n"})
        self.assertEqual(verl_msgs[1]["content"][3], {"type": "image", "image": "data:image/jpeg;base64,BB"})

    def test_observation_formatter_includes_calibration_and_notes(self):
        front = CameraCalibration(
            name="front",
            width=384,
            height=384,
            fx=420.0,
            fy=420.0,
            cx=192.0,
            cy=192.0,
            position_cm=(118.0, 0.0, 68.0),
            rotation_wc=((0.0, 0.6, -0.8), (1.0, 0.0, 0.0), (0.0, -0.8, -0.6)),
        )
        wrist = CameraCalibration(
            name="wrist",
            width=384,
            height=384,
            fx=280.0,
            fy=280.0,
            cx=192.0,
            cy=192.0,
            position_cm=(32.0, 0.0, 32.0),
            rotation_wc=((0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        )
        sys_prompt = build_system_prompt(front, table_z_cm=1.5, robot_description="6-DoF tabletop arm")
        self.assertIn("ROBOT: 6-DoF tabletop arm", sys_prompt)
        self.assertIn("COORDINATE FRAME:", sys_prompt)
        self.assertIn("The table top is at z = 1.5.", sys_prompt)
        self.assertIn("FAILURES:", sys_prompt)
        self.assertIn("CAMERAS:", sys_prompt)
        self.assertIn("FRONT CAMERA CALIBRATION: The camera is calibrated.", sys_prompt)
        self.assertIn("focal length 420.0 px", sys_prompt)
        self.assertIn("GRIPPER:", sys_prompt)
        self.assertIn("point down|down15|down30|down45|down60|down75|forward", sys_prompt)
        self.assertIn("RESPONSE FORMAT: every turn, first think inside <think> and </think>", sys_prompt)
        self.assertIn("No JSON. Each section header starts its own line.", sys_prompt)

        obs = format_observation_text(
            task="Stack cube.",
            turn=2,
            max_turns=20,
            fingertip_cm=(36.0, 0.0, 26.0),
            gripper_opening_cm=8.0,
            approach_preset="down",
            cameras=[wrist],
            feedback=["OK (move z -5) - ok"],
            history=["turn 1: move z -5 -> ok | after: tip@(36, 0, 26) opening 8.0 cm"],
            notes="Cube seen.",
        )
        self.assertIn("TASK: Stack cube.", obs)
        self.assertIn("TURN 2 of 20.", obs)
        self.assertIn("RESULT OF YOUR LAST COMMANDS:", obs)
        self.assertIn("CURRENT STATE:", obs)
        self.assertIn("gripper position (fingertip centre) = (36.0, 0.0, 26.0) cm", obs)
        self.assertIn("WRIST CAMERA CALIBRATION (current pose):", obs)
        self.assertIn("YOUR NOTES FROM PREVIOUS TURNS", obs)
        self.assertIn("Cube seen.", obs)
        self.assertIn("HISTORY OF YOUR COMMANDS AND THEIR OUTCOMES:", obs)
        self.assertEqual(parse_reply("NOTES:\na\nCOMMANDS:\nwait").notes, "a")


if __name__ == "__main__":
    unittest.main()
