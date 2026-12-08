from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from roma.sim.robolab.protocol import (
    IMAGE_SIZE,
    build_robolab_system_prompt,
    build_robolab_turn_prompt,
    collect_robolab_jobs,
    front_description,
    history_line,
    load_robolab_jobs,
    load_robolab_results,
    load_task_table,
    merge_moves,
    parse_robolab_command,
    project_point,
    summarize_robolab_results,
    validate_robolab_reply,
    wrist_description,
)
from roma.sim.robolab.worker import (
    build_arg_parser,
    extract_reply_text,
    panda_fk_z,
    parse_base_urls,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_front_pose():
    # Representative RoboLab over-shoulder left camera pose (base frame, cm).
    pos = (10.0, 48.0, 56.0)
    right = (0.35, -0.92, -0.17)
    down = (0.49, 0.34, -0.80)
    view = (0.80, -0.20, -0.57)
    return (pos, right, down, view, 420.0, (192.0, 192.0), (IMAGE_SIZE, IMAGE_SIZE))


def _sample_wrist_pose():
    # Representative DROID wrist camera pose looking down beside the fingers.
    pos = (40.0, -5.0, 32.0)
    right = (0.0, -1.0, 0.0)
    down = (-0.9848, 0.0, -0.1736)
    view = (0.1736, 0.0, -0.9848)
    return (pos, right, down, view, 266.7, (192.0, 192.0), (IMAGE_SIZE, IMAGE_SIZE))


class RoboLabProtocolTests(unittest.TestCase):
    def test_command_grammar_and_done_rejection(self):
        self.assertEqual(
            parse_robolab_command("  - `move +12.5 -4 0` "),
            {"op": "move3", "d": [12.5, -4.0, 0.0], "text": "move +12.5 -4 0"},
        )
        self.assertEqual(
            parse_robolab_command("1. move z -8.5"),
            {"op": "move1", "axis": "z", "cm": -8.5, "text": "move z -8.5"},
        )
        self.assertEqual(
            parse_robolab_command("rotate yaw -45"),
            {"op": "rotate", "axis": "yaw", "deg": -45.0, "text": "rotate yaw -45"},
        )
        self.assertEqual(
            parse_robolab_command("point down30"),
            {"op": "point", "preset": "down30", "text": "point down30"},
        )
        self.assertEqual(
            parse_robolab_command("gripper close"),
            {"op": "gripper", "value": 0.0, "text": "gripper close"},
        )
        self.assertEqual(
            parse_robolab_command("gripper open"),
            {"op": "gripper", "value": 1.0, "text": "gripper open"},
        )
        self.assertEqual(
            parse_robolab_command("gripper 0.25"),
            {"op": "gripper", "value": 0.25, "text": "gripper 0.25"},
        )
        self.assertEqual(parse_robolab_command("home"), {"op": "home", "text": "home"})
        self.assertEqual(parse_robolab_command("wait"), {"op": "wait", "text": "wait"})

        # 'done' is intentionally outside the RoboLab grammar
        self.assertIsNone(parse_robolab_command("done"))
        self.assertIsNone(parse_robolab_command("gripper 1.5"))
        self.assertIsNone(parse_robolab_command("point up"))

    def test_validate_reply(self):
        valid = "NOTES:\nBlock at (48, 2, 3).\nCOMMANDS:\nmove x +2\nmove z -8\n"
        rep, err = validate_robolab_reply(valid)
        self.assertIsNone(err)
        self.assertIsNotNone(rep)
        assert rep is not None
        self.assertEqual(rep["notes"], "Block at (48, 2, 3).")
        self.assertEqual(len(rep["parsed"]), 2)

        rep_done, err_done = validate_robolab_reply("NOTES:\nok\nCOMMANDS:\ndone\n")
        self.assertIsNone(rep_done)
        self.assertIn("not in the command grammar", err_done or "")

        rep_empty, err_empty = validate_robolab_reply("   ")
        self.assertIsNone(rep_empty)
        self.assertIn("empty", err_empty or "")

        rep_many, err_many = validate_robolab_reply(
            "COMMANDS:\nwait\nwait\nwait\nwait\nwait\n"
        )
        self.assertIsNone(rep_many)
        self.assertIn("1 to 4", err_many or "")

        rep_trapped, err_trapped = validate_robolab_reply("<think>COMMANDS:\nwait</think>\nNOTES:\nforgot")
        self.assertIsNone(rep_trapped)
        self.assertIn("no COMMANDS section", err_trapped or "")

    def test_merge_moves(self):
        cmds = [
            parse_robolab_command("move x +2.0"),
            parse_robolab_command("move z -9.0"),
            parse_robolab_command("gripper close"),
        ]
        merged = merge_moves([c for c in cmds if c is not None])
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["op"], "move3")
        self.assertEqual(merged[0]["d"], [2.0, 0.0, -9.0])
        self.assertIn("as one move +2.0 +0.0 -9.0", merged[0]["text"])
        self.assertEqual(merged[1]["op"], "gripper")

        # Larger horizontal move (> 3 cm) must NOT merge
        large = [
            parse_robolab_command("move +4.0 +0.0 +0.0"),
            parse_robolab_command("move z -8.0"),
        ]
        merged_large = merge_moves([c for c in large if c is not None])
        self.assertEqual(len(merged_large), 2)

        # Vertical lift + horizontal carry must NOT merge
        lift_carry = [
            parse_robolab_command("move z +2.0"),
            parse_robolab_command("move x +10.0"),
        ]
        merged_lc = merge_moves([c for c in lift_carry if c is not None])
        self.assertEqual(len(merged_lc), 2)

    def test_system_and_turn_prompts(self):
        fp = _sample_front_pose()
        wp = _sample_wrist_pose()
        u, v = project_point(wp, (40.0, 0.0, 20.0))
        self.assertTrue(math.isfinite(u) and math.isfinite(v))

        fdesc = front_description(fp)
        self.assertIn("robot's LEFT", fdesc)
        self.assertIn("over the robot's left shoulder", fdesc)

        wdesc = wrist_description(wp, (43.0, -2.0, 20.0), (0.0, 0.0, -1.0), pad_y=48)
        self.assertIn("fills rows 48 to 336", wdesc)
        self.assertIn("384x384 image", wdesc)

        sys_prompt = build_robolab_system_prompt(
            table_z_cm=0.0,
            front_pose=fp,
            wrist_desc=wdesc,
            step_limit=900,
            thinking=True,
            think_guide=True,
            close_comp=True,
        )
        self.assertIn("A close grips at the height the gripper position has when 'gripper close' is sent", sys_prompt)
        self.assertNotIn("Closing also draws the gripper back along its axis", sys_prompt)
        self.assertIn("OVER_SHOULDER CAMERA CALIBRATION:", sys_prompt)
        self.assertIn("<think>", sys_prompt)
        self.assertIn("No JSON. Each section header starts its own line.", sys_prompt)

        sys_nocomp = build_robolab_system_prompt(
            table_z_cm=0.0,
            front_pose=fp,
            wrist_desc=wdesc,
            step_limit=900,
            thinking=False,
            close_comp=False,
        )
        self.assertIn("Closing also draws the gripper back along its axis", sys_nocomp)
        self.assertIn("REASONING:", sys_nocomp)

        # Turn 1 omits empty NOTES and HISTORY blocks
        state = {"pos": [43.0, -2.0, 20.0], "approach": [0.0, 0.0, -1.0], "finger_axis": [0.0, 1.0, 0.0], "opening": 8.5}
        t1 = build_robolab_turn_prompt(
            "Put the cube in the bowl",
            1,
            None,
            [],
            state,
            0,
            wp,
            "",
            [],
            ["frames/turn001_shoulder.jpg", "frames/turn001_wrist.jpg"],
            step_limit=900,
        )
        self.assertIn("TURN 1.\n", t1)
        self.assertIn("steps used: 0 of 900", t1)
        self.assertNotIn("YOUR NOTES FROM PREVIOUS TURNS", t1)
        self.assertNotIn("HISTORY OF YOUR COMMANDS", t1)
        self.assertNotIn("RESULT OF YOUR LAST COMMANDS", t1)

        fb = [
            {"command": "move z -5", "ok": False, "note": "stopped 2.1 cm short"},
            {"command": "gripper close", "ok": False, "note": "", "skipped": True},
        ]
        hline = history_line(1, fb, state)
        self.assertIn("move z -5 -> FAILED; gripper close -> skipped", hline)
        t2 = build_robolab_turn_prompt(
            "Put the cube in the bowl",
            2,
            60,
            fb,
            state,
            18,
            wp,
            "Cube at (45, 0, 3).",
            [hline],
            ["frames/turn002_shoulder.jpg", "frames/turn002_wrist.jpg"],
            step_limit=900,
        )
        self.assertIn("TURN 2 of 60.", t2)
        self.assertIn("RESULT OF YOUR LAST COMMANDS:", t2)
        self.assertIn("- cmd 1: FAILED: stopped 2.1 cm short (move z -5)", t2)
        self.assertIn("- cmd 2: SKIPPED (gripper close; an earlier command failed)", t2)
        self.assertIn("YOUR NOTES FROM PREVIOUS TURNS", t2)
        self.assertIn("HISTORY OF YOUR COMMANDS", t2)


class RoboLabTaskTableAndScriptsTests(unittest.TestCase):
    def test_bundled_120_task_table(self):
        table = load_task_table()
        self.assertEqual(len(table), 120)
        names = [row["task"] for row in table]
        self.assertEqual(len(set(names)), 120)
        counts = {"simple": 0, "moderate": 0, "complex": 0}
        for row in table:
            counts[row["difficulty_label"]] += 1
        self.assertEqual(counts, {"simple": 64, "moderate": 39, "complex": 17})

    def test_upstream_task_table_format_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "task_table.csv"
            p.write_text(
                "task_name,scene,instruction,episode_s,attributes,num_subtasks,difficulty_label\n"
                "BananaInBowlTask (benchmark/banana_in_bowl_task.py),s.usda,Put banana,50,sem,1,simple\n"
                "CleanUpToysTask (benchmark/clean_up_toys.py),t.usda,Clean up,300,sort,9,complex\n",
                encoding="utf-8",
            )
            rows = load_task_table(p)
            self.assertEqual([r["task"] for r in rows], ["BananaInBowlTask", "CleanUpToysTask"])
            self.assertEqual([r["difficulty_label"] for r in rows], ["simple", "complex"])

    def test_collect_jobs_and_cli_prepare_and_summarize(self):
        table = load_task_table()
        jobs = collect_robolab_jobs(table, episodes=10, episodes_per_job=2)
        self.assertEqual(len(jobs), 600)
        self.assertEqual(sum(e1 - e0 + 1 for _, e0, e1 in jobs), 1200)
        # Longest-horizon tasks (300 s) scheduled first
        first_task_dur = {r["task"]: r["episode_s"] for r in table}[jobs[0][0]]
        self.assertEqual(first_task_dur, 300)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jobs_file = tmp_path / "jobs_complex.txt"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "prepare_robolab_jobs.py"),
                    "--difficulties",
                    "complex",
                    "--episodes",
                    "4",
                    "--episodes-per-job",
                    "2",
                    "--output",
                    str(jobs_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("17 tasks, 68 episodes", proc.stdout)
            parsed_jobs = load_robolab_jobs(jobs_file)
            self.assertEqual(len(parsed_jobs), 34)

            # Create mock episode results covering all 3 tiers
            run_dir = tmp_path / "run"
            mock_rows = [
                ("BananaInBowlTask", 0, True, "success", 1.0, 12, 180),
                ("BananaInBowlTask", 1, False, "time_limit", 0.0, 45, 750),
                ("AppleAndYogurtInBowlTask", 0, True, "success", 1.0, 28, 420),
                ("CleanUpToysTask", 0, False, "time_limit", 0.5, 90, 2400),
            ]
            for task, ep, ok, end, score, turns, steps in mock_rows:
                ep_dir = run_dir / "episodes" / task / f"ep{ep:02d}"
                ep_dir.mkdir(parents=True, exist_ok=True)
                (ep_dir / "result.json").write_text(
                    json.dumps(
                        {
                            "task": task,
                            "ep": ep,
                            "success": ok,
                            "end": end,
                            "subtask_score": score,
                            "turns": turns,
                            "steps": steps,
                        }
                    ),
                    encoding="utf-8",
                )

            loaded = load_robolab_results(run_dir)
            self.assertEqual(len(loaded), 4)
            summary = summarize_robolab_results(loaded, table, expected_episodes_per_task=1)
            self.assertEqual(summary["overall"]["episodes"], 4)
            self.assertEqual(summary["overall"]["successes"], 2)
            self.assertAlmostEqual(summary["overall"]["success_rate"], 0.5)
            self.assertAlmostEqual(summary["overall"]["score"], 0.625)
            self.assertEqual(summary["by_difficulty"]["simple"]["successes"], 1)
            self.assertEqual(summary["by_difficulty"]["moderate"]["successes"], 1)
            self.assertEqual(summary["by_difficulty"]["complex"]["successes"], 0)
            self.assertAlmostEqual(summary["by_difficulty"]["complex"]["score"], 0.5)

            report_json = tmp_path / "report.json"
            sum_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "summarize_robolab.py"),
                    str(run_dir),
                    "--json-out",
                    str(report_json),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("### RoboLab-120 Summary", sum_proc.stdout)
            self.assertIn("2/4 (50.0%)", sum_proc.stdout)
            self.assertTrue(report_json.exists())

    def test_score_denominator_counts_diverged_and_error_as_zero_and_checks_per_task_completeness(self):
        mini_table = [
            {"task": "TaskA", "difficulty_label": "simple", "episode_s": 60, "num_subtasks": 1},
            {"task": "TaskB", "difficulty_label": "complex", "episode_s": 120, "num_subtasks": 2},
        ]
        # TaskA has 2 episodes (1 success + 1 physics_diverged with None score); TaskB has 0 episodes.
        # Total records == 2 == len(mini_table)*1, yet TaskB is missing 1 and TaskA has 1 extra.
        rows = [
            {"task": "TaskA", "ep": 0, "success": True, "end": "success", "subtask_score": 1.0, "turns": 5, "steps": 50},
            {"task": "TaskA", "ep": 1, "success": False, "end": "physics_diverged", "subtask_score": None, "turns": 3, "steps": 20},
        ]
        summary = summarize_robolab_results(rows, mini_table, expected_episodes_per_task=1)
        # Score must divide by total episodes (2), NOT only non-None scores (1): 1.0 / 2 = 0.5
        self.assertAlmostEqual(summary["overall"]["score"], 0.5)
        self.assertEqual(summary["overall"]["scored_episodes"], 1)
        self.assertEqual(summary["missing_episodes"], 1)
        self.assertEqual(summary["extra_episodes"], 1)
        self.assertFalse(summary["complete"])


class RoboLabWorkerHelperTests(unittest.TestCase):
    def test_parse_base_urls(self):
        self.assertEqual(
            parse_base_urls("http://host1:8000/v1, http://host2:8001, http://host3:8002/v1/chat/completions"),
            [
                "http://host1:8000/v1/chat/completions",
                "http://host2:8001/v1/chat/completions",
                "http://host3:8002/v1/chat/completions",
            ],
        )
        with self.assertRaises(ValueError):
            parse_base_urls(" , ")

    def test_extract_reply_text_both_server_modes(self):
        # Mode 1: vLLM --reasoning-parser qwen3
        text1, raw1 = extract_reply_text(
            {"reasoning_content": "ray math", "content": "\nNOTES:\nok\nCOMMANDS:\nwait"},
            thinking_enabled=True,
        )
        self.assertEqual(text1, "NOTES:\nok\nCOMMANDS:\nwait")
        self.assertIn("<think>\nray math\n</think>", raw1)

        # Mode 2: raw completion with </think> inside content
        text2, raw2 = extract_reply_text(
            {"content": "<think>\nray math\n</think>\n\nNOTES:\nok\nCOMMANDS:\nwait"},
            thinking_enabled=True,
        )
        self.assertEqual(text2, "NOTES:\nok\nCOMMANDS:\nwait")
        self.assertTrue(raw2.startswith("<think>"))

        # Mode 3: max_tokens exhausted inside reasoning_content -> empty text, no crash
        text3, raw3 = extract_reply_text(
            {"reasoning_content": "long thought...", "content": ""},
            thinking_enabled=True,
        )
        self.assertEqual(text3, "")
        self.assertIn("long thought...", raw3)

        # Mode 4: max_tokens hit inside unclosed <think> without --reasoning-parser -> empty text
        text4, _raw4 = extract_reply_text(
            {"content": "draft reasoning mentioning\nCOMMANDS:\nwait"},
            thinking_enabled=True,
            finish_reason="length",
        )
        self.assertEqual(text4, "")

    def test_panda_fk_z_and_cli_defaults(self):
        # Neutral Panda joint angles produce finite heights above the base
        wrist_z, tip_z = panda_fk_z([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
        self.assertGreater(wrist_z, 0.3)
        self.assertGreater(tip_z, 0.1)

        parser = build_arg_parser()
        args = parser.parse_args(["--jobs", "jobs.txt", "--out-dir", "out"])
        self.assertEqual(args.temperature, 0.0)
        self.assertEqual(args.max_tokens, 16384)
        self.assertEqual(args.reasoning_effort, "medium")
        self.assertTrue(args.think_guide)
        self.assertTrue(args.wrist_wide)
        self.assertTrue(args.close_comp)
        self.assertEqual(args.speed, "fast")
        self.assertEqual(args.max_turns, 0)
        self.assertEqual(args.max_bad, 5)

    def test_motion_controller_math_if_numpy_available(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in lightweight CPU environment")

        from roma.sim.robolab.controller import MotionController as MC

        link_pose = [0.42, -0.05, 0.31, 0.0, 1.0, 0.0, 0.0]
        tool_pose = MC.tool_pose_of_link(link_pose)
        roundtrip = MC.link_pose_of_tool(tool_pose)
        np.testing.assert_allclose(roundtrip[:3], link_pose[:3], atol=1e-9)
        self.assertLess(MC.quat_angle(roundtrip[3:], link_pose[3:]), 1e-9)

        rpy = [0.2, -0.4, 0.7]
        rot = MC.rpy_to_matrix(rpy)
        np.testing.assert_allclose(MC.matrix_to_rpy(rot), rpy, atol=1e-9)
        q = MC.matrix_to_quat(rot)
        np.testing.assert_allclose(MC.quat_to_matrix(q), rot, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
