import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from roma.data.rl import build_rl_records, load_tasks, write_rl_parquet
from roma.data.sft import validate_sft_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent


class DataToolsTests(unittest.TestCase):
    def test_sample_sft_jsonl_passes_validation_with_robot_replies(self):
        sample = REPO_ROOT / "examples" / "data" / "sft_sample.jsonl"
        report = validate_sft_jsonl(sample, check_files=True, check_robot_replies=True)
        self.assertTrue(report.ok, msg=f"Errors: {report.errors}")
        self.assertEqual(report.rows, 2)
        self.assertEqual(report.vision_rows, 2)
        self.assertEqual(report.warnings, [])

    def test_sample_prompt_and_observation_files_match_contract(self):
        sys_text = (REPO_ROOT / "examples" / "data" / "sample_system.txt").read_text(encoding="utf-8")
        obs_text = (REPO_ROOT / "examples" / "data" / "sample_observation.txt").read_text(encoding="utf-8")
        self.assertIn("COORDINATE FRAME:", sys_text)
        self.assertIn("The table top is at z = 1.5.", sys_text)
        self.assertIn("FRONT CAMERA CALIBRATION: The camera is calibrated.", sys_text)
        self.assertIn("RESPONSE FORMAT:", sys_text)
        self.assertIn("TASK: put the tennis ball on top of the can.", obs_text)
        self.assertIn("CURRENT STATE:", obs_text)
        self.assertIn("WRIST CAMERA CALIBRATION (current pose):", obs_text)

    def test_sft_validator_detects_image_order_warning_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"
            rows = [
                {
                    "messages": [
                        {"role": "user", "content": "<image>\nDescribe cube."},
                        {"role": "assistant", "content": "A cube."},
                    ],
                    "images": ["missing.jpg"],
                },
                {
                    "messages": [
                        {"role": "user", "content": "No image marker"},
                        {"role": "assistant", "content": "ok"},
                    ],
                    "images": ["extra.jpg"],
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            report = validate_sft_jsonl(p, check_files=True)
            self.assertFalse(report.ok)
            self.assertTrue(any("missing image file" in e for e in report.errors))
            self.assertTrue(any("0 <image> markers" in e for e in report.errors))
            self.assertTrue(any("text before images" in w for w in report.warnings))

    def test_rl_task_manifest_loader_and_records(self):
        sample = REPO_ROOT / "examples" / "data" / "rl_tasks_sample.jsonl"
        tasks = load_tasks(sample)
        self.assertEqual(len(tasks), 4)
        records = build_rl_records(tasks)
        self.assertEqual(records[0]["data_source"], "roma")
        self.assertEqual(records[0]["extra_info"]["spec"], "place_cube_on_plate")
        self.assertEqual(records[0]["extra_info"]["max_turns"], 20)

        if importlib.util.find_spec("pyarrow"):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "tasks.parquet"
                count = write_rl_parquet(sample, out)
                self.assertEqual(count, 4)
                self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
