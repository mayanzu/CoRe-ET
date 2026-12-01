import json
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest
from etecb.demo import run_demo


ROOT = Path(__file__).resolve().parents[1]


class DemoTests(unittest.TestCase):
    def test_demo_preserves_remote_information_boundary(self):
        with (ROOT / "configs/demo.toml").open("rb") as stream:
            result = run_demo(tomllib.load(stream))
        self.assertFalse(result["baseline_integrated"])
        self.assertTrue(result["delivered_under_ideal_demo_link"])
        self.assertEqual(result["route"]["action"], "TX-CH")
        self.assertEqual(result["remote_report_sequence_still"], 0)
        self.assertLess(result["remote_bill_counter_j"], result["source_actual_bill_j"])
        self.assertGreater(result["relay_outstanding_hold_j"], 0)

    def test_command_line_demo_outputs_parseable_labeled_json(self):
        completed = subprocess.run([sys.executable, "-B", "-m", "etecb.demo"],
                                   cwd=ROOT, capture_output=True, text=True, check=True)
        result = json.loads(completed.stdout)
        self.assertIn("synthetic mechanism demo", result["mode"])


if __name__ == "__main__":
    unittest.main()
