import tempfile
import unittest
from pathlib import Path

from agents.memory.memory_view import render
from benchmarks.memory_features_bench import run_config


class MemoryFeatureTests(unittest.TestCase):
    def run_one(self, **flags):
        with tempfile.TemporaryDirectory() as tmp:
            return run_config("t", flags, 10, 0, 900, tmp)

    def test_switching_a_feature_off_changes_its_column(self):
        full = self.run_one()
        self.assertEqual(full["outdated"], 0)
        self.assertGreater(self.run_one(stale_check=False)["outdated"], 0)
        self.assertGreater(self.run_one(decisions=False)["outdated"], 0)
        self.assertEqual(self.run_one(lessons=False)["lesson"], 0)

    def test_memory_view_without_a_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("no memory items", render(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
