import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from agents.llm.backends import MockLLM
from benchmarks.bench import one_trial

AGENTS = ["baseline", "baseline-window", "memory+criteria", "mea"]


class BenchTrialTests(unittest.TestCase):
    def setUp(self):
        with contextlib.redirect_stdout(io.StringIO()):      # bench prints progress lines
            self.rows = one_trial(MockLLM(), "Compare options, then recommend", 8, 4, 4000,
                                  Path(tempfile.mkdtemp()), "t", AGENTS, window=3)

    def test_window_baseline_forgets_early_facts_and_fails(self):
        row = self.rows["baseline-window"]
        self.assertEqual(row["completed"], 0)
        self.assertLess(row["recall_pct"], 100)
        self.assertIn("failed_report", row)

    def test_crash_costs_only_the_baselines_repeats(self):
        self.assertEqual(self.rows["mea"]["repeated_steps"], 0)
        self.assertEqual(self.rows["memory+criteria"]["repeated_steps"], 0)
        self.assertGreater(self.rows["baseline"]["repeated_steps"], 0)


if __name__ == "__main__":
    unittest.main()
