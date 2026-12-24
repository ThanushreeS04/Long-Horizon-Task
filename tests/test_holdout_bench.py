import tempfile
import unittest
from pathlib import Path

from benchmarks.holdout_bench import run


class HoldoutBenchTests(unittest.TestCase):
    def test_both_packings_run_on_the_same_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = run("old", 20, 900, 0, Path(tmp) / "a")
            new = run("current", 20, 900, 0, Path(tmp) / "b")
        self.assertEqual(old["needed"], new["needed"])
        self.assertEqual(new["outdated"], 0)


if __name__ == "__main__":
    unittest.main()
