import tempfile
import unittest

from benchmarks.stale_memory_bench import classify, run_case


class StaleMemoryBenchTests(unittest.TestCase):
    def old_count(self, scenario, protected):
        with tempfile.TemporaryDirectory() as tmp:
            return sum(r["old_in_prompt"] for r in run_case(scenario, protected, 0, tmp))

    def test_file_edit_is_caught_only_with_stale_check(self):
        self.assertEqual(self.old_count("file_edit", False), 3)
        self.assertEqual(self.old_count("file_edit", True), 0)

    def test_rollback_is_caught_only_with_retiring(self):
        self.assertEqual(self.old_count("rollback", False), 3)
        self.assertEqual(self.old_count("rollback", True), 0)

    def test_reversal_is_replaced_only_with_decision_tracking(self):
        self.assertEqual(self.old_count("reversal", False), 3)
        self.assertEqual(self.old_count("reversal", True), 0)

    def test_replies_are_classified(self):
        self.assertEqual(classify("1234", 1234, 5678), "old")
        self.assertEqual(classify("It is 5,678.", 1234, 5678), "new")
        self.assertEqual(classify("UNKNOWN", 1234, 5678), "unknown")
        self.assertEqual(classify("1234 or 5678", 1234, 5678), "unclear")


if __name__ == "__main__":
    unittest.main()
