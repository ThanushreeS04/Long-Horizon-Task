import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import solve
from agents.memory.memory_items import ItemStore


def run_solve(*extra):
    """Run solve.main() on the mock model with all output going to a temp folder."""
    tmp = Path(tempfile.mkdtemp())
    argv = ["solve.py", "Compare two databases and recommend one", "--llm", "mock", "--steps", "8",
            "--out", str(tmp / "guide.md"), *extra]
    buf = io.StringIO()
    with mock.patch.object(solve, "DATA", tmp / "data"), mock.patch.object(solve, "ROOT", tmp), \
            mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
        solve.main()
    return buf.getvalue(), tmp / "data"


class SolveMemoryHookTests(unittest.TestCase):
    def test_flag_runs_the_hook_and_keeps_the_items_file(self):
        out, data = run_solve("--only", "mea", "--memory-hook", "strict", "--interrupt-at", "3")
        self.assertIn("MEMORY HOOK  (strict mode)", out)
        self.assertIn("python memory_inspect.py", out)
        files = list((data / "memory_items").glob("*.items.json"))
        self.assertEqual(len(files), 1)
        facts = [i for i in ItemStore(files[0]).active() if i.kind == "fact"]
        self.assertEqual(len(facts), 8)          # one verified fact per step, across the crash and resume

    def test_open_mode_and_durable_run_work_together(self):
        out, data = run_solve("--only", "mea", "--memory-hook", "open", "--durable", "--interrupt-at", "3")
        self.assertIn("MEMORY HOOK  (open mode)", out)
        self.assertIn("DURABILITY", out)
        self.assertTrue(list((data / "memory_items").glob("*.items.json")))

    def test_without_the_flag_nothing_changes(self):
        out, data = run_solve("--only", "mea")
        self.assertNotIn("MEMORY HOOK", out)
        self.assertFalse((data / "memory_items").exists())

    def test_flag_on_a_non_mea_run_prints_a_note(self):
        out, data = run_solve("--only", "baseline", "--memory-hook", "strict")
        self.assertIn("--memory-hook only affects the MEA agent", out)
        self.assertFalse((data / "memory_items").exists())

    def test_hook_budget_is_passed_through(self):
        run_solve("--only", "mea", "--memory-hook", "open", "--hook-budget", "300")
        self.assertEqual(solve.HOOKS[-1].budget, 300)

    def test_bad_mode_is_rejected(self):
        with mock.patch.object(sys, "argv", ["solve.py", "x", "--memory-hook", "loose"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            solve.main()


if __name__ == "__main__":
    unittest.main()
