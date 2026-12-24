import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agents.tools.repo_agent import RepoAgent, git, refusal, run_tests
from solve_repo import make_demo

GOOD = ("FILE: prices.py\n```python\ndef total(prices):\n    return sum(prices)\n\n\n"
        "def discount(amount, percent):\n    return amount - amount * percent // 100\n```\n"
        "SUMMARY: fixed both functions")
BAD = "FILE: prices.py\n```python\ndef total(prices):\n    return 1\n```\nSUMMARY: guess"
COMMAND = [sys.executable, "-m", "unittest", "discover"]


class Script:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return {"text": self.replies.pop(0)}


class RepoAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = make_demo(self.root / "source")

    def agent(self, llm, **kwargs):
        return RepoAgent(llm, self.source, self.root / "work", self.root / "items.json",
                         test_command=COMMAND, **kwargs)

    def test_failure_is_undone_remembered_and_then_fixed(self):
        llm = Script(BAD, GOOD)
        agent = self.agent(llm)
        passed, log = agent.solve("Make the price tests pass")
        self.assertTrue(passed)
        self.assertEqual([e["passed"] for e in log], [False, True])
        self.assertIn("Memory from earlier work", llm.prompts[1])
        self.assertIn("return sum", (agent.work / "prices.py").read_text())

    def test_the_original_repository_is_not_changed(self):
        self.agent(Script(GOOD)).solve("Make the price tests pass")
        self.assertIn("return 0", (self.source / "prices.py").read_text())
        self.assertEqual(git(self.source, "status", "--porcelain").strip(), "")

    def test_nothing_is_committed_when_tests_fail(self):
        agent = self.agent(Script(BAD), attempts=1)
        self.assertFalse(agent.solve("Make the price tests pass")[0])
        self.assertIn("return 0", (agent.work / "prices.py").read_text())

    def test_tests_and_outside_paths_cannot_be_written(self):
        for name in ("test_prices.py", "tests/x.py", "Conftest.py", "../x.py", "/x.py",
                     ".git/hooks/x.py", "run.bat", "C:/x.py"):
            self.assertIsNotNone(refusal(self.source, name), name)
        self.assertIsNone(refusal(self.source, "pkg/prices.py"))

    def test_api_keys_are_hidden_from_the_tests(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "secret"}):
            code = "import os,sys; sys.exit('GEMINI_API_KEY' in os.environ)"
            self.assertTrue(run_tests(self.source, [sys.executable, "-c", code])[0])


if __name__ == "__main__":
    unittest.main()
