import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.llm.backends import MockLLM
from agents.llm_agents import make_plan
from agents.roles.sandbox_auditor import SandboxAuditor, extract_code, run_python_sandboxed
from agents.workflow import add_dependencies

GOAL = "Compare options, then write a recommendation"
GOOD = "def add(a, b):\n    return a + b\n"


class RunnerTests(unittest.TestCase):
    def test_good_code_passes_its_tests(self):
        r = run_python_sandboxed(GOOD, "assert add(2, 3) == 5")
        self.assertTrue(r["ok"], r)

    def test_wrong_logic_fails_its_tests(self):
        r = run_python_sandboxed("def add(a, b):\n    return a * b\n", "assert add(2, 3) == 5")
        self.assertFalse(r["ok"])
        self.assertIn("AssertionError", r["stderr"])

    def test_syntax_error_is_caught_before_running(self):
        r = run_python_sandboxed("def add(a, b) return a + b")
        self.assertEqual(r["stage"], "syntax")

    def test_infinite_loop_is_killed(self):
        r = run_python_sandboxed("while True:\n    pass", timeout=1)
        self.assertEqual(r["stage"], "timeout")

    def test_network_and_shell_are_blocked(self):
        for code in ("import socket; socket.create_connection(('example.com', 80))",
                     "import os; os.system('echo hi')",
                     "import subprocess; subprocess.Popen(['echo', 'hi'])"):
            r = run_python_sandboxed(code)
            self.assertFalse(r["ok"], code)
            self.assertIn("disabled in the sandbox", r["stderr"])

    def test_secrets_in_the_parent_environment_do_not_reach_the_child(self):
        import os
        os.environ["LH_TEST_SECRET"] = "s3cret"
        try:
            r = run_python_sandboxed("import os\nassert 'LH_TEST_SECRET' not in os.environ")
            self.assertTrue(r["ok"], r)
        finally:
            del os.environ["LH_TEST_SECRET"]

    def test_extract_code(self):
        self.assertEqual(extract_code("hi\n```python\nx = 1\n```\nbye"), "x = 1")
        self.assertEqual(extract_code("no code here"), "")


class AuditorTests(unittest.TestCase):
    def audit(self, text, tests=None, **kw):
        steps = add_dependencies(make_plan(MockLLM(), GOAL, 4)[0])
        step = dict(steps[1])
        if tests:
            step["tests"] = tests
        contract = {"step_id": step["id"], "goal": "g", "acceptance": [], "depends_on": [],
                    "evidence": {}, "attempt": 1, "last_rejection": None, "final": False}
        state = {"plan": steps, "pending_step_ids": [], "step_history": [], "errors": [], "findings": []}
        out = f"FACT-2: {step['code']} done.\n{text}\n" + "padding " * 20
        return SandboxAuditor(**kw).audit(contract, step, {"output": out}, state)

    def test_prose_only_step_is_untouched(self):
        self.assertTrue(self.audit("Just a plain description of the work.")["verified"])

    def test_correct_code_is_verified(self):
        res = self.audit(f"```python\n{GOOD}```", ["assert add(2, 3) == 5"])
        self.assertTrue(res["verified"], res["reason"])
        self.assertTrue(res["evidence"]["sandbox"]["ok"])

    def test_plausible_but_wrong_code_is_rejected_with_reason(self):
        res = self.audit("```python\ndef add(a, b):\n    return a * b\n```", ["assert add(2, 3) == 5"])
        self.assertFalse(res["verified"])
        self.assertIn("failed its tests", res["reason"])

    def test_tests_without_code_are_rejected(self):
        res = self.audit("I added the numbers, trust me.", ["assert add(2, 3) == 5"])
        self.assertFalse(res["verified"])

    def test_require_tests_rejects_code_less_steps(self):
        self.assertFalse(self.audit("prose only", require_tests=True)["verified"])


if __name__ == "__main__":
    unittest.main()