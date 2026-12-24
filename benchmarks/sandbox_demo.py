"""Viva demo: the default auditor accepts plausible-but-wrong code, the sandbox auditor does not.

    python -m benchmarks.sandbox_demo
"""
import sys

from agents.tools.content_checks import ContentAuditor
from agents.llm.backends import MockLLM
from agents.llm_agents import make_plan
from agents.roles.sandbox_auditor import SandboxAuditor
from agents.workflow import add_dependencies

GOAL = "Compare options, then write a recommendation"
TESTS = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]
CASES = [
    ("correct add()",        "def add(a, b):\n    return a + b"),
    ("wrong logic (a * b)",  "def add(a, b):\n    return a * b"),
    ("syntax error",         "def add(a, b)\n    return a + b"),
    ("infinite loop",        "def add(a, b):\n    while True:\n        pass"),
    ("tries to use network", "import socket\nsocket.create_connection(('example.com', 80))\n"
                             "def add(a, b):\n    return a + b"),
]


def audit(auditor, code):
    steps = add_dependencies(make_plan(MockLLM(), GOAL, 4)[0])
    step = dict(steps[1], tests=TESTS)
    contract = {"step_id": step["id"], "goal": "g", "acceptance": [], "depends_on": [],
                "evidence": {}, "attempt": 1, "last_rejection": None, "final": False}
    state = {"plan": steps, "pending_step_ids": [], "step_history": [], "errors": [], "findings": []}
    out = f"FACT-2: {step['code']} implemented add().\n```python\n{code}\n```\n" + "notes " * 20
    return auditor.audit(contract, step, {"output": out}, state)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rules, sandbox = ContentAuditor("python"), SandboxAuditor("python", timeout=2)
    print(f"{'Case':<24}{'Rule auditor':<16}{'Sandbox auditor':<18}Reason")
    print("-" * 100)
    for name, code in CASES:
        a, b = audit(rules, code), audit(sandbox, code)
        print(f"{name:<24}{'ACCEPT' if a['verified'] else 'reject':<16}"
              f"{'ACCEPT' if b['verified'] else 'reject':<18}{'' if b['verified'] else b['reason'][:60]}")
    print("\nThe rule auditor checks format only; the sandbox auditor checks behaviour.")


if __name__ == "__main__":
    main()