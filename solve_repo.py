"""Let the agent change a Git repository and verify the change with tests.

  python solve_repo.py --demo --llm gemini
  python solve_repo.py --repo D:\\my_project --goal "Make the failing tests pass" --llm gemini
  (repeat --goal to run several goals in order, sharing memory)
"""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from agents.llm.backends import make_llm
from agents.tools.repo_agent import RepoAgent, git

DATA = Path(__file__).parent / "data"
DEMO = {
    "prices.py": "def total(prices):\n    return 0\n\n\ndef discount(amount, percent):\n    return amount\n",
    "test_prices.py": (
        "import unittest\n\nfrom prices import discount, total\n\n\n"
        "class PriceTests(unittest.TestCase):\n"
        "    def test_total(self):\n        self.assertEqual(total([2, 3, 5]), 10)\n\n"
        "    def test_discount(self):\n        self.assertEqual(discount(200, 10), 180)\n"),
}


def make_demo(folder):
    folder.mkdir(parents=True)
    for name, text in DEMO.items():
        (folder / name).write_text(text, encoding="utf-8")
    git(folder, "init", "-q")
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", "demo with two failing tests")
    return folder


def main():
    ap = argparse.ArgumentParser(description="Change a Git repository and verify with tests.")
    ap.add_argument("--repo")
    ap.add_argument("--goal", action="append", help="repeatable")
    ap.add_argument("--demo", action="store_true", help="use a small repository with a bug")
    ap.add_argument("--llm", choices=["gemini", "ollama", "anthropic"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--attempts", type=int, default=3)
    a = ap.parse_args()
    run = DATA / "repo_runs" / f"{datetime.now():%Y%m%d-%H%M%S}"
    if a.demo:
        a.repo = make_demo(run / "demo_source")
        a.goal = a.goal or ["Make the tests in test_prices.py pass"]
    if not a.repo or not a.goal:
        ap.error("give --repo and --goal, or use --demo")
    if git(a.repo, "status", "--porcelain").strip():
        print("Note: uncommitted changes are not included. The agent works from the last commit.")
    agent = RepoAgent(make_llm(a.llm, a.model), a.repo, run / "work",
                      run / "memory.items.json", attempts=a.attempts,
                      shared_path=DATA / "memory_items" / "shared_lessons.json")
    start = git(agent.work, "rev-parse", "HEAD").strip()
    print("Tests run with:", " ".join(agent.command[1:]))
    report = []
    for n, goal in enumerate(a.goal, 1):
        passed, log = agent.solve(goal, n)
        report += log
        print(f"\nGoal {n}: {'PASSED' if passed else 'FAILED'} after {len(log)} attempt(s): {goal}")
        for entry in log:
            if entry["refused"]:
                print("  Refused:", "; ".join(entry["refused"]))
    patch = git(agent.work, "diff", start, "HEAD")
    (run / "changes.patch").write_text(patch, encoding="utf-8")
    (run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + (patch or "No verified change.\n"))
    print(f"Saved in: {run}\nYour repository was not changed. Review changes.patch before applying it.")


if __name__ == "__main__":
    main()
