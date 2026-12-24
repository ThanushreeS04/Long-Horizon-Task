"""Does the model write DECISION lines on its own during a normal MEA run? (item 4)

  python -m benchmarks.decision_emission --llm gemini
"""
import argparse
import tempfile
from pathlib import Path

from agents.llm.backends import make_llm
from agents.llm_agents import make_plan
from agents.mea import MEAAgent
from agents.memory.memory_hook import MemoryHook

GOAL = "Choose a database, a language and a hosting option for a student attendance app, then plan it"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["mock", "gemini", "ollama"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args()
    llm = make_llm(a.llm, a.model)
    steps, _ = make_plan(llm, GOAL, a.steps)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        hook = MemoryHook(Path(tmp) / "items.json", mode="open", track_decisions=True)
        report = MEAAgent(llm, Path(tmp) / "memory.json", memory_hook=hook).run(
            {"task_id": "d", "goal": GOAL, "success_criteria": [], "steps": steps})
        found = [i for i in hook.store.items.values() if i.kind == "decision"]
        print(f"\nCompleted: {report['completed']}")
        print(f"Steps that recorded a decision: {len({i.step_id for i in found})}/{len(steps)}")
        for item in found:
            print(f"  {item.step_id}  [{item.status}]  {item.text}")


if __name__ == "__main__":
    main()
