"""Cross-task memory and consolidation, each off and on. No model needed.

  python -m benchmarks.memory_extra_bench
"""
import tempfile
from pathlib import Path

from agents.memory.memory_hook import MemoryHook


def _contract(goal):
    return {"goal": goal, "depends_on": [], "evidence": {}, "attempt": 1}


def cross_task(on, folder):
    """Task A fails on five things; task B then meets the same five."""
    topics = ["invoice rounding", "date parsing", "login timeout", "file upload", "email header"]
    seen = 0
    for n, topic in enumerate(topics):
        shared = Path(folder) / f"shared{n}.json" if on else None
        a = MemoryHook(mode="open", shared_path=shared)
        a.after_attempt({"id": "step-1", "description": f"fix {topic}"}, {"output": ""},
                        {"verified": False, "reason": f"{topic} test failed"}, {"task_id": "A"})
        b = MemoryHook(mode="open", shared_path=shared)
        lines = b.before_step(_contract(f"fix {topic}"), {"id": "step-1", "description": topic},
                              {"task_id": "B"})
        seen += any("earlier task" in line for line in lines)
    return seen, len(topics)


def consolidation(after, facts=40, budget=900):
    """How many of the early values still reach the prompt after a long task."""
    hook = MemoryHook(mode="open", budget_chars=budget, consolidate_after=after)
    state = {"task_id": "c"}
    for n in range(facts):
        hook.after_attempt({"id": f"step-{n}"}, {"output": f"The value of item {n} is {5000 + n}."},
                           {"verified": True}, state)
    text = "\n".join(hook.before_step(_contract("list the value of each item"),
                                      {"id": "ask", "description": "item values"}, state))
    return sum(str(5000 + n) in text for n in range(facts)), facts


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for on in (False, True):
            got, of = cross_task(on, Path(tmp) / str(on))
            print(f"cross-task {'on ' if on else 'off'}   earlier lesson in prompt: {got}/{of}")
    for after in (0, 5):
        got, of = consolidation(after)
        print(f"consolidate {'on ' if after else 'off'}  values in prompt: {got}/{of}")


if __name__ == "__main__":
    main()
