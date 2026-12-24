import tempfile
import unittest
from pathlib import Path

from agents.memory.memory_hook import MemoryHook
from benchmarks.memory_extra_bench import consolidation, cross_task

OK = {"verified": True}


def ask(hook, state, goal="item values"):
    contract = {"goal": goal, "depends_on": [], "evidence": {}, "attempt": 1}
    return hook.before_step(contract, {"id": "ask", "description": goal}, state)


def fill(hook, state, count):
    for n in range(count):
        hook.after_attempt({"id": f"step-{n}"}, {"output": f"The value of item {n} is {5000 + n}."},
                           OK, state)


class MemoryAdditionTests(unittest.TestCase):
    def test_item_text_stays_within_budget(self):
        hook = MemoryHook(mode="open", budget_chars=600)
        state = {"task_id": "t"}
        fill(hook, state, 60)
        self.assertLessEqual(sum(len(x) + 1 for x in ask(hook, state)), 600)

    def test_lessons_reach_a_later_task_only_when_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(cross_task(False, Path(tmp) / "off")[0], 0)
            self.assertEqual(cross_task(True, Path(tmp) / "on")[0], 5)

    def test_lessons_stay_inside_their_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp) / "s.json"
            a = MemoryHook(shared_path=shared)
            a.repo_key = "one"
            a.after_attempt({"id": "s1", "description": "parse dates"}, {"output": ""},
                            {"verified": False, "reason": "bad"}, {"task_id": "A"})
            b = MemoryHook(mode="open", shared_path=shared)
            b.repo_key = "two"
            self.assertEqual(ask(b, {"task_id": "B"}, "parse dates"), [])

    def test_consolidation_keeps_more_values(self):
        self.assertGreater(consolidation(5)[0], consolidation(0)[0])

    def test_rollback_undoes_a_summary(self):
        hook = MemoryHook(mode="open", consolidate_after=2)
        state = {"task_id": "t", "pending_step_ids": []}
        fill(hook, state, 8)
        state["pending_step_ids"] = ["step-0"]
        self.assertNotIn("5000", "\n".join(ask(hook, state)))
        self.assertIn("5001", "\n".join(ask(hook, state)))

    def test_only_offered_ids_can_be_recalled(self):
        hook = MemoryHook(mode="open", budget_chars=300, recall_on_request=True)
        state = {"task_id": "t"}
        fill(hook, state, 20)
        ask(hook, state)
        wanted = next(iter(hook.offered))
        self.assertEqual(len(hook.requested(f"RECALL {wanted}")), 1)
        self.assertEqual(hook.requested("RECALL m999"), [])

    def test_log_says_why(self):
        hook = MemoryHook(mode="open", budget_chars=300)
        state = {"task_id": "t"}
        fill(hook, state, 20)
        ask(hook, state)
        results = {w["result"] for w in hook.log[-1]["why"]}
        self.assertEqual(results, {"shown", "did not fit the budget"})


if __name__ == "__main__":
    unittest.main()
