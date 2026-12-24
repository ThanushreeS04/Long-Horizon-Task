import unittest

from agents.memory.budget import TieredBudget
from agents.memory.memory_hook import MemoryHook


class RecallAndPressureTests(unittest.TestCase):
    def _lines(self, attempt, recall=True):
        hook = MemoryHook(None, budget_chars=300, mode="open", recall_on_retry=recall)
        for n in range(8):
            hook.store.add("fact", f"result {n}: " + "x" * 40, step_id=f"s{n}", evidence={"task": "t"})
        return hook.before_step({"attempt": attempt}, {"id": "s9", "description": "result"},
                                {"task_id": "t", "pending_step_ids": ["s9"]})

    def test_retry_brings_back_dropped_items(self):
        self.assertFalse(any("[recalled" in x for x in self._lines(1)))
        self.assertTrue(any("[recalled" in x for x in self._lines(2)))
        self.assertFalse(any("[recalled" in x for x in self._lines(2, recall=False)))

    def test_token_pressure_shrinks_the_budget(self):
        budget = TieredBudget(1000, token_limit=100)
        budget.tokens_used = lambda: 80
        self.assertEqual(budget({"attempt": 1}, {}, {}), 450)
        self.assertEqual(budget.last["reason"], "token_pressure")


if __name__ == "__main__":
    unittest.main()
