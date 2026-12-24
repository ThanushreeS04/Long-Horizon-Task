import unittest

from agents.mea import Executor
from agents.memory.memory_hook import DECISION, MemoryHook


def contract():
    return {"step_id": "step-1", "goal": "pick a database", "acceptance": [], "depends_on": [],
            "evidence": {}, "last_rejection": "", "rules": "Reply with line 1."}


class DecisionCaptureTests(unittest.TestCase):
    def test_rule_comes_after_the_reply_rules(self):
        c = contract()
        MemoryHook(track_decisions=True).before_step(c, {"id": "step-1"}, {"task_id": "t"})
        prompt = Executor.build_prompt("goal", c, {"id": "step-1"})
        self.assertGreater(prompt.index("DECISION <name>"), prompt.index("Reply with line 1."))

    def test_small_format_differences_are_accepted(self):
        for text in ("DECISION database = sqlite", "- DECISION database = sqlite",
                     "**DECISION** database = sqlite", "Decision: database = sqlite"):
            self.assertEqual(DECISION.findall(text), [("database", "sqlite")], text)

    def test_ordinary_sentences_are_ignored(self):
        self.assertEqual(DECISION.findall("Decision making: cost = the main factor"), [])


if __name__ == "__main__":
    unittest.main()
