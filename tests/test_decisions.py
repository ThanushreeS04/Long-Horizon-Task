import unittest

from agents.memory.memory_hook import MemoryHook


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.hook = MemoryHook(None, mode="open", track_decisions=True)
        self.state = {"task_id": "t", "pending_step_ids": []}

    def save(self, step, output):
        self.hook.after_attempt({"id": step}, {"output": output}, {"verified": True}, self.state)

    def texts(self):
        return [i.text for i in self.hook.store.active()]

    def test_new_value_replaces_old_one(self):
        self.save("s1", "Chose storage.\nDECISION database = sqlite")
        self.save("s2", "DECISION database = postgres")
        self.assertEqual(self.texts(), ["Chose storage.", "DECISION database = postgres"])

    def test_rollback_brings_the_old_decision_back(self):
        self.save("s1", "DECISION database = sqlite")
        self.save("s2", "DECISION database = postgres")
        self.state["pending_step_ids"] = ["s2"]
        self.hook.sync(self.state)
        self.assertEqual(self.texts(), ["DECISION database = sqlite"])


if __name__ == "__main__":
    unittest.main()
