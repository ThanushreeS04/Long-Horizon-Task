import json
import tempfile
import unittest
from pathlib import Path

from agents.memory.budget import TieredBudget, context_tier
from agents.memory.durable import make_durable
from agents.llm.backends import MockLLM
from agents.mea import MEAAgent
from agents.memory.memory_hook import MemoryHook
from agents.memory.memory_items import ItemStore
from agents.memory.repo_map import RepoGrounding, mentioned_files
from tests.test_memory_hook import make_task


class MemorySafetyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_damaged_file_is_restored_from_backup(self):
        path = self.dir / "a.items.json"
        store = ItemStore(path)
        store.add("fact", "one")
        store.add("fact", "two")
        path.write_text("{ broken", encoding="utf-8")
        again = ItemStore(path)
        self.assertEqual([i.text for i in again.active()], ["one"])   # the last good copy
        self.assertIn("restored", again.recovered)
        self.assertTrue(list(self.dir.glob("*.corrupt-*")))

    def test_damaged_file_without_backup_starts_empty(self):
        path = self.dir / "a.items.json"
        path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
        self.assertEqual(ItemStore(path).items, {})

    def test_read_only_leaves_the_damaged_file_alone(self):
        path = self.dir / "a.items.json"
        path.write_text("{ broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            ItemStore(path, read_only=True)
        self.assertEqual(path.read_text(encoding="utf-8"), "{ broken")

    def test_rollback_retires_facts_of_undone_steps(self):
        path = self.dir / "s.json"
        task = make_task(6)
        hook = MemoryHook(MemoryHook.default_path(path))
        agent = make_durable(MEAAgent(MockLLM(), path, memory_hook=hook))
        agent.run(task)
        seq = next(s for s, reason, _, _ in agent.memory.checkpoints(task["task_id"]).list()
                   if reason == "verified step-3")
        state = agent.memory.rollback(task["task_id"], seq)
        hook.sync(state)
        live = {i.step_id for i in hook.store.active() if i.kind == "fact"}
        self.assertTrue(live)
        self.assertFalse(live & set(state["pending_step_ids"]))

    def test_no_fact_is_saved_if_the_commit_fails(self):
        path = self.dir / "s.json"
        hook = MemoryHook(MemoryHook.default_path(path))
        agent = MEAAgent(MockLLM(), path, memory_hook=hook)

        def crash(*args):
            raise RuntimeError("crash during commit")

        agent.memory.record_attempt = crash
        with self.assertRaises(RuntimeError):
            agent.run(make_task(6))
        self.assertEqual(hook.store.active(), [])

    def test_fact_goes_stale_when_a_named_file_changes(self):
        (self.dir / "app.py").write_text("x = 1", encoding="utf-8")
        (self.dir / "pp.py").write_text("y = 1", encoding="utf-8")
        ground = RepoGrounding(self.dir)
        hook = MemoryHook(mode="open", grounding=ground, files_of=mentioned_files(ground))
        state = {"task_id": "t", "pending_step_ids": []}
        step = {"id": "step-1", "description": "Read app.py"}
        hook.after_attempt(step, {"message": "x is 1"}, {"verified": True}, state)
        item = hook.store.active()[0]
        self.assertEqual(list(item.files), ["app.py"])
        (self.dir / "app.py").write_text("x = 2", encoding="utf-8")
        hook.before_step({}, {"id": "step-2", "description": "use x"}, state)
        self.assertEqual(item.status, "stale")

    def test_tiers(self):
        self.assertEqual(context_tier(0, 0)[0], 0)
        self.assertEqual(context_tier(1, 0)[0], 1)
        self.assertEqual(context_tier(0, 2)[0], 2)
        self.assertEqual(context_tier(0, 0, pressure=0.8)[0], 2)

    def test_adaptive_budget_is_used_and_logged(self):
        hook = MemoryHook(mode="open", budget_fn=TieredBudget(1000))
        state = {"task_id": "t", "pending_step_ids": ["step-2"]}
        hook.before_step({"attempt": 2}, {"id": "step-2", "description": "x"}, state)
        self.assertEqual((hook.log[0]["budget_chars"], hook.log[0]["tier"]), (700, 1))


if __name__ == "__main__":
    unittest.main()
