import json
import tempfile
import unittest
from pathlib import Path

from agents.memory.memory_items import ItemStore, Retriever, tokenize, STALE, SUPERSEDED
from agents.memory.memory_manager import MemoryManager


def make_store(n=60):
    s = ItemStore()
    for i in range(1, n + 1):
        topic = "postgres pricing tier is 25 dollars" if i == 3 else f"generic note number {i} about step work"
        s.add("fact", f"FACT-{i}: {topic} code K{i:03d}", step_id=f"step-{i}")
    return s


class TestMemoryItems(unittest.TestCase):
    def test_tokenize_splits_identifiers(self):
        self.assertEqual(tokenize("parseConfig_file"), ["parse", "config", "file"])

    def test_needle_survives_where_recency_drops_it(self):
        store = make_store()
        ctx = Retriever().build_context(store, "compare postgres pricing", budget_chars=900)
        self.assertLessEqual(sum(len(f"[{f['kind']}] {f['text']}") + 1 for f in ctx["key_facts"]), 900)
        self.assertTrue(any("K003" in f["text"] for f in ctx["key_facts"]))
        self.assertGreater(ctx["older_facts_dropped"], 0)
        # the existing recency-based builder loses the same fact under the same budget
        state = {"goal": "g", "findings": [i.text for i in store.active()], "pending_step_ids": [],
                 "step_history": [], "errors": []}
        old = MemoryManager(Path(tempfile.mkdtemp()) / "x.json").build_bounded_context(state, 900)
        self.assertFalse(any("K003" in f for f in old["key_facts"]))

    def test_supersede_retires_old_item(self):
        s = ItemStore()
        a = s.add("fact", "api base url is http://old")
        s.add("fact", "api base url is http://new", supersedes=a.id)
        self.assertEqual(a.status, SUPERSEDED)
        self.assertEqual(len(s.active()), 1)
        ctx = Retriever().build_context(s, "api base url", 2000)
        self.assertEqual(len(ctx["key_facts"]), 1)
        self.assertIn("new", ctx["key_facts"][0]["text"])

    def test_staleness_when_file_changes(self):
        s = ItemStore()
        s.add("fact", "utils.py defines slugify", files={"utils.py": "h1"})
        s.add("fact", "README mentions install", files={"README.md": "h9"})
        stale = s.refresh_staleness(lambda p: {"utils.py": "h2", "README.md": "h9"}[p])
        self.assertEqual(len(stale), 1)
        self.assertEqual(s.items[stale[0]].status, STALE)

    def test_lessons_and_pinned_constraints_are_kept(self):
        s = make_store(40)
        s.add("constraint", "never edit files under tests/", importance=1.0)
        s.add_lesson("step-7", "regex parser", "it ignored unicode input", "use str.split")
        ctx = Retriever().build_context(s, "parser unicode", 700)
        kinds = [f["kind"] for f in ctx["key_facts"]]
        self.assertIn("constraint", kinds)
        self.assertIn("lesson", kinds)

    def test_dependency_boost(self):
        store = make_store()
        ctx = Retriever().build_context(store, "unrelated words", 600, boost_steps={"step-5"})
        self.assertTrue(any(f["step"] == "step-5" for f in ctx["key_facts"]))

    def test_persistence_roundtrip(self):
        p = Path(tempfile.mkdtemp()) / "items.json"
        s = ItemStore(p)
        a = s.add("decision", "use sqlite", importance=0.9)
        s2 = ItemStore(p)
        self.assertEqual(s2.items[a.id].text, "use sqlite")
        self.assertEqual(s2.add("fact", "x").id, "m2")

    def test_bad_kind_rejected(self):
        with self.assertRaises(ValueError):
            ItemStore().add("gossip", "x")


if __name__ == "__main__":
    unittest.main()
