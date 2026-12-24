import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.memory import memory_lab
from agents.memory.events import LoggedLLM
from agents.memory.memory_items import ItemStore, Retriever
from agents.memory.runlock import RunLock, TaskLocked


class Fake:
    def complete(self, prompt, **kw):
        return {"text": "ok", "input_tokens": 1, "output_tokens": 1}


class NewFeatureTests(unittest.TestCase):
    def test_newer_value_wins_and_rollback_brings_old_back(self):
        store = ItemStore()
        old = store.add("fact", "db = mysql")
        new = store.add("fact", "db = sqlite")
        r = Retriever(check_conflicts=True)
        self.assertEqual([i.id for _, i in r.rank(store, "db")], [new.id])
        store.retire([new.id])
        self.assertEqual([i.id for _, i in r.rank(store, "db")], [old.id])

    def test_sentence_change_history_and_forget(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "memory_items" / "a.items.json"
            store = ItemStore(path)
            old = store.add("fact", "The db chosen is mysql.")
            new = store.add("fact", "We now use sqlite as the db.")
            store.save()
            data = memory_lab.view(Path(d), "a.items.json", 2000)
            self.assertEqual(data["history"]["db"], ["mysql", "sqlite"])
            self.assertEqual(data["items"][0]["state"], "outdated")
            self.assertTrue(memory_lab.forget(Path(d), "a.items.json", new.id))
            self.assertEqual(memory_lab.view(Path(d), "a.items.json", 2000)["items"][0]["state"], "active")
            self.assertFalse(memory_lab.forget(Path(d), "../x", old.id))

    def test_decay_lowers_an_unused_item(self):
        store = ItemStore()
        old = store.add("fact", "alpha note")
        for n in range(5):
            store.add("fact", f"other {n}")
        score = lambda r: dict((i.id, s) for s, i in r.rank(store, "alpha"))[old.id]
        self.assertLess(score(Retriever(half_life=2)), score(Retriever()))

    def test_second_lock_is_refused_until_release(self):
        with tempfile.TemporaryDirectory() as d:
            first = RunLock(d, "t").acquire()
            with self.assertRaises(TaskLocked):
                RunLock(d, "t").acquire()
            first.release()
            RunLock(d, "t").acquire().release()

    def test_each_call_is_logged(self):
        with tempfile.TemporaryDirectory() as d:
            llm = LoggedLLM(Fake(), Path(d) / "e.jsonl")
            llm.complete("hello")
            llm.complete("again")
            self.assertEqual(len((Path(d) / "e.jsonl").read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
