import tempfile
import unittest
from pathlib import Path

from agents.memory.budget import adaptive_budget_chars, count_tokens
from agents.memory.lessons import summarize_pytest_failure, record_failure_lesson
from agents.memory.memory_items import ItemStore
from agents.memory.repo_map import RepoGrounding
from agents.memory.trace_store import TraceStore

PYTEST_OUT = """\
tests/test_slug.py:5: in test_unicode
    assert slugify("Café") == "cafe"
E   AssertionError: assert 'caf' == 'cafe'
utils.py:12: AssertionError
FAILED tests/test_slug.py::test_unicode - AssertionError: assert 'caf' == 'cafe'
"""


def make_repo():
    d = Path(tempfile.mkdtemp())
    (d / "utils.py").write_text("def slugify(text, sep):\n    return text\nclass Cache:\n    def get(self, k): pass\n")
    (d / "db.py").write_text("def connect(url):\n    pass\n")
    (d / ".git").mkdir()
    (d / ".git" / "x.py").write_text("def hidden(): pass\n")
    return d


class TestExtras(unittest.TestCase):
    def test_symbols_and_skip_dirs(self):
        g = RepoGrounding(make_repo())
        self.assertIn("def slugify(text, sep)", g.symbols("utils.py"))
        self.assertIn("Cache.get(self, k)", g.symbols("utils.py"))
        self.assertNotIn("hidden", g.repo_map(2000))

    def test_localize_and_map_query(self):
        g = RepoGrounding(make_repo())
        self.assertEqual(g.localize("fix slugify of text")[0], "utils.py")
        self.assertTrue(g.repo_map(2000, query="database connect").startswith("db.py"))

    def test_staleness_via_repo_hash(self):
        d = make_repo()
        g = RepoGrounding(d)
        s = ItemStore()
        s.add("fact", "slugify returns text unchanged", files={"utils.py": g.hash_of("utils.py")})
        self.assertEqual(s.refresh_staleness(g.hash_of), [])
        (d / "utils.py").write_text("def slugify(text, sep):\n    return text.lower()\n")
        self.assertEqual(len(s.refresh_staleness(g.hash_of)), 1)

    def test_trace_store_offload_recall_and_stale(self):
        d = make_repo()
        g = RepoGrounding(d)
        ts = TraceStore(Path(tempfile.mkdtemp()), g, keep_chars=60)
        a = ts.offload("test_output", "x" * 500, step_id="step-2", files=["utils.py"])
        self.assertLess(len(a["preview"]), 100)
        self.assertTrue(ts.recall(a["id"])["ok"])
        (d / "utils.py").write_text("changed\n")
        r = ts.recall(a["id"])
        self.assertFalse(r["ok"])
        self.assertIn("stale", r["reason"])
        self.assertFalse(ts.recall("t99")["ok"])

    def test_trace_store_persists_index(self):
        p = Path(tempfile.mkdtemp())
        TraceStore(p).offload("diff", "abc")
        self.assertIn("t1", TraceStore(p).index)

    def test_pytest_summary_and_lesson(self):
        s = summarize_pytest_failure(PYTEST_OUT)
        self.assertEqual(s["tests"], ["tests/test_slug.py::test_unicode"])
        self.assertIn("AssertionError: assert 'caf' == 'cafe'", s["errors"])
        self.assertEqual(s["files"], ["utils.py"])
        store = ItemStore()
        item = record_failure_lesson(store, "step-3", "slugify fix", PYTEST_OUT, "normalise NFKD first")
        self.assertEqual(item.kind, "lesson")
        self.assertIn("normalise NFKD", item.text)
        self.assertIsNone(record_failure_lesson(store, "step-4", "x", "all good"))

    def test_budget_and_token_provenance(self):
        small = adaptive_budget_chars(4096, 2, 3000)
        big = adaptive_budget_chars(32768, 40, 3000)
        self.assertGreaterEqual(small, 800)
        self.assertGreater(big, small)
        self.assertEqual(count_tokens("abcd" * 10, 77), (77, "provider_reported"))
        self.assertEqual(count_tokens("abcd" * 10), (10, "estimated"))


if __name__ == "__main__":
    unittest.main()
