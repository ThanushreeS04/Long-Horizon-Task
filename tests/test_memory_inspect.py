import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import memory_inspect as mi
from agents.memory.memory_items import ItemStore


def sample_store(path=None):
    s = ItemStore(path)
    old = s.add("fact", "price is 10 code K001", step_id="step-1", evidence={"task": "t1"})
    s.add("fact", "price is 20 code K001", step_id="step-1", evidence={"task": "t1"}, supersedes=old.id)
    s.add_lesson("step-2", "fix parser", "it ignored unicode").evidence = {"task": "t1"}
    s.add("constraint", "never edit tests", importance=1.0, evidence={"task": "t1"})
    s.add("fact", "other task fact", step_id="step-1", evidence={"task": "t2"})
    s.save()
    return s


def run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mi.main(argv)
    return code, buf.getvalue()


class InspectTests(unittest.TestCase):
    def test_counts_and_sections(self):
        text = mi.render(sample_store().items.values())
        self.assertIn("ACTIVE (4)", text)
        self.assertIn("RETIRED (1)", text)
        self.assertIn("t1, t2", text)
        fact_row = next(l for l in text.splitlines() if l.startswith("fact"))
        self.assertEqual(fact_row.split(), ["fact", "2", "1", "0"])

    def test_lessons_listed_before_facts_and_retired_shows_replacement(self):
        text = mi.render(sample_store().items.values())
        self.assertLess(text.index("LESSON step-2"), text.index("price is 20"))
        self.assertIn("replaced by m2", text)

    def test_task_and_kind_filters(self):
        items = sample_store().items.values()
        only_t2 = mi.render(items, task="t2")
        self.assertIn("other task fact", only_t2)
        self.assertNotIn("price is", only_t2)
        only_lessons = mi.render(items, kind="lesson")
        self.assertIn("LESSON step-2", only_lessons)
        self.assertNotIn("price is", only_lessons)
        self.assertIn("No items match", mi.render(items, task="nope"))

    def test_empty_store(self):
        self.assertIn("holds no items", mi.render([]))

    def test_retired_list_is_capped_unless_all(self):
        s = ItemStore()
        prev = s.add("fact", "v0", step_id="step-1")
        for n in range(1, 15):
            prev = s.add("fact", f"v{n}", step_id="step-1", supersedes=prev.id)
        capped = mi.render(s.items.values())
        self.assertIn("... 6 more (use --all)", capped)
        self.assertNotIn("more (use --all)", mi.render(s.items.values(), show_all=True))

    def test_long_text_is_clipped_and_files_shown(self):
        s = ItemStore()
        s.add("fact", "x" * 500, files={"utils.py": "abc"})
        text = mi.render(s.items.values(), width=40)
        self.assertIn("...", text)
        self.assertIn("files=utils.py", text)

    def test_cli_reads_file_and_does_not_modify_it(self):
        path = Path(tempfile.mkdtemp()) / "run_mea.items.json"
        sample_store(path)
        before = path.read_bytes()
        code, out = run_cli([str(path)])
        self.assertEqual(code, 0)
        self.assertIn("ACTIVE (4)", out)
        self.assertEqual(path.read_bytes(), before)

    def test_cli_missing_and_corrupt_files(self):
        code, out = run_cli(["no_such_file.items.json"])
        self.assertEqual(code, 1)
        self.assertIn("File not found", out)
        bad = Path(tempfile.mkdtemp()) / "bad.items.json"
        bad.write_text("{not json", encoding="utf-8")
        code, out = run_cli([str(bad)])
        self.assertEqual(code, 1)
        self.assertIn("Could not read", out)

    def test_newest_items_file_is_found(self):
        d = Path(tempfile.mkdtemp())
        (d / "sub").mkdir()
        a, b = d / "a.items.json", d / "sub" / "b.items.json"
        a.write_text("[]", encoding="utf-8")
        b.write_text("[]", encoding="utf-8")
        os.utime(a, (1000, 1000))
        os.utime(b, (2000, 2000))
        self.assertEqual(mi.newest_items_file(d), b)
        self.assertIsNone(mi.newest_items_file(Path(tempfile.mkdtemp())))


if __name__ == "__main__":
    unittest.main()
