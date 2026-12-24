import tempfile
import unittest
from pathlib import Path

from agents.llm.backends import MockLLM
from agents.llm_agents import make_plan
from agents.roles.manager import Manager
from agents.mea import Executor, MEAAgent
from agents.memory.memory_hook import MemoryHook
from agents.memory.memory_items import ItemStore, SUPERSEDED, STALE
from agents.memory.repo_map import RepoGrounding
from agents.workflow import add_dependencies

GOAL = "Compare options, then write a recommendation"


def make_task(n):
    steps, _ = make_plan(MockLLM(), GOAL, n)
    return {"task_id": "t", "goal": GOAL, "success_criteria": [], "steps": add_dependencies(steps)}


def tmp():
    return Path(tempfile.mkdtemp()) / "m.json"


class FlakyLLM(MockLLM):
    def __init__(self, index, times):
        self.index, self.times, self.prompts = index, times, []

    def complete(self, prompt, kind="step", max_tokens=500, meta=None):
        self.prompts.append(prompt)
        if meta and meta.get("index") == self.index and kind == "step" and self.times > 0:
            self.times -= 1
            return {"text": "I could not do it.", "input_tokens": 1, "output_tokens": 1}
        return super().complete(prompt, kind, max_tokens, meta)


class HookTests(unittest.TestCase):
    def test_run_completes_and_records_facts(self):
        path = tmp()
        hook = MemoryHook(MemoryHook.default_path(path))
        rep = MEAAgent(MockLLM(), path, memory_hook=hook).run(make_task(8))
        self.assertTrue(rep["completed"])
        self.assertEqual(rep["integrity_events"], [])
        facts = [i for i in hook.store.active() if i.kind == "fact"]
        self.assertEqual(len(facts), 8)
        self.assertTrue(MemoryHook.default_path(path).exists())

    def test_retry_prompt_contains_the_lesson(self):
        llm = FlakyLLM(index=1, times=1)
        path = tmp()
        hook = MemoryHook(MemoryHook.default_path(path))
        rep = MEAAgent(llm, path, replan=False, memory_hook=hook).run(make_task(6))
        self.assertTrue(rep["completed"])
        with_lesson = [p for p in llm.prompts if "Relevant memory" in p and "LESSON step-1" in p]
        self.assertEqual(len(with_lesson), 1)
        self.assertEqual(len([i for i in hook.store.active() if i.kind == "lesson"]), 1)

    def test_without_hook_prompt_has_no_memory_section(self):
        llm = FlakyLLM(index=1, times=1)
        MEAAgent(llm, tmp(), replan=False).run(make_task(6))
        self.assertFalse(any("Relevant memory" in p for p in llm.prompts))

    def test_strict_mode_keeps_unrelated_facts_out(self):
        state = {"task_id": "t"}
        hook = MemoryHook(mode="strict")
        ok = {"verified": True}
        for n in (1, 2, 3):
            hook.after_attempt({"id": f"step-{n}"}, {"message": f"FACT-{n}: x code K{n}"}, ok, state)
        contract = {"goal": "g", "depends_on": ["step-1"], "evidence": {}}
        lines = hook.before_step(contract, {"id": "step-4", "description": "x"}, state)
        self.assertTrue(any("K1" in l for l in lines))
        self.assertFalse(any("K2" in l or "K3" in l for l in lines))

    def test_open_mode_retrieves_relevant_facts_from_any_step(self):
        state = {"task_id": "t"}
        hook = MemoryHook(mode="open", budget_chars=500)
        ok = {"verified": True}
        for n in range(1, 30):
            txt = "postgres pricing code K003" if n == 3 else f"filler note {n}"
            hook.after_attempt({"id": f"step-{n}"}, {"message": txt}, ok, state)
        contract = {"goal": "compare postgres pricing", "depends_on": [], "evidence": {}}
        lines = hook.before_step(contract, {"id": "step-30", "description": "postgres pricing"}, state)
        self.assertTrue(any("K003" in l for l in lines))

    def test_facts_already_in_evidence_are_not_repeated(self):
        state = {"task_id": "t"}
        hook = MemoryHook(mode="open")
        hook.after_attempt({"id": "step-1"}, {"message": "FACT-1 alpha"}, {"verified": True}, state)
        contract = {"goal": "g", "depends_on": ["step-1"], "evidence": {"step-1": "FACT-1 alpha"}}
        self.assertEqual(hook.before_step(contract, {"id": "step-2", "description": "d"}, state), [])
        self.assertNotIn("memory_context", contract)

    def test_memory_is_per_task(self):
        hook = MemoryHook(mode="open")
        hook.after_attempt({"id": "step-1"}, {"message": "secret of task A"}, {"verified": True}, {"task_id": "A"})
        contract = {"goal": "secret", "depends_on": [], "evidence": {}}
        self.assertEqual(hook.before_step(contract, {"id": "s", "description": "secret"}, {"task_id": "B"}), [])

    def test_pytest_failure_becomes_specific_lesson(self):
        out = ("E   AssertionError: assert 1 == 2\nu.py:3: AssertionError\n"
               "FAILED tests/test_u.py::test_a - AssertionError: assert 1 == 2\n")
        hook = MemoryHook()
        hook.after_attempt({"id": "step-2", "description": "fix u"}, {"output": out},
                           {"verified": False, "reason": "tests failed"}, {"task_id": "t"})
        lesson = [i for i in hook.store.active() if i.kind == "lesson"][0]
        self.assertIn("test_u.py::test_a", lesson.text)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            MemoryHook(mode="loose")


PYTEST_OUT = ("E   AssertionError: assert 1 == 2\nutils.py:3: AssertionError\n"
              "FAILED tests/test_u.py::test_a - AssertionError: assert 1 == 2\n")


def make_repo():
    d = Path(tempfile.mkdtemp())
    (d / "utils.py").write_text("def f():\n    return 1\n")
    return d


class LifecycleTests(unittest.TestCase):
    def test_reverified_step_supersedes_its_old_fact(self):
        state, hook = {"task_id": "t"}, MemoryHook(mode="open")
        ok = {"verified": True}
        hook.after_attempt({"id": "step-1"}, {"message": "price is 10"}, ok, state)
        hook.after_attempt({"id": "step-1"}, {"message": "price is 20"}, ok, state)
        hook.after_attempt({"id": "step-1"}, {"message": "price is 30"}, ok, state)
        facts = [i for i in hook.store.items.values() if i.kind == "fact"]
        self.assertEqual([i.status for i in facts], [SUPERSEDED, SUPERSEDED, "active"])
        contract = {"goal": "price", "depends_on": [], "evidence": {}}
        lines = hook.before_step(contract, {"id": "step-2", "description": "price"}, state)
        self.assertEqual(len(lines), 1)
        self.assertIn("30", lines[0])

    def test_replaced_steps_lose_their_facts(self):
        state, hook = {"task_id": "t"}, MemoryHook(mode="open")
        hook.after_attempt({"id": "step-1"}, {"message": "old plan result"}, {"verified": True}, state)
        state["replaced_step_ids"] = ["step-1"]
        contract = {"goal": "result", "depends_on": [], "evidence": {}}
        self.assertEqual(hook.before_step(contract, {"id": "step-2", "description": "result"}, state), [])
        self.assertEqual(hook.store.items["m1"].status, SUPERSEDED)

    def test_fact_goes_stale_when_its_file_changes(self):
        d = make_repo()
        hook = MemoryHook(mode="open", grounding=RepoGrounding(d),
                          files_of=lambda step, result: ["utils.py"])
        state = {"task_id": "t"}
        hook.after_attempt({"id": "step-1"}, {"message": "f returns 1"}, {"verified": True}, state)
        contract = {"goal": "f returns", "depends_on": [], "evidence": {}}
        step = {"id": "step-2", "description": "f returns"}
        self.assertEqual(len(hook.before_step(dict(contract), step, state)), 1)
        (d / "utils.py").write_text("def f():\n    return 2\n")
        self.assertEqual(hook.before_step(dict(contract), step, state), [])
        self.assertEqual(hook.store.items["m1"].status, STALE)

    def test_lesson_is_not_stale_at_creation_and_goes_stale_on_change(self):
        d = make_repo()
        hook = MemoryHook(mode="strict", grounding=RepoGrounding(d))
        state = {"task_id": "t"}
        hook.after_attempt({"id": "step-2", "description": "fix f"}, {"output": PYTEST_OUT},
                           {"verified": False, "reason": "tests failed"}, state)
        step = {"id": "step-2", "description": "fix f"}
        contract = {"goal": "fix f", "depends_on": [], "evidence": {}}
        self.assertEqual(len(hook.before_step(dict(contract), step, state)), 1)   # regression: was stale at once
        (d / "utils.py").write_text("def f():\n    return 3\n")
        self.assertEqual(hook.before_step(dict(contract), step, state), [])

    def test_without_grounding_nothing_goes_stale(self):
        hook = MemoryHook(mode="strict")
        state = {"task_id": "t"}
        hook.after_attempt({"id": "step-2", "description": "fix f"}, {"output": PYTEST_OUT},
                           {"verified": False, "reason": "x"}, state)
        lesson = next(iter(hook.store.items.values()))
        self.assertEqual(lesson.files, {})
        contract = {"goal": "fix f", "depends_on": [], "evidence": {}}
        self.assertEqual(len(hook.before_step(contract, {"id": "step-2", "description": "fix f"}, state)), 1)

    def test_retire_only_touches_active_items(self):
        s = ItemStore()
        a = s.add("fact", "a")
        s.add("fact", "b")
        self.assertEqual(s.retire([a.id, "nope"]), 1)
        self.assertEqual(s.retire([a.id]), 0)
        self.assertEqual(len(s.active()), 1)


if __name__ == "__main__":
    unittest.main()
