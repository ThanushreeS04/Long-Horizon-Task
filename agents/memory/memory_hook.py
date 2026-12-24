"""Opt-in memory hook for MEAAgent: records what each step produced or why it failed, and
adds a short 'memory_context' to the next contract's prompt (never to its evidence).

mode="strict": only lessons and constraints are added. Facts from steps the contract does not
               depend on stay out, because the Auditor flags codes of unrelated steps.
mode="open":   relevant facts from any earlier step are retrieved too (real repo / natural tasks).
"""
import re
from pathlib import Path

from agents.memory.lessons import record_failure_lesson
from agents.memory.memory_items import STALE, ItemStore, Retriever
from agents.memory.memory_trust import sanitize_untrusted


DECISION = re.compile(r"(?m)^[ \t]*DECISION[ \t]+([\w.-]+)[ \t]*=[ \t]*(.+?)[ \t\r]*$")

class MemoryHook:
    def __init__(self, path=None, budget_chars=1200, mode="strict", max_fact_chars=300,
                 grounding=None, files_of=None, retriever=None, budget_fn=None,
                 recall_on_retry=False, track_decisions=False):
        """grounding: optional RepoGrounding. files_of(step, result) -> list of repo-relative
        paths the result depends on. With both, items are bound to file hashes and become
        stale (and are no longer shown) when those files change."""
        if mode not in ("strict", "open"):
            raise ValueError("mode must be 'strict' or 'open'")
        self.grounding, self.files_of = grounding, files_of
        self.store = ItemStore(path)
        # retriever: any object with Retriever's build_context API (e.g. memory_embed.HybridRetriever).
        # budget_fn(contract, step, state) -> chars lets the budget follow the task (see budget.py).
        self.retriever = retriever or Retriever(item_chars=max_fact_chars)
        self.budget_fn = budget_fn
        self.recall_on_retry = recall_on_retry     # bring back dropped items when a step is retried
        self.track_decisions = track_decisions     # a new value replaces the old one of that name
        self.budget, self.mode, self.max_fact = budget_chars, mode, max_fact_chars
        self.last_context = []
        self.injected = 0                  # memory lines added to prompts so far (for benchmarks)
        self.log = []                      # one record per step: budget, items shown and dropped

    @staticmethod
    def default_path(memory_path):
        p = Path(memory_path)
        return p.with_name(p.stem + ".items.json")

    def _mine(self, task_id):
        return [i for i in self.store.active() if i.evidence.get("task") == task_id]

    def sync(self, state):
        """Retire facts and decisions of steps that are pending again (rollback or demotion).
        A decision that a retired one had replaced becomes active again. Lessons are kept."""
        pending = set(state.get("pending_step_ids", []))
        gone = [i for i in self._mine(state["task_id"])
                if i.kind in ("fact", "decision") and i.step_id in pending]
        count = self.store.retire([i.id for i in gone], status="stale")
        restored = 0
        for item in sorted(gone, key=lambda i: -i.seq):
            old = self.store.items.get(item.supersedes) if item.kind == "decision" else None
            while old is not None and old.step_id in pending:
                old = self.store.items.get(old.supersedes)
            if old is not None and old.status == "superseded":
                old.status, restored = "active", restored + 1
        if restored:
            self.store.save()
        return count

    def before_step(self, contract, step, state):
        """Fills contract['memory_context'] (list of strings). Leaves evidence untouched."""
        task_id = state["task_id"]
        replaced = set(state.get("replaced_step_ids", []))
        if replaced:                                  # steps the plan dropped: their facts no longer apply
            self.store.retire([i.id for i in self._mine(task_id) if i.step_id in replaced])
        self.sync(state)
        if self.grounding is not None:
            self.store.refresh_staleness(self.grounding.hash_of)
        allowed = {step["id"], *contract.get("depends_on", [])}
        have = {str(v) for v in contract.get("evidence", {}).values()}
        view = ItemStore()
        for i in self._mine(task_id):
            if i.kind in ("fact", "decision") and (i.text in have or
                                     (self.mode == "strict" and i.step_id not in allowed)):
                continue                            # already shown, or not allowed in strict mode
            if i.kind == "lesson" and self.mode == "strict" and i.step_id != step["id"]:
                continue                            # lessons of other steps may carry their codes
            view.items[i.id] = i
        query = f"{step.get('description', '')} {contract.get('goal', '')}"
        budget = self.budget_fn(contract, step, state) if self.budget_fn else self.budget
        uses = {i.id: i.uses for i in view.items.values()}
        ctx = self.retriever.build_context(view, query, budget, boost_steps={step["id"]})
        lines = [f"[{f['kind']}] {f['text']}" for f in ctx["key_facts"]]
        recalled = []
        if self.recall_on_retry and contract.get("attempt", 1) > 1:
            # dropped ids are in relevance order; add whole items within half a budget extra
            room = budget // 2
            for item_id in ctx.get("recall_ids", []):
                got = self.recall(item_id)
                if not got["ok"]:
                    continue
                line = f"[recalled {got['kind']}] {got['text'][:self.max_fact]}"
                if len(line) <= room and len(recalled) < 3:
                    lines.append(line)
                    recalled.append(item_id)
                    room -= len(line)
        if ctx["older_facts_dropped"] > len(recalled):
            ids = ", ".join(ctx.get("recall_ids", [])[:8])
            ids = ", ".join([i for i in ctx.get("recall_ids", []) if i not in recalled][:8])
            lines.append(f"({ctx['older_facts_dropped'] - len(recalled)} older memory items not shown"
                         + (f"; recall ids: {ids}" if ids else "") + ")")
        if self.track_decisions:
            lines.append("To record or change a decision, write a line: DECISION <name> = <value>")
        self.last_context = lines
        entry = {"step": step["id"], "budget_chars": budget,
                 "shown": [i.id for i in view.items.values() if i.uses > uses[i.id]],
                 "dropped": ctx["older_facts_dropped"] - len(recalled), "recalled": recalled}
        if getattr(self.budget_fn, "last", None):      # TieredBudget also says why
            entry.update(self.budget_fn.last)
        self.log.append(entry)
        self.injected += len(lines)
        if lines:
            contract["memory_context"] = lines
        return lines

    def after_attempt(self, step, result, audit, state):
        task_id = state["task_id"]
        ev = {"task": task_id}
        if audit["verified"]:
            text = result.get("message") or result.get("output") or ""
            if self.track_decisions:
                found = dict(DECISION.findall(result.get("output") or text))
                text = DECISION.sub("", text).strip()     # keep old values out of plain facts
                for name, value in found.items():
                    self._decide(name.lower(), value.strip(), step, result, ev)
            text = text[:self.max_fact]
            if text:
                earlier = [i for i in self._mine(task_id)
                           if i.kind == "fact" and i.step_id == step["id"]]
                self.store.add("fact", text, step_id=step["id"], evidence=ev,
                               importance=0.9 if step.get("final") else 0.5,
                               files=self._hashes(step, result),
                               supersedes=earlier[-1].id if earlier else "")
                if len(earlier) > 1:                   # older duplicates from before the last one
                    self.store.retire([i.id for i in earlier[:-1]])
            return
        output = result.get("output", "")
        hash_of = self.grounding.hash_of if self.grounding is not None else None
        item = record_failure_lesson(self.store, step["id"], step.get("description", step["id"]),
                                     output, hash_of=hash_of)
        if item is None:
            item = self.store.add_lesson(step["id"], step.get("description", step["id"]),
                                         audit.get("reason") or "audit rejected the attempt")
        item.evidence = {**ev, "trust": "tool_output"}
        item.text, _ = sanitize_untrusted(item.text, max_chars=self.max_fact * 2)   # text came from test output
        self.store.save()

    def _decide(self, name, value, step, result, ev):
        """Save a named decision. It replaces the active decision with the same name."""
        old = [i for i in self._mine(ev["task"])
               if i.kind == "decision" and i.evidence.get("key") == name]
        self.store.add("decision", f"DECISION {name} = {value}"[:self.max_fact], step_id=step["id"],
                       evidence={**ev, "key": name}, importance=0.8,
                       files=self._hashes(step, result), supersedes=old[-1].id if old else "")

    def recall(self, item_id, trace_store=None):
        """Fetch one item that did not fit the prompt (ids come from the 'not shown' line).
        Superseded or stale items are withheld with a reason; t-ids go to a TraceStore."""
        if item_id.startswith("t") and trace_store is not None:
            return trace_store.recall(item_id)
        item = self.store.get(item_id) if hasattr(self.store, "get") else self.store.items.get(item_id)
        if item is None:
            return {"ok": False, "reason": "unknown id"}
        if item.status != "active":
            return {"ok": False, "reason": f"item is {item.status}", "kind": item.kind}
        item.uses += 1
        return {"ok": True, "kind": item.kind, "step": item.step_id, "text": item.text}

    def _hashes(self, step, result):
        if self.grounding is None or self.files_of is None:
            return {}
        return {f: self.grounding.hash_of(f) for f in self.files_of(step, result)}
