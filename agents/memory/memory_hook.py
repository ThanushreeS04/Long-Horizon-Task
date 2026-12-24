"""Opt-in memory hook for MEAAgent: records what each step produced or why it failed, and
adds a short 'memory_context' to the next contract's prompt (never to its evidence).

mode="strict": only lessons and constraints are added. Facts from steps the contract does not
               depend on stay out, because the Auditor flags codes of unrelated steps.
mode="open":   relevant facts from any earlier step are retrieved too (real repo / natural tasks).
"""
import re
from dataclasses import replace
from pathlib import Path

from agents.memory.lessons import record_failure_lesson
from agents.memory.memory_items import STALE, ItemStore, Retriever, bm25_scores
from agents.memory.memory_trust import sanitize_untrusted


DECISION = re.compile(r"(?m)^[ \t>*-]*(?:DECISION|Decision)\*{0,2}:?\*{0,2}[ \t]+([\w.-]+)"
                      r"[ \t]*=[ \t]*(.+?)[ \t*\r]*$")     # tolerates bullets, bold and 'Decision:'
DECISION_RULE = ("If this step settles a choice, or changes an earlier one, add it as an extra last "
                 "line in exactly this form: DECISION <name> = <value> "
                 "(for example: DECISION database = sqlite).")
REQUEST = re.compile(r"(?m)^[ \t]*RECALL[ \t]+([ms]\d+)[ \t\r]*$")
FILLER = re.compile(r"\b(the|a|an|is|are|was|were|of|that|this)\b ?", re.I)
FOOTER_CHARS = 150          # room kept for the 'not shown' line


class MemoryHook:
    def __init__(self, path=None, budget_chars=1200, mode="strict", max_fact_chars=300,
                 grounding=None, files_of=None, retriever=None, budget_fn=None,
                 recall_on_retry=False, track_decisions=False,
                 shared_path=None, recall_on_request=False, consolidate_after=0,
                 half_life=0, check_conflicts=False):
        """grounding: optional RepoGrounding. files_of(step, result) -> list of repo-relative
        paths the result depends on. With both, items are bound to file hashes and become
        stale (and are no longer shown) when those files change."""
        if mode not in ("strict", "open"):
            raise ValueError("mode must be 'strict' or 'open'")
        self.grounding, self.files_of = grounding, files_of
        self.store = ItemStore(path)
        # retriever: any object with Retriever's build_context API (e.g. memory_embed.HybridRetriever).
        # budget_fn(contract, step, state) -> chars lets the budget follow the task (see budget.py).
        self.retriever = retriever or Retriever(item_chars=max_fact_chars, half_life=half_life,
                                                check_conflicts=check_conflicts)
        self.budget_fn = budget_fn
        self.recall_on_retry = recall_on_retry     # bring back dropped items when a step is retried
        self.track_decisions = track_decisions     # a new value replaces the old one of that name
        # shared_path: lessons kept across tasks, only reused for the same repository
        self.shared = ItemStore(shared_path) if shared_path else None
        self.repo_key = str(grounding.root) if grounding is not None and hasattr(grounding, "root") else ""
        self.recall_on_request = recall_on_request   # the model may write 'RECALL <id>'
        self.consolidate_after = consolidate_after   # merge old facts beyond this many (0 = off)
        self.offered = {}                            # id -> item that did not fit the last prompt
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
        for summary in self._mine(state["task_id"]):     # a merged summary with a pending source
            sources = [self.store.items.get(s) for s in summary.evidence.get("sources", [])]
            if any(s is not None and s.step_id in pending for s in sources):
                self.store.retire([summary.id], status="stale")
                for s in sources:
                    if s is not None and s.status == "superseded" and s.step_id not in pending:
                        s.status = "active"
                self.store.retire([s.id for s in sources if s is not None and s.step_id in pending],
                                  status="stale")
                self.store.save()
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
        for i in self._from_earlier_tasks(task_id, query):
            view.items[i.id] = i
        budget = self.budget_fn(contract, step, state) if self.budget_fn else self.budget
        uses = {i.id: i.uses for i in view.items.values()}
        ranked = self.retriever.rank(view, query, {step["id"]})
        room_for_items = max(budget - FOOTER_CHARS, budget // 2)
        ctx = self.retriever.build_context(view, query, room_for_items, boost_steps={step["id"]})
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
        self.offered = {i: view.items[i] for i in ctx.get("recall_ids", [])
                        if i in view.items and i not in recalled}
        if self.recall_on_request and self.offered:
            lines.append("To read an item that is not shown, reply with a line: RECALL <id>")
        if self.track_decisions and not step.get("final"):
            contract["reply_rule"] = DECISION_RULE   # goes after the step's own reply rules
        self.last_context = lines
        entry = {"step": step["id"], "budget_chars": budget,
                 "shown": [i.id for i in view.items.values() if i.uses > uses[i.id]],
                 "dropped": ctx["older_facts_dropped"] - len(recalled), "recalled": recalled}
        kept = {f["id"] for f in ctx["key_facts"]}
        entry["why"] = [{"id": i.id, "kind": i.kind, "score": round(score, 2),
                         "result": ("shown" if i.id in kept else "recalled" if i.id in recalled
                                    else "did not fit the budget"), "text": i.text[:80]}
                        for score, i in ranked]
        if getattr(self.budget_fn, "last", None):      # TieredBudget also says why
            entry.update(self.budget_fn.last)
        if getattr(self.retriever, "conflicts", None):
            entry["conflicts"] = list(self.retriever.conflicts)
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
                self._consolidate(task_id)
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
        if self.shared is not None:
            old = {i.text for i in self.shared.active()}
            text = re.sub(r"^LESSON \S+:", "LESSON (earlier task):", item.text)
            if text not in old:
                self.shared.add("lesson", text, importance=0.6, files=item.files,
                                evidence={**ev, "repo": self.repo_key})

    def _from_earlier_tasks(self, task_id, query, limit=2):
        """Lessons of other tasks on the same repository that match the query."""
        if self.shared is None:
            return []
        if self.grounding is not None:
            self.shared.refresh_staleness(self.grounding.hash_of)
        found = {i.id: i for i in self.shared.active()
                 if i.evidence.get("repo") == self.repo_key and i.evidence.get("task") != task_id}
        scores = bm25_scores(query, {k: i.text for k, i in found.items()}) if found else {}
        best = sorted((k for k in scores if scores[k] > 0), key=lambda k: -scores[k])[:limit]
        return [replace(found[k], id="s" + k[1:], seq=0) for k in best]

    def _consolidate(self, task_id):
        """Merge the oldest facts into short summaries. Rule-based (no model call), so wording
        is lost. Facts tied to files, and final results, are never merged."""
        if not self.consolidate_after or self.mode != "open":
            return
        facts = sorted((i for i in self._mine(task_id) if i.kind == "fact" and not i.files
                        and i.importance < 0.9 and "sources" not in i.evidence), key=lambda i: i.seq)
        extra = facts[:max(len(facts) - self.consolidate_after, 0)]
        if len(extra) < 4:
            return
        parts, sources, size = [], [], 0
        for f in extra:
            short = FILLER.sub("", f.text.split("\n")[0]).strip().rstrip(".")[:80]
            if size + len(short) + 2 > self.max_fact - 10:
                break
            parts.append(short)
            sources.append(f.id)
            size += len(short) + 2
        if len(sources) > 1:
            self.store.add("fact", "Earlier: " + "; ".join(parts), importance=0.5,
                           evidence={"task": task_id, "sources": sources})
            self.store.retire(sources)

    def requested(self, output):
        """Lines answering 'RECALL <id>' requests, for ids offered in the last prompt."""
        if not self.recall_on_request:
            return []
        lines = []
        for item_id in list(dict.fromkeys(REQUEST.findall(output or "")))[:3]:
            item = self.offered.get(item_id)
            if item is not None and item.status == "active":
                lines.append(f"[recalled {item.kind}] {item.text[:self.max_fact]}")
        return lines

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
