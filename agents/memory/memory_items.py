"""Structured memory items + relevance-aware retrieval (stdlib only).

Adds what MemoryManager lacks:
  * typed items (fact / decision / constraint / lesson / artifact_ref) with status
  * supersession   - a newer item can retire an older one instead of both staying
  * repo grounding - an item can name files + hashes; if a file changed, it goes stale
  * retrieval      - BM25 relevance + recency + importance, packed under a char budget
  * nothing is hidden: dropped items are reported as ids so they can be recalled by id

It does not touch MemoryManager; use it next to it.
"""
import json
import math
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ACTIVE, SUPERSEDED, STALE = "active", "superseded", "stale"
KINDS = ("fact", "decision", "constraint", "lesson", "artifact_ref")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tokenize(text):
    """snake_case, camelCase and paths are split so code identifiers match their parts."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


@dataclass
class MemoryItem:
    id: str
    kind: str
    text: str
    step_id: str = ""
    importance: float = 0.5            # 0..1, set by the caller
    status: str = ACTIVE
    supersedes: str = ""               # id of the item this one replaced
    files: dict = field(default_factory=dict)   # path -> content hash when the item was written
    evidence: dict = field(default_factory=dict)
    created: str = field(default_factory=_now)
    seq: int = 0                       # insertion order (recency without clocks)
    uses: int = 0
    last_used: int = 0               # newest seq at the time it was last shown


class ItemStore:
    def __init__(self, path=None, read_only=False):
        """A damaged file does not stop the agent: it is set aside as *.corrupt-<time> and the
        last good copy (*.bak) is used, or the store starts empty. read_only=True changes
        nothing on disk and raises instead."""
        self.path = Path(path) if path else None
        self.items = {}
        self.recovered = None              # set to a message when a damaged file was replaced
        if self.path and self.path.exists():
            try:
                self.items = self._load(self.path)
            except (ValueError, TypeError, KeyError):
                if read_only:
                    raise
                self._recover()
        self._seq = max((i.seq for i in self.items.values()), default=0)

    @staticmethod
    def _load(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("items file must hold a list")
        return {d["id"]: MemoryItem(**d) for d in data}

    def _backup_path(self):
        return self.path.with_suffix(self.path.suffix + ".bak")

    def _recover(self):
        aside = self.path.with_name(f"{self.path.name}.corrupt-{time.time_ns()}")
        self.path.replace(aside)
        try:
            self.items = self._load(self._backup_path())
            source = "restored from backup"
        except (OSError, ValueError, TypeError, KeyError):
            self.items, source = {}, "started empty"
        self.recovered = f"damaged items file moved to {aside.name}; {source}"
        self.save()

    def add(self, kind, text, step_id="", importance=0.5, files=None, evidence=None,
            supersedes=""):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self._seq += 1
        item = MemoryItem(id=f"m{self._seq}", kind=kind, text=str(text), step_id=step_id,
                          importance=max(0.0, min(1.0, importance)), files=dict(files or {}),
                          evidence=dict(evidence or {}), supersedes=supersedes, seq=self._seq)
        if supersedes:
            old = self.items.get(supersedes)
            if old is None:
                raise KeyError(supersedes)
            old.status = SUPERSEDED
        self.items[item.id] = item
        self.save()
        return item

    def add_lesson(self, step_id, failed, why, fix=""):
        text = f"LESSON {step_id}: {failed} failed because {why}." + (f" What worked: {fix}" if fix else "")
        return self.add("lesson", text, step_id=step_id, importance=0.8)

    def active(self):
        return [i for i in self.items.values() if i.status == ACTIVE]

    def retire(self, ids, status=SUPERSEDED):
        """Take items out of circulation without a replacement (e.g. their step was replanned away)."""
        n = 0
        for i in ids:
            item = self.items.get(i)
            if item is not None and item.status == ACTIVE:
                item.status = status
                n += 1
        if n:
            self.save()
        return n

    def refresh_staleness(self, hash_of):
        """hash_of(path) -> current hash or None if the file is gone. Returns ids made stale."""
        changed = []
        for i in self.active():
            if any(hash_of(p) != h for p, h in i.files.items()):
                i.status = STALE
                changed.append(i.id)
        if changed:
            self.save()
        return changed

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump([asdict(i) for i in self.items.values()], f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        if self.path.exists():                   # keep the previous good version
            shutil.copy2(self.path, self._backup_path())
        for attempt in range(8):                 # Windows may lock the file briefly
            try:
                tmp.replace(self.path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))


def bm25_scores(query, docs, k1=1.5, b=0.75):
    """docs: {id: text}. Returns {id: score}. Plain Okapi BM25."""
    toks = {i: tokenize(t) for i, t in docs.items()}
    n = len(toks) or 1
    avg = sum(len(t) for t in toks.values()) / n or 1.0
    df = {}
    for t in toks.values():
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    q = set(tokenize(query))
    out = {}
    for i, t in toks.items():
        s = 0.0
        for w in q:
            tf = t.count(w)
            if tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avg))
        out[i] = s
    return out


ASSIGN = re.compile(r"\b([A-Za-z_][\w.-]*)[ \t]*=[ \t]*([\w./-]*\w)")


# (pattern, group holding the name, group holding the value). Only these sentence forms are caught.
_V = r"([\w./-]*\w)"
SENTENCES = [(re.compile(p, re.I), n, v) for p, n, v in (
    (rf"\bnow use {_V} as the (\w+)", 2, 1),
    (r"\bthe (\w+) chosen is " + _V, 1, 2),
    (r"\b(\w+) is now " + _V, 1, 2),
    (r"\b(?:changed|switched) (?:the )?(\w+) (?:from [\w./-]+ )?to " + _V, 1, 2))]


def assignments(text):
    """(name, value) pairs stated in a piece of text."""
    found = ASSIGN.findall(text)
    for pattern, n, v in SENTENCES:
        found += [(x.group(n), x.group(v)) for x in pattern.finditer(text)]
    return found


def value_history(items):
    """{name: [values in the order they were saved]}."""
    history = {}
    for item in sorted(items, key=lambda i: i.seq):
        if item.kind in ("fact", "decision"):
            for name, value in assignments(item.text):
                values = history.setdefault(name.lower(), [])
                if not values or values[-1] != value.lower():
                    values.append(value.lower())
    return history


def find_conflicts(items):
    """Items of one task that give the same name different values ('db = sqlite').
    Returns [(old_item, new_item, name)]. Read-time only: nothing is changed on disk,
    so if the newer item is rolled back the older one counts again."""
    latest, found = {}, []
    for item in sorted(items, key=lambda i: i.seq):
        if item.kind not in ("fact", "decision"):
            continue
        for name, value in assignments(item.text):
            key = (item.evidence.get("task"), name.lower())
            if key in latest and latest[key][1] != value.lower():
                found.append((latest[key][0], item, name.lower()))
            latest[key] = (item, value.lower())
    return found


class Retriever:
    def __init__(self, w_rel=0.55, w_rec=0.20, w_imp=0.25, pin_kinds=("constraint",),
                 item_chars=240, half_life=0, check_conflicts=False):
        self.half_life, self.check_conflicts = half_life, check_conflicts
        self.conflicts = []
        self.w_rel, self.w_rec, self.w_imp = w_rel, w_rec, w_imp
        self.pin_kinds, self.item_chars = pin_kinds, item_chars

    def rank(self, store, query, boost_steps=()):
        act = store.active()
        if not act:
            return []
        rel = bm25_scores(query, {i.id: i.text for i in act})
        top = max(rel.values()) or 1.0
        hi = max(i.seq for i in act) or 1
        penalty = {}
        self.conflicts = []
        if self.check_conflicts:
            for old, new_item, name in find_conflicts(act):
                self.conflicts.append({"name": name, "old": old.id, "new": new_item.id})
                # an item that only states the old value is hidden; a longer one is pushed down
                penalty[old.id] = 0.0 if len(assignments(old.text)) == 1 and len(old.text) < 80 else 0.3
            act = [i for i in act if penalty.get(i.id) != 0.0]
        scored = []
        for i in act:
            s = (self.w_rel * rel[i.id] / top + self.w_rec * i.seq / hi
                 + self.w_imp * i.importance)
            if self.half_life:                         # unused memories fade
                idle = hi - max(i.seq, i.last_used)
                s *= 0.5 ** (idle / self.half_life)
            s *= penalty.get(i.id, 1.0)
            if i.step_id and i.step_id in boost_steps:     # known dependency: always competitive
                s += 0.5
            scored.append((s, i))
        scored.sort(key=lambda p: (-p[0], -p[1].seq))
        return scored

    def build_context(self, store, query, budget_chars=2000, boost_steps=()):
        """Same idea as MemoryManager.build_bounded_context, but relevance decides what stays.
        Items are kept whole or dropped (a code is never cut); the dropped ids are listed.
        The budget counts the lines that reach the prompt, so it is never exceeded (except when
        a single pinned item alone is larger). Only the best lesson of another step keeps its rank."""
        ranked = self.rank(store, query, boost_steps)
        pinned = [i for s, i in ranked if i.kind in self.pin_kinds]
        rest = [i for s, i in ranked if i.kind not in self.pin_kinds]
        others = [i for i in rest if i.kind == "lesson" and i.step_id not in boost_steps]
        rest = [i for i in rest if i not in others[1:]] + others[1:]   # one keeps its rank
        lines = {}
        for i in pinned + rest:
            lines[i.id] = {"id": i.id, "kind": i.kind, "step": i.step_id,
                           "text": i.text if len(i.text) <= self.item_chars
                           else i.text[:self.item_chars - 3] + "..."}

        def render(kept, dropped_ids):
            ordered = sorted(kept, key=lambda i: i.seq)        # read in the order it happened
            return {"key_facts": [lines[i.id] for i in ordered],
                    "older_facts_dropped": len(dropped_ids),
                    "recall_ids": dropped_ids[:40]}            # fetch any of these by id

        everything = pinned + rest
        kept, used = [], 0
        for i in everything:
            size = len(f"[{i.kind}] {lines[i.id]['text']}") + 1
            if used + size <= budget_chars or (i in pinned and not kept):
                kept.append(i)
                used += size
        kept_ids = {i.id for i in kept}
        dropped = [i.id for i in everything if i.id not in kept_ids]
        newest = max((i.seq for i in everything), default=0)
        for i in kept:
            i.uses += 1
            i.last_used = newest
        return render(kept, dropped)
