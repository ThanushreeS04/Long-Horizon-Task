"""Offload big observations (test output, file dumps, diffs) to disk; keep a short anchor in
context. An anchor can be recalled by id and is checked against the repo before reuse
(idea from MemTrace: evidence is only restored if it is still valid)."""
import hashlib
import json
import os
from pathlib import Path


class TraceStore:
    def __init__(self, directory, grounding=None, keep_chars=240):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.grounding, self.keep = grounding, keep_chars
        self._index = self.dir / "index.json"
        self.index = json.loads(self._index.read_text("utf-8")) if self._index.exists() else {}

    def _flush(self):
        tmp = self._index.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.index, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self._index)

    def offload(self, kind, text, step_id="", files=(), tests=()):
        text = str(text)
        tid = f"t{len(self.index) + 1}"
        (self.dir / f"{tid}.txt").write_text(text, encoding="utf-8")
        half = self.keep // 2
        preview = text if len(text) <= self.keep else text[:half] + " ... " + text[-half:]
        self.index[tid] = {
            "id": tid, "kind": kind, "step": step_id, "chars": len(text),
            "sha": hashlib.sha256(text.encode()).hexdigest()[:12], "preview": preview,
            "tests": list(tests),
            "files": {f: (self.grounding.hash_of(f) if self.grounding else None) for f in files}}
        self._flush()
        return self.anchor(tid)

    def anchor(self, tid):
        a = self.index[tid]
        return {k: a[k] for k in ("id", "kind", "step", "chars", "preview")}

    def is_valid(self, tid):
        """False if any file the trace was about has changed or vanished since."""
        if not self.grounding:
            return True
        return all(self.grounding.hash_of(f) == h for f, h in self.index[tid]["files"].items())

    def recall(self, tid, max_chars=2000):
        """Full text only while still valid; otherwise say why it was withheld."""
        if tid not in self.index:
            return {"ok": False, "reason": "unknown id"}
        if not self.is_valid(tid):
            return {"ok": False, "reason": "stale: a file this trace depends on has changed",
                    "anchor": self.anchor(tid)}
        text = (self.dir / f"{tid}.txt").read_text(encoding="utf-8")
        return {"ok": True, "text": text[:max_chars], "truncated": len(text) > max_chars}
