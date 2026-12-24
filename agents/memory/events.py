"""One JSON line per model call: who, what, tokens, seconds."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path


class LoggedLLM:
    """Wraps any LLM object. Set .agent before each agent runs."""

    def __init__(self, llm, path):
        self._llm, self.path, self.agent, self.calls = llm, Path(path), "planner", 0

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def complete(self, prompt, kind="step", max_tokens=500, meta=None):
        start, result, error = time.perf_counter(), {}, None
        try:
            result = self._llm.complete(prompt, kind=kind, max_tokens=max_tokens, meta=meta)
            return result
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            self.calls += 1
            self._write({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "agent": self.agent, "call": self.calls, "kind": kind,
                         "input_tokens": result.get("input_tokens"),
                         "output_tokens": result.get("output_tokens"),
                         "seconds": round(time.perf_counter() - start, 4), "error": error})

    def _write(self, event):
        try:                                   # logging must never stop a run
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
        except OSError:
            pass
