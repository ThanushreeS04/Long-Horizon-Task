"""Turn a memory_hook_bench.py result file into a markdown table for the report.

  python -m benchmarks.results_table                       (newest data/memory_hook_*.json)
  python -m benchmarks.results_table data/memory_hook_20261206-101500.json

Prints the setup line (backend, model, trials, hook budget, fail-rate) above the table so the
numbers are never shown without how they were made. Mock-model files get a warning banner.
"""
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
COLS = [("Steps", "steps"), ("Condition", "condition"), ("Completed", "completed"),
        ("Rejected attempts", "rejected_attempts"), ("LLM calls", "llm_calls"),
        ("Input tokens", "input_tokens"), ("Avg prompt tokens", "avg_prompt_tokens"),
        ("Recall %", "recall_pct"), ("Integrity flags", "integrity_flags"),
        ("Memory lines", "memory_lines_injected")]


def newest():
    files = sorted(DATA.glob("memory_hook_*.json"))
    if not files:
        sys.exit("No data/memory_hook_*.json found. Run memory_hook_bench.py first.")
    return files[-1]


def render(doc):
    s = doc["settings"]
    lines = []
    if doc["backend"] == "mock":
        lines += ["> WARNING: this file is from the MOCK model. It ignores prompts, so it shows",
                  "> plumbing and token overhead only, never a benefit. Do not report it as a result.", ""]
    lines.append(f"Setup: backend={doc['backend']}, model={doc.get('model')}, sizes={s['sizes']}, "
                 f"trials per size={s['trials']}, hook budget={s['hook_budget']} chars, "
                 f"fail-rate={s['fail_rate']}, crash/resume at {s['interrupt_frac']:.0%}.")
    lines += ["", "| " + " | ".join(c for c, _ in COLS) + " |",
              "|" + "---|" * len(COLS)]
    for row in doc["summary"]:
        lines.append("| " + " | ".join(str(row[k]) for _, k in COLS) + " |")
    lines += ["", "Values are means over trials; 'Completed' is trials finished out of trials run.",
              "Small trial counts: report these as counts, not as significant differences."]
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest()
    print(render(json.loads(path.read_text(encoding="utf-8"))))
