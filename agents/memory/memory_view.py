"""HTML page showing what memory saved, replaced and dropped in the last run (item 2)."""
import html
import json
from pathlib import Path


def _latest(folder, pattern):
    files = sorted(Path(folder).glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _table(head, rows):
    cell = lambda tag, row: "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in row)
    return (f"<table><tr>{cell('th', head)}</tr>"
            + "".join(f"<tr>{cell('td', r)}</tr>" for r in rows) + "</table>")


def render(data_dir):
    data = Path(data_dir)
    parts = ["<!doctype html><meta charset='utf-8'><title>Memory view</title>",
             "<style>body{font:14px sans-serif;margin:24px}table{border-collapse:collapse;width:100%}",
             "td,th{border:1px solid #ccc;padding:6px;text-align:left;vertical-align:top}</style>",
             "<h1>Memory view</h1><p><a href='/'>Back to dashboard</a></p>"]
    run = _latest(data, "*_comparison.json")
    items = run and data / "memory_items" / (run.stem.replace("_comparison", "") + "_mea.items.json")
    if not items or not items.exists():
        return "".join(parts) + ("<p>The last run saved no memory items. Start the dashboard with "
                                 "<code>python frontend.py --memory</code> and run MEA.</p>")
    saved = json.loads(items.read_text(encoding="utf-8"))
    parts.append("<h2>Saved items</h2>" + _table(
        ["Id", "Step", "Kind", "Status", "Text"],
        [[i["id"], i["step_id"], i["kind"], i["status"], i["text"]] for i in saved]))
    log = json.loads(run.read_text(encoding="utf-8")).get("mea", {}).get("memory_log", [])
    parts.append("<h2>What each step was given</h2>" + _table(
        ["Step", "Budget (chars)", "Shown", "Dropped", "Recalled"],
        [[e.get("step"), e.get("budget_chars"), ", ".join(e.get("shown", [])), e.get("dropped"),
          ", ".join(e.get("recalled", []))] for e in log]))
    why = [[e.get("step"), w["id"], w["kind"], w["score"], w["result"], w["text"]]
           for e in log for w in e.get("why", [])]
    if why:
        parts.append("<h2>Why was this shown?</h2><p>Higher scores are picked first. Only one "
                     "lesson from another step keeps its rank.</p>"
                     + _table(["Step", "Id", "Kind", "Score", "Result", "Text"], why))
    return "".join(parts)
