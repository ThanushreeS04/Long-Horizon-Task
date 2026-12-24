"""Look inside what the memory hook stored. Read-only: it never changes the items file.

  python memory_inspect.py                       newest data/**/*.items.json
  python memory_inspect.py path\\to\\run_mea.items.json
  python memory_inspect.py --kind lesson         only lessons
  python memory_inspect.py --task <task_id>      only one task (a file can hold several)
  python memory_inspect.py --all                 show every retired item, not just the last few

Shows how many items of each kind are active, superseded or stale, then the active items
(lessons first), then the retired ones with what replaced them. Use it in the viva to show
what the agent remembered and what it let go of.
"""
import argparse
import sys
from pathlib import Path

from agents.memory.memory_items import ACTIVE, ItemStore

ROOT = Path(__file__).resolve().parent
KIND_ORDER = ["lesson", "constraint", "decision", "fact", "artifact_ref"]
RETIRED_SHOWN = 8


def newest_items_file(root=None):
    base = Path(root) if root else ROOT / "data"
    files = [p for p in base.rglob("*.items.json") if p.is_file()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def _clip(text, width):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:max(width - 3, 1)] + "..."


def _line(i, width):
    files = f"  files={','.join(i.files)}" if i.files else ""
    return (f"  {i.id:<5} {i.kind:<12} {i.step_id or '-':<9} imp={i.importance:<4} used={i.uses:<3} "
            f"{_clip(i.text, width)}{files}")


def render(items, path="", task=None, kind=None, width=70, show_all=False):
    """items: iterable of MemoryItem. Returns the report as text."""
    items = list(items)
    tasks = sorted({i.evidence.get("task", "") for i in items})
    if task:
        items = [i for i in items if i.evidence.get("task") == task]
    if kind:
        items = [i for i in items if i.kind == kind]
    out = [f"Memory items file : {path}" if path else "Memory items",
           f"Tasks in file     : {', '.join(t or '(none)' for t in tasks) or '(none)'}"]
    if not items:
        out.append("\nNo items match." if (task or kind) else "\nThe file holds no items.")
        return "\n".join(out)

    kinds = [k for k in KIND_ORDER if any(i.kind == k for i in items)] + \
            sorted({i.kind for i in items} - set(KIND_ORDER))
    statuses = ["active", "superseded", "stale"]
    out += ["", f"{'kind':<14}" + "".join(f"{s:>12}" for s in statuses), "-" * (14 + 12 * len(statuses))]
    for k in kinds:
        out.append(f"{k:<14}" + "".join(f"{sum(1 for i in items if i.kind == k and i.status == s):>12}"
                                        for s in statuses))

    replaced_by = {i.supersedes: i.id for i in items if i.supersedes}
    active = [i for i in items if i.status == ACTIVE]
    active.sort(key=lambda i: (kinds.index(i.kind), i.seq))
    out += ["", f"ACTIVE ({len(active)})  - what the agent can still be shown"]
    out += [_line(i, width) for i in active] or ["  (none)"]

    retired = sorted((i for i in items if i.status != ACTIVE), key=lambda i: -i.seq)
    out += ["", f"RETIRED ({len(retired)})  - superseded by a newer item, or stale because a file changed"]
    shown = retired if show_all else retired[:RETIRED_SHOWN]
    for i in shown:
        why = (f"replaced by {replaced_by[i.id]}" if i.id in replaced_by else i.status)
        out.append(_line(i, width) + f"   [{why}]")
    if not retired:
        out.append("  (none)")
    elif len(retired) > len(shown):
        out.append(f"  ... {len(retired) - len(shown)} more (use --all)")
    return "\n".join(out)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Show what the memory hook stored (read-only).")
    ap.add_argument("file", nargs="?", help="an *.items.json file (default: the newest one under data/)")
    ap.add_argument("--task", help="only items of this task id")
    ap.add_argument("--kind", help="only this kind: fact, lesson, constraint, decision, artifact_ref")
    ap.add_argument("--width", type=int, default=70, help="characters of text per item")
    ap.add_argument("--all", action="store_true", help="list every retired item")
    a = ap.parse_args(argv)

    path = Path(a.file) if a.file else newest_items_file()
    if path is None:
        print("No *.items.json file found under data/. Run solve.py with --memory-hook first, "
              "or pass a file path.")
        return 1
    if not path.is_file():
        print(f"File not found: {path}")
        return 1
    try:
        store = ItemStore(path, read_only=True)
    except (ValueError, TypeError, KeyError) as exc:
        print(f"Could not read {path} as a memory items file ({type(exc).__name__}: {exc}).")
        return 1
    print(render(store.items.values(), path, a.task, a.kind, a.width, a.all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
