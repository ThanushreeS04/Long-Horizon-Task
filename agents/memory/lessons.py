"""Turn a failed pytest run into a reusable lesson, with no LLM call.
Pulls the failing test ids, the assertion/error lines and the files named in the traceback."""
import re

_FAILED = re.compile(r"^(?:FAILED|ERROR)\s+(\S+?)(?:\s+-\s+(.*))?$", re.M)
_ERRLINE = re.compile(r"^E\s+(.*)$", re.M)
_FILE = re.compile(r"^([\w./\\-]+\.py):\d+", re.M)


def summarize_pytest_failure(output, max_tests=3, max_err=3):
    out = str(output)
    failed = _FAILED.findall(out)
    errs = []
    for e in _ERRLINE.findall(out):
        e = e.strip()
        if e and e not in errs:
            errs.append(e)
    files = []
    for f in _FILE.findall(out):
        f = f.replace("\\", "/")
        if f not in files and not f.startswith("tests/") and "site-packages" not in f:
            files.append(f)
    return {"tests": [t for t, _ in failed][:max_tests],
            "errors": errs[:max_err] or [m for _, m in failed if m][:max_err],
            "files": files[:3]}


def record_failure_lesson(store, step_id, attempted, pytest_output, fix="", hash_of=None):
    """Adds a 'lesson' item (see memory_items.ItemStore). Returns the item or None if nothing parsed."""
    s = summarize_pytest_failure(pytest_output)
    if not (s["tests"] or s["errors"]):
        return None
    why = "; ".join(s["errors"]) or "tests failed"
    if s["tests"]:
        why += f" (failing: {', '.join(s['tests'])})"
    item = store.add_lesson(step_id, attempted, why, fix)
    # With hash_of (e.g. RepoGrounding.hash_of) the lesson is tied to the files named in the
    # traceback and goes stale if they change; without it the lesson has no file binding.
    item.files = {f: hash_of(f) for f in s["files"]} if hash_of else {}
    return item
