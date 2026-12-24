"""Edit a real Git repository, check it with tests, and remember what happened.

The work happens in a clone, so the original repository is not changed. A change is committed
only if the tests pass; otherwise it is undone and the failure becomes a memory lesson.
Warning: the tests run model-written code on this computer. This is not a security sandbox.
"""
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

from agents.memory.memory_hook import MemoryHook
from agents.memory.memory_items import bm25_scores
from agents.memory.repo_map import RepoGrounding, mentioned_files

BLOCK = re.compile(r"(?ms)^FILE:[ \t]*(\S+)[ \t]*\r?\n```[\w+-]*\r?\n(.*?)^```")
ALLOWED = {".py", ".md", ".txt"}
PROTECTED = {"conftest.py", "setup.py", "sitecustomize.py", "usercustomize.py"}
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)


def git(repo, *args):
    done = subprocess.run(["git", "-c", "user.name=agent", "-c", "user.email=agent@local", *args],
                          cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout


def default_test_command():
    if importlib.util.find_spec("pytest"):
        return [sys.executable, "-m", "pytest", "-q"]
    return [sys.executable, "-m", "unittest", "discover"]


def run_tests(repo, command, timeout=120):
    """(passed, output). API keys and tokens are removed from the tests' environment."""
    env = {k: v for k, v in os.environ.items() if not SECRET.search(k)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        done = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"E   tests did not finish within {timeout} seconds"
    output = done.stdout + done.stderr
    ran_nothing = "Ran 0 tests" in output or "no tests ran" in output
    return done.returncode == 0 and not ran_nothing, output[-4000:]


def refusal(repo, name):
    """Why the model may not write this path, or None if it may."""
    path = PurePosixPath(name.replace("\\", "/"))
    parts = [p.lower() for p in path.parts]
    if path.is_absolute() or ".." in parts or ":" in name or not parts:
        return "outside the repository"
    if any(p.startswith(".") for p in parts):
        return "hidden file or folder"
    if path.suffix.lower() not in ALLOWED:
        return "file type not allowed"
    if parts[-1] in PROTECTED or parts[-1].startswith("test_") or parts[-1].endswith("_test.py") \
            or any(p in ("test", "tests") for p in parts[:-1]):
        return "tests and test settings are read-only"
    if not (Path(repo) / path).resolve().is_relative_to(Path(repo).resolve()):
        return "outside the repository"
    return None


class RepoAgent:
    def __init__(self, llm, source, workdir, items_path, test_command=None, attempts=3,
                 budget=1500, file_chars=12000, shared_path=None):
        source = Path(source).resolve()
        if not (source / ".git").exists():
            raise ValueError(f"{source} is not a Git repository")
        self.work = Path(workdir).resolve()
        git(source, "clone", "-q", str(source), str(self.work))
        self.llm, self.attempts, self.file_chars = llm, attempts, file_chars
        self.command = test_command or default_test_command()
        grounding = RepoGrounding(self.work)
        self.hook = MemoryHook(items_path, budget_chars=budget, mode="open", grounding=grounding,
                               files_of=mentioned_files(grounding), track_decisions=True,
                               shared_path=shared_path)
        self.hook.repo_key = str(source)          # the clone's path changes, the source does not
        self.task = "repo-" + hashlib.md5(str(source).encode()).hexdigest()[:8]

    def _files(self, query):
        """The most relevant tracked files that fit, shown in full."""
        texts = {}
        for name in git(self.work, "ls-files").splitlines():
            path = self.work / name
            if path.suffix in ALLOWED and path.is_file() and not path.is_symlink():
                texts[name] = path.read_text(encoding="utf-8", errors="replace")
        scores = bm25_scores(query, {n: f"{n}\n{t}" for n, t in texts.items()}) if texts else {}
        shown, used = [], 0
        for name in sorted(texts, key=lambda n: (-scores.get(n, 0), n)):
            if used + len(texts[name]) <= self.file_chars:
                shown.append(f"--- {name} ---\n{texts[name]}")
                used += len(texts[name])
        return "\n".join(sorted(texts)), "\n".join(shown)

    def solve(self, goal, number=1):
        step = {"id": f"goal-{number}", "description": goal}
        state = {"task_id": self.task, "pending_step_ids": []}
        failure, log = "", []
        for attempt in range(1, self.attempts + 1):
            contract = {"goal": goal, "depends_on": [], "evidence": {}, "attempt": attempt}
            memory = self.hook.before_step(contract, step, state)
            names, contents = self._files(f"{goal}\n{failure}")
            prompt = "\n\n".join(filter(None, [
                f"You are changing a Python repository.\nGoal: {goal}",
                "Memory from earlier work:\n" + "\n".join(memory) if memory else "",
                f"Files:\n{names}", contents,
                f"Your last attempt was undone because:\n{failure}" if failure else "",
                "Reply with every file you change, complete, in exactly this form:\n"
                "FILE: path/name.py\n```python\n<whole file>\n```\n"
                "Do not edit tests. Then add one line: SUMMARY: <what you changed>",
                contract.get("reply_rule", "")]))
            reply = self.llm.complete(prompt, max_tokens=4000)["text"]
            changed, problems = self._write(reply)
            if changed:
                passed, output = run_tests(self.work, self.command)
            else:
                passed, output = False, "no file was changed. " + "; ".join(problems)
            log.append({"goal": number, "attempt": attempt, "files": changed, "passed": passed,
                        "refused": problems, "output": output[-600:]})
            summary = next((line[8:].strip() for line in reply.splitlines()
                            if line.startswith("SUMMARY:")), "")
            result = {"output": reply if passed else output,
                      "message": f"Changed {', '.join(changed)}: {summary}"}
            if passed:
                git(self.work, "add", "-A", "--", *changed)
                git(self.work, "commit", "-qm", f"agent: {goal[:60]}")
                self.hook.after_attempt(step, result, {"verified": True}, state)
                return True, log
            git(self.work, "reset", "-q", "--hard")
            git(self.work, "clean", "-qfd")
            failure = "\n".join(output.strip().splitlines()[-15:])
            self.hook.after_attempt(step, result, {"verified": False,
                                    "reason": failure[-300:]}, state)
        return False, log

    def _write(self, reply):
        changed, problems = [], []
        for name, body in BLOCK.findall(reply):
            why = refusal(self.work, name)
            if why:
                problems.append(f"{name}: {why}")
                continue
            path = self.work / name
            if path.is_file() and path.read_text(encoding="utf-8", errors="replace") == body:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
            changed.append(name.replace("\\", "/"))
        return changed, problems
