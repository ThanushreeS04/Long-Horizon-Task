"""Sandboxed outcome auditor: runs the code a step produced and checks it WORKS.

Steps with neither code nor tests pass through untouched, so it is safe to use on the
normal mock pipeline.

ISOLATION LEVEL: best-effort, NOT a security boundary.
  * separate process, `python -I`, empty temp working dir
  * wall-clock timeout, and on Linux/macOS CPU-time and memory limits
  * network, subprocess and os.system disabled inside the child by monkeypatching
  * minimal environment (no API keys leak into the child)
"""
import os
import re
import subprocess
import sys
import tempfile
import time

from agents.tools.content_checks import ContentAuditor

_RUNNER = r'''
import sys, builtins
def _deny(name):
    def f(*a, **k):
        raise PermissionError(name + " is disabled in the sandbox")
    return f
import socket, subprocess, os
socket.socket.connect = _deny("network access")
socket.create_connection = _deny("network access")
subprocess.Popen = _deny("subprocess")
os.system = _deny("os.system")
for _n in ("execv", "execve", "execl", "execlp", "spawnl", "spawnv", "fork", "popen"):
    if hasattr(os, _n):
        setattr(os, _n, _deny("os." + _n))
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[3]), int(sys.argv[3])))
    resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[4]) * 1024 * 1024,) * 2)
except Exception:
    pass                                    # Windows: no resource module; the timeout still applies
ns = {"__name__": "__sandbox__"}
exec(compile(open(sys.argv[1], encoding="utf-8").read(), "<step code>", "exec"), ns)
tests = open(sys.argv[2], encoding="utf-8").read()
if tests.strip():
    exec(compile(tests, "<step tests>", "exec"), ns)
'''

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def extract_code(text):
    """Code blocks from a fenced reply (joined), or '' when there are none."""
    blocks = _FENCE.findall(text or "")
    return "\n\n".join(b.strip("\n") for b in blocks)


def run_python_sandboxed(code, tests="", timeout=5.0, mem_mb=256):
    """Run `code` then `tests` in a child interpreter. Returns a dict:
    ok, stage ('syntax'|'run'|'timeout'|'ok'), returncode, stdout, stderr, seconds."""
    t0 = time.perf_counter()
    try:
        compile(code, "<step code>", "exec")
    except SyntaxError as exc:
        return {"ok": False, "stage": "syntax", "returncode": None, "stdout": "",
                "stderr": f"SyntaxError: {exc.msg} (line {exc.lineno})", "seconds": 0.0}
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    with tempfile.TemporaryDirectory(prefix="lh_sandbox_") as d:
        files = {}
        for name, body in (("runner.py", _RUNNER), ("code.py", code), ("tests.py", tests)):
            files[name] = os.path.join(d, name)
            with open(files[name], "w", encoding="utf-8") as fh:
                fh.write(body)
        cmd = [sys.executable, "-I", files["runner.py"], files["code.py"], files["tests.py"],
               str(max(1, int(timeout) + 1)), str(mem_mb)]
        try:
            p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True,
                               timeout=timeout, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return {"ok": False, "stage": "timeout", "returncode": None, "stdout": out[-500:],
                    "stderr": f"timed out after {timeout:g}s (infinite loop?)",
                    "seconds": round(time.perf_counter() - t0, 3)}
    return {"ok": p.returncode == 0, "stage": "ok" if p.returncode == 0 else "run",
            "returncode": p.returncode, "stdout": p.stdout[-500:], "stderr": p.stderr[-500:],
            "seconds": round(time.perf_counter() - t0, 3)}


def _last_line(stderr):
    lines = [ln for ln in (stderr or "").strip().splitlines() if ln.strip()]
    return lines[-1] if lines else "non-zero exit"


class SandboxAuditor(ContentAuditor):
    """ContentAuditor + 'does the code actually run and pass the step's tests'.

    A step opts in by carrying  step["tests"] = ["assert add(2, 3) == 5", ...]  and/or by
    having a fenced Python block in its output. Final (report) steps are never run."""

    def __init__(self, language="python", allowed_modules=(), timeout=5.0, mem_mb=256,
                 require_tests=False):
        super().__init__(language, allowed_modules)
        self.timeout, self.mem_mb, self.require_tests = timeout, mem_mb, require_tests

    def audit(self, contract, step, result, state):
        res = super().audit(contract, step, result, state)
        if not res["verified"] or step.get("final"):
            return res
        tests = "\n".join(step.get("tests") or [])
        code = extract_code(result.get("output", ""))
        if not code and not tests:
            if self.require_tests:
                return self._reject(res, "no code block to run")
            return res                                   # prose-only step: nothing to execute
        if tests and not code:
            return self._reject(res, "step has tests but the output contains no ```python block")
        run = run_python_sandboxed(code, tests, self.timeout, self.mem_mb)
        res["evidence"]["sandbox"] = {k: run[k] for k in ("ok", "stage", "returncode", "seconds")}
        if run["ok"]:
            return res
        why = {"syntax": "code does not compile", "timeout": "code did not finish in time",
               "run": "code failed when run" if not tests else "code failed its tests"}[run["stage"]]
        return self._reject(res, f"{why}: {_last_line(run['stderr'])}", run)

    @staticmethod
    def _reject(res, reason, run=None):
        res.update(verified=False, status="incomplete", reason="sandbox check: " + reason,
                   gaps=list(res.get("gaps", [])) + [reason])
        if run:
            res["evidence"]["sandbox"] = {k: run[k] for k in ("ok", "stage", "returncode", "seconds")}
        return res