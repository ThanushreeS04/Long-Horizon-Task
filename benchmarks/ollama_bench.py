"""One command to run the whole real-model evaluation and rebuild the report.

    python -m benchmarks.ollama_bench --model qwen2.5:3b                 # defaults (~1-3 h on CPU)
    python -m benchmarks.ollama_bench --model qwen2.5:7b --trials 20 --sizes 8 12
    python -m benchmarks.ollama_bench --model qwen2.5:3b --quick         # 2 trials, one size: smoke test

Checks that Ollama is running and the model is pulled BEFORE starting. Each stage is
independent: if one fails the others still run.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def preflight(host, model):
    host = host.rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=5) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return f"Cannot reach Ollama at {host} ({exc}). Start it with:  ollama serve"
    if not any(n == model or n.split(":")[0] == model for n in names):
        return f"Model '{model}' is not pulled. Run:  ollama pull {model}\n  Available: {', '.join(names) or 'none'}"
    return None


def stage(name, cmd):
    print(f"\n{'=' * 70}\n{name}\n  $ {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=HERE)
    return name, rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12])
    ap.add_argument("--quick", action="store_true", help="2 trials, one small size")
    a = ap.parse_args()
    if a.quick:
        a.trials, a.sizes = 2, [6]
    problem = preflight(a.host, a.model)
    if problem:
        sys.exit("Preflight failed: " + problem)
    py, base = sys.executable, ["--llm", "ollama", "--model", a.model]
    t = str(a.trials)
    sizes = [str(s) for s in a.sizes]
    results = [
        stage("1/4 token growth + crash recovery", [py, "-m", "benchmarks.bench", "--sizes", *sizes, "--trials", t, *base]),
        stage("2/4 failure injection + replanning", [py, "-m", "benchmarks.mea_bench", "--sizes", sizes[0], "--trials", t, *base]),
        stage("3/4 human-in-the-loop (ASK)", [py, "-m", "benchmarks.ask_bench", "--trials", t, "--steps", sizes[0], *base]),
        stage("4/4 report", [py, "-m", "benchmarks.make_report"]),
    ]
    print("\nSUMMARY")
    for name, rc, secs in results:
        print(f"  {'OK  ' if rc == 0 else 'FAIL'} {name}  ({secs / 60:.1f} min)")
    sys.exit(0 if all(rc == 0 for _, rc, _ in results) else 1)


if __name__ == "__main__":
    main()