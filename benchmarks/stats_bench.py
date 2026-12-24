"""Repeat solve.py and report mean, spread and a paired test against the baseline.

    python -m benchmarks.stats_bench --trials 10 --llm ollama --model qwen2.5:3b
"""
import argparse
import itertools
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["Plan a product launch", "Plan a simple calculator program",
         "Design a library management system"]
METRICS = ["completed", "input_tokens", "peak_prompt_tokens", "repeated_steps", "elapsed_seconds"]


def sign_flip_p(diffs):
    """Exact two-sided paired permutation test (sampled above 16 pairs)."""
    import random
    n, seen = len(diffs), abs(sum(diffs))
    if n <= 16:
        signs = itertools.product((1, -1), repeat=n)
    else:
        rng = random.Random(0)
        signs = ([rng.choice((1, -1)) for _ in range(n)] for _ in range(20000))
    hits = total = 0
    for s in signs:
        total += 1
        hits += abs(sum(a * d for a, d in zip(s, diffs))) >= seen - 1e-9
    return hits / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--model")
    args = ap.parse_args()
    runs, stamp = [], time.strftime("%Y%m%d-%H%M%S")
    with tempfile.TemporaryDirectory() as tmp:
        for t in range(args.trials):
            task_id = f"stats-{stamp}-{t}"
            cmd = [sys.executable, str(ROOT / "solve.py"), TASKS[t % len(TASKS)], "--only", "all",
                   "--steps", str(args.steps), "--llm", args.llm, "--task-id", task_id, "--events",
                   "--out", str(Path(tmp) / "guide.md")]
            if args.model:
                cmd += ["--model", args.model]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
            runs.append(json.loads((ROOT / "data" / f"{task_id}_comparison.json").read_text(encoding="utf-8")))
            print(f"trial {t + 1}/{args.trials} done", flush=True)
    for metric in METRICS:
        print(f"\n{metric}")
        base = [float(r["baseline"][metric]) for r in runs]
        for agent in ("baseline", "memory", "mea"):
            vals = [float(r[agent][metric]) for r in runs]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            line = f"  {agent:<9} mean {statistics.mean(vals):10.2f}  sd {sd:8.2f}"
            if agent != "baseline":
                diffs = [v - b for v, b in zip(vals, base)]
                line += f"  diff {statistics.mean(diffs):+10.2f}  p={sign_flip_p(diffs):.4f}"
            print(line)
    if args.llm == "mock":
        print("\nMock model: this only checks the script. Use a real model for results.")


if __name__ == "__main__":
    main()
