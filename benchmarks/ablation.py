"""Compare the MEA agent with and without conflict check and decay.

    python -m benchmarks.ablation --trials 10 --llm gemini --model gemini-3.5-flash-lite
"""
import argparse
import csv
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
VARIANTS = {"no extras": [], "conflict check": ["--conflict-check"],
            "decay": ["--decay", "4"], "both": ["--conflict-check", "--decay", "4"]}
METRICS = ["completed", "facts_recalled", "input_tokens", "peak_prompt_tokens", "elapsed_seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--model")
    args = ap.parse_args()
    stamp, rows = time.strftime("%Y%m%d-%H%M%S"), []
    out = ROOT / "data" / f"ablation-{stamp}.csv"
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for t in range(args.trials):
            for n, (name, flags) in enumerate(VARIANTS.items()):
                task_id = f"abl-{stamp}-{t}-{n}"
                cmd = [sys.executable, str(ROOT / "solve.py"), TASKS[t % len(TASKS)],
                       "--only", "mea", "--memory-hook", "open", "--steps", str(args.steps),
                       "--llm", args.llm, "--task-id", task_id,
                       "--out", str(Path(tmp) / "guide.md"), *flags]
                if args.model:
                    cmd += ["--model", args.model]
                done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors="replace")
                if done.returncode:
                    print(f"trial {t + 1}, {name}: FAILED {done.stderr.strip()[-200:]}")
                    continue
                result = json.loads((ROOT / "data" / f"{task_id}_comparison.json").read_text(encoding="utf-8"))["mea"]
                rows.append({"trial": t + 1, "variant": name, **{m: float(result[m]) for m in METRICS}})
                with open(out, "w", newline="", encoding="utf-8") as f:   # saved after every run
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                print(f"trial {t + 1}/{args.trials}, {name}: done", flush=True)
    for metric in METRICS:
        print(f"\n{metric}")
        for name in VARIANTS:
            vals = [r[metric] for r in rows if r["variant"] == name]
            if vals:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                print(f"  {name:<15} mean {statistics.mean(vals):10.2f}  sd {sd:8.2f}  runs {len(vals)}")
    if rows:
        print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
