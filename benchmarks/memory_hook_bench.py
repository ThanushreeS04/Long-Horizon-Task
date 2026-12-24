"""Does the memory hook change what MEA does? Same tasks, same model, paired conditions.

Conditions:  mea              no hook (your current MEA)
             mea+hook-strict  lessons + facts the step depends on
             mea+hook-open    lessons + relevant facts from any earlier step
             mea+hook-open-adaptive   same, with a smaller budget after a failure
             mea+hook-open-recall     adaptive, and dropped items come back on a retry

Each trial: build one plan, then run every condition on it, crash half-way and resume
(like bench.py). Output: a table plus data/memory_hook_<stamp>.json with one row per run.

  python -m benchmarks.memory_hook_bench                                        (mock: plumbing check only)
  python -m benchmarks.memory_hook_bench --sizes 10 20 --trials 3 --llm ollama --model <your-model>
  python -m benchmarks.memory_hook_bench --llm mock --fail-rate 0.3             (exercise the failure path)

IMPORTANT: the mock model ignores its prompt, so on mock a hook cannot change success;
only a real model run can show whether the memory section helps.
"""
import argparse
import json
import random
import tempfile
from datetime import datetime
from pathlib import Path

from agents.memory.budget import TieredBudget
from agents.llm.backends import make_llm
from agents.llm_agents import make_plan
from agents.mea import MEAAgent
from agents.memory.memory_hook import MemoryHook
from agents.workflow import add_dependencies
from benchmarks.bench import DATA, DEFAULT_TASK, mean, measured
from solve import merge, recall

CONDITIONS = ["mea", "mea+hook-strict", "mea+hook-open", "mea+hook-open-adaptive", "mea+hook-open-recall"]


class FailFirstTry:
    """Wraps any model: with probability p a step's FIRST attempt returns a useless answer.
    The decision is fixed per (seed, step index), so every condition faces the same failures."""

    def __init__(self, llm, p, seed):
        self._llm, self._p, self._seed, self._seen = llm, p, seed, set()

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def complete(self, prompt, kind="step", max_tokens=500, meta=None):
        idx = (meta or {}).get("index")
        if kind == "step" and idx is not None and idx not in self._seen:
            self._seen.add(idx)
            if random.Random(f"{self._seed}-{idx}").random() < self._p:
                return {"text": "I could not do it.", "input_tokens": 1, "output_tokens": 1}
        return self._llm.complete(prompt, kind, max_tokens, meta)


def make_agent(cond, llm, path, budget):
    if cond == "mea":
        return MEAAgent(llm, path, replan=False), None
    mode = cond.split("-")[1]
    hook = MemoryHook(MemoryHook.default_path(path), budget_chars=budget, mode=mode,
                      budget_fn=TieredBudget(budget) if cond.endswith(("adaptive", "recall")) else None,
                      recall_on_retry=cond.endswith("recall"))
    return MEAAgent(llm, path, replan=False, memory_hook=hook), hook


def run_condition(cond, base_llm, task, k, budget, workdir, tag, fail_rate, seed):
    llm = FailFirstTry(base_llm, fail_rate, seed) if fail_rate else base_llm
    path, hooks, sessions = workdir / f"{tag}_{cond}.json", [], []

    def session(stop_after=None):
        agent, hook = make_agent(cond, llm, path, budget)
        if hook:
            hooks.append(hook)
        sessions.append(agent.run(task, stop_after=stop_after))

    if k:
        session(stop_after=k)          # crash
    session()                          # restart / resume
    r = merge(sessions)
    found, total = recall(r["final_output"], len(task["steps"]) - 1, r["replan_map"])
    return {"completed": int(r["final_verified"]), "verified_steps": r["verified_steps"],
            "llm_calls": r["llm_calls"], "rejected_attempts": r["rejected_attempts"],
            "integrity_flags": r["integrity_flags"], "input_tokens": r["input_tokens"],
            "avg_prompt_tokens": r["avg_prompt_tokens"], "recall_pct": round(100 * found / total, 1),
            "memory_lines_injected": sum(h.injected for h in hooks),
            "memory_items_dropped": sum(e["dropped"] for h in hooks for e in h.log)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    ap.add_argument("--interrupt-frac", type=float, default=0.5)
    ap.add_argument("--llm", choices=["mock", "anthropic", "ollama", "gemini"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--hook-budget", type=int, default=1200, help="max characters of memory per prompt")
    ap.add_argument("--fail-rate", type=float, default=0.0,
                    help="wrap the model so this share of steps fail on the first try (same for all conditions)")
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    llm, stamp = make_llm(a.llm, a.model), datetime.now().strftime("%Y%m%d-%H%M%S")
    DATA.mkdir(exist_ok=True)
    raw, summary = [], []
    tmp = tempfile.TemporaryDirectory(prefix="lh_hook_", ignore_cleanup_errors=True)
    try:
        for n in a.sizes:
            k = min(int(n * a.interrupt_frac), n - 1)
            per = {c: [] for c in a.conditions}
            for t in range(1, a.trials + 1):
                steps, _ = make_plan(llm, a.task, n)
                task = {"task_id": f"{stamp}_{n}_{t}", "goal": a.task, "success_criteria": [],
                        "steps": add_dependencies(steps)}
                for c in a.conditions:
                    print(f"  {n} steps, trial {t}: {c} ...", flush=True)
                    row = run_condition(c, llm, task, k, a.hook_budget, Path(tmp.name),
                                        f"{n}_{t}", a.fail_rate, f"{a.seed}-{t}")
                    per[c].append(row)
                    raw.append({"steps": n, "trial": t, "condition": c, **row})
            for c, rows in per.items():
                agg = {"steps": n, "condition": c, "trials": len(rows),
                       "completed": f"{sum(r['completed'] for r in rows)}/{len(rows)}"}
                for key in rows[0]:
                    if key != "completed":
                        agg[key] = mean([r[key] for r in rows])
                summary.append(agg)
    finally:
        tmp.cleanup()

    cols = [("Steps", "steps", 7), ("Condition", "condition", 24), ("Done", "completed", 7),
            ("Reject", "rejected_attempts", 8), ("Calls", "llm_calls", 8), ("InTok", "input_tokens", 10),
            ("AvgPrompt", "avg_prompt_tokens", 11), ("Recall%", "recall_pct", 9),
            ("Flags", "integrity_flags", 7), ("MemLines", "memory_lines_injected", 10),
            ("Dropped", "memory_items_dropped", 9)]
    print("\n" + "".join(f"{c:>{w}}" for c, _, w in cols))
    print("-" * sum(w for _, _, w in cols))
    for row in summary:
        print("".join(f"{str(row[k]):>{w}}" for _, k, w in cols))
    out = DATA / f"memory_hook_{stamp}.json"
    out.write_text(json.dumps({"backend": llm.name, "model": getattr(llm, "model", None),
                               "settings": vars(a), "summary": summary, "runs": raw}, indent=2),
                   encoding="utf-8")
    print(f"\nSaved: {out}")
    if a.llm == "mock":
        print("Note: mock model ignores prompts, so this only checks plumbing, not benefit.")


if __name__ == "__main__":
    main()
