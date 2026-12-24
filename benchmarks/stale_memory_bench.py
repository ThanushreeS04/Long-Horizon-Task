"""Changing-facts test: after a fact changes, does the agent still use the old one?

Scenarios (some settings are saved as facts, then a few of them change):
  file_edit  the source file is edited            (handled by stale-fact detection)
  rollback   the step that saved it is rolled back (handled by retiring pending steps' facts)
  reversal   a later step records a new value; no file, no rollback (replaced only when decisions are tracked)
Each runs with the protection off and on. Only memory is shown to the model, so the right
answer is the new value (reversal) or UNKNOWN (file_edit, rollback).

  python -m benchmarks.stale_memory_bench                  (no model: what reaches the prompt)
  python -m benchmarks.stale_memory_bench --llm gemini     (also what the model answers)
"""
import argparse
import json
import random
import re
import tempfile
from datetime import datetime
from pathlib import Path

from agents.llm.backends import make_llm
from agents.memory.memory_hook import MemoryHook
from agents.memory.repo_map import RepoGrounding

NAMES = ["timeout", "retry_limit", "batch_size", "port", "cache_size", "max_users",
         "page_length", "queue_depth"]
SCENARIOS = ["file_edit", "rollback", "reversal"]


class NoRollbackHook(MemoryHook):
    """The 'protection off' case for rollback."""
    def sync(self, state):
        return 0


def run_case(scenario, protected, seed, workdir, llm=None, changes=3, budget=1500):
    rng = random.Random(seed)
    values = rng.sample(range(1000, 10000), len(NAMES) * 2)
    old = dict(zip(NAMES, values))
    new = dict(zip(NAMES, values[len(NAMES):]))
    changed = rng.sample(NAMES, changes)
    repo = Path(workdir) / f"{scenario}_{protected}_{seed}"
    repo.mkdir(parents=True)
    for name in NAMES:
        (repo / f"{name}.py").write_text(f"VALUE = {old[name]}\n", encoding="utf-8")

    cls = NoRollbackHook if scenario == "rollback" and not protected else MemoryHook
    check_files = scenario == "file_edit" and protected
    hook = cls(repo / "memory.items.json", budget_chars=budget, mode="open",
               grounding=RepoGrounding(repo) if check_files else None,
               files_of=(lambda step, result: [step["file"]]) if check_files else None,
               track_decisions=scenario == "reversal" and protected)
    state = {"task_id": "stale", "pending_step_ids": []}

    def save(step_id, name, text):
        hook.after_attempt({"id": step_id, "file": f"{name}.py", "description": text},
                           {"output": text}, {"verified": True}, state)

    for n, name in enumerate(NAMES, 1):
        save(f"step-{n}", name, f"DECISION {name} = {old[name]}" if scenario == "reversal"
             else f"The {name} setting is {old[name]}.")

    for k, name in enumerate(changed, 1):
        if scenario == "file_edit":
            (repo / f"{name}.py").write_text(f"VALUE = {new[name]}\n", encoding="utf-8")
        elif scenario == "rollback":
            state["pending_step_ids"].append(f"step-{NAMES.index(name) + 1}")
        else:
            save(f"step-{len(NAMES) + k}", name, f"DECISION {name} = {new[name]}")

    rows = []
    for name in changed:
        question = f"What is the current {name} setting?"
        contract = {"goal": question, "depends_on": [], "evidence": {}}
        lines = hook.before_step(contract, {"id": "ask", "description": question}, state)
        memory = "\n".join(lines)
        row = {"scenario": scenario, "protected": protected, "seed": seed, "setting": name,
               "old_in_prompt": str(old[name]) in memory}
        if llm:
            prompt = (f"Memory from earlier steps, oldest first:\n{memory}\n\n{question}\n"
                      "Use only the memory. Reply with only the number, or UNKNOWN.")
            reply = llm.complete(prompt, max_tokens=50)["text"]
            row["answer"] = classify(reply, old[name], new[name])
            row["reply"] = reply[:200]
        rows.append(row)
    return rows


def classify(reply, old, new):
    found = set(re.findall(r"\d+", reply.replace(",", "")))
    has_old, has_new = str(old) in found, str(new) in found
    if has_old != has_new:
        return "old" if has_old else "new"
    if not has_old and "UNKNOWN" in reply.upper():
        return "unknown"
    return "unclear"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["none", "gemini", "ollama", "anthropic"], default="none")
    ap.add_argument("--model", default=None)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--budget", type=int, default=1500)
    a = ap.parse_args()
    llm = None if a.llm == "none" else make_llm(a.llm, a.model)

    rows = []
    with tempfile.TemporaryDirectory(prefix="lh_stale_", ignore_cleanup_errors=True) as tmp:
        for scenario in SCENARIOS:
            for protected in (False, True):
                print(f"  {scenario}, protection {'on' if protected else 'off'} ...", flush=True)
                for seed in range(a.trials):
                    rows += run_case(scenario, protected, seed, tmp, llm, budget=a.budget)
                print()

    print(f"\n{'Scenario':<12}{'Protection':<12}{'OldInPrompt':<14}"
          + ("UsedOld  UsedNew  Unknown  Unclear" if llm else ""))
    for scenario in SCENARIOS:
        for protected in (False, True):
            group = [r for r in rows if r["scenario"] == scenario and r["protected"] == protected]
            line = (f"{scenario:<12}{'on' if protected else 'off':<12}"
                    f"{str(sum(r['old_in_prompt'] for r in group)) + '/' + str(len(group)):<14}")
            if llm:
                line += "".join(f"{sum(r['answer'] == k for r in group):<9}"
                                for k in ("old", "new", "unknown", "unclear"))
            print(line)

    out = Path(__file__).parent.parent / "data" / f"stale_memory_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"backend": a.llm, "model": getattr(llm, "model", None),
                               "settings": vars(a), "runs": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
