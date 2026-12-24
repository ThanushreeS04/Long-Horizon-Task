"""All memory experiments in one command.

    python -m benchmarks.memory_eval                                       # offline, free
    python -m benchmarks.memory_eval --llm gemini --model gemini-3.5-flash-lite
    add --full to run the agent ablation as well
"""
import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agents.llm.backends import make_llm
from agents.memory.memory_items import ItemStore, Retriever

# name, first value, current value, a third value
CASES = [("db", "mysql", "sqlite", "mongodb"), ("language", "java", "python", "ruby"),
         ("theme", "dark", "light", "blue"), ("auth", "otp", "password", "oauth"),
         ("host", "aws", "azure", "heroku"), ("format", "xml", "json", "yaml"),
         ("editor", "vim", "vscode", "emacs"), ("charts", "bar", "line", "pie"),
         ("queue", "redis", "kafka", "rabbitmq"), ("city", "pune", "delhi", "mumbai")]
# facts saved in order; {o} first, {c} current (correct), {t} third
SCENARIOS = {
    "name = value": ["{n} = {o}", "{n} = {c}"],
    "plain sentence": ["The {n} chosen is {o}.", "We now use {c} as the {n}."],
    "changed twice": ["{n} = {t}", "{n} = {o}", "{n} = {c}"],
    "old mentioned again": ["{n} = {o}", "{n} = {c}", "Earlier notes mention {o} for {n}."],
    "new phrasing": ["The {n} chosen is {o}.", "Dropping {o}; {c} from here on for {n}."],
    "wrong fact added later": ["{n} = {c}", "{n} = {t}"],
}


def has(word, text):
    return re.search(rf"\b{re.escape(word)}\b", text, re.I) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock", choices=["mock", "gemini", "ollama", "anthropic"])
    ap.add_argument("--model")
    ap.add_argument("--full", action="store_true", help="also run benchmarks.ablation")
    args = ap.parse_args()
    llm = None if args.llm == "mock" else make_llm(args.llm, args.model)
    rows = []
    print(f"{'scenario':<24}{'conflict check':<16}{'wrong value shown':<20}correct answers")
    for scenario, facts in SCENARIOS.items():
        for check in (False, True):
            shown = correct = 0
            for n, o, c, t in CASES:
                store = ItemStore()
                for k, fact in enumerate(facts):
                    store.add("fact", fact.format(n=n, o=o, c=c, t=t))
                    for j in range(3):
                        store.add("fact", f"Module {3 * k + j + 1} was reviewed and approved.")
                view = Retriever(check_conflicts=check).build_context(store, n, budget_chars=600)
                notes = "\n".join(f"- {line['text']}" for line in view["key_facts"])
                wrong = [v for v in (o, t) if v != c]
                shown += any(has(v, notes) for v in wrong)
                if llm:
                    answer = llm.complete(f"Project notes:\n{notes}\n\nWhat is the current {n}? "
                                          "Reply with the value only.", kind="step", max_tokens=200)["text"]
                    correct += has(c, answer) and not any(has(v, answer) for v in wrong)
                    if args.llm == "gemini":
                        time.sleep(4)
            total = len(CASES)
            row = {"scenario": scenario, "conflict_check": "on" if check else "off",
                   "wrong_value_shown": f"{shown}/{total}",
                   "correct": f"{correct}/{total}" if llm else "-"}
            rows.append(row)
            print(f"{scenario:<24}{row['conflict_check']:<16}{row['wrong_value_shown']:<20}{row['correct']}",
                  flush=True)
    out = ROOT / "data" / f"memory_eval-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved to {out}")
    if args.full:
        cmd = [sys.executable, "-m", "benchmarks.ablation", "--llm", args.llm]
        subprocess.run(cmd + (["--model", args.model] if args.model else []), cwd=ROOT)


if __name__ == "__main__":
    main()
