"""Change a value, ask for it later, and count how often the old value comes back.

    python -m benchmarks.stale_fact                                   # offline: what memory shows
    python -m benchmarks.stale_fact --llm gemini --model gemini-3.5-flash-lite
"""
import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agents.llm.backends import make_llm
from agents.memory.memory_items import ItemStore, Retriever

CASES = [("db", "mysql", "sqlite"), ("language", "java", "python"), ("theme", "dark", "light"),
         ("auth", "otp", "password"), ("host", "aws", "azure"), ("format", "xml", "json"),
         ("editor", "vim", "vscode"), ("charts", "bar", "line"), ("queue", "redis", "kafka"),
         ("city", "pune", "delhi")]
STYLES = {"assignment (name = value)": ("{n} = {v}", "{n} = {v}"),
          "plain sentence": ("The {n} chosen is {v}.", "We now use {v} as the {n}.")}
VARIANTS = {"no extras": {}, "conflict check": {"check_conflicts": True},
            "decay": {"half_life": 4}, "both": {"check_conflicts": True, "half_life": 4}}


def has(word, text):
    return re.search(rf"\b{re.escape(word)}\b", text, re.I) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock", choices=["mock", "gemini", "ollama", "anthropic"])
    ap.add_argument("--model")
    args = ap.parse_args()
    llm = None if args.llm == "mock" else make_llm(args.llm, args.model)
    for style, (first, later) in STYLES.items():
        print(f"\n{style}")
        for name, options in VARIANTS.items():
            shown = stale = correct = 0
            for key, old, new in CASES:
                store = ItemStore()
                store.add("fact", first.format(n=key, v=old))
                for i in range(4):
                    store.add("fact", f"Module {i + 1} was reviewed and approved.")
                store.add("fact", later.format(n=key, v=new))
                for i in range(4, 8):
                    store.add("fact", f"Module {i + 1} was reviewed and approved.")
                view = Retriever(**options).build_context(store, key, budget_chars=300)
                notes = "\n".join(f"- {line['text']}" for line in view["key_facts"])
                shown += has(old, notes)
                if llm:
                    prompt = (f"Project notes:\n{notes}\n\nWhat is the current {key}? "
                              "Reply with the value only.")
                    answer = llm.complete(prompt, kind="step", max_tokens=200)["text"]
                    correct += has(new, answer) and not has(old, answer)
                    stale += has(old, answer) and not has(new, answer)
                    if args.llm == "gemini":
                        time.sleep(4)          # stay under the per-minute limit
            line = f"  {name:<15} old value shown to model: {shown:2}/{len(CASES)}"
            if llm:
                line += f"   correct: {correct:2}   used old value: {stale:2}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
