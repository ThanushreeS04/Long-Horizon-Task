"""Ablation harness for memory strategies. Synthetic and mock-only: it shows how each
strategy behaves under controlled conditions, not how a model performs.

Strategies: recency (current build_bounded_context), window (last k), retriever (BM25+score)
Metrics:    needed-fact recall, irrelevant share, stale facts served, context chars

  python -m benchmarks.memory_ablation --steps 40 80 --budget 800 --trials 8
"""
import argparse
import json
import random
import tempfile
from pathlib import Path

from agents.memory.memory_items import ItemStore, Retriever
from agents.memory.memory_manager import MemoryManager

TOPICS = ["postgres pricing", "redis eviction", "kafka partitions", "s3 lifecycle",
          "oauth refresh", "nginx timeout", "docker layers", "cron drift", "grpc retries",
          "jwt expiry", "csv encoding", "lru cache"]


def build_case(n, rng):
    """n filler facts, one needed early fact, one fact that was later superseded."""
    topic, other = rng.sample(TOPICS, 2)
    pos = rng.randint(2, max(3, n // 4))
    store, texts = ItemStore(), []
    old = None
    for i in range(1, n + 1):
        if i == pos:
            txt = f"FACT-{i}: {topic} detail code K{i:03d}"
        elif i == pos + 1:
            txt = f"FACT-{i}: {other} limit is 10 code S{i:03d}"
        else:
            txt = f"FACT-{i}: filler note {i} about routine work"
        it = store.add("fact", txt, step_id=f"step-{i}")
        texts.append(txt)
        if i == pos + 1:
            old = it
    newer = store.add("fact", f"FACT-{n + 1}: {other} limit is 20 code S{n + 1:03d}",
                      step_id=f"step-{n + 1}", supersedes=old.id)
    texts.append(newer.text)
    return {"store": store, "texts": texts, "needed": f"K{pos:03d}", "query": f"need {topic}",
            "stale_code": f"S{pos + 1:03d}", "stale_query": other}


def run(n, budget, trials, seed=0):
    rng = random.Random(seed)
    res = {k: {"recall": 0, "stale": 0, "chars": 0, "irrelevant": 0, "facts": 0}
           for k in ("recency", "window", "retriever")}
    for _ in range(trials):
        c = build_case(n, rng)
        mm = MemoryManager(Path(tempfile.mkdtemp()) / "x.json")
        state = {"goal": "g", "findings": c["texts"], "pending_step_ids": [],
                 "step_history": [], "errors": []}
        ctxs = {"recency": [str(f) for f in mm.build_bounded_context(state, budget)["key_facts"]],
                "window": c["texts"][-5:],
                "retriever": [f["text"] for f in Retriever().build_context(
                    c["store"], c["query"] + " " + c["stale_query"], budget)["key_facts"]]}
        for name, facts in ctxs.items():
            blob = " ".join(facts)
            r = res[name]
            r["recall"] += c["needed"] in blob
            r["stale"] += c["stale_code"] in blob           # the superseded value is still shown
            r["chars"] += len(json.dumps(facts))
            r["facts"] += len(facts)
            r["irrelevant"] += sum("filler" in f for f in facts)
    return {name: {"needed_fact_recall": round(r["recall"] / trials, 3),
                   "stale_facts_served": r["stale"],
                   "irrelevant_share": round(r["irrelevant"] / max(r["facts"], 1), 3),
                   "avg_context_chars": round(r["chars"] / trials)} for name, r in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[40, 80])
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--trials", type=int, default=8)
    a = ap.parse_args()
    out = {str(n): run(n, a.budget, a.trials) for n in a.steps}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
