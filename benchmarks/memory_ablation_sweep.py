"""Sweep ablation: where the needed fact sits x how the query is worded x ranking weights.

memory_ablation.py only puts the needed fact early, where a recency drop is bound to lose it.
This sweep also puts it in the middle and at the end, and phrases the query either with the
fact's own words (lexical) or with related words that share none (paraphrase), which BM25
cannot match. Synthetic and mock-only: it tests the selection mechanism, not a model.

  python -m benchmarks.memory_ablation_sweep --steps 80 --budget 800 --trials 20
  python -m benchmarks.memory_ablation_sweep --ollama-embed nomic-embed-text   # adds a hybrid column if reachable
"""
import argparse
import json
import random
import tempfile
from pathlib import Path

from agents.memory.memory_items import ItemStore, Retriever
from agents.memory.memory_manager import MemoryManager

TOPICS = {  # topic -> paraphrase with no shared words
    "postgres pricing": "database cost", "redis eviction": "cache removal policy",
    "kafka partitions": "message stream shards", "s3 lifecycle": "object storage retention",
    "oauth refresh": "login renewal", "nginx timeout": "web server wait limit",
    "docker layers": "container image stages", "cron drift": "scheduled job skew",
    "grpc retries": "remote call reattempts", "jwt expiry": "session token lifetime",
    "csv encoding": "spreadsheet text format", "lru cache": "recently used memory store"}
POSITIONS = {"early": lambda n: 3, "middle": lambda n: n // 2, "late": lambda n: n - 3}
WEIGHTS = {"bm25_only": (1.0, 0.0, 0.0), "default .55/.20/.25": (0.55, 0.20, 0.25),
           "relevance .8/.1/.1": (0.8, 0.1, 0.1), "recency .2/.6/.2": (0.2, 0.6, 0.2),
           "recency_only 0/1/0": (0.0, 1.0, 0.0)}


def build_case(n, pos, paraphrase, rng):
    topic, other = rng.sample(list(TOPICS), 2)
    store, texts, old = ItemStore(), [], None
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
    query = f"need {TOPICS[topic]}" if paraphrase else f"need {topic}"
    return {"store": store, "texts": texts, "needed": f"K{pos:03d}", "query": query,
            "stale_code": f"S{pos + 1:03d}"}


def strategies(extra=None):
    out = {"recency (old)": "recency", "window last 5": "window"}
    out.update({f"retriever {k}": Retriever(*w) for k, w in WEIGHTS.items()})
    out.update(extra or {})
    return out


def select(strategy, case, budget):
    if strategy == "recency":
        mm = MemoryManager(Path(tempfile.mkdtemp()) / "x.json")
        state = {"goal": "g", "findings": case["texts"], "pending_step_ids": [],
                 "step_history": [], "errors": []}
        return [str(f) for f in mm.build_bounded_context(state, budget)["key_facts"]]
    if strategy == "window":
        return case["texts"][-5:]
    return [f["text"] for f in strategy.build_context(case["store"], case["query"], budget)["key_facts"]]


def sweep(n=80, budget=800, trials=20, seed=0, extra=None):
    strats = strategies(extra)
    res = {s: {} for s in strats}
    for pos_name, pos_fn in POSITIONS.items():
        for para in (False, True):
            cell = f"{pos_name}/{'paraphrase' if para else 'lexical'}"
            for name, strat in strats.items():
                rng = random.Random(f"{seed}-{cell}")           # same cases for every strategy
                hit = stale = chars = 0
                for _ in range(trials):
                    c = build_case(n, pos_fn(n), para, rng)
                    blob_facts = select(strat, c, budget)
                    hit += c["needed"] in " ".join(blob_facts)
                    stale += c["stale_code"] in " ".join(blob_facts)
                    chars += len(json.dumps(blob_facts))
                res[name][cell] = {"recall": round(hit / trials, 2), "stale_served": stale,
                                   "avg_chars": round(chars / trials)}
    return res


def table(res):
    cells = list(next(iter(res.values())))
    rows = [f"{'strategy':28}" + "".join(f"{c:>20}" for c in cells)]
    for name, by in res.items():
        rows.append(f"{name:28}" + "".join(f"{by[c]['recall']:20.2f}" for c in cells))
    return "needed-fact recall\n" + "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--ollama-embed", metavar="MODEL")
    ap.add_argument("--out")
    a = ap.parse_args()
    extra = None
    if a.ollama_embed:
        from agents.memory.memory_embed import HybridRetriever, ollama_embed_fn
        h = HybridRetriever(ollama_embed_fn(a.ollama_embed))
        extra = {f"hybrid BM25+{a.ollama_embed}": h}
    res = sweep(a.steps, a.budget, a.trials, extra=extra)
    print(table(res))
    if extra and extra and next(iter(extra.values())).last_error:
        print("\nNOTE: embedder failed, hybrid column is BM25-only:", next(iter(extra.values())).last_error)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
