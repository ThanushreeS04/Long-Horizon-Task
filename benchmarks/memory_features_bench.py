"""Long memory task with each feature switched on and off (items 1, 3 and 5).

Eight settings are saved early, then many unrelated results. Later two source files change
and two decisions are replaced. Each setting is then asked about, in different words.

  python -m benchmarks.memory_features_bench                      (no model needed)
  python -m benchmarks.memory_features_bench --sizes 20 80 --budget 800
  python -m benchmarks.memory_features_bench --retriever ollama   (BM25 + embeddings;
                                              first run: ollama pull nomic-embed-text)
  python -m benchmarks.memory_features_bench --llm gemini --sizes 40   (also scores answers)
"""
import argparse
import json
import random
import tempfile
from datetime import datetime
from pathlib import Path

from agents.llm.backends import make_llm
from agents.memory.budget import TieredBudget
from agents.memory.memory_embed import HybridRetriever, ollama_embed_fn
from agents.memory.memory_hook import MemoryHook
from agents.memory.repo_map import RepoGrounding

# name, question in other words
SETTINGS = [("request_timeout", "How long before a call gives up?"),
            ("retry_limit", "How many times is a failed call attempted again?"),
            ("database_port", "Which network door does the data store listen on?"),
            ("cache_size", "How much can be kept for quick reuse?"),
            ("max_users", "How many people may be signed in at once?"),
            ("page_length", "How many rows appear on one screen?"),
            ("queue_depth", "How many jobs can wait in line?"),
            ("session_expiry", "When is an idle login ended?")]
EDITED, REVERSED = [0, 1], [2, 3]

FEATURES = ("stale_check", "decisions", "lessons")
CONFIGS = [("all on", {}), ("no stale check", {"stale_check": False}),
           ("no decisions", {"decisions": False}), ("no lessons", {"lessons": False}),
           ("+ adaptive", {"adaptive": True}), ("+ adaptive, recall", {"adaptive": True, "recall": True})]


def run_config(name, flags, size, seed, budget, workdir, retriever=None, llm=None):
    on = {**{f: True for f in FEATURES}, "adaptive": False, "recall": False, **flags}
    rng = random.Random(seed)
    values = rng.sample(range(1000, 10000), len(SETTINGS) * 2)
    old, new = values[:len(SETTINGS)], values[len(SETTINGS):]
    repo = Path(workdir) / f"{name}_{size}_{seed}".replace(" ", "_").replace(",", "")
    repo.mkdir(parents=True)
    for key, _ in SETTINGS:
        (repo / f"{key}.py").write_text("VALUE = 1\n", encoding="utf-8")
    kw = {"retriever": retriever} if retriever else {}
    hook = MemoryHook(repo / "items.json", budget_chars=budget, mode="open",
                      grounding=RepoGrounding(repo) if on["stale_check"] else None,
                      files_of=(lambda s, r: [s["file"]] if "file" in s else []),
                      budget_fn=TieredBudget(budget) if on["adaptive"] else None,
                      recall_on_retry=on["recall"], track_decisions=on["decisions"], **kw)
    state = {"task_id": "f", "pending_step_ids": []}

    def save(step, text, ok=True):
        hook.after_attempt(step, {"output": text}, {"verified": ok, "reason": "value was missing"}, state)

    for i, (key, _) in enumerate(SETTINGS):
        label = key.replace("_", " ")
        step = {"id": f"set-{i}", "description": label}
        if i in REVERSED:
            save(step, f"DECISION {key} = {old[i]}")
        else:
            if i in EDITED:
                step["file"] = f"{key}.py"
            save(step, f"The {label} is {old[i]}.")
    for n in range(size):
        save({"id": f"work-{n}"}, f"Checked module_{n}: {rng.randint(10, 99)} items reviewed, no change.")
    for i in EDITED:
        (repo / f"{SETTINGS[i][0]}.py").write_text("VALUE = 2\n", encoding="utf-8")
    for i in REVERSED:
        save({"id": f"change-{i}"}, f"DECISION {SETTINGS[i][0]} = {new[i]}")

    row = {"config": name, "size": size, "needed": 0, "found": 0, "outdated": 0,
           "lesson": 0, "chars": 0, "correct": 0}
    for i, (key, question) in enumerate(SETTINGS):
        step = {"id": f"ask-{i}", "description": f"{key.replace('_', ' ')}: {question}"}
        if on["lessons"]:
            save(step, "I do not know.", ok=False)        # a first attempt failed
        lines = hook.before_step({"goal": question, "depends_on": [], "evidence": {}, "attempt": 2},
                                 step, state)
        memory = "\n".join(lines)
        current = None if i in EDITED else str(new[i] if i in REVERSED else old[i])
        if current:
            row["needed"] += 1
            row["found"] += current in memory
        if i in EDITED + REVERSED:
            row["outdated"] += str(old[i]) in memory
        row["lesson"] += f"LESSON {step['id']}" in memory
        row["chars"] += len(memory)
        if llm:
            reply = llm.complete(f"Memory, oldest first:\n{memory}\n\nWhat is the current "
                                 f"{key.replace('_', ' ')}? Reply with only the number, or UNKNOWN.",
                                 max_tokens=50)["text"]
            row["correct"] += (current in reply) if current else ("UNKNOWN" in reply.upper())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 40, 80])
    ap.add_argument("--budget", type=int, default=900)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--retriever", choices=["bm25", "ollama"], default="bm25")
    ap.add_argument("--llm", choices=["none", "gemini", "ollama"], default="none")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    llm = None if a.llm == "none" else make_llm(a.llm, a.model)
    trials = 1 if llm else a.trials
    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for size in a.sizes:
            print(f"\n{size} unrelated results, budget {a.budget}, retriever {a.retriever}")
            print(f"{'Configuration':<20}{'Found':<9}{'Outdated':<10}{'Lessons':<9}{'Chars':<7}"
                  + ("Correct" if llm else ""))
            for name, flags in CONFIGS:
                group = []
                for seed in range(trials):
                    retriever = HybridRetriever(ollama_embed_fn()) if a.retriever == "ollama" else None
                    group.append(run_config(name, flags, size, seed, a.budget,
                                            Path(tmp) / str(seed), retriever, llm))
                    if retriever and retriever.last_error:
                        raise SystemExit(f"Embeddings failed: {retriever.last_error}")
                rows += group
                total = lambda k: sum(r[k] for r in group)
                asked = len(SETTINGS) * trials
                print(f"{name:<20}{str(total('found')) + '/' + str(total('needed')):<9}"
                      f"{str(total('outdated')) + '/' + str(4 * trials):<10}"
                      f"{str(total('lesson')) + '/' + str(asked):<9}{total('chars') // asked:<7}"
                      + (f"{total('correct')}/{asked}" if llm else ""))
    out = Path(__file__).parent.parent / "data" / f"memory_features_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"settings": vars(a), "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
