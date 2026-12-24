"""Second memory test: the old packing against the current one, on data the fix was not built on.

Different from memory_features_bench: answers are words, not numbers; unrelated results reuse
the topic words; one value is rolled back; and the number of failed attempts varies.

  python -m benchmarks.holdout_bench                  (no model)
  python -m benchmarks.holdout_bench --llm gemini     (16 calls)
  python -m benchmarks.holdout_bench --embeddings     (adds current packing with embeddings;
                                             first run: ollama pull nomic-embed-text)
"""
import argparse
import json
import random
import tempfile
from datetime import datetime
from pathlib import Path

from agents.llm.backends import make_llm
from agents.memory.memory_embed import HybridRetriever, ollama_embed_fn
from agents.memory.memory_hook import FOOTER_CHARS, MemoryHook
from agents.memory.memory_items import Retriever
from agents.memory.repo_map import RepoGrounding

TOPICS = [("mail_server", "Which machine sends our outgoing messages?"),
          ("image_library", "What do we use to resize pictures?"),
          ("backup_day", "When is the weekly copy of data made?"),
          ("log_format", "How are events written to disk?"),
          ("payment_provider", "Who processes card charges?"),
          ("deploy_branch", "Which line of code goes live?"),
          ("auth_method", "How do people prove who they are?"),
          ("report_owner", "Who signs off the monthly summary?")]
WORDS = ["falcon", "orchid", "granite", "lantern", "meadow", "cobalt", "juniper", "harbor",
         "saffron", "quartz", "willow", "ember", "tundra", "pebble", "cedar", "marlin"]
EDITED, REPLACED, ROLLED_BACK = [0], [1, 2], [3]


class OldPacking(Retriever):
    """build_context as it was before the fix: the size of the serialised dictionary, including
    dropped ids, counts against the budget, and lessons compete freely with facts."""
    def build_context(self, store, query, budget_chars=2000, boost_steps=()):
        budget_chars += FOOTER_CHARS                       # the old hook reserved no footer
        ranked = [i for _, i in self.rank(store, query, boost_steps)]
        lines = {i.id: {"id": i.id, "kind": i.kind, "step": i.step_id,
                        "text": i.text[:self.item_chars]} for i in ranked}

        def render(kept, dropped):
            return {"key_facts": [lines[i.id] for i in sorted(kept, key=lambda i: i.seq)],
                    "older_facts_dropped": len(dropped), "recall_ids": dropped[:40]}

        kept, skipped = [], []
        for n, item in enumerate(ranked):
            later = [j.id for j in ranked[n + 1:]]
            if len(json.dumps(render(kept + [item], skipped + later))) <= budget_chars:
                kept.append(item)
            else:
                skipped.append(item.id)
        for item in kept:
            item.uses += 1
        return render(kept, [i.id for i in ranked if i not in kept])


def run(packing, size, budget, seed, workdir, llm=None):
    rng = random.Random(seed)
    values = rng.sample(WORDS, len(TOPICS) * 2)
    old, new = values[:len(TOPICS)], values[len(TOPICS):]
    repo = Path(workdir)
    repo.mkdir(parents=True)
    (repo / "mail_server.py").write_text("HOST = 1\n", encoding="utf-8")
    retriever = None
    if packing == "old":
        retriever = OldPacking(item_chars=300)
    elif packing == "embed":
        retriever = HybridRetriever(ollama_embed_fn(), item_chars=300)
    hook = MemoryHook(repo / "items.json", budget_chars=budget, mode="open",
                      grounding=RepoGrounding(repo), track_decisions=True,
                      files_of=lambda s, r: [s["file"]] if "file" in s else [],
                      retriever=retriever)
    state = {"task_id": "h", "pending_step_ids": []}

    def save(step, text, ok=True):
        hook.after_attempt(step, {"output": text}, {"verified": ok, "reason": "check failed"}, state)

    order = list(range(len(TOPICS)))
    rng.shuffle(order)
    noise = [f"Looked over the {rng.choice(TOPICS)[0].replace('_', ' ')} notes, ticket {n}; "
             "nothing was changed." for n in range(size)]
    for pos, i in enumerate(order):
        key = TOPICS[i][0]
        step = {"id": f"set-{i}", "description": key.replace("_", " ")}
        if i in EDITED:
            step["file"] = f"{key}.py"
        save(step, f"DECISION {key} = {old[i]}" if i in REPLACED
             else f"For the {key.replace('_', ' ')} the team settled on {old[i]}.")
        for n in range(pos * size // len(TOPICS), (pos + 1) * size // len(TOPICS)):
            save({"id": f"work-{n}"}, noise[n])
    for n in range(rng.randint(2, 8)):                     # some unrelated failed attempts
        save({"id": f"try-{n}", "description": f"tidy module {n}"}, "", ok=False)
    (repo / "mail_server.py").write_text("HOST = 2\n", encoding="utf-8")
    for i in REPLACED:
        save({"id": f"change-{i}"}, f"DECISION {TOPICS[i][0]} = {new[i]}")
    state["pending_step_ids"] = [f"set-{i}" for i in ROLLED_BACK]

    row = {"packing": packing, "size": size, "budget": budget, "seed": seed, "needed": 0,
           "found": 0, "outdated": 0, "chars": 0, "correct": 0}
    for i, (key, question) in enumerate(TOPICS):
        step = {"id": f"ask-{i}", "description": question}
        lines = hook.before_step({"goal": question, "depends_on": [], "evidence": {}}, step, state)
        memory = "\n".join(lines)
        current = None if i in EDITED + ROLLED_BACK else new[i] if i in REPLACED else old[i]
        if current:
            row["needed"] += 1
            row["found"] += current in memory
        if i in EDITED + REPLACED + ROLLED_BACK:
            row["outdated"] += old[i] in memory
        row["chars"] += len(memory)
        if llm:
            reply = llm.complete(f"Memory, oldest first:\n{memory}\n\n{question}\nUse only the "
                                 "memory. Reply with one word, or UNKNOWN.", max_tokens=50)["text"]
            row["correct"] += (current or "unknown") in reply.lower()
    if packing == "embed" and retriever.last_error:
        raise SystemExit(f"Embeddings failed: {retriever.last_error}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["none", "gemini", "ollama"], default="none")
    ap.add_argument("--model", default=None)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--embeddings", action="store_true")
    a = ap.parse_args()
    llm = None if a.llm == "none" else make_llm(a.llm, a.model)
    trials, sizes, budgets = (1, [40], [900]) if llm else (a.trials, [20, 60], [600, 900, 1500])
    rows = []
    print(f"{'Unrelated':<11}{'Budget':<8}{'Packing':<9}{'Found':<9}{'Outdated':<10}{'Chars':<7}"
          + ("Correct" if llm else ""))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for size in sizes:
            for budget in budgets:
                for packing in ("old", "current") + (("embed",) if a.embeddings else ()):
                    group = [run(packing, size, budget, s, Path(tmp) / f"{size}_{budget}_{packing}_{s}", llm)
                             for s in range(trials)]
                    rows += group
                    total = lambda k: sum(r[k] for r in group)
                    print(f"{size:<11}{budget:<8}{packing:<9}"
                          f"{str(total('found')) + '/' + str(total('needed')):<9}"
                          f"{str(total('outdated')) + '/' + str(4 * trials):<10}"
                          f"{total('chars') // (8 * trials):<7}"
                          + (f"{total('correct')}/{8 * trials}" if llm else ""))
    out = Path(__file__).parent.parent / "data" / f"holdout_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"settings": vars(a), "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
