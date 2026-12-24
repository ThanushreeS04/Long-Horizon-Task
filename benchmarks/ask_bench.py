"""Human-in-the-loop (ASK) benchmark: what does asking a person buy you on an ambiguous task?

One step of the plan needs information only a human has (the region). Four arms:

  autonomous      no question is asked; the executor guesses (needs_input removed)
  ask_off         the manager asks, nobody answers -> run stops with status 'ask', state saved
  ask_answered    the manager asks, a person answers immediately
  ask_then_resume ask_off first (session 1 stops), then a NEW agent answers and resumes

HONEST SCOPE: with --llm mock the 'answer in output' column is always 0 (the mock model ignores
guidance), so only the mechanism columns are meaningful. Use --llm ollama for real behaviour.

    python -m benchmarks.ask_bench
    python -m benchmarks.ask_bench --llm ollama --model qwen2.5:3b --trials 5
"""
import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

from agents.llm.backends import MockLLM, make_llm
from agents.llm_agents import make_plan
from agents.mea import MEAAgent
from agents.workflow import add_dependencies

GOAL = "Plan a product launch, compare markets, then write a recommendation"
ASK_STEP = 3
QUESTION = "Which region is the launch for?"
ANSWER = "The launch is for the EU only, so GDPR applies."
MARKER = "GDPR"


class Spy:
    """Wraps any backend and remembers every executor prompt and output by step index."""

    def __init__(self, llm):
        self.llm, self.name = llm, llm.name
        self.prompts, self.outputs = {}, {}

    def complete(self, prompt, kind="step", max_tokens=500, meta=None):
        r = self.llm.complete(prompt, kind, max_tokens, meta)
        if kind == "step" and meta:
            self.prompts.setdefault(meta["index"], []).append(prompt)
            self.outputs.setdefault(meta["index"], []).append(r["text"])
        return r


def make_task(n, ask):
    steps = add_dependencies(make_plan(MockLLM(), GOAL, n)[0])
    if ask:
        steps[ASK_STEP - 1].update(needs_input=True, question=QUESTION)
    return {"task_id": "ask-bench", "goal": GOAL, "success_criteria": [], "steps": steps}


def run_arm(arm, llm_name, model, n):
    spy = Spy(make_llm(llm_name, model))
    path = Path(tempfile.mkdtemp()) / "m.json"
    task = make_task(n, ask=arm != "autonomous")
    answer = (lambda q: ANSWER)
    reports = []
    if arm == "autonomous":
        reports.append(MEAAgent(spy, path).run(task))
    elif arm == "ask_off":
        reports.append(MEAAgent(spy, path, ask_fn=None).run(task))
    elif arm == "ask_answered":
        reports.append(MEAAgent(spy, path, ask_fn=answer).run(task))
    elif arm == "ask_then_resume":
        reports.append(MEAAgent(spy, path, ask_fn=None).run(task))
        reports.append(MEAAgent(spy, path, ask_fn=answer).run(task))     # fresh agent = "new process"
    executed = [e for r in reports for e in r.get("executed", [])]
    seen, repeated = set(), 0
    for sid, ok in executed:
        repeated += sid in seen
        if ok:
            seen.add(sid)
    prompts = " ".join(spy.prompts.get(ASK_STEP, []))
    outputs = " ".join(spy.outputs.get(ASK_STEP, []))
    last = reports[-1]
    return {"arm": arm, "completed": bool(last["completed"]), "stopped": last["stopped_because"],
            "rounds": sum(r["rounds"] for r in reports),
            "llm_calls": sum(r["llm_calls"] for r in reports),
            "input_tokens": sum(r["input_tokens"] for r in reports),
            "repeated_steps": repeated,
            "answer_in_prompt": MARKER in prompts, "answer_in_output": MARKER in outputs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["mock", "anthropic", "ollama"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arms = ["autonomous", "ask_off", "ask_answered", "ask_then_resume"]
    rows = []
    for arm in arms:
        trials = [run_arm(arm, a.llm, a.model, a.steps) for _ in range(a.trials)]
        agg = {"arm": arm, "trials": a.trials}
        for k in ("completed", "answer_in_prompt", "answer_in_output"):
            agg[k + "_pct"] = round(100 * sum(t[k] for t in trials) / a.trials, 1)
        for k in ("rounds", "llm_calls", "input_tokens", "repeated_steps"):
            agg[k] = round(sum(t[k] for t in trials) / a.trials, 1)
        agg["stopped"] = trials[-1]["stopped"]
        rows.append(agg)
    hdr = f"{'Arm':<17}{'Done%':>7}{'Stopped':>11}{'Rounds':>8}{'Calls':>7}{'InTok':>8}{'Redone':>8}{'Ans>prompt%':>13}{'Ans>output%':>13}"
    print(f"Backend: {a.llm}{'/' + a.model if a.model else ''}  steps={a.steps}  trials={a.trials}\n")
    print(hdr + "\n" + "-" * len(hdr))
    for r in rows:
        print(f"{r['arm']:<17}{r['completed_pct']:>7}{r['stopped']:>11}{r['rounds']:>8}{r['llm_calls']:>7}"
              f"{r['input_tokens']:>8}{r['repeated_steps']:>8}{r['answer_in_prompt_pct']:>13}{r['answer_in_output_pct']:>13}")
    out = Path(a.out) if a.out else Path("data") / f"askbench_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"backend": a.llm, "model": a.model,
                               "settings": {"steps": a.steps, "trials": a.trials}, "summary": rows}, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()