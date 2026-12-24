"""Assemble the project report from the benchmark result files.

Finds the NEWEST result file of each kind under data/ and data/results/, and writes
  outputs/REPORT.md   (paste into Word / GitHub)
  outputs/report.tex  (compile with pdflatex)

Sections marked TODO are for you to write. Every number in the tables comes straight
from the result files, so re-run this after any new benchmark.

    python -m benchmarks.make_report --title "Long-Horizon AI Agents" --author "Thanushree S"
"""
import argparse
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = [  # (file prefix, backend filter or None, heading, what it shows)
    ("benchmark_", "mock", "Token growth and crash recovery (mock model)",
     "Baseline vs Memory vs MEA agent; the run is interrupted halfway and restarted."),
    ("benchmark_", "ollama", "Same benchmark on a real local model",
     "Real-model check of the mock results; fewer trials because CPU inference is slow."),
    ("meabench_", None, "Failure injection and replanning",
     "Dead steps, transient faults and crashes; compares MEA with and without replanning."),
    ("durablebench_", None, "Durable recovery under file corruption",
     "Process killed mid-round, with and without a torn JSON file."),
    ("askbench_", None, "Human-in-the-loop (ASK) on an ambiguous step",
     "What asking a person buys compared with letting the executor guess."),
]
LABELS = {"completion_pct": "Done %", "unique_verified": "Verified", "verified_steps": "Verified",
          "llm_calls": "LLM calls", "repeated_steps": "Repeated", "rejected_attempts": "Rejected",
          "replan_events": "Replans", "replans": "Replans", "blocked_steps": "Blocked",
          "input_tokens": "Input tokens", "output_tokens": "Output tokens",
          "peak_prompt_tokens": "Peak prompt", "recall_pct": "Recall %", "steps": "Steps",
          "agent": "Agent", "arm": "Arm", "trials": "Trials", "scenario": "Scenario",
          "stopped": "Stopped", "rounds": "Rounds", "completed_pct": "Done %",
          "answer_in_prompt_pct": "Answer in prompt %", "answer_in_output_pct": "Answer in output %"}
SKIP = {"avg_prompt_tokens", "memory_seconds", "elapsed_seconds", "peak_python_kb", "integrity_flags"}


def newest(prefix, backend):
    files = sorted(list((ROOT / "data").glob(prefix + "*.json")) + list((ROOT / "data/results").glob(prefix + "*.json")),
                   key=lambda p: p.name.split("_", 1)[1])
    for f in reversed(files):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(d, dict) and isinstance(d.get("summary"), list) and d["summary"]:
            if backend is None or d.get("backend") == backend:
                return f, d
    return None, None


def fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def columns(rows):
    keys = []
    for r in rows:
        for k, v in r.items():
            if k not in keys and k not in SKIP and not isinstance(v, (dict, list)):
                keys.append(k)
    return keys


def md_table(rows):
    cols = columns(rows)
    out = ["| " + " | ".join(LABELS.get(c, c.replace("_", " ").title()) for c in cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def tex_escape(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def tex_table(rows, caption, label):
    cols = columns(rows)
    head = " & ".join(tex_escape(LABELS.get(c, c.replace("_", " ").title())) for c in cols)
    body = "\n".join(" & ".join(tex_escape(fmt(r.get(c, ""))) for c in cols) + r" \\" for r in rows)
    return (f"\\begin{{table}}[h]\\centering\\small\n\\caption{{{tex_escape(caption)}}}\\label{{{label}}}\n"
            f"\\resizebox{{\\textwidth}}{{!}}{{\\begin{{tabular}}{{{'l' * len(cols)}}}\\hline\n{head} \\\\ \\hline\n"
            f"{body}\n\\hline\\end{{tabular}}}}\n\\end{{table}}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="Long-Horizon AI Agents: Persistent Memory, Bounded Context and Fault Recovery")
    ap.add_argument("--author", default="Your Name")
    a = ap.parse_args()
    sections, found = [], []
    for i, (prefix, backend, heading, blurb) in enumerate(KINDS):
        f, d = newest(prefix, backend)
        if not f:
            sections.append((heading, blurb, None, None, None))
            continue
        model = f"{d.get('backend')}" + (f" / {d['model']}" if d.get("model") else "") if d.get("backend") else "n/a"
        trials = d.get("settings", {}).get("trials", "?")
        found.append(f.name)
        sections.append((heading, blurb, d["summary"], f"{f.name} - backend {model}, {trials} trial(s) per row", f"tab:{i}"))

    md = [f"# {a.title}", f"**{a.author}** - generated {date.today():%d %B %Y}", "",
          "## 1. Abstract", "TODO: 150 words. Problem, approach (Manager-Executor-Auditor + durable memory), headline results.", "",
          "## 2. Problem and motivation",
          "TODO: context-window growth (quadratic tokens), loss of early facts, crashes that restart from scratch, "
          "steps that can never pass (infinite retry).", "",
          "## 3. Method", "TODO: describe Manager, Executor (fresh context), Auditor (independent), MemoryManager "
          "(JSON, bounded context), durable layer (journal, checkpoints, reconcile), Replanner, optional SandboxAuditor.", "",
          "## 4. Results"]
    tex = [r"\documentclass[11pt,a4paper]{article}", r"\usepackage[margin=2.2cm]{geometry}",
           r"\usepackage{graphicx,booktabs}", r"\graphicspath{{data/results/charts/}}",
           f"\\title{{{tex_escape(a.title)}}}", f"\\author{{{tex_escape(a.author)}}}", r"\date{\today}",
           r"\begin{document}\maketitle", r"\section{Abstract}", "TODO.", r"\section{Method}", "TODO.", r"\section{Results}"]
    for heading, blurb, rows, src, label in sections:
        md += [f"### {heading}", blurb, ""]
        tex += [f"\\subsection{{{tex_escape(heading)}}}", tex_escape(blurb)]
        if rows:
            md += [md_table(rows), "", f"*Source: {src}*", ""]
            tex += [tex_table(rows, heading, label)]
        else:
            md += ["*No result file found yet - run the matching benchmark and re-run this script.*", ""]
            tex += [r"\emph{No result file found yet.}"]
    charts = sorted((ROOT / "data/results/charts").glob("*.svg"))
    if charts:
        md += ["### Charts", *[f"- `{c.relative_to(ROOT).as_posix()}`" for c in charts], ""]
    md += ["## 5. Limitations (be upfront)",
           "- The default auditor checks structure (labels, codes, length); behavioural checks need SandboxAuditor with step tests.",
           "- Mock-model results show the mechanism; only real-model rows support claims about model behaviour.",
           "- Token counts are estimates (characters / 4).",
           "- The sandbox is best-effort process isolation, not a security boundary.", "",
           "## 6. Conclusion and future work", "TODO.", "", "## References",
           "TODO: LongHorizon-Harness, Plan-and-Act, and any others you cite.", ""]
    tex += [r"\section{Limitations}", "See REPORT.md.", r"\section{Conclusion}", "TODO.", r"\end{document}"]
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    (out / "report.tex").write_text("\n".join(tex), encoding="utf-8")
    print("Used:", ", ".join(found) or "no result files")
    print(f"Wrote {out / 'REPORT.md'} and {out / 'report.tex'}")


if __name__ == "__main__":
    main()