"""Basic hygiene for memory text that came from tool output (pytest logs, file contents).

Lessons are built from test output, and memory is injected into later prompts, so a hostile
or accidental line such as "ignore previous instructions" in a log could act as an instruction.
This is a HEURISTIC filter, not a security guarantee: it removes obvious instruction-like lines,
control characters and prompt-template tokens, and tells you whether it changed anything.
"""
import re

_PATTERNS = [re.compile(p, re.I) for p in (
    r"ignore (all |any |the )?(previous|prior|above|earlier)",
    r"disregard (all |any |the )?(previous|prior|above|earlier|instructions)",
    r"\bnew instructions?\b",
    r"^\s*(system|assistant|user|developer)\s*[:>]",
    r"<\|[^>]*\|>|\[/?(INST|SYS)\]|</?(system|assistant|user)>",
    r"\byou (must|should|will) (now |instead )?(reveal|ignore|delete|run|execute|send|override)",
    r"\b(reveal|print) (the |your )?(system )?prompt\b",
)]
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def sanitize_untrusted(text, max_chars=300):
    """Return (clean_text, was_modified)."""
    raw = str(text)
    lines, modified = [], False
    for line in _CTRL.sub("", raw).splitlines() or [""]:
        if any(p.search(line) for p in _PATTERNS):
            lines.append("[instruction-like text removed]")
            modified = True
        else:
            lines.append(line)
    clean = " ".join(" ".join(lines).split())
    if len(clean) > max_chars:
        clean, modified = clean[:max_chars - 3] + "...", True
    return clean, modified or clean != " ".join(raw.split())
