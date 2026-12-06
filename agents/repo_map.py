"""Repository grounding: file hashes, a compact symbol map, and BM25 file localisation.
Stdlib only. Lets memory items point at real files and be checked against the repo."""
import ast
import hashlib
from pathlib import Path

from .memory_items import bm25_scores

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".agent-state", ".pytest_cache"}


class RepoGrounding:
    def __init__(self, root):
        self.root = Path(root)

    def files(self, suffix=".py"):
        return sorted(p for p in self.root.rglob(f"*{suffix}")
                      if not (set(p.relative_to(self.root).parts) & SKIP_DIRS))

    def hash_of(self, rel_path):
        """sha256 of the file now, or None if it is gone. Plug into ItemStore.refresh_staleness."""
        p = self.root / rel_path
        try:
            return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        except OSError:
            return None

    def symbols(self, rel_path):
        """['class Foo', 'def bar(a, b)', 'Foo.baz(self)'] - signatures only, no bodies."""
        try:
            tree = ast.parse((self.root / rel_path).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            return []
        out = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                out.append(f"class {node.name}")
                out += [f"{node.name}.{n.name}({', '.join(a.arg for a in n.args.args)})"
                        for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(f"def {node.name}({', '.join(a.arg for a in node.args.args)})")
        return out

    def repo_map(self, max_chars=1500, query=None, top_files=None):
        """Aider-style map: file -> symbols. With a query, the most relevant files come first."""
        docs = {str(p.relative_to(self.root)).replace("\\", "/"):
                str(p.relative_to(self.root)) + " " + " ".join(self.symbols(p.relative_to(self.root)))
                for p in self.files()}
        order = list(docs)
        if query:
            sc = bm25_scores(query, docs)
            order = sorted(docs, key=lambda k: (-sc[k], k))
        if top_files:
            order = order[:top_files]
        lines, used = [], 0
        for rel in order:
            syms = self.symbols(rel)
            line = rel + (": " + "; ".join(syms[:12]) if syms else "")
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

    def localize(self, query, k=5):
        """Rank files for an issue/step description (cold-start localisation)."""
        docs = {str(p.relative_to(self.root)).replace("\\", "/"):
                str(p.relative_to(self.root)) + " " + " ".join(self.symbols(p.relative_to(self.root)))
                for p in self.files()}
        sc = bm25_scores(query, docs)
        return [f for f in sorted(docs, key=lambda x: (-sc[x], x))[:k] if sc[f] > 0]
