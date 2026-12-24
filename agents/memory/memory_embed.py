"""Optional embedding retrieval, to compare against BM25 (closes "keyword retrieval only").

Stdlib only. The embedder is injected, so the code is testable without a model; the default
`ollama_embed_fn` calls a local Ollama server (POST /api/embed). If the embedder fails, the
retriever falls back to BM25 and records why in `last_error`, so a run never breaks on it.

HybridRetriever fuses the BM25 ranking and the embedding ranking with reciprocal rank fusion
(RRF), then applies the same recency + importance + dependency-boost scoring as Retriever.
It has the same build_context API, so it can be passed to MemoryHook(retriever=...).
"""
import hashlib
import json
import math
import urllib.request
from pathlib import Path

from agents.memory.memory_items import Retriever, bm25_scores


def ollama_embed_fn(model="nomic-embed-text", host="http://localhost:11434", timeout=30):
    def embed(texts):
        body = json.dumps({"model": model, "input": list(texts)}).encode()
        req = urllib.request.Request(host.rstrip("/") + "/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())["embeddings"]
    return embed


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


class EmbeddingIndex:
    """Caches one vector per distinct text (by hash), in memory and optionally on disk."""

    def __init__(self, embed_fn, cache_path=None):
        self.embed_fn = embed_fn
        self.path = Path(cache_path) if cache_path else None
        self.cache = json.loads(self.path.read_text("utf-8")) if self.path and self.path.exists() else {}
        self.calls = 0                                   # embed_fn invocations (cost visibility)

    @staticmethod
    def _key(text):
        return hashlib.sha256(str(text).encode()).hexdigest()[:20]

    def vectors(self, texts):
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self.cache]
        if missing:
            vecs = self.embed_fn(missing)
            if len(vecs) != len(missing):
                raise ValueError("embedder returned the wrong number of vectors")
            self.calls += 1
            for t, v in zip(missing, vecs):
                self.cache[self._key(t)] = list(v)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.cache), encoding="utf-8")
        return [self.cache[self._key(t)] for t in texts]


class HybridRetriever(Retriever):
    def __init__(self, embed_fn, *, cache_path=None, k_rrf=60, **kwargs):
        super().__init__(**kwargs)
        self.index = EmbeddingIndex(embed_fn, cache_path)
        self.k_rrf = k_rrf
        self.last_error = None

    def _relevance(self, query, act):
        """Relevance in [0, 1] per item id: RRF of BM25 and embedding similarity."""
        bm = bm25_scores(query, {i.id: i.text for i in act})
        score = {i.id: 0.0 for i in act}
        for rank, (iid, s) in enumerate(sorted(bm.items(), key=lambda kv: -kv[1])):
            if s > 0:                                    # zero BM25 means "no lexical evidence"
                score[iid] += 1.0 / (self.k_rrf + rank + 1)
        try:
            vecs = self.index.vectors([query] + [i.text for i in act])
            sims = {i.id: cosine(vecs[0], v) for i, v in zip(act, vecs[1:])}
            for rank, (iid, _) in enumerate(sorted(sims.items(), key=lambda kv: -kv[1])):
                score[iid] += 1.0 / (self.k_rrf + rank + 1)
            self.last_error = None
        except Exception as exc:                         # network, model missing, bad shape...
            self.last_error = f"{type(exc).__name__}: {exc}"
        top = max(score.values()) or 1.0
        return {k: v / top for k, v in score.items()}

    def rank(self, store, query, boost_steps=()):
        act = store.active()
        if not act:
            return []
        rel = self._relevance(query, act)
        hi = max(i.seq for i in act) or 1
        scored = []
        for i in act:
            s = self.w_rel * rel[i.id] + self.w_rec * i.seq / hi + self.w_imp * i.importance
            if i.step_id and i.step_id in boost_steps:
                s += 0.5
            scored.append((s, i))
        scored.sort(key=lambda p: (-p[0], -p[1].seq))
        return scored
