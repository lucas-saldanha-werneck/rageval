"""Three offline retrievers: BM25, character n-gram cosine, and RRF fusion.

The n-gram retriever is a cheap stand-in for a dense (embedding) retriever so
the demo runs without a model or network. To test a real retriever, wrap it in
an object with `rank(query) -> list[doc_id]` and pass it to `evaluate`.
"""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text):
    return _TOKEN.findall(text.lower())


class BM25:
    name = "bm25"

    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = list(docs)
        self.k1, self.b = k1, b
        self.tf = {i: Counter(tokens(t)) for i, t in docs.items()}
        self.len = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avg = sum(self.len.values()) / max(len(self.len), 1)
        df = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = len(self.ids)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query):
        out = {}
        for i in self.ids:
            s = 0.0
            for w in tokens(query):
                f = self.tf[i].get(w, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                    s += self.idf[w] * f * (self.k1 + 1) / norm
            out[i] = s
        return out

    def rank(self, query):
        return _order(self.scores(query), self.ids)


def _ngrams(text, n=3):
    grams = Counter()
    for w in tokens(text):
        w = f"^{w}$"
        for j in range(max(len(w) - n + 1, 1)):
            grams[w[j:j + n]] += 1
    return grams


def _cos(a, b):
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class NgramCosine:
    name = "ngram"

    def __init__(self, docs):
        self.ids = list(docs)
        self.vec = {i: _ngrams(t) for i, t in docs.items()}

    def rank(self, query):
        q = _ngrams(query)
        return _order({i: _cos(q, v) for i, v in self.vec.items()}, self.ids)


class RRF:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (c + rank)."""

    def __init__(self, retrievers, c=60):
        self.parts, self.c = retrievers, c
        self.ids = retrievers[0].ids
        self.name = "rrf"

    def rank(self, query):
        score = Counter()
        for r in self.parts:
            for pos, d in enumerate(r.rank(query), start=1):
                score[d] += 1.0 / (self.c + pos)
        return _order(score, self.ids)


def _order(scores, ids):
    # Ties break by corpus order so results are reproducible.
    pos = {d: i for i, d in enumerate(ids)}
    return sorted(ids, key=lambda d: (-scores.get(d, 0.0), pos[d]))
