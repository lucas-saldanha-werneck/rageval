"""Ranking metrics. A ranking is a list of doc ids, best first.
`relevant` is the set of doc ids that count as correct answers."""
import math


def hit_at_k(ranking, relevant, k):
    return 1.0 if any(d in relevant for d in ranking[:k]) else 0.0


def recall_at_k(ranking, relevant, k):
    if not relevant:
        return 0.0
    found = len(set(ranking[:k]) & set(relevant))
    return found / len(relevant)


def reciprocal_rank(ranking, relevant, k=None):
    top = ranking if k is None else ranking[:k]
    for i, d in enumerate(top, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranking, relevant, k):
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 1)
              for i, d in enumerate(ranking[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1)
                for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal
