import json
from . import metrics


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path):
    return {r["id"]: r["text"] for r in load_jsonl(path)}


def evaluate(retriever, golden, k=3):
    """Return (summary, per_query). Each golden row: {query, relevant: [ids]}."""
    rows = []
    for g in golden:
        rel = set(g["relevant"])
        ranking = retriever.rank(g["query"])
        rows.append({
            "query": g["query"],
            "relevant": sorted(rel),
            "top": ranking[:k],
            "hit": metrics.hit_at_k(ranking, rel, k),
            "recall": metrics.recall_at_k(ranking, rel, k),
            "rr": metrics.reciprocal_rank(ranking, rel),
            "ndcg": metrics.ndcg_at_k(ranking, rel, k),
        })
    n = max(len(rows), 1)
    summary = {
        "name": retriever.name,
        "k": k,
        "n": len(rows),
        f"hit@{k}": sum(r["hit"] for r in rows) / n,
        f"recall@{k}": sum(r["recall"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
        f"ndcg@{k}": sum(r["ndcg"] for r in rows) / n,
    }
    return summary, rows


def check_gate(summary, baseline, tolerance=0.0):
    """List metrics that fell below the baseline by more than `tolerance`."""
    failures = []
    for key, base in baseline.items():
        if key in ("name", "k", "n"):
            continue
        if key in summary and summary[key] < base - tolerance:
            failures.append(f"{key}: {summary[key]:.3f} < baseline {base:.3f}")
    return failures
