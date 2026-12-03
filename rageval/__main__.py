import argparse
import json
import sys

from .evaluate import check_gate, evaluate, load_corpus, load_jsonl
from .retrievers import BM25, RRF, NgramCosine


def main(argv=None):
    p = argparse.ArgumentParser(prog="rageval", description="Evaluate retrievers against a golden set.")
    p.add_argument("--corpus", required=True, help="JSONL of {id, text}")
    p.add_argument("--golden", required=True, help="JSONL of {query, relevant:[ids]}")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--save-baseline", help="write the rrf summary to this JSON file")
    p.add_argument("--baseline", help="fail (exit 1) if rrf falls below this JSON file")
    p.add_argument("--tolerance", type=float, default=0.0)
    a = p.parse_args(argv)

    docs = load_corpus(a.corpus)
    golden = load_jsonl(a.golden)
    bm25, ng = BM25(docs), NgramCosine(docs)
    systems = [bm25, ng, RRF([bm25, ng])]

    key = f"recall@{a.k}"
    print(f"{'retriever':<8} {'hit@'+str(a.k):>6} {key:>9} {'mrr':>6} {'ndcg@'+str(a.k):>7}")
    results = {}
    for s in systems:
        summ, rows = evaluate(s, golden, a.k)
        results[s.name] = (summ, rows)
        print(f"{s.name:<8} {summ[f'hit@{a.k}']:>6.2f} {summ[key]:>9.2f} "
              f"{summ['mrr']:>6.2f} {summ[f'ndcg@{a.k}']:>7.2f}")

    print(f"\nQueries where rrf misses the answer in the top {a.k}:")
    misses = [r for r in results["rrf"][1] if r["hit"] == 0]
    for r in misses or []:
        print(f"  - {r['query']!r} wanted {r['relevant']} got {r['top']}")
    if not misses:
        print("  (none)")

    print("\nQueries where one retriever found the answer and the other did not:")
    split = 0
    for rb, rn in zip(results["bm25"][1], results["ngram"][1]):
        if rb["hit"] != rn["hit"]:
            split += 1
            who = "bm25" if rb["hit"] else "ngram"
            print(f"  - {rb['query']!r}: only {who} found it")
    if not split:
        print("  (none)")

    summary = results["rrf"][0]
    if a.save_baseline:
        with open(a.save_baseline, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if a.baseline:
        with open(a.baseline, encoding="utf-8") as f:
            fails = check_gate(summary, json.load(f), a.tolerance)
        if fails:
            print("\nREGRESSION:\n  " + "\n  ".join(fails))
            return 1
        print("\nGate passed: rrf is at or above the baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
