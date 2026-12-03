import json
import math
import os

import pytest

from rageval import metrics
from rageval.__main__ import main
from rageval.evaluate import check_gate, evaluate, load_corpus, load_jsonl
from rageval.retrievers import BM25, RRF, NgramCosine, tokens

HERE = os.path.dirname(__file__)
EX = os.path.join(HERE, "..", "examples")
DOCS = {"a": "red apple pie", "b": "blue car engine", "c": "green apple tree"}


def test_hit_and_recall():
    assert metrics.hit_at_k(["x", "a"], {"a"}, 1) == 0.0
    assert metrics.hit_at_k(["x", "a"], {"a"}, 2) == 1.0
    assert metrics.recall_at_k(["a", "x", "b"], {"a", "b"}, 2) == 0.5
    assert metrics.recall_at_k(["a"], set(), 3) == 0.0


def test_reciprocal_rank():
    assert metrics.reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank(["x"], {"a"}) == 0.0
    assert metrics.reciprocal_rank(["x", "a"], {"a"}, k=1) == 0.0


def test_ndcg_perfect_and_worse():
    assert metrics.ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)
    worse = metrics.ndcg_at_k(["x", "a"], {"a"}, 2)
    assert worse == pytest.approx(1 / math.log2(3))
    assert metrics.ndcg_at_k(["a"], set(), 2) == 0.0


def test_tokens_lowercase_and_punctuation():
    assert tokens("VPN error-809!") == ["vpn", "error", "809"]


def test_bm25_ranks_matching_doc_first():
    assert BM25(DOCS).rank("apple pie")[0] == "a"


def test_bm25_no_match_is_stable_corpus_order():
    assert BM25(DOCS).rank("zzz") == ["a", "b", "c"]


def test_ngram_handles_typo():
    assert NgramCosine(DOCS).rank("engin")[0] == "b"


def test_rrf_combines_lists():
    r = RRF([BM25(DOCS), NgramCosine(DOCS)])
    assert r.rank("apple tree")[0] == "c"
    assert sorted(r.rank("apple")) == ["a", "b", "c"]


def test_rrf_formula_single_list():
    class Fixed:
        ids = ["a", "b"]
        name = "fixed"

        def rank(self, q):
            return ["b", "a"]

    assert RRF([Fixed()]).rank("q") == ["b", "a"]


def test_evaluate_summary_values():
    golden = [{"query": "apple pie", "relevant": ["a"]},
              {"query": "engine", "relevant": ["b"]}]
    summ, rows = evaluate(BM25(DOCS), golden, k=1)
    assert summ["hit@1"] == 1.0 and summ["mrr"] == 1.0 and summ["n"] == 2
    assert len(rows) == 2 and rows[0]["top"] == ["a"]


def test_gate_flags_regression_and_respects_tolerance():
    base = {"name": "rrf", "k": 3, "n": 5, "hit@3": 0.8, "mrr": 0.6}
    now = {"hit@3": 0.7, "mrr": 0.6}
    assert check_gate(now, base) == ["hit@3: 0.700 < baseline 0.800"]
    assert check_gate(now, base, tolerance=0.15) == []


def test_examples_load():
    docs = load_corpus(os.path.join(EX, "corpus.jsonl"))
    golden = load_jsonl(os.path.join(EX, "golden.jsonl"))
    assert len(docs) == 16 and len(golden) == 14
    assert all(set(g["relevant"]) <= set(docs) for g in golden)


def test_cli_baseline_roundtrip(tmp_path, capsys):
    corpus = os.path.join(EX, "corpus.jsonl")
    golden = os.path.join(EX, "golden.jsonl")
    base = tmp_path / "base.json"
    assert main(["--corpus", corpus, "--golden", golden, "--save-baseline", str(base)]) == 0
    assert main(["--corpus", corpus, "--golden", golden, "--baseline", str(base)]) == 0
    saved = json.loads(base.read_text())
    saved["hit@3"] = 1.0
    base.write_text(json.dumps(saved))
    assert main(["--corpus", corpus, "--golden", golden, "--baseline", str(base)]) == 1
    assert "REGRESSION" in capsys.readouterr().out


def test_example_run_is_deterministic():
    golden = load_jsonl(os.path.join(EX, "golden.jsonl"))
    docs = load_corpus(os.path.join(EX, "corpus.jsonl"))
    a = evaluate(RRF([BM25(docs), NgramCosine(docs)]), golden)[0]
    b = evaluate(RRF([BM25(docs), NgramCosine(docs)]), golden)[0]
    assert a == b
