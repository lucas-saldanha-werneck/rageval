# rageval

A small harness that scores a retriever against a golden set of questions and fails when the score drops. Pure Python standard library, no network, no model.

Independent demo, not affiliated with BairesDev. The documents and questions in `examples/` are invented sample data about a made-up company.

## Why

When you change a RAG pipeline (new chunking, a reranker, a hybrid search switch), the answers feel better or worse, and nobody can say by how much. A golden set of questions with the documents that should come back turns that into numbers you can check in CI.

## What it does

- Loads a corpus (`{id, text}` per line) and a golden set (`{query, relevant: [ids]}` per line).
- Scores three retrievers: BM25, a character n-gram cosine retriever (a cheap stand-in for embeddings, so the demo runs offline), and reciprocal rank fusion (RRF) of the two.
- Reports hit@k, recall@k, MRR and nDCG@k.
- Lists the questions where fusion misses, and the questions where only one retriever found the answer.
- `--save-baseline` stores the fused scores. `--baseline` exits with code 1 if any metric falls below the stored value, so a pull request that makes retrieval worse fails the build.

To test your own retriever, write a class with a `name`, an `ids` list and a `rank(query)` method that returns doc ids, best first, and pass it to `rageval.evaluate.evaluate`.

## Run it

Python 3.12 or newer.

```sh
git clone https://github.com/lucas-saldanha-werneck/rageval.git
cd rageval
python -m rageval --corpus examples/corpus.jsonl --golden examples/golden.jsonl -k 3

# regression gate
python -m rageval --corpus examples/corpus.jsonl --golden examples/golden.jsonl --save-baseline baseline.json
python -m rageval --corpus examples/corpus.jsonl --golden examples/golden.jsonl --baseline baseline.json
```

Tests: `pip install pytest && python -m pytest -q`.

## A result from the sample data

With 16 documents and 14 questions, k=3:

| retriever | hit@3 | MRR |
|---|---|---|
| bm25 | 0.79 | 0.63 |
| ngram | 0.79 | 0.66 |
| rrf | 0.64 | 0.60 |

Fusing the two lowered hit@3 from 0.79 to 0.64. Each retriever alone found 11 of 14 answers, but they missed different ones (bm25 alone found the laptop question, ngram alone found the remote-work one). RRF found 9 of 14: the answer sat at a middling rank in both lists, so fusion did not lift it into the top three. Hybrid search is not better by default. You have to measure it on your own questions, and this is the kind of check the tool is for. This is a statement about this toy data and these toy retrievers, not about hybrid search in general.

## What was tested

- Unit tests for each metric, with hand-computed values (14 tests, all offline).
- BM25 ranking, the typo case for n-grams, RRF ordering, stable tie-breaking.
- The baseline file round trip: save, pass, then fail after the stored score is raised.
- The sample files load and every golden id exists in the corpus.
- CI runs the tests and the sample report on every push.

## What was not tested

- No real embedding model, vector database or reranker. The n-gram retriever is a stand-in.
- No large corpus. The sample has 16 documents, so differences of one question move the scores by about 7 points.
- No confidence intervals or significance tests.
- Relevance is binary. Graded relevance and answer-quality (LLM-judge) checks are not covered.
- Only English text and ASCII tokenization.
