"""Measure retrieval quality on a small labelled question set.

For each question we know which document holds the answer. We report:
- hit@k: share of questions where that document appears in the top k results
- MRR: mean reciprocal rank of the first correct result

Usage:
    python -m eval.eval_retrieval                  # hybrid search (default)
    python -m eval.eval_retrieval --compare        # vector vs keyword vs hybrid
    python -m eval.eval_retrieval --min-hit-rate 0.9   # fail (exit 1) below this; used in CI
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from app.config import load_settings
from app.embeddings import make_embedder
from app.ingest import make_chunks
from app.store import Store

ROOT = Path(__file__).resolve().parent.parent


def build_store(settings) -> Store:
    store = Store(Path(tempfile.mkdtemp()), make_embedder(settings.embedder, settings.st_model))
    for path in sorted((ROOT / "sample_docs").glob("*.md")):
        store.add(make_chunks(path.name, path.read_bytes(), settings.chunk_size, settings.chunk_overlap))
    return store


def evaluate(store: Store, questions: list[dict], k: int, method: str) -> dict:
    hits, rr = 0, 0.0
    for q in questions:
        if method == "hybrid":
            ranked = [c["source"] for c, _ in store.search(q["question"], k)]
        else:
            rank_fn = store.vector_ranking if method == "vector" else store.keyword_ranking
            ranked = [store.chunks[i]["source"] for i in rank_fn(q["question"], k)]
        if q["source"] in ranked:
            hits += 1
            rr += 1 / (ranked.index(q["source"]) + 1)
    n = len(questions)
    return {"method": method, "k": k, "questions": n, "hit_rate": round(hits / n, 3), "mrr": round(rr / n, 3)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--min-hit-rate", type=float, default=None)
    args = parser.parse_args()

    settings = load_settings()
    questions = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line.strip()]
    store = build_store(settings)
    methods = ["vector", "keyword", "hybrid"] if args.compare else ["hybrid"]
    results = [evaluate(store, questions, args.k, m) for m in methods]
    print(f"embedder: {store.embedder.name}, chunks: {len(store.chunks)}")
    for r in results:
        print(f"{r['method']:>8}  hit@{r['k']} = {r['hit_rate']:.3f}   MRR = {r['mrr']:.3f}   ({r['questions']} questions)")

    hybrid = results[-1]
    if args.min_hit_rate is not None and hybrid["hit_rate"] < args.min_hit_rate:
        print(f"FAIL: hit rate {hybrid['hit_rate']} is below {args.min_hit_rate}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
