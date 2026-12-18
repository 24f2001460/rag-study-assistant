"""Chunk store with hybrid search: FAISS vectors + BM25 keywords, merged with
Reciprocal Rank Fusion (RRF). Saved to disk so uploads survive a restart."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk

STOPWORDS = set(
    "a an the is are was were be been being of to in on for and or with by as at from "
    "that this these those it its what which how why when who whom does do did can could "
    "should would will into than then there their about i you we they he she me my".split()
)
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class Store:
    def __init__(self, data_dir: Path, embedder):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.chunks: list[dict] = []
        self.vectors = np.zeros((0, embedder.dim), dtype="float32")
        self._load()
        self._rebuild()

    # ---- persistence -------------------------------------------------
    @property
    def _meta_path(self) -> Path:
        return self.dir / "chunks.json"

    @property
    def _vec_path(self) -> Path:
        return self.dir / "vectors.npy"

    def _load(self) -> None:
        if not (self._meta_path.exists() and self._vec_path.exists()):
            return
        saved = json.loads(self._meta_path.read_text())
        # Vectors from a different embedder can't be mixed with new ones.
        if saved.get("embedder") != self.embedder.name or saved.get("dim") != self.embedder.dim:
            return
        self.chunks = saved["chunks"]
        self.vectors = np.load(self._vec_path)

    def _save(self) -> None:
        meta = {"embedder": self.embedder.name, "dim": self.embedder.dim, "chunks": self.chunks}
        self._meta_path.write_text(json.dumps(meta))
        np.save(self._vec_path, self.vectors)

    def _rebuild(self) -> None:
        self.index = faiss.IndexFlatIP(self.embedder.dim)  # cosine, as vectors are normalised
        if len(self.vectors):
            self.index.add(self.vectors)
        self.bm25 = BM25Okapi([tokenize(c["text"]) or ["_"] for c in self.chunks]) if self.chunks else None

    # ---- documents ---------------------------------------------------
    def has_doc(self, doc_id: str) -> bool:
        return any(c["doc_id"] == doc_id for c in self.chunks)

    def add(self, chunks: list[Chunk]) -> int:
        known = {c["id"] for c in self.chunks}
        new = [asdict(c) for c in chunks if c.id not in known]
        if not new:
            return 0
        vectors = self.embedder.embed([c["text"] for c in new])
        self.chunks.extend(new)
        self.vectors = np.vstack([self.vectors, vectors])
        self._rebuild()
        self._save()
        return len(new)

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(c["doc_id"], {"id": c["doc_id"], "source": c["source"], "chunks": 0, "pages": set()})
            d["chunks"] += 1
            if c["page"] is not None:
                d["pages"].add(c["page"])
        return [{**d, "pages": len(d["pages"]) or None} for d in docs.values()]

    def delete(self, doc_id: str) -> bool:
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        if len(keep) == len(self.chunks):
            return False
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, self.embedder.dim), dtype="float32")
        self._rebuild()
        self._save()
        return True

    # ---- search ------------------------------------------------------
    def vector_ranking(self, query: str, n: int) -> list[int]:
        _, ids = self.index.search(self.embedder.embed([query]), n)
        return [int(i) for i in ids[0] if i >= 0]

    def keyword_ranking(self, query: str, n: int) -> list[int]:
        tokens = tokenize(query)
        if not tokens or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokens)
        return [int(i) for i in np.argsort(-scores)[:n] if scores[i] > 0]

    def search(self, query: str, k: int = 4) -> list[tuple[dict, float]]:
        """Top-k chunks by RRF over the vector and keyword rankings."""
        if not self.chunks:
            return []
        n = min(len(self.chunks), max(3 * k, 10))
        fused: dict[int, float] = {}
        for ranking in (self.vector_ranking(query, n), self.keyword_ranking(query, n)):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        best = sorted(fused.items(), key=lambda item: -item[1])[:k]
        return [(self.chunks[i], round(score, 5)) for i, score in best]
