"""Text embedders.

- `hashing` needs no download and works offline. It hashes character n-grams, so
  it matches wording rather than meaning. Good for tests, CI and quick demos.
- `sentence-transformers` gives real semantic search. Install
  requirements-embeddings.txt and set EMBEDDER=sentence-transformers.
"""

import numpy as np


class HashingEmbedder:
    name = "hashing-char-3-5"

    def __init__(self, n_features: int = 4096):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = n_features
        self._vec = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._vec.transform([t.lower() for t in texts]).toarray().astype("float32")


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()
        self.name = model_name

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
        return np.asarray(vectors, dtype="float32")


def make_embedder(kind: str, model_name: str = ""):
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    raise ValueError(f"Unknown EMBEDDER '{kind}'. Use 'hashing' or 'sentence-transformers'.")
