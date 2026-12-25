"""Text embedders.

Two interchangeable backends behind one interface:
- SentenceTransformerEmbedder: a small neural model (all-MiniLM-L6-v2) run locally. Default.
- TfidfEmbedder: word-frequency vectors from scikit-learn. No model download, so it is used
  in CI and as a fallback when the neural model is not installed.
Choose with the EMBEDDER environment variable: "sentence-transformers" or "tfidf".
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    name: str

    def fit(self, texts: list[str]) -> None:
        """Learn from the corpus if the method needs it (TF-IDF does; neural models do not)."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised vector per text, so a dot product is cosine similarity."""


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class TfidfEmbedder(Embedder):
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self._vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder.fit() must be called on the corpus first")
        return _normalise(self._vectorizer.transform(texts).toarray())


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # optional heavy dependency
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def get_embedder(kind: str | None = None) -> Embedder:
    kind = (kind or os.getenv("EMBEDDER", "sentence-transformers")).lower()
    if kind == "tfidf":
        return TfidfEmbedder()
    try:
        return SentenceTransformerEmbedder()
    except Exception as exc:  # not installed, or the model cannot be downloaded
        print(f"[embeddings] sentence-transformers unavailable ({exc.__class__.__name__}); using TF-IDF")
        return TfidfEmbedder()
