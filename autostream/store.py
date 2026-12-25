"""Vector store: chunks and their embeddings in an in-memory Chroma collection."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import chromadb

from .embeddings import Embedder
from .ingest import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float     # cosine similarity, 1.0 = identical meaning


class VectorStore:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks = {c.id: c for c in chunks}
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        client = chromadb.EphemeralClient()
        # a unique name per store, so several stores (e.g. in experiments) never clash
        self._collection = client.create_collection(
            name=f"autostream-{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"})
        self._collection.add(
            ids=[c.id for c in chunks],
            documents=texts,
            metadatas=[{"source": c.source} for c in chunks],
            embeddings=embedder.embed(texts).tolist(),
        )

    def search(self, query: str, k: int = 3) -> list[Hit]:
        """Return the k most similar chunks, best first.

        Chroma's index is approximate and returns tied scores in no fixed order, which made
        evaluation results change between runs. For a corpus this small we score every chunk
        and break ties by chunk id, so the same question always gets the same chunks.
        """
        result = self._collection.query(
            query_embeddings=self.embedder.embed([query]).tolist(), n_results=len(self.chunks))
        # Chroma returns cosine *distance*; similarity = 1 - distance
        hits = [Hit(self.chunks[i], round(1.0 - d, 6))
                for i, d in zip(result["ids"][0], result["distances"][0])]
        hits.sort(key=lambda h: (-h.score, h.chunk.id))
        return hits[:k]
