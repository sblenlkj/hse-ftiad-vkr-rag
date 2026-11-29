"""Persistent Chroma collection; no embedding calls or corpus parsing."""
from pathlib import Path
from typing import Sequence

import chromadb

from vkr_searcher.application.models.indexing import IndexRecord, Metadata, VectorHit


class ChromaVectorStore:
    def __init__(self, directory: Path, collection_name: str) -> None:
        self.client = chromadb.PersistentClient(path=str(directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def list_metadata(self) -> dict[str, Metadata]:
        result = self.collection.get(include=["metadatas"])
        return dict(zip(result["ids"], result["metadatas"] or [], strict=True))

    def upsert(
        self, records: Sequence[IndexRecord], embeddings: Sequence[Sequence[float]]
    ) -> None:
        self.collection.upsert(
            ids=[r.id for r in records],
            documents=[r.text for r in records],
            metadatas=[r.metadata for r in records],
            embeddings=[list(v) for v in embeddings],
        )

    def delete(self, ids: list[str]) -> None:
        self.collection.delete(ids=ids)

    def search_by_vector(
        self, vector: Sequence[float], *, top_k: int = 5, ids: set[str] | None = None
    ) -> list[VectorHit]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        count = self.collection.count()
        if not count or ids == set():
            return []
        result = self.collection.query(
            query_embeddings=[list(vector)],
            n_results=min(top_k, count if ids is None else len(ids)),
            ids=sorted(ids) if ids is not None else None,
            include=["metadatas", "distances"],
        )
        return [
            VectorHit(id=identity, score=1.0 - distance, metadata=metadata)
            for identity, distance, metadata in zip(
                result["ids"][0], result["distances"][0], result["metadatas"][0],
                strict=True,
            )
        ]
