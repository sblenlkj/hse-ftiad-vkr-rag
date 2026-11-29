"""Hybrid retrieval over one snapshot of the existing abstract collection."""
from math import isclose

from vkr_searcher.application.models.retrieval import VKRHit
from vkr_searcher.application.ports.vector_store import VectorStorePort
from vkr_searcher.application.retrieval.bm25 import BM25Search
from vkr_searcher.application.ports.retriever import SemanticRetrieverPort
from vkr_searcher.application.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    def __init__(
        self, dense: SemanticRetrieverPort, store: VectorStorePort, *,
        candidate_k: int = 20, rrf_k: int = 60, dense_weight: float = 0.5,
        bm25_weight: float | None = None,
    ) -> None:
        if bm25_weight is None:
            bm25_weight = 1 - dense_weight
        if candidate_k < 1 or rrf_k < 1 or not (0 < dense_weight < 1 and 0 < bm25_weight < 1):
            raise ValueError("Invalid hybrid ranking parameters")
        if not isclose(dense_weight + bm25_weight, 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Hybrid ranking weights must sum to 1")
        self.dense = dense
        self.store = store
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.metadata = store.list_metadata()
        self.bm25 = BM25Search({
            identity: f"{m['title']}\n\n{m['abstract']}"
            for identity, m in self.metadata.items()
        })

    def search(
        self, query: str | None = None, *, keywords: list[str] | None = None,
        supervisor: str | None = None, year_from: int | None = None,
        year_to: int | None = None, top_k: int = 5,
    ) -> list[VKRHit]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if year_from is not None and year_to is not None and year_from > year_to:
            raise ValueError("year_from must be <= year_to")
        query = (query or "").strip()
        keywords = [word.strip() for word in (keywords or []) if word.strip()]
        surname = (supervisor or "").strip().casefold().replace("ё", "е")
        if not (query or keywords or surname or year_from is not None or year_to is not None):
            raise ValueError("At least one search criterion is required")
        if not self.metadata:
            raise ValueError("Index is empty; run uv run vkr-index first")

        def matches(identity: str) -> bool:
            m = self.metadata[identity]
            name = str(m.get("supervisor", "")).casefold().replace("ё", "е").split()
            year = int(m["year"])
            return (
                (not surname or bool(name and name[0] == surname))
                and (year_from is None or year >= year_from)
                and (year_to is None or year <= year_to)
            )

        ids = {identity for identity in self.metadata if matches(identity)}
        if not ids:
            return []
        limit = max(top_k, self.candidate_k)
        # Chroma IDs are the stable VKR IDs in the abstract collection.
        dense_hits = self.dense.search(query, top_k=limit, ids=ids) if query else []
        sparse_hits = self.bm25.search(keywords, ids=ids, top_k=limit) if keywords else []

        if query and keywords:
            ranked = reciprocal_rank_fusion(
                [[hit.id for hit in dense_hits], [identity for identity, _ in sparse_hits]],
                weights=[self.dense_weight, self.bm25_weight], k=self.rrf_k,
            )
        elif query:
            ranked = [(hit.id, hit.score) for hit in dense_hits]
        elif keywords:
            ranked = sparse_hits
        else:
            ranked = [(identity, 0.0) for identity in sorted(
                ids, key=lambda i: (-int(self.metadata[i]["year"]), i)
            )]
        return [
            VKRHit.from_metadata(self.metadata[identity], score=score, rank=rank)
            for rank, (identity, score) in enumerate(ranked[:top_k], start=1)
        ]
