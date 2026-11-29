"""Dense retrieval over the abstract collection."""
from vkr_searcher.application.models.retrieval import VKRHit
from vkr_searcher.application.ports.embeddings import EmbeddingPort
from vkr_searcher.application.ports.vector_store import VectorStorePort


class DenseRetriever:
    def __init__(self, embedder: EmbeddingPort, store: VectorStorePort) -> None:
        self.embedder = embedder
        self.store = store

    def search(
        self, query: str, *, top_k: int = 5, ids: set[str] | None = None
    ) -> list[VKRHit]:
        if not query.strip():
            raise ValueError("query must be nonempty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        metadata = self.store.list_metadata()
        if not metadata:
            raise ValueError("Index is empty; run uv run vkr-index first")
        if any(m.get("model") != self.embedder.model_name for m in metadata.values()):
            raise ValueError("Index and embedding models differ; rebuild explicitly")
        if ids is not None and not ids:
            return []
        hits = self.store.search_by_vector(
            self.embedder.embed_query(query), top_k=top_k, ids=ids
        )
        return [
            VKRHit.from_metadata(hit.metadata, score=hit.score, rank=rank)
            for rank, hit in enumerate(hits, start=1)
        ]
