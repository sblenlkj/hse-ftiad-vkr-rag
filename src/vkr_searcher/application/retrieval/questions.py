"""HyPE semantic retrieval: question vectors -> unique original VKRs."""
from collections import Counter

from vkr_searcher.application.models.retrieval import VKRHit
from vkr_searcher.application.ports.embeddings import EmbeddingPort
from vkr_searcher.application.ports.vector_store import VectorStorePort


class QuestionRetriever:
    def __init__(
        self, embedder: EmbeddingPort, questions_store: VectorStorePort,
        abstracts_store: VectorStorePort,
    ) -> None:
        self.embedder = embedder
        self.questions_store = questions_store
        self.abstracts_store = abstracts_store

    def search(
        self, query: str, *, top_k: int = 5, ids: set[str] | None = None
    ) -> list[VKRHit]:
        if not query.strip():
            raise ValueError("query must be nonempty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if ids is not None and not ids:
            return []

        abstracts = self.abstracts_store.list_metadata()
        questions = self.questions_store.list_metadata()
        if not abstracts:
            raise ValueError("Abstract index is empty; run uv run vkr-index first")
        if not questions:
            raise ValueError("Question index is empty; run uv run vkr-index-questions first")
        if any(m.get("model") != self.embedder.model_name for m in questions.values()):
            raise ValueError("Question index and embedding models differ; rebuild explicitly")

        # Filter by original VKR IDs, then translate to question record IDs.
        eligible = {
            question_id: str(m["source_vkr_id"])
            for question_id, m in questions.items()
            if str(m["source_vkr_id"]) in abstracts
            and (ids is None or str(m["source_vkr_id"]) in ids)
        }
        if not eligible:
            return []

        # Enough candidates even if several highly ranked questions share a VKR.
        counts = Counter(eligible.values())
        limit = min(len(eligible), top_k * max(counts.values()))
        hits = self.questions_store.search_by_vector(
            self.embedder.embed_query(query), top_k=limit, ids=set(eligible),
        )

        # Max similarity per original VKR; never return synthetic evidence.
        best: dict[str, float] = {}
        for hit in hits:
            source_id = eligible[hit.id]
            best[source_id] = max(best.get(source_id, float("-inf")), hit.score)
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            VKRHit.from_metadata(abstracts[source_id], score=score, rank=rank)
            for rank, (source_id, score) in enumerate(ranked, start=1)
        ]
