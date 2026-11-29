"""Assemble retrieval strategies from injected provider-independent ports."""
from dataclasses import dataclass

from vkr_searcher.application.ports.embeddings import EmbeddingPort
from vkr_searcher.application.ports.vector_store import VectorStorePort
from vkr_searcher.application.retrieval.dense import DenseRetriever
from vkr_searcher.application.retrieval.hybrid import HybridRetriever
from vkr_searcher.application.retrieval.questions import QuestionRetriever


@dataclass(frozen=True)
class Retrievers:
    semantic: DenseRetriever
    hybrid: HybridRetriever
    hype: HybridRetriever
    semantic_hype: QuestionRetriever


def create_retrievers(
    embedder: EmbeddingPort,
    abstracts_store: VectorStorePort,
    questions_store: VectorStorePort,
    *, dense_weight: float = 0.5, bm25_weight: float | None = None,
) -> Retrievers:
    semantic = DenseRetriever(embedder, abstracts_store)
    hybrid = HybridRetriever(
        semantic, abstracts_store, dense_weight=dense_weight, bm25_weight=bm25_weight,
    )
    semantic_hype = QuestionRetriever(embedder, questions_store, abstracts_store)
    hype = HybridRetriever(
        semantic_hype, abstracts_store, dense_weight=dense_weight, bm25_weight=bm25_weight,
    )
    return Retrievers(
        semantic=semantic, hybrid=hybrid, hype=hype, semantic_hype=semantic_hype,
    )
