"""Semantic retrieval contract: IDs and returned hits refer to original VKRs."""
from typing import Protocol

from vkr_searcher.application.models.retrieval import VKRHit


class SemanticRetrieverPort(Protocol):
    def search(
        self, query: str, *, top_k: int = 5, ids: set[str] | None = None
    ) -> list[VKRHit]: ...
