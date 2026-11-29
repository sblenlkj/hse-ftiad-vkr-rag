"""Storage contract: callers supply embeddings, not raw queries."""
from typing import Protocol, Sequence

from vkr_searcher.application.models.indexing import IndexRecord, Metadata, VectorHit


class VectorStorePort(Protocol):
    def list_metadata(self) -> dict[str, Metadata]: ...
    def upsert(
        self, records: Sequence[IndexRecord], embeddings: Sequence[Sequence[float]]
    ) -> None: ...
    def delete(self, ids: list[str]) -> None: ...
    def search_by_vector(
        self, vector: Sequence[float], *, top_k: int = 5, ids: set[str] | None = None
    ) -> list[VectorHit]: ...
