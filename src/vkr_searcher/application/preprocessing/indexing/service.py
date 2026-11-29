"""Shared incremental indexing of prepared records."""
import hashlib
from typing import Sequence

from vkr_searcher.application.models.indexing import IndexRecord
from vkr_searcher.application.ports.embeddings import EmbeddingPort
from vkr_searcher.application.ports.vector_store import VectorStorePort


class IndexingService:
    def __init__(
        self, embedder: EmbeddingPort, store: VectorStorePort, *, batch_size: int = 16
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.embedder = embedder
        self.store = store
        self.batch_size = batch_size

    def index(self, records: Sequence[IndexRecord]) -> dict[str, int]:
        if not records:
            raise ValueError("Refusing to synchronize an empty corpus")
        if len({record.id for record in records}) != len(records):
            raise ValueError("Duplicate index record IDs")

        existing = self.store.list_metadata()
        if any(m.get("model") != self.embedder.model_name for m in existing.values()):
            raise ValueError("Existing index uses another embedding model; rebuild explicitly")

        prepared = [
            IndexRecord(
                record.id,
                record.text,
                {
                    **record.metadata,
                    "fingerprint": hashlib.sha256(record.text.encode("utf-8")).hexdigest(),
                    "model": self.embedder.model_name,
                },
            )
            for record in records
        ]
        changed = [r for r in prepared if existing.get(r.id) != r.metadata]
        for start in range(0, len(changed), self.batch_size):
            batch = changed[start:start + self.batch_size]
            embeddings = self.embedder.embed_documents([r.text for r in batch])
            if len(embeddings) != len(batch) or any(len(v) == 0 for v in embeddings):
                raise ValueError("Invalid embedding batch")
            self.store.upsert(batch, embeddings)

        stale = sorted(set(existing) - {r.id for r in prepared})
        if stale:
            self.store.delete(stale)
        return {"total": len(prepared), "updated": len(changed), "deleted": len(stale)}
