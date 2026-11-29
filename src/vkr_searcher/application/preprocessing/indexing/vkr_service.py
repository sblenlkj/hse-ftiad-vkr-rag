"""Prepare VKR documents for incremental indexing."""
from pathlib import Path

from vkr_searcher.application.models.indexing import IndexRecord
from vkr_searcher.application.preprocessing.indexing.service import IndexingService
from vkr_searcher.application.preprocessing.parsing.searcher import load_records


class VKRIndexingService:
    def __init__(
        self, indexer: IndexingService, corpus_path: Path, *, max_embedding_chars: int
    ) -> None:
        if max_embedding_chars < 1:
            raise ValueError("max_embedding_chars must be positive")
        self.indexer = indexer
        self.corpus_path = corpus_path
        self.max_embedding_chars = max_embedding_chars

    def run(self) -> dict[str, int]:
        if not self.corpus_path.is_file():
            raise FileNotFoundError(self.corpus_path)
        records = load_records(self.corpus_path)
        documents = [
            IndexRecord(
                id=vkr.id,
                text=f"{vkr.title.strip()}\n\n{vkr.abstract.strip()}"[:self.max_embedding_chars],
                metadata={
                    key: value
                    for key, value in {
                        "source_vkr_id": vkr.id,
                        "title": vkr.title,
                        "abstract": vkr.abstract,
                        "year": vkr.year,
                        "url": vkr.url,
                        "supervisor": vkr.supervisor,
                        "grade": vkr.grade,
                    }.items()
                    if value is not None
                },
            )
            for vkr in sorted(records.values(), key=lambda item: item.id)
            if vkr.title.strip() or vkr.abstract.strip()
        ]
        return self.indexer.index(documents)
