"""Prepare synthetic question records for the shared incremental indexer."""
import json
from pathlib import Path

from vkr_searcher.application.models.indexing import IndexRecord
from vkr_searcher.application.preprocessing.indexing.service import IndexingService
from vkr_searcher.application.preprocessing.parsing.searcher import load_records


class QuestionsIndexingService:
    def __init__(
        self, indexer: IndexingService, questions_path: Path, corpus_path: Path,
        *, max_embedding_chars: int,
    ) -> None:
        if max_embedding_chars < 1:
            raise ValueError("max_embedding_chars must be positive")
        self.indexer = indexer
        self.questions_path = questions_path
        self.corpus_path = corpus_path
        self.max_embedding_chars = max_embedding_chars

    def run(self, *, allow_partial: bool = False) -> dict[str, int]:
        if not self.corpus_path.is_file():
            raise FileNotFoundError(self.corpus_path)
        corpus = load_records(self.corpus_path)
        if not corpus:
            raise ValueError("Source VKR corpus is empty")
        records = []
        seen = set()
        with self.questions_path.open(encoding="utf-8") as source:
            for line_no, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = row["vkr_id"]
                questions = row["questions"]
                if not isinstance(identity, str) or identity not in corpus or identity in seen:
                    raise ValueError(f"Invalid or duplicate VKR ID at line {line_no}: {identity}")
                if not isinstance(questions, list) or len(questions) != 3:
                    raise ValueError(f"Expected three questions for {identity}")
                if any(not isinstance(q, str) or not q.strip() for q in questions):
                    raise ValueError(f"Empty or invalid question for {identity}")
                texts = [q.strip() for q in questions]
                if len({q.casefold() for q in texts}) != 3:
                    raise ValueError(f"Duplicate questions for {identity}")
                if any(len(q) > self.max_embedding_chars for q in texts):
                    raise ValueError(f"Question too long for {identity}")
                seen.add(identity)
                for index, question in enumerate(texts, start=1):
                    records.append(IndexRecord(
                        id=f"{identity}_q{index}", text=question,
                        metadata={"source_vkr_id": identity},
                    ))

        missing = set(corpus) - seen
        if missing and not allow_partial:
            raise ValueError(
                f"Questions cover {len(seen)}/{len(corpus)} VKRs; "
                "use --allow-partial for a smoke test only"
            )
        if allow_partial:
            # The shared indexer synchronizes a full snapshot; never let a
            # partial input accidentally delete already indexed questions.
            existing = self.indexer.store.list_metadata()
            if set(existing) - {record.id for record in records}:
                raise ValueError("Partial question input would delete existing records")
        return self.indexer.index(records)
