"""Common retrieval result for original VKR records."""
from dataclasses import dataclass

from vkr_searcher.application.models.indexing import Metadata


@dataclass(frozen=True)
class VKRHit:
    id: str
    title: str
    abstract: str
    year: int
    url: str
    score: float
    rank: int
    supervisor: str | None = None
    grade: int | None = None

    @classmethod
    def from_metadata(cls, metadata: Metadata, *, score: float, rank: int) -> "VKRHit":
        supervisor = metadata.get("supervisor")
        grade = metadata.get("grade")
        return cls(
            id=str(metadata["source_vkr_id"]),
            title=str(metadata["title"]),
            abstract=str(metadata["abstract"]),
            year=int(metadata["year"]),
            url=str(metadata["url"]),
            score=score,
            rank=rank,
            supervisor=str(supervisor) if supervisor is not None else None,
            grade=int(grade) if grade is not None else None,
        )
