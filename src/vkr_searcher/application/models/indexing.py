"""Provider-independent records stored in a vector collection."""
from dataclasses import dataclass

Metadata = dict[str, str | int | float | bool]


@dataclass(frozen=True)
class IndexRecord:
    id: str
    text: str
    metadata: Metadata


@dataclass(frozen=True)
class VectorHit:
    id: str
    score: float
    metadata: Metadata
