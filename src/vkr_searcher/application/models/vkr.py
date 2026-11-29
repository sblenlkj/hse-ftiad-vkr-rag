"""Structured thesis record; source ID and local serial number are different."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class VKR:
    id: str                  # Stable source ID: HSE /edu/vkr/<id>
    id_number: int           # 1..N, assigned deterministically at export
    url: str
    title: str
    abstract: str
    year: int
    program: str
    student: str | None = None
    supervisor: str | None = None
    supervisor_url: str | None = None
    faculty: str | None = None
    grade: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)
