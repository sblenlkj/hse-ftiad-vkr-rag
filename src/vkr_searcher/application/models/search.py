"""Serializable web search result for agents."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WebSearchResult:
    title: str
    url: str
    content: str
    score: float | None = None
