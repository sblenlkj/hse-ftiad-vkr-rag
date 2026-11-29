from typing import Protocol

from vkr_searcher.application.models.search import WebSearchResult


class WebSearchPort(Protocol):
    def search(self, query: str, limit: int = 5) -> list[WebSearchResult]: ...
