"""Tavily web search adapter, matching application WebSearchPort."""
from tavily import TavilyClient
from vkr_searcher.application.models.search import WebSearchResult
from vkr_searcher.core.config import TavilySettings


class TavilySearchAdapter:
    def __init__(self, settings: TavilySettings, *, client=None) -> None:
        self._client = client or TavilyClient(api_key=settings.api_key.get_secret_value())

    def search(self, query: str, limit: int = 5) -> list[WebSearchResult]:
        if not query.strip():
            raise ValueError("query must be nonempty")
        if limit < 1:
            raise ValueError("limit must be positive")
        response = self._client.search(
            query=query, max_results=limit,
            include_answer=False, include_raw_content=False,
        )
        return [
            WebSearchResult(
                title=str(hit.get("title", "")),
                url=str(hit.get("url", "")),
                content=str(hit.get("content", "")),
                score=hit.get("score"),
            )
            for hit in response.get("results", [])
        ]
