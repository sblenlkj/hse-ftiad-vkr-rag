"""Web baseline with a mandatory Tavily tool."""
from langchain_core.tools import tool

from vkr_searcher.agents.factory import build_search_agent
from vkr_searcher.agents.prompt import WEB_PROMPT
from vkr_searcher.application.ports.web_search import WebSearchPort


def build_agent_web(*, llm, web_search: WebSearchPort, top_k: int = 5):
    if web_search is None:
        raise ValueError("Web agent requires Tavily search")

    @tool
    def search_web(query: str) -> str:
        """Найти сведения в публичном интернете. Возвращает ссылки и выдержки."""
        hits = web_search.search(query, limit=top_k)
        return "\n\n".join(
            f"{hit.title}\n{hit.url}\n{hit.content}" for hit in hits
        ) or "No search results"

    return build_search_agent(llm=llm, search_tool=search_web, system_prompt=WEB_PROMPT)
