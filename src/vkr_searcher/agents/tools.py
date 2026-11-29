"""Thin LangChain tools over retrieval application services."""
import json
from dataclasses import asdict

from langchain_core.tools import tool

from vkr_searcher.application.models.retrieval import VKRHit
from vkr_searcher.application.ports.retriever import SemanticRetrieverPort
from vkr_searcher.application.retrieval.hybrid import HybridRetriever


def _serialize(hits: list[VKRHit]) -> str:
    return json.dumps([asdict(hit) for hit in hits], ensure_ascii=False)


def create_dense_tool(retriever: SemanticRetrieverPort, *, top_k: int = 5):
    @tool
    def search_vkr(query: str) -> str:
        """Найти релевантные ВКР по смыслу запроса. Передай содержательный поисковый запрос."""
        return _serialize(retriever.search(query, top_k=top_k))

    return search_vkr


def create_hybrid_tool(retriever: HybridRetriever, *, top_k: int = 5):
    @tool
    def search_vkr(
        query: str = "",
        keywords: list[str] | None = None,
        supervisor: str = "",
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> str:
        """Найти ВКР по смыслу, ключевым словам и точным фильтрам.
        query: содержательный запрос без ограничений по годам и руководителю.
        keywords: важные термины на русском или английском, без служебных слов.
        supervisor: фамилия руководителя в именительном падеже; пусто, если не указана.
        year_from, year_to: границы годов защиты включительно; null, если не заданы.
        Для тематического поиска передай query и keywords. Для поиска только по
        метаданным оставь query пустым, keywords не передавай. Не выдумывай фильтры.
        """
        return _serialize(retriever.search(
            query, keywords=keywords, supervisor=supervisor,
            year_from=year_from, year_to=year_to, top_k=top_k,
        ))

    return search_vkr


def create_sparse_tool(retriever: HybridRetriever, *, top_k: int = 5):
    @tool
    def search_vkr(keywords: list[str]) -> str:
        """Найти ВКР только по ключевым словам (BM25).
        Передай непустой список важных терминов на русском или английском.
        Не передавай семантический запрос или отдельные metadata-фильтры.
        """
        return _serialize(retriever.search(keywords=keywords, top_k=top_k))

    return search_vkr
