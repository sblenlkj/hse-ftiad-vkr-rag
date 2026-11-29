"""Semantic HyPE RAG: dense search over synthetic questions only."""
from vkr_searcher.agents.factory import build_search_agent
from vkr_searcher.agents.tools import create_dense_tool
from vkr_searcher.application.ports.retriever import SemanticRetrieverPort


def build_agent_semantic_hype_rag(*, llm, retriever: SemanticRetrieverPort, top_k: int = 5):
    return build_search_agent(
        llm=llm, search_tool=create_dense_tool(retriever, top_k=top_k)
    )
