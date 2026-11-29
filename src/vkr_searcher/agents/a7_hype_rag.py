"""HyPE RAG: same hybrid tool, question-based semantic strategy."""
from vkr_searcher.agents.factory import build_search_agent
from vkr_searcher.agents.tools import create_hybrid_tool
from vkr_searcher.application.retrieval.hybrid import HybridRetriever


def build_agent_hype_rag(*, llm, retriever: HybridRetriever, top_k: int = 5):
    return build_search_agent(
        llm=llm, search_tool=create_hybrid_tool(retriever, top_k=top_k)
    )
