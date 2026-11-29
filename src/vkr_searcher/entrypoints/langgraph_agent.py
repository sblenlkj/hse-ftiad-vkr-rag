"""LangGraph composition root: provider clients, retrieval and seven agents."""
from vkr_searcher.adapters.outbound.chroma import ChromaVectorStore
from vkr_searcher.adapters.outbound.gigachat import GigaChatEmbedder, create_gigachat_chat_model
from vkr_searcher.adapters.outbound.tavily import TavilySearchAdapter
from vkr_searcher.agents.a1_simple_llm import build_agent_simple
from vkr_searcher.agents.a2_web import build_agent_web
from vkr_searcher.agents.a3_sparse_rag import build_agent_sparse_rag
from vkr_searcher.agents.a4_semantic_rag import build_agent_simple_rag
from vkr_searcher.agents.a5_semantic_hype_rag import build_agent_semantic_hype_rag
from vkr_searcher.agents.a6_hybrid_rag import build_agent_hybrid_rag
from vkr_searcher.agents.a7_hype_rag import build_agent_hype_rag
from vkr_searcher.application.retrieval.bootstrap import create_retrievers
from vkr_searcher.core.config import Settings, get_settings


def create_graphs(settings: Settings):
    if settings.embeddings_settings is None:
        raise ValueError("Enable GigaChat embeddings for RAG")
    if settings.internet_search_settings is None:
        raise ValueError("Enable Tavily for the web baseline")
    if settings.abstracts_collection == settings.questions_collection:
        raise ValueError("Abstract and question collections must be distinct")

    llm = create_gigachat_chat_model(settings.llm_settings)
    embedder = GigaChatEmbedder(settings.embeddings_settings)
    abstracts = ChromaVectorStore(settings.chroma_path, settings.abstracts_collection)
    questions = ChromaVectorStore(settings.chroma_path, settings.questions_collection)
    retrievers = create_retrievers(
        embedder, abstracts, questions,
        dense_weight=settings.rag_dense_weight, bm25_weight=settings.rag_bm25_weight,
    )
    web_search = TavilySearchAdapter(settings.internet_search_settings)
    top_k = settings.rag_top_k

    return (
        build_agent_simple(llm=llm),
        build_agent_web(llm=llm, web_search=web_search, top_k=top_k),
        build_agent_sparse_rag(llm=llm, retriever=retrievers.hybrid, top_k=top_k),
        build_agent_simple_rag(llm=llm, retriever=retrievers.semantic, top_k=top_k),
        build_agent_semantic_hype_rag(llm=llm, retriever=retrievers.semantic_hype, top_k=top_k),
        build_agent_hybrid_rag(llm=llm, retriever=retrievers.hybrid, top_k=top_k),
        build_agent_hype_rag(llm=llm, retriever=retrievers.hype, top_k=top_k),
    )


(
    agent_simple, agent_web, agent_sparse_rag, agent_simple_rag, agent_semantic_hype_rag,
    agent_hybrid_rag, agent_hype_rag,
) = create_graphs(get_settings())
