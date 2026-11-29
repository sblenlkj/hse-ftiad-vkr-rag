"""Standard RAG agent with fake model and injected search services."""
import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from vkr_searcher.agents.a3_sparse_rag import build_agent_sparse_rag
from vkr_searcher.agents.a4_semantic_rag import build_agent_simple_rag
from vkr_searcher.agents.a5_semantic_hype_rag import build_agent_semantic_hype_rag
from vkr_searcher.agents.a6_hybrid_rag import build_agent_hybrid_rag
from vkr_searcher.agents.a7_hype_rag import build_agent_hype_rag
from vkr_searcher.application.models.retrieval import VKRHit

import pytest


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tool_choice=tool_choice, **kwargs)


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query=None, **kwargs):
        self.calls.append((query, kwargs))
        return [VKRHit(
            id="42", title="Исследование OCR", abstract="OCR без разметки",
            year=2025, url="https://www.hse.ru/edu/vkr/42", score=0.9, rank=1,
        )]


@pytest.mark.parametrize("builder,arguments", [
    (build_agent_sparse_rag, {"keywords": ["OCR"]}),
    (build_agent_simple_rag, {"query": "OCR"}),
    (build_agent_semantic_hype_rag, {"query": "OCR"}),
    (build_agent_hybrid_rag, {"query": "OCR", "keywords": ["OCR"], "year_from": 2024}),
    (build_agent_hype_rag, {"query": "OCR", "keywords": ["OCR"], "year_from": 2024}),
])
def test_search_and_answer(builder, arguments):
    retriever = FakeRetriever()
    model = FakeModel(messages=iter([
        AIMessage(content="", tool_calls=[
            {"name": "search_vkr", "args": arguments, "id": "call-1"}
        ]),
        AIMessage(content="По источнику ВКР 42: OCR без разметки."),
    ]))
    agent = builder(llm=model, retriever=retriever, top_k=3)
    output = agent.invoke({"messages": [HumanMessage(content="Как улучшить OCR?")]})
    assert len(retriever.calls) == 1
    assert retriever.calls[0][0] == arguments.get("query")
    assert retriever.calls[0][1]["top_k"] == 3
    if "year_from" in arguments:
        assert retriever.calls[0][1]["year_from"] == 2024
        assert retriever.calls[0][1]["keywords"] == ["OCR"]
    elif "keywords" in arguments:
        assert retriever.calls[0][1] == {"keywords": ["OCR"], "top_k": 3}
    else:
        assert retriever.calls[0][1] == {"top_k": 3}
    tool_messages = [m for m in output["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    evidence = json.loads(tool_messages[0].content)
    assert evidence[0]["id"] == "42"
    assert evidence[0]["url"] == "https://www.hse.ru/edu/vkr/42"
    assert "OCR без разметки" in output["messages"][-1].content
