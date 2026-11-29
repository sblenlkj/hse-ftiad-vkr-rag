"""One standard LangChain agent factory for all retrieval methods."""
from langchain.agents import create_agent

from vkr_searcher.agents.prompt import RAG_PROMPT


def build_search_agent(*, llm, search_tool, system_prompt: str = RAG_PROMPT):
    return create_agent(
        model=llm,
        tools=[search_tool],
        system_prompt=system_prompt,
    )
