"""Plain LLM baseline without tools."""
from langchain.agents import create_agent

from vkr_searcher.agents.prompt import SIMPLE_PROMPT


def build_agent_simple(*, llm):
    return create_agent(model=llm, tools=[], system_prompt=SIMPLE_PROMPT)
