"""Port for model calls; compatible with LangChain chat-model invoke."""
from typing import Protocol, Any


class LLMPort(Protocol):
    def invoke(self, input: Any, **kwargs: Any) -> Any: ...
