from typing import Protocol, Sequence


class EmbeddingPort(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> Sequence[Sequence[float]]: ...
    def embed_query(self, text: str) -> Sequence[float]: ...
