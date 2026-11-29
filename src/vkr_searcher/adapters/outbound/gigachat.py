"""GigaChat integration for the application's LLM and embedding ports."""
from threading import Lock

from langchain_gigachat.chat_models import GigaChat
from langchain_gigachat.embeddings import GigaChatEmbeddings

from vkr_searcher.core.config import GigaChatSettings
from vkr_searcher.core.logger import get_logger

LOG = get_logger(__name__)


def create_gigachat_chat_model(settings: GigaChatSettings) -> GigaChat:
    """Build the LangChain chat model at the composition root."""
    return GigaChat(
        credentials=settings.credentials.get_secret_value(),
        scope=settings.scope,
        model=settings.model,
        verify_ssl_certs=settings.verify_ssl_certs,
        temperature=0.0,
    )


class GigaChatEmbedder:
    """Adapter implementing EmbeddingPort; uses the official LangChain client."""

    def __init__(self, settings: GigaChatSettings, *, batch_size: int = 16) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model_name = settings.embeddings_model
        self._batch_size = batch_size
        self._lock = Lock()
        self._client = GigaChatEmbeddings(
            credentials=settings.credentials.get_secret_value(),
            scope=settings.scope,
            model=settings.embeddings_model,
            verify_ssl_certs=settings.verify_ssl_certs,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start:start + self._batch_size]
            LOG.info("GigaChat embedding batch: %d texts", len(batch))
            with self._lock:
                result = self._client.embed_documents(batch)
            if len(result) != len(batch):
                raise ValueError("GigaChat returned unexpected embedding count")
            vectors.extend([list(map(float, vector)) for vector in result])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query must be nonempty")
        with self._lock:
            return list(map(float, self._client.embed_query(text)))
