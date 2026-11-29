"""Offline indexing entrypoint."""
import json
import logging

from vkr_searcher.adapters.outbound.chroma import ChromaVectorStore
from vkr_searcher.adapters.outbound.gigachat import GigaChatEmbedder
from vkr_searcher.application.preprocessing.indexing.service import IndexingService
from vkr_searcher.application.preprocessing.indexing.vkr_service import VKRIndexingService
from vkr_searcher.core.config import get_settings
from vkr_searcher.core.logger import setup_logger


def main() -> None:
    setup_logger(logging.INFO)
    settings = get_settings()
    if settings.embeddings_settings is None:
        raise ValueError("Enable GigaChat embeddings in configuration")
    embedder = GigaChatEmbedder(settings.embeddings_settings)
    store = ChromaVectorStore(settings.chroma_path, settings.abstracts_collection)
    service = VKRIndexingService(
        IndexingService(embedder, store),
        settings.corpus_path,
        max_embedding_chars=settings.max_embedding_chars,
    )
    print(json.dumps(service.run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
