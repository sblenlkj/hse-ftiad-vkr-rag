"""Offline indexing of synthetic questions, independent of abstract indexing."""
import argparse
import json
import logging

from vkr_searcher.adapters.outbound.chroma import ChromaVectorStore
from vkr_searcher.adapters.outbound.gigachat import GigaChatEmbedder
from vkr_searcher.application.preprocessing.indexing.questions_service import QuestionsIndexingService
from vkr_searcher.application.preprocessing.indexing.service import IndexingService
from vkr_searcher.core.config import get_settings
from vkr_searcher.core.logger import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    setup_logger(logging.INFO)
    settings = get_settings()
    if settings.embeddings_settings is None:
        raise ValueError("Enable GigaChat embeddings in configuration")
    if settings.questions_collection == settings.abstracts_collection:
        raise ValueError("Question and abstract collections must be distinct")
    embedder = GigaChatEmbedder(settings.embeddings_settings)
    store = ChromaVectorStore(settings.chroma_path, settings.questions_collection)
    service = QuestionsIndexingService(
        IndexingService(embedder, store), settings.questions_path, settings.corpus_path,
        max_embedding_chars=settings.max_embedding_chars,
    )
    print(json.dumps(service.run(allow_partial=args.allow_partial), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
