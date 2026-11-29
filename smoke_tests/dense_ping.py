"""Smoke test against the existing persistent VKR index."""
import argparse
import time

from vkr_searcher.adapters.outbound.chroma import ChromaVectorStore
from vkr_searcher.adapters.outbound.gigachat import GigaChatEmbedder
from vkr_searcher.application.retrieval.dense import DenseRetriever
from vkr_searcher.core.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default="Применение машинного обучения для обнаружения мошеннических транзакций")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    if settings.embeddings_settings is None:
        raise ValueError("Enable GigaChat embeddings in configuration")
    if not (settings.chroma_path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"Existing Chroma index not found: {settings.chroma_path}")

    start = time.perf_counter()
    store = ChromaVectorStore(settings.chroma_path, settings.abstracts_collection)
    retriever = DenseRetriever(GigaChatEmbedder(settings.embeddings_settings), store)

    print(f"Collection: {settings.abstracts_collection}")
    print(f"Documents: {len(store.list_metadata())}")
    print(f"Query: {args.query}")

    hits = retriever.search(
        args.query, top_k=settings.rag_top_k if args.top_k is None else args.top_k
    )
    if not hits:
        raise RuntimeError("Dense retrieval returned no results")

    for hit in hits:
        print(f"\n{hit.rank}. {hit.title} ({hit.year})")
        print(f"ID: {hit.id} | cosine similarity: {hit.score:.4f}")
        print(f"URL: {hit.url}")
        print(f"Abstract: {hit.abstract[:500]}")

    print(f"\nTime taken: {time.perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
