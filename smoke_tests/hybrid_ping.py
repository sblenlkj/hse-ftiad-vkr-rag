"""Inspect hybrid retrieval against the existing Chroma index."""
import argparse
import time

from vkr_searcher.adapters.outbound.chroma import ChromaVectorStore
from vkr_searcher.adapters.outbound.gigachat import GigaChatEmbedder
from vkr_searcher.application.retrieval.dense import DenseRetriever
from vkr_searcher.application.retrieval.hybrid import HybridRetriever
from vkr_searcher.application.retrieval.questions import QuestionRetriever
from vkr_searcher.core.config import get_settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?")
    parser.add_argument("--keywords", nargs="+")
    parser.add_argument("--hype", action="store_true", help="Use question embeddings instead of abstracts")
    parser.add_argument("--supervisor")
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    settings = get_settings()
    if settings.embeddings_settings is None:
        raise ValueError("Enable GigaChat embeddings in configuration")
    if not (settings.chroma_path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(settings.chroma_path)

    start = time.perf_counter()
    store = ChromaVectorStore(settings.chroma_path, settings.abstracts_collection)
    embedder = GigaChatEmbedder(settings.embeddings_settings)
    if args.hype:
        if settings.questions_collection == settings.abstracts_collection:
            raise ValueError("Question and abstract collections must be distinct")
        questions = ChromaVectorStore(settings.chroma_path, settings.questions_collection)
        question_metadata = questions.list_metadata()
        if not question_metadata:
            raise ValueError("Run uv run vkr-index-questions first")
        covered = {str(m["source_vkr_id"]) for m in question_metadata.values()} & store.list_metadata().keys()
        print(f"Questions: {len(question_metadata)} | Covered VKRs: {len(covered)}/{len(store.list_metadata())}")
        dense = QuestionRetriever(embedder, questions, store)
    else:
        dense = DenseRetriever(embedder, store)
    retriever = HybridRetriever(
        dense, store, dense_weight=settings.rag_dense_weight, bm25_weight=settings.rag_bm25_weight,
    )
    if not any(value is not None for value in (
        args.query, args.keywords, args.supervisor, args.year_from, args.year_to
    )):
        args.query = "Применение машинного обучения для обнаружения мошеннических транзакций"
        args.keywords = ["мошенничество", "транзакции", "аномалии"]

    hits = retriever.search(
        args.query, keywords=args.keywords, supervisor=args.supervisor,
        year_from=args.year_from, year_to=args.year_to,
        top_k=settings.rag_top_k if args.top_k is None else args.top_k,
    )
    print(f"Mode: {'HyPE' if args.hype else 'Hybrid'} | Collection: {settings.abstracts_collection} | Documents: {len(retriever.metadata)}")
    print(f"Query: {args.query} | Keywords: {args.keywords}")
    if args.query and args.keywords:
        print(f"RRF weights: dense={retriever.dense_weight:g} | BM25={retriever.bm25_weight:g}")
    print(f"Supervisor: {args.supervisor} | Years: {args.year_from}–{args.year_to}")
    for hit in hits:
        print(f"\n{hit.rank}. {hit.title} ({hit.year}) | score: {hit.score:.5f}")
        print(f"ID: {hit.id} | Supervisor: {hit.supervisor} | Grade: {hit.grade}")
        print(hit.url)
        print(hit.abstract[:500])
    print(f"\nFound: {len(hits)} | Time: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
