import json

import pytest

from vkr_searcher.application.models.indexing import VectorHit
from vkr_searcher.application.preprocessing.indexing.questions_service import QuestionsIndexingService
from vkr_searcher.application.retrieval.hybrid import HybridRetriever
from vkr_searcher.application.retrieval.questions import QuestionRetriever


class Store:
    def __init__(self, metadata, ranking=()):
        self.metadata = metadata
        self.ranking = ranking
        self.last_ids = None
        self.last_k = None

    def list_metadata(self):
        return self.metadata

    def search_by_vector(self, vector, *, top_k=5, ids=None):
        self.last_ids, self.last_k = ids, top_k
        return [
            VectorHit(i, score, self.metadata[i])
            for i, score in self.ranking if ids is None or i in ids
        ][:top_k]


class Embedder:
    model_name = "Embeddings"

    def __init__(self):
        self.calls = []

    def embed_query(self, query):
        self.calls.append(query)
        return [1.0, 0.0]


@pytest.fixture
def stores():
    abstracts = Store({
        i: {"source_vkr_id": i, "title": title, "abstract": abstract,
            "year": year, "supervisor": supervisor, "url": f"https://example.org/{i}"}
        for i, title, abstract, year, supervisor in [
            ("1", "Мошенничество", "Транзакции", 2025, "Иванов Иван Иванович"),
            ("2", "Трансформеры", "BERT", 2024, "Иванов Пётр Петрович"),
            ("3", "Рынки", "Валюты", 2020, "Петров Пётр Петрович"),
        ]
    })
    questions = Store({
        f"{i}_q{j}": {"source_vkr_id": i, "model": "Embeddings"}
        for i in ["1", "2", "3"] for j in range(1, 4)
    }, [
        ("1_q1", .99), ("1_q2", .98), ("1_q3", .97),
        ("2_q1", .9), ("3_q1", .8), ("2_q2", .7),
        ("2_q3", .6), ("3_q2", .5), ("3_q3", .4),
    ])
    return abstracts, questions


def test_dedup_before_top_k(stores):
    abstracts, questions = stores
    retriever = QuestionRetriever(Embedder(), questions, abstracts)
    hits = retriever.search("query", top_k=2)
    assert [h.id for h in hits] == ["1", "2"]
    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].score == .99
    assert hits[0].abstract == "Транзакции"
    assert questions.last_k == 6


def test_source_filters_translate_to_question_ids(stores):
    abstracts, questions = stores
    retriever = QuestionRetriever(Embedder(), questions, abstracts)
    assert [h.id for h in retriever.search("query", ids={"2"})] == ["2"]
    assert questions.last_ids == {"2_q1", "2_q2", "2_q3"}


def test_hype_reuses_hybrid(stores):
    abstracts, questions = stores
    retriever = HybridRetriever(QuestionRetriever(Embedder(), questions, abstracts), abstracts)
    hits = retriever.search("query", keywords=["BERT"], supervisor="Иванов", year_from=2024)
    assert [h.id for h in hits] == ["2", "1"]
    assert questions.last_ids == {f"{i}_q{j}" for i in ["1", "2"] for j in range(1, 4)}


def test_no_eligible_questions_skips_embedding(stores):
    abstracts, questions = stores
    embedder = Embedder()
    retriever = QuestionRetriever(embedder, questions, abstracts)
    assert retriever.search("query", ids={"unknown"}) == []
    assert embedder.calls == []


class FakeIndexer:
    def __init__(self):
        self.store = Store({})
        self.records = []

    def index(self, records):
        self.records = records
        return {"total": len(records)}


def test_question_indexing_requires_full_snapshot(tmp_path):
    corpus = tmp_path / "vkr.jsonl"
    corpus.write_text("".join(json.dumps({
        "id": i, "id_number": int(i), "title": "Test", "abstract": "Text",
        "year": 2025, "url": "https://example.org", "program": "Test",
    }) + "\n" for i in ["1", "2"]), encoding="utf-8")
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"vkr_id": "1", "questions": ["Q1?", "Q2?", "Q3?"]}) + "\n", encoding="utf-8")
    indexer = FakeIndexer()
    service = QuestionsIndexingService(indexer, questions, corpus, max_embedding_chars=1500)
    with pytest.raises(ValueError, match="cover 1/2"):
        service.run()
    assert service.run(allow_partial=True) == {"total": 3}
    assert [r.id for r in indexer.records] == ["1_q1", "1_q2", "1_q3"]
    assert all(r.metadata == {"source_vkr_id": "1"} for r in indexer.records)
    indexer.store.metadata["2_q1"] = {"source_vkr_id": "2"}
    with pytest.raises(ValueError, match="would delete"):
        service.run(allow_partial=True)
