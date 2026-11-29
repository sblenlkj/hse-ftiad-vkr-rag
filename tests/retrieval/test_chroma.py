"""Offline indexing and dense retrieval tests using fake providers."""
import json

import pytest

from vkr_searcher.application.preprocessing.indexing.service import IndexingService
from vkr_searcher.application.preprocessing.indexing.vkr_service import VKRIndexingService
from vkr_searcher.application.models.indexing import VectorHit
from vkr_searcher.application.retrieval.dense import DenseRetriever


class FakeEmbedder:
    model_name = "Embeddings"

    def __init__(self):
        self.documents = []
        self.queries = []

    def embed_documents(self, texts):
        self.documents.extend(texts)
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.0]


class FakeStore:
    def __init__(self):
        self.records = {}

    def list_metadata(self):
        return {key: record.metadata for key, record in self.records.items()}

    def upsert(self, records, embeddings):
        for record, vector in zip(records, embeddings, strict=True):
            assert len(vector) == 2
            self.records[record.id] = record

    def delete(self, ids):
        for identity in ids:
            del self.records[identity]

    def search_by_vector(self, vector, *, top_k=5, ids=None):
        return [
            VectorHit(record.id, 0.8, record.metadata)
            for record in [r for r in self.records.values() if ids is None or r.id in ids][:top_k]
        ]


def write_corpus(path, titles):
    rows = [
        {
            "id": str(i), "id_number": i, "title": title,
            "abstract": f"Аннотация {i}", "year": 2026,
            "url": f"https://www.hse.ru/edu/vkr/{i}",
            "program": "Финтех",
        }
        for i, title in enumerate(titles, 1)
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_incremental_index_and_search(tmp_path):
    source = tmp_path / "vkr.jsonl"
    write_corpus(source, ["OCR", "Аномалии"])
    embedder, store = FakeEmbedder(), FakeStore()
    service = VKRIndexingService(IndexingService(embedder, store, batch_size=1), source, max_embedding_chars=1500)

    assert service.run() == {"total": 2, "updated": 2, "deleted": 0}
    assert embedder.documents == ["OCR\n\nАннотация 1", "Аномалии\n\nАннотация 2"]
    assert service.run()["updated"] == 0
    assert len(embedder.documents) == 2

    hits = DenseRetriever(embedder, store).search("OCR", top_k=5)
    assert [hit.id for hit in hits] == ["1", "2"]
    assert hits[0].score == pytest.approx(0.8)
    assert hits[0].url == "https://www.hse.ru/edu/vkr/1"
    assert embedder.queries == ["OCR"]

    write_corpus(source, ["Новая тема"])
    assert service.run() == {"total": 1, "updated": 1, "deleted": 1}
    assert set(store.records) == {"1"}


def test_metadata_for_filtering(tmp_path):
    source = tmp_path / "vkr.jsonl"
    write_corpus(source, ["OCR", "Аномалии"])
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    rows[0].update(supervisor="Семёнов Иван Петрович", grade=9)
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    embedder, store = FakeEmbedder(), FakeStore()
    VKRIndexingService(IndexingService(embedder, store), source, max_embedding_chars=1500).run()

    metadata = store.records["1"].metadata
    assert set(metadata) == {
        "source_vkr_id", "title", "abstract", "year", "url",
        "supervisor", "grade", "fingerprint", "model",
    }
    assert metadata["year"] == 2026
    assert metadata["grade"] == 9
    assert metadata["supervisor"] == "Семёнов Иван Петрович"
    missing = store.records["2"].metadata
    assert "grade" not in missing
    assert "supervisor" not in missing
    assert embedder.documents[0] == "OCR\n\nАннотация 1"


def test_embedding_text_truncated_but_abstract_preserved(tmp_path):
    source = tmp_path / "vkr.jsonl"
    write_corpus(source, ["OCR"])
    row = json.loads(source.read_text(encoding="utf-8"))
    row["abstract"] = "Текст аннотации. " * 200
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    embedder, store = FakeEmbedder(), FakeStore()

    VKRIndexingService(IndexingService(embedder, store), source, max_embedding_chars=100).run()

    assert embedder.documents == [("OCR\n\n" + row["abstract"].strip())[:100]]
    assert len(embedder.documents[0]) == 100
    assert store.records["1"].metadata["abstract"] == row["abstract"]


def test_missing_or_empty_corpus_does_not_delete_existing_index(tmp_path):
    source = tmp_path / "vkr.jsonl"
    write_corpus(source, ["OCR"])
    embedder, store = FakeEmbedder(), FakeStore()
    service = VKRIndexingService(IndexingService(embedder, store), source, max_embedding_chars=1500)
    service.run()
    source.unlink()
    with pytest.raises(FileNotFoundError):
        service.run()
    source.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty corpus"):
        service.run()
    assert set(store.records) == {"1"}


def test_model_change_requires_rebuild(tmp_path):
    source = tmp_path / "vkr.jsonl"
    write_corpus(source, ["OCR"])
    embedder, store = FakeEmbedder(), FakeStore()
    service = VKRIndexingService(IndexingService(embedder, store), source, max_embedding_chars=1500)
    service.run()
    embedder.model_name = "Other"
    with pytest.raises(ValueError, match="another embedding model"):
        service.run()
    with pytest.raises(ValueError, match="models differ"):
        DenseRetriever(embedder, store).search("OCR")


@pytest.mark.parametrize(("query", "top_k"), [("", 5), (" ", 5), ("OCR", 0)])
def test_invalid_search(query, top_k):
    with pytest.raises(ValueError):
        DenseRetriever(FakeEmbedder(), FakeStore()).search(query, top_k=top_k)
