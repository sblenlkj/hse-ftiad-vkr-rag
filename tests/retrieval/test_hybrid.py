import pytest

from vkr_searcher.application.models.indexing import VectorHit
from vkr_searcher.application.retrieval.bm25 import BM25Search
from vkr_searcher.application.retrieval.dense import DenseRetriever
from vkr_searcher.application.retrieval.hybrid import HybridRetriever
from vkr_searcher.application.retrieval.normalization import PymorphyNormalizer
from vkr_searcher.application.retrieval.rrf import reciprocal_rank_fusion


class FakeEmbedder:
    model_name = "Embeddings"

    def __init__(self):
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        return [1.0, 0.0]


class FakeStore:
    def __init__(self):
        self.metadata = {
            i: {
                "source_vkr_id": i, "title": title, "abstract": abstract,
                "year": year, "supervisor": supervisor, "url": f"https://example.org/{i}",
                "model": "Embeddings",
            }
            for i, title, abstract, year, supervisor in [
                ("1", "Валютные операции", "Банк", 2021, "Иванов Иван Иванович"),
                ("2", "Детекция мошенничества", "Анализ транзакций LSTM", 2025, "Семёнов Иван Петрович"),
                ("3", "Трансформеры", "Модели BERT", 2024, "Семёнов Пётр Иванович"),
                ("4", "Транзакции", "Мошенничество", 2020, "Семёнов Иван Петрович"),
            ]
        }
        self.last_ids = None

    def list_metadata(self):
        return self.metadata

    def search_by_vector(self, vector, *, top_k=5, ids=None):
        self.last_ids = ids
        return [
            VectorHit(i, 0.9 - index * 0.01, self.metadata[i])
            for index, i in enumerate(self.metadata)
            if ids is None or i in ids
        ][:top_k]


@pytest.fixture
def hybrid():
    store, embedder = FakeStore(), FakeEmbedder()
    return HybridRetriever(DenseRetriever(embedder, store), store), store, embedder


def test_normalizer():
    assert PymorphyNormalizer().tokenize("транзакциями LSTM") == ["транзакция", "lstm"]


def test_bm25():
    bm25 = BM25Search({"a": "Обнаружение транзакций LSTM", "b": "Валютные операции"})
    assert [i for i, _ in bm25.search(["транзакциями", "lstm"])] == ["a"]
    assert bm25.search(["транзакциями"], ids={"b"}) == []


def test_rrf():
    hits = reciprocal_rank_fusion([["1", "2"], ["2", "3"]], weights=[0.5, 0.5])
    assert hits[0][0] == "2"
    assert hits[0][1] == pytest.approx(0.5 / 62 + 0.5 / 61)


def test_filters_apply_before_dense_and_bm25(hybrid):
    retriever, store, embedder = hybrid
    hits = retriever.search("финансы", keywords=["транзакциями"], supervisor="семенов",
                            year_from=2024, year_to=2025, top_k=2)
    assert store.last_ids == {"2", "3"}
    assert [hit.id for hit in hits] == ["2", "3"]
    assert hits[0].supervisor == "Семёнов Иван Петрович"
    assert embedder.queries == ["финансы"]


def test_metadata_only_and_empty(hybrid):
    retriever, store, embedder = hybrid
    assert [hit.id for hit in retriever.search(supervisor="Семёнов")] == ["2", "3", "4"]
    assert retriever.search("финансы", supervisor="Неизвестный") == []
    assert embedder.queries == []


def test_keyword_only(hybrid):
    retriever, _, embedder = hybrid
    assert [hit.id for hit in retriever.search(keywords=["BERT"])] == ["3"]
    assert embedder.queries == []


def test_invalid_year_range(hybrid):
    with pytest.raises(ValueError):
        hybrid[0].search(year_from=2026, year_to=2020)


def test_configurable_weights_affect_fusion():
    store, embedder = FakeStore(), FakeEmbedder()
    retriever = HybridRetriever(DenseRetriever(embedder, store), store,
                                dense_weight=0.9, bm25_weight=0.1)
    hits = retriever.search("финансы", keywords=["BERT"])
    scores = {hit.id: hit.score for hit in hits}
    assert scores["1"] == pytest.approx(0.9 / 61)
    assert scores["3"] == pytest.approx(0.9 / 63 + 0.1 / 61)


def test_bootstrap_propagates_weights():
    from vkr_searcher.application.retrieval.bootstrap import create_retrievers

    store = FakeStore()
    retrievers = create_retrievers(FakeEmbedder(), store, store,
                                  dense_weight=0.8, bm25_weight=0.2)
    for retriever in (retrievers.hybrid, retrievers.hype):
        assert retriever.dense_weight == 0.8
        assert retriever.bm25_weight == 0.2
