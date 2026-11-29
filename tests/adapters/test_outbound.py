"""Real SDK constructors are patched at module boundary; no external calls."""
from pydantic import SecretStr
import pytest

from vkr_searcher.core.config import GigaChatSettings, TavilySettings
from vkr_searcher.adapters.outbound import gigachat
from vkr_searcher.adapters.outbound.tavily import TavilySearchAdapter


class FakeEmbeddings:
    instances = []

    def __init__(self, **kwargs):
        self.options = kwargs
        self.calls = []
        self.instances.append(self)

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t))] for t in texts]

    def embed_query(self, text):
        self.calls.append(text)
        return [2.0]


class FakeChatModel:
    def __init__(self, **kwargs):
        self.options = kwargs


class FakeTavily:
    def search(self, **kwargs):
        assert kwargs["include_answer"] is False
        assert kwargs["include_raw_content"] is False
        return {"results": [
            {"title": "Source", "url": "https://example.org",
             "content": "Evidence", "score": 0.7}
        ]}


def test_gigachat_embeds_full_text_in_batches(monkeypatch):
    monkeypatch.setattr(gigachat, "GigaChatEmbeddings", FakeEmbeddings)
    FakeEmbeddings.instances.clear()
    settings = GigaChatSettings(credentials=SecretStr("dummy"), _env_file=None)
    adapter = gigachat.GigaChatEmbedder(settings, batch_size=1)
    texts = ["Title\n\nAbstract", "Second"]
    assert adapter.embed_documents(texts) == [[15.0], [6.0]]
    assert FakeEmbeddings.instances[0].calls[:2] == [[texts[0]], [texts[1]]]
    assert adapter.embed_query("OCR") == [2.0]
    assert adapter.embed_documents([]) == []
    assert FakeEmbeddings.instances[0].options["model"] == "Embeddings"


def test_gigachat_creates_chat_model(monkeypatch):
    monkeypatch.setattr(gigachat, "GigaChat", FakeChatModel)
    settings = GigaChatSettings(credentials=SecretStr("dummy"), _env_file=None)
    client = gigachat.create_gigachat_chat_model(settings)
    assert client.options["model"] == settings.model
    assert client.options["credentials"] == "dummy"


def test_gigachat_rejects_invalid_batch(monkeypatch):
    monkeypatch.setattr(gigachat, "GigaChatEmbeddings", FakeEmbeddings)
    settings = GigaChatSettings(credentials=SecretStr("dummy"), _env_file=None)
    with pytest.raises(ValueError, match="batch_size"):
        gigachat.GigaChatEmbedder(settings, batch_size=0)


def test_tavily_adapter():
    settings = TavilySettings(api_key=SecretStr("dummy"), _env_file=None)
    adapter = TavilySearchAdapter(settings, client=FakeTavily())
    hits = adapter.search("AI", limit=3)
    assert hits[0].url == "https://example.org"
    with pytest.raises(ValueError, match="nonempty"):
        adapter.search("  ")
