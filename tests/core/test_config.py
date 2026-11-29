"""AppSettings validates selected provider settings without importing SDKs."""
import pytest
from pydantic import SecretStr
from pydantic_core import ValidationError

from vkr_searcher.core.config import Settings


@pytest.fixture(autouse=True)
def valid_gigachat(monkeypatch, tmp_path):
    # Nested provider settings also read .env relative to the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "dummy-for-test")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("INTERNET_SEARCH_ENABLED", "false")


def test_optional_integrations_off():
    settings = Settings(_env_file=None)
    assert settings.embeddings_settings is None
    assert settings.internet_search_settings is None
    assert isinstance(settings.llm_settings.credentials, SecretStr)
    assert "dummy-for-test" not in repr(settings.llm_settings)


def test_enabled_embeddings_require_kind(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "true")
    monkeypatch.delenv("EMBEDDINGS_KIND", raising=False)
    with pytest.raises(ValueError, match="EMBEDDINGS_KIND"):
        Settings(_env_file=None)


def test_enabled_tavily_requires_key(monkeypatch):
    monkeypatch.setenv("INTERNET_SEARCH_ENABLED", "true")
    monkeypatch.setenv("INTERNET_SEARCH_KIND", "tavily")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_enabled_providers(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "true")
    monkeypatch.setenv("EMBEDDINGS_KIND", "gigachat")
    monkeypatch.setenv("INTERNET_SEARCH_ENABLED", "true")
    monkeypatch.setenv("INTERNET_SEARCH_KIND", "tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "dummy-tavily")
    settings = Settings(_env_file=None)
    assert settings.embeddings_settings.embeddings_model == "Embeddings"
    assert settings.internet_search_settings.api_key.get_secret_value() == "dummy-tavily"


def test_invalid_top_k(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "0")
    with pytest.raises(ValueError, match="RAG_TOP_K"):
        Settings(_env_file=None)


def test_embedding_chars_from_env(monkeypatch):
    monkeypatch.setenv("MAX_EMBEDDING_CHARS", "1200")
    assert Settings(_env_file=None).max_embedding_chars == 1200


def test_invalid_embedding_chars(monkeypatch):
    monkeypatch.setenv("MAX_EMBEDDING_CHARS", "0")
    with pytest.raises(ValueError, match="MAX_EMBEDDING_CHARS"):
        Settings(_env_file=None)


def test_hybrid_weights_from_env(monkeypatch):
    monkeypatch.setenv("RAG_DENSE_WEIGHT", "0.8")
    monkeypatch.setenv("RAG_BM25_WEIGHT", "0.2")
    settings = Settings(_env_file=None)
    assert settings.rag_dense_weight == 0.8
    assert settings.rag_bm25_weight == 0.2


@pytest.mark.parametrize("dense,bm25", [("0.8", "0.5"), ("0", "1"), ("nan", "0.5")])
def test_invalid_hybrid_weights(monkeypatch, dense, bm25):
    monkeypatch.setenv("RAG_DENSE_WEIGHT", dense)
    monkeypatch.setenv("RAG_BM25_WEIGHT", bm25)
    with pytest.raises(ValueError, match="RAG_DENSE_WEIGHT"):
        Settings(_env_file=None)
