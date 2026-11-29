"""Validated configuration only: no runtime SDK clients or graph imports."""
from __future__ import annotations

from functools import lru_cache
from math import isclose
from pathlib import Path
from typing import Any, Literal

from pydantic import PrivateAttr, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class _EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore",
    )


class GigaChatSettings(_EnvSettings):
    model_config = SettingsConfigDict(env_prefix="GIGACHAT_")

    credentials: SecretStr
    scope: str = "GIGACHAT_API_PERS"
    model: str = "GigaChat-2-Pro"
    embeddings_model: str = "Embeddings"
    verify_ssl_certs: bool = True


class TavilySettings(_EnvSettings):
    model_config = SettingsConfigDict(env_prefix="TAVILY_")
    api_key: SecretStr


class Settings(_EnvSettings):
    llm_kind: Literal["gigachat"] = "gigachat"
    embeddings_enabled: bool = False
    embeddings_kind: Literal["gigachat"] | None = None
    internet_search_enabled: bool = False
    internet_search_kind: Literal["tavily"] | None = None

    corpus_path: Path = Path("data/vkr.jsonl")
    chroma_path: Path = Path("data/chroma")
    abstracts_collection: str = "vkr_abstracts"
    questions_collection: str = "vkr_questions"
    clusters_collection: str = "vkr_clusters"
    questions_path: Path = Path("data/generated/questions.jsonl")
    clusters_path: Path = Path("data/generated/clusters.json")
    rag_top_k: int = 5
    rag_dense_weight: float = 0.5
    rag_bm25_weight: float = 0.5
    max_embedding_chars: int = 1500

    _llm_settings: GigaChatSettings = PrivateAttr()
    _embeddings_settings: GigaChatSettings | None = PrivateAttr(default=None)
    _internet_search_settings: TavilySettings | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        if self.rag_top_k < 1:
            raise ValueError("RAG_TOP_K must be positive")
        if not (0 < self.rag_dense_weight < 1 and 0 < self.rag_bm25_weight < 1):
            raise ValueError("RAG_DENSE_WEIGHT and RAG_BM25_WEIGHT must be between 0 and 1 (exclusive)")
        if not isclose(self.rag_dense_weight + self.rag_bm25_weight, 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError("RAG_DENSE_WEIGHT and RAG_BM25_WEIGHT must sum to 1")
        if self.max_embedding_chars < 1:
            raise ValueError("MAX_EMBEDDING_CHARS must be positive")
        if self.llm_kind == "gigachat":
            self._llm_settings = GigaChatSettings()
        else:
            raise ValueError(f"Unsupported LLM kind: {self.llm_kind}")

        if self.embeddings_enabled:
            if self.embeddings_kind == "gigachat":
                self._embeddings_settings = GigaChatSettings()
            else:
                raise ValueError("EMBEDDINGS_KIND must be 'gigachat' when enabled")

        if self.internet_search_enabled:
            if self.internet_search_kind == "tavily":
                self._internet_search_settings = TavilySettings()
            else:
                raise ValueError("INTERNET_SEARCH_KIND must be 'tavily' when enabled")

    @property
    def llm_settings(self) -> GigaChatSettings:
        return self._llm_settings

    @property
    def embeddings_settings(self) -> GigaChatSettings | None:
        return self._embeddings_settings

    @property
    def internet_search_settings(self) -> TavilySettings | None:
        return self._internet_search_settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
