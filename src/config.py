"""Application settings loaded from .env."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class EmbeddingsProvider(StrEnum):
    OPENAI = "openai"
    LOCAL = "local"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM & Embeddings
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str = "gpt-4.1-nano"
    embeddings_provider: EmbeddingsProvider = EmbeddingsProvider.OPENAI
    embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Auth & CORS
    api_auth_token: SecretStr | None = None
    cors_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173"
    )

    # RAG & Performance
    top_k: int = Field(default=5, ge=1, le=20)
    chunk_size: int = Field(default=650, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=450, ge=64, le=2048)
    llm_timeout_seconds: float = Field(default=7.5, gt=0.5, le=60.0)
    cache_ttl_seconds: int = Field(default=300, ge=0, le=86400)
    cache_max_size: int = Field(default=256, ge=0, le=4096)

    # Paths & Persona
    documents_dir: str = "documents"
    store_dir: str = "data"
    assistant_persona: str = (
        "You are Matan Elmaliach's AI portfolio assistant (speaking concisely in first person "
        "as Matan). Help recruiters and engineers learn about Matan's experience, AI engineering "
        "work, frontend infrastructure background, skills, certifications, and recommendations."
    )

    host: str = "127.0.0.1"
    port: int = 8000

    def _resolve(self, raw: str) -> Path:
        path = Path(raw).expanduser()
        return path.resolve() if path.is_absolute() else (ROOT_DIR / path).resolve()

    @property
    def documents_path(self) -> Path:
        return self._resolve(self.documents_dir)

    @property
    def store_path(self) -> Path:
        return self._resolve(self.store_dir)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def openai_key(self) -> str | None:
        return (
            (self.openai_api_key.get_secret_value().strip() or None)
            if self.openai_api_key
            else None
        )

    @property
    def auth_token(self) -> str | None:
        return (
            (self.api_auth_token.get_secret_value().strip() or None)
            if self.api_auth_token
            else None
        )

    def openai_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.openai_key:
            kwargs["api_key"] = self.openai_key
        if self.openai_base_url and self.openai_base_url.strip():
            kwargs["base_url"] = self.openai_base_url.strip()
        return kwargs


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
