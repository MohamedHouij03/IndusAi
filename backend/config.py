"""Application settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LLMProvider = Literal["none", "ollama", "mistral", "gemini"]
ParsingMode = Literal["text", "table_aware"]
RetrievalMode = Literal["semantic", "keyword", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- General -----------------------------------------------------------
    app_name: str = "IndusAI"
    log_level: str = "INFO"
    api_key: str = Field(default="", description="Shared secret required by every /api endpoint.")

    # --- Storage -----------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    database_url: str = ""
    corpus_dir: Path = PROJECT_ROOT / "corpus"
    index_on_startup: bool = True

    # --- Generative AI provider (answer generation and optional LLM extraction) ---
    # none    -> no generative model: extractive answers (verbatim quotes) and rule-based extraction
    # ollama  -> local model served by Ollama (no data leaves the machine, no API cost)
    # mistral / gemini -> hosted APIs (key required)
    llm_provider: LLMProvider = "ollama"
    llm_timeout_seconds: int = 180
    llm_temperature: float = 0.0
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-latest"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # --- Document processing -------------------------------------------------
    max_upload_mb: int = 25
    max_pdf_pages: int = 300

    # --- RAG -------------------------------------------------------------------
    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "intfloat/multilingual-e5-small"
    parsing_mode: ParsingMode = "table_aware"
    retrieval_mode: RetrievalMode = "hybrid"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    rag_top_k: int = 5
    # Cosine similarity of the best semantic hit below which the question is treated as not covered
    # by the corpus (calibrated with scripts/evaluate_rag.py).
    rag_min_score: float = 0.80
    rag_min_score_hashing: float = 0.15  # the lexical test embedder uses a different score scale
    rag_max_context_chars: int = 7000
    rag_history_turns: int = 3

    @field_validator("data_dir", "corpus_dir", mode="after")
    @classmethod
    def _anchor_to_project(cls, value: Path) -> Path:
        """Relative paths are resolved against the project root, not the current directory."""
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("chunk_overlap", mode="after")
    @classmethod
    def _overlap_smaller_than_chunk(cls, value: int, info) -> int:  # noqa: ANN001
        size = info.data.get("chunk_size", 1000)
        if value < 0 or value >= size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        return value

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'indusai.db').as_posix()}"

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def vector_store_dir(self) -> Path:
        return self.data_dir / "vector_store"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def llm_model(self) -> str:
        return {
            "ollama": self.ollama_model,
            "mistral": self.mistral_model,
            "gemini": self.gemini_model,
        }.get(self.llm_provider, "")

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "none":
            return False
        if self.llm_provider == "ollama":
            return bool(self.ollama_model)
        if self.llm_provider == "mistral":
            return bool(self.mistral_api_key)
        return bool(self.gemini_api_key)

    def ensure_directories(self) -> None:
        for directory in (self.data_dir, self.documents_dir, self.vector_store_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
