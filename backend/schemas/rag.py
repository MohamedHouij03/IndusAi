from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

RetrievalModeParam = Literal["semantic", "keyword", "hybrid"]


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(None, ge=1, le=20)
    retrieval_mode: RetrievalModeParam | None = None
    document_ids: list[int] | None = Field(None, max_length=50)
    categories: list[str] | None = Field(None, max_length=10)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)
    task: Literal["qa", "maintenance"] = "qa"
    include_prompt: bool = False

    @field_validator("question")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("The question is too short.")
        return value


class RetrievedChunkRead(BaseModel):
    rank: int
    chunk_id: str
    document_id: int
    document_key: str
    title: str
    filename: str
    category: str
    page: int
    section: str | None
    source_url: str | None
    contains_table: bool
    semantic_score: float | None
    keyword_score: float | None
    fused_score: float | None
    method: str
    text: str


class CitationRead(BaseModel):
    source_id: str
    chunk_id: str
    document_id: int
    title: str
    filename: str
    page: int
    source_url: str | None
    excerpt: str
    semantic_score: float | None


class AskResponse(BaseModel):
    question: str
    retrieval_query: str
    status: Literal["answered", "partial", "insufficient_information"]
    answer: str
    citations: list[CitationRead]
    engine: str
    generation: Literal["llm", "extractive", "extractive_fallback", "retrieval_gate"]
    llm_error: str | None = None
    missing_information: str | None
    notes: list[str]
    invalid_citations: list[str]
    unsupported_numbers: list[str]
    retrieved: list[RetrievedChunkRead]
    best_score: float | None
    threshold: float
    top_k: int
    retrieval_mode: str
    timings_ms: dict[str, float]
    flagged_injections: list[str]
    context_truncated: bool
    prompt: str | None = None
    notice: str


class SearchResponse(BaseModel):
    query: str
    retrieval_mode: str
    top_k: int
    embedding_model: str
    embedding_dimension: int
    latency_ms: float
    hits: list[RetrievedChunkRead]
