from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_key: str
    title: str
    original_filename: str
    file_size: int
    page_count: int | None
    category: str
    category_source: str
    category_confidence: float | None
    manufacturer: str | None
    source_url: str | None
    collection: str
    status: str
    parsing_mode: str | None
    extraction_method: str | None
    chunk_count: int
    table_count: int
    raw_chars: int | None
    clean_chars: int | None
    processing_report: dict[str, Any] | None
    error_message: str | None
    created_at: dt.datetime
    indexed_at: dt.datetime | None


class DocumentUpdate(BaseModel):
    category: str | None = None
    title: str | None = Field(None, max_length=300)
    manufacturer: str | None = Field(None, max_length=120)
    source_url: str | None = Field(None, max_length=500)


class ChunkRead(BaseModel):
    chunk_id: str
    document_id: int
    page: int
    chunk_index: int
    section: str | None
    char_count: int
    contains_table: bool
    parsing_mode: str
    text: str
    metadata: dict[str, Any]


class ImportCorpusResponse(BaseModel):
    added: int
    problems: list[str]
    documents: list[DocumentRead]
