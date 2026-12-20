from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, TimestampMixin, in_values

DOCUMENT_STATUSES = ("pending", "processing", "indexed", "failed")
EXTRACTION_STATUSES = ("draft", "approved", "rejected")
COLLECTIONS = ("academic_corpus", "uploaded")


class Document(TimestampMixin, Base):
    """An industrial document stored on disk, classified and indexed for retrieval."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(in_values("status", DOCUMENT_STATUSES), name="ck_document_status"),
        CheckConstraint(in_values("collection", COLLECTIONS), name="ck_document_collection"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_key: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(80), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer)
    category: Mapped[str] = mapped_column(String(40), default="other_technical_document", nullable=False)
    category_source: Mapped[str] = mapped_column(String(20), default="auto", nullable=False)  # auto | manifest | user
    category_confidence: Mapped[float | None] = mapped_column()
    manufacturer: Mapped[str | None] = mapped_column(String(120))
    source_url: Mapped[str | None] = mapped_column(String(500))
    collection: Mapped[str] = mapped_column(String(20), default="uploaded", nullable=False)
    status: Mapped[str] = mapped_column(String(12), default="pending", nullable=False)
    parsing_mode: Mapped[str | None] = mapped_column(String(20))
    extraction_method: Mapped[str | None] = mapped_column(String(10))  # text | empty
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    table_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    raw_chars: Mapped[int | None] = mapped_column(Integer)
    clean_chars: Mapped[int | None] = mapped_column(Integer)
    processing_report: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error_message: Mapped[str | None] = mapped_column(Text)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime)

    extractions: Mapped[list[Extraction]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Extraction(TimestampMixin, Base):
    """Structured information extracted from a document, reviewed by a human before it is trusted."""

    __tablename__ = "extractions"
    __table_args__ = (CheckConstraint(in_values("status", EXTRACTION_STATUSES), name="ck_extraction_status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(40), nullable=False)
    engine: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str] = mapped_column(String(10), default="draft", nullable=False, index=True)
    draft: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    validated: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    evidence_check: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    corrected_fields: Mapped[list[str] | None] = mapped_column(JSON)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    reviewer_note: Mapped[str | None] = mapped_column(Text)
    processing_ms: Mapped[int | None] = mapped_column(Integer)
    notes: Mapped[list[str] | None] = mapped_column(JSON)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime)

    document: Mapped[Document] = relationship(back_populates="extractions")
