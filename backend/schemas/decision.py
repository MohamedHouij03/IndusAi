from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CompareRequest(BaseModel):
    document_ids: list[int] = Field(min_length=2, max_length=6)
    common_only: bool = True


class RequirementsRequest(BaseModel):
    requirements: str = Field(min_length=3, max_length=2000)
    document_ids: list[int] = Field(min_length=1, max_length=10)


class ExtractionRunRequest(BaseModel):
    document_id: int
    engine: Literal["auto", "rules", "llm", "hybrid"] = "auto"


class ExtractionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: int
    category: str
    engine: str
    status: str
    draft: dict[str, Any]
    validated: dict[str, Any] | None
    evidence_check: dict[str, Any] | None
    corrected_fields: list[str] | None
    is_current: bool
    reviewer_note: str | None
    processing_ms: int | None
    notes: list[str] | None
    created_at: dt.datetime
    reviewed_at: dt.datetime | None


class ApproveRequest(BaseModel):
    data: dict[str, Any] | None = Field(None, description="Corrected extraction; omit to approve the draft as is.")
    note: str | None = Field(None, max_length=1000)


class RejectRequest(BaseModel):
    note: str | None = Field(None, max_length=1000)
