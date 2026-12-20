from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.api.deps import require_api_key, settings_dependency
from backend.config import Settings
from backend.database import get_db
from backend.schemas.decision import ApproveRequest, ExtractionRead, ExtractionRunRequest, RejectRequest
from backend.schemas.extraction import SCHEMA_BY_CATEGORY
from backend.services import extraction_service

router = APIRouter(prefix="/api/extractions", tags=["extraction"], dependencies=[Depends(require_api_key)])


@router.get("/schemas")
def schemas() -> dict[str, dict]:
    """JSON schema of the extraction model of every document category."""
    return {category: model.model_json_schema() for category, model in SCHEMA_BY_CATEGORY.items()}


@router.post("", response_model=ExtractionRead, status_code=201)
def run(request: ExtractionRunRequest, db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    """Extract structured information from a document; the result is a draft awaiting human review."""
    return extraction_service.run_extraction(db, request.document_id, settings, request.engine)


@router.get("", response_model=list[ExtractionRead])
def list_extractions(document_id: int | None = None, status: str | None = None, db: Session = Depends(get_db)):
    return extraction_service.list_extractions(db, document_id, status)


@router.get("/{extraction_id}", response_model=ExtractionRead)
def get_extraction(extraction_id: int, db: Session = Depends(get_db)):
    return extraction_service.get_extraction(db, extraction_id)


@router.post("/{extraction_id}/approve", response_model=ExtractionRead)
def approve(extraction_id: int, request: ApproveRequest, db: Session = Depends(get_db)):
    return extraction_service.approve_extraction(db, extraction_id, request.data, request.note)


@router.post("/{extraction_id}/reject", response_model=ExtractionRead)
def reject(extraction_id: int, request: RejectRequest, db: Session = Depends(get_db)):
    return extraction_service.reject_extraction(db, extraction_id, request.note)
