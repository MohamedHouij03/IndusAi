from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.api.deps import require_api_key, settings_dependency
from backend.config import Settings
from backend.database import get_db
from backend.schemas.decision import CompareRequest, RequirementsRequest
from backend.services import comparison_service, requirements_service

router = APIRouter(prefix="/api/decision", tags=["decision support"], dependencies=[Depends(require_api_key)])


@router.post("/compare")
def compare(request: CompareRequest, db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    """Side-by-side table of the documented specifications of 2-6 documents."""
    return comparison_service.compare_documents(db, request.document_ids, settings, request.common_only)


@router.post("/requirements")
def requirements(request: RequirementsRequest, db: Session = Depends(get_db),
                 settings: Settings = Depends(settings_dependency)):
    """Deterministic check of natural-language requirements against documented specifications."""
    return requirements_service.assess(db, request.requirements, request.document_ids, settings)
