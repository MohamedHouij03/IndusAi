from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.api.deps import require_api_key, settings_dependency
from backend.config import Settings
from backend.database import get_db
from backend.services import system_service
from backend.services.errors import NotFoundError

router = APIRouter(prefix="/api/system", tags=["system"], dependencies=[Depends(require_api_key)])


@router.get("/overview")
def overview(db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    return system_service.overview(db, settings)


@router.get("/health")
def health(request: Request, check_llm: bool = True, db: Session = Depends(get_db),
           settings: Settings = Depends(settings_dependency)):
    return system_service.health(db, settings, check_llm) | {"version": request.app.version}


@router.get("/pipeline")
def pipeline(settings: Settings = Depends(settings_dependency)):
    """RAG configuration actually in use: parsing, chunking, embedding model and dimension, index size, LLM."""
    return system_service.pipeline_info(settings)


@router.get("/evaluations")
def evaluations():
    return system_service.list_evaluation_results()


@router.get("/evaluations/{name}")
def evaluation(name: str):
    result = system_service.read_evaluation_result(name)
    if result is None:
        raise NotFoundError("Evaluation result not found.")
    return result
