"""FastAPI application entry point: `uvicorn backend.main:app`."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.api import decision, documents, extractions, rag, system
from backend.config import get_settings
from backend.database import init_db, session_scope
from backend.logging_config import configure_logging
from backend.services.document_service import import_corpus, index_pending_documents
from backend.services.errors import ServiceError
from backend.services.llm_service import LLMError, get_llm_client

logger = logging.getLogger("backend")


def _startup_indexing() -> threading.Thread:
    """Import the downloaded corpus and index pending documents in the background."""

    def run() -> None:
        settings = get_settings()
        try:
            with session_scope() as db:
                added, problems = import_corpus(db, settings)
            for problem in problems:
                logger.warning("corpus", extra={"problem": problem})
            count = index_pending_documents(settings)
            logger.info("startup indexing finished", extra={"corpus_added": added, "indexed": count})
        except Exception:
            logger.exception("startup indexing failed")

    thread = threading.Thread(target=run, name="document-indexer", daemon=True)
    thread.start()
    return thread


def _startup_llm_warm_up() -> threading.Thread | None:
    """Load the local model in the background, so the first question does not wait for it (Ollama only)."""
    client = get_llm_client(get_settings())
    if client is None or not hasattr(client, "warm_up"):
        return None

    def run() -> None:
        try:
            seconds = client.warm_up()
            logger.info("LLM loaded", extra={"model": client.model_name, "load_s": round(seconds, 1)})
        except LLMError as exc:
            logger.warning("LLM warm-up failed: answers will use the extractive fallback until it is available",
                           extra={"error": str(exc)})

    thread = threading.Thread(target=run, name="llm-warm-up", daemon=True)
    thread.start()
    return thread


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    if not settings.api_key:
        logger.error("API_KEY is not set: every /api endpoint will answer 503 until it is configured")
    settings.ensure_directories()
    init_db()
    indexer = _startup_indexing() if settings.index_on_startup else None
    _startup_llm_warm_up()
    logger.info("application started", extra={"llm_provider": settings.llm_provider,
                                               "parsing_mode": settings.parsing_mode,
                                               "retrieval_mode": settings.retrieval_mode})
    yield
    if indexer is not None:
        indexer.join(timeout=5)


def create_app() -> FastAPI:
    app = FastAPI(
        title="IndusAI API",
        description="RAG question answering over technical PDF documents, with source citations, "
                    "structured extraction and document comparison.",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):  # noqa: ANN001, ANN202
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        logger.info("request", extra={
            "request_id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        })
        return response

    @app.exception_handler(ServiceError)
    async def service_error_handler(_request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, **exc.details})

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", "")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/health", tags=["system"])
    def liveness() -> dict[str, str]:
        return {"status": "ok"}

    for module in (documents, rag, extractions, decision, system):
        app.include_router(module.router)
    return app


app = create_app()
