from __future__ import annotations

import time
from dataclasses import asdict

from fastapi import APIRouter, Depends, Query

from backend.api.deps import require_api_key, settings_dependency
from backend.config import Settings
from backend.rag.pipeline import RagResponse, get_pipeline
from backend.rag.retrieval import RetrievedChunk
from backend.schemas.rag import AskRequest, AskResponse, CitationRead, RetrievalModeParam, RetrievedChunkRead, SearchResponse
from backend.services.llm_service import get_llm_client

router = APIRouter(prefix="/api/rag", tags=["rag"], dependencies=[Depends(require_api_key)])


def _chunk_read(hit: RetrievedChunk) -> RetrievedChunkRead:
    return RetrievedChunkRead(**{k: v for k, v in asdict(hit).items() if k in RetrievedChunkRead.model_fields})


def to_ask_response(result: RagResponse, include_prompt: bool) -> AskResponse:
    generated = result.generated
    return AskResponse(
        question=result.question,
        retrieval_query=result.retrieval_query,
        status=result.status,
        answer=result.answer,
        citations=[CitationRead(**asdict(c)) for c in generated.citations],
        engine=generated.engine,
        generation=generated.generation,
        llm_error=generated.llm_error,
        missing_information=generated.missing_information,
        notes=generated.notes,
        invalid_citations=generated.invalid_citations,
        unsupported_numbers=generated.unsupported_numbers,
        retrieved=[_chunk_read(hit) for hit in result.retrieved],
        best_score=result.best_score,
        threshold=result.threshold,
        top_k=result.top_k,
        retrieval_mode=result.retrieval_mode,
        timings_ms=result.timings_ms,
        flagged_injections=result.prompt.flagged_injections if result.prompt else [],
        context_truncated=result.prompt.truncated if result.prompt else False,
        prompt=result.prompt.full_text if (include_prompt and result.prompt) else None,
        notice=result.notice,
    )


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, settings: Settings = Depends(settings_dependency)):
    """Full RAG: retrieval (Top-k, filters) -> context augmentation -> grounded generation with citations."""
    result = get_pipeline(settings).ask(
        request.question,
        get_llm_client(settings),
        top_k=request.top_k,
        mode=request.retrieval_mode,
        document_ids=request.document_ids,
        categories=request.categories,
        history=[turn.model_dump() for turn in request.history],
        task=request.task,
    )
    return to_ask_response(result, request.include_prompt)


@router.get("/search", response_model=SearchResponse)
def search(q: str = Query(min_length=3, max_length=500), top_k: int = Query(5, ge=1, le=20),
           mode: RetrievalModeParam | None = None, document_id: list[int] | None = Query(None),
           category: list[str] | None = Query(None), settings: Settings = Depends(settings_dependency)):
    """Retrieval only: the Top-k chunks with their scores and metadata (no generation)."""
    pipeline = get_pipeline(settings)
    started = time.perf_counter()
    hits = pipeline.retrieve(q, top_k, mode, document_id, category)
    return SearchResponse(
        query=q,
        retrieval_mode=mode or settings.retrieval_mode,
        top_k=top_k,
        embedding_model=pipeline.embedder.name,
        embedding_dimension=pipeline.embedder.dimension,
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
        hits=[_chunk_read(hit) for hit in hits],
    )
