"""System overview, health checks, pipeline configuration and stored evaluation results.

Every figure is computed from the live database, the vector store or result files produced by the
evaluation scripts; nothing is hard-coded.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from backend.config import PROJECT_ROOT, Settings
from backend.models import Document, Extraction
from backend.rag.loading import load_corpus_manifest
from backend.rag.pipeline import get_pipeline
from backend.services.llm_service import get_llm_client

logger = logging.getLogger(__name__)

EVALUATION_DIR = PROJECT_ROOT / "evaluation" / "results"


def overview(db: Session, settings: Settings) -> dict:
    documents = db.scalar(select(func.count()).select_from(Document)) or 0
    by_status = dict(db.execute(select(Document.status, func.count()).group_by(Document.status)).all())
    by_category = dict(db.execute(select(Document.category, func.count()).group_by(Document.category)).all())
    by_collection = dict(db.execute(select(Document.collection, func.count()).group_by(Document.collection)).all())
    chunks_db = db.scalar(select(func.coalesce(func.sum(Document.chunk_count), 0)).where(Document.status == "indexed")) or 0
    pages = db.scalar(select(func.coalesce(func.sum(Document.page_count), 0))) or 0
    extractions = dict(db.execute(select(Extraction.status, func.count()).group_by(Extraction.status)).all())
    try:
        vectors = get_pipeline(settings).store.count()
    except Exception as exc:  # vector store unavailable
        logger.warning("vector store count failed", extra={"error": repr(exc)})
        vectors = None
    return {
        "documents_imported": documents,
        "documents_indexed": by_status.get("indexed", 0),
        "documents_pending": by_status.get("pending", 0) + by_status.get("processing", 0),
        "documents_failed": by_status.get("failed", 0),
        "pages": pages,
        "indexed_chunks": chunks_db,
        "indexed_vectors": vectors,
        "extractions_validated": extractions.get("approved", 0),
        "extractions_draft": extractions.get("draft", 0),
        "extractions_rejected": extractions.get("rejected", 0),
        "categories": by_category,
        "collections": by_collection,
    }


def health(db: Session, settings: Settings, check_llm: bool = True) -> dict:
    checks: dict[str, dict] = {}
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = {"ok": True, "detail": settings.resolved_database_url.split("///")[-1].split("/")[-1]}
    except Exception as exc:
        checks["database"] = {"ok": False, "detail": repr(exc)}
    pipeline = get_pipeline(settings)
    try:
        checks["vector_store"] = {"ok": True, "detail": f"ChromaDB collection {pipeline.store.name}"}
    except Exception as exc:
        checks["vector_store"] = {"ok": False, "detail": repr(exc)}
    try:
        embedder = pipeline.embedder
        checks["embedding_model"] = {"ok": True, "detail": f"{embedder.name} ({embedder.dimension} dimensions)"}
    except Exception as exc:
        checks["embedding_model"] = {"ok": False, "detail": repr(exc)}
    client = get_llm_client(settings)
    if client is None:
        checks["llm"] = {"ok": False, "detail": "No generative model configured (extractive answers only)."}
    elif check_llm and hasattr(client, "ping"):
        reachable = client.ping()
        checks["llm"] = {"ok": reachable, "detail": f"{client.provider}:{client.model_name}"
                         + ("" if reachable else " - server unreachable or model not pulled")}
    else:
        checks["llm"] = {"ok": True, "detail": f"{client.provider}:{client.model_name} (API key configured)"}
    manifest = load_corpus_manifest(settings.corpus_dir)
    present = [e for e in manifest if e.local_path(settings.corpus_dir).is_file()]
    checks["academic_corpus"] = {"ok": bool(manifest) and len(present) == len(manifest),
                                 "detail": f"{len(present)}/{len(manifest)} PDFs downloaded"}
    essential = ("database", "vector_store", "embedding_model")
    return {"status": "ok" if all(checks[k]["ok"] for k in essential) else "degraded", "checks": checks}


def pipeline_info(settings: Settings) -> dict:
    pipeline = get_pipeline(settings)
    embedder = pipeline.embedder
    client = get_llm_client(settings)
    return {
        "parsing_mode": pipeline.parsing_mode,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_backend": settings.embedding_backend,
        "embedding_model": embedder.name,
        "embedding_dimension": embedder.dimension,
        "embedding_max_sequence_length": getattr(embedder, "max_seq_length", None),
        "vector_store": "ChromaDB (persistent, HNSW, cosine distance)",
        "collection": pipeline.store.name,
        "vector_store_path": str(settings.vector_store_dir),
        "indexed_vectors": pipeline.store.count(),
        "vectors_by_document": pipeline.store.count_by_document(),
        "retrieval_mode": settings.retrieval_mode,
        "top_k": settings.rag_top_k,
        "min_similarity": pipeline.min_score,
        "score_definitions": {
            "semantic_score": "cosine similarity between query and chunk embeddings (1 - cosine distance)",
            "keyword_score": "Okapi BM25 score (k1=1.5, b=0.75), only comparable within one query",
            "fused_score": "Reciprocal Rank Fusion: sum over rankings of 1/(60 + rank)",
        },
        "llm_provider": settings.llm_provider,
        "llm_model": f"{client.provider}:{client.model_name}" if client else None,
        "llm_temperature": settings.llm_temperature,
        "max_context_chars": settings.rag_max_context_chars,
        "history_turns": settings.rag_history_turns,
    }


def list_evaluation_results(directory: Path = EVALUATION_DIR) -> list[dict]:
    if not directory.is_dir():
        return []
    results = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        results.append({"name": path.stem, "generated_at": data.get("generated_at"), "kind": data.get("kind"),
                        "description": data.get("description")})
    return results


def read_evaluation_result(name: str, directory: Path = EVALUATION_DIR) -> dict | None:
    allowed = {item["name"] for item in list_evaluation_results(directory)}
    if name not in allowed:  # whitelist: no path built from user input
        return None
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
