"""Orchestration of the RAG stages: indexing (load -> parse -> preprocess -> chunk -> embed -> store)
and question answering (retrieve -> augment -> generate)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from backend.config import Settings, get_settings
from backend.rag.chunking import Chunk, DocumentMeta, chunk_document
from backend.rag.embeddings import Embedder, HashingEmbedder, load_embedder
from backend.rag.generation import DECISION_SUPPORT_NOTICE, GeneratedAnswer, generate_answer, insufficient_information
from backend.rag.parsing import ParsedDocument, parse_pdf
from backend.rag.preprocessing import PreprocessedDocument, preprocess_document
from backend.rag.prompting import PromptBundle, build_prompt, contextualize_query
from backend.rag.retrieval import RetrievedChunk, Retriever
from backend.rag.vector_store import VectorStore, collection_name
from backend.services.llm_service import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class ProcessedDocument:
    parsed: ParsedDocument
    preprocessed: PreprocessedDocument
    chunks: list[Chunk]
    timings_ms: dict[str, float]


@dataclass
class IndexingReport:
    document_id: int
    page_count: int
    table_count: int
    chunk_count: int
    raw_chars: int
    clean_chars: int
    extraction_method: str
    parsing_mode: str
    timings_ms: dict[str, float]


@dataclass
class RagResponse:
    question: str
    retrieval_query: str
    status: str
    answer: str
    generated: GeneratedAnswer
    retrieved: list[RetrievedChunk]
    prompt: PromptBundle | None
    best_score: float | None
    threshold: float
    top_k: int
    retrieval_mode: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    notice: str = DECISION_SUPPORT_NOTICE


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class RagPipeline:
    def __init__(self, settings: Settings, embedder: Embedder | None = None, store: VectorStore | None = None,
                 parsing_mode: str | None = None) -> None:
        self.settings = settings
        self.parsing_mode = parsing_mode or settings.parsing_mode
        self._embedder = embedder
        self._store = store
        self._retriever: Retriever | None = None
        self._lock = threading.RLock()

    # -- lazily created components ---------------------------------------------------------
    @property
    def embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                self._embedder = load_embedder(self.settings)
            return self._embedder

    @property
    def store(self) -> VectorStore:
        with self._lock:
            if self._store is None:
                name = collection_name(self.parsing_mode, self.embedder.name)
                self._store = VectorStore(self.settings.vector_store_dir, name)
            return self._store

    @property
    def retriever(self) -> Retriever:
        with self._lock:
            if self._retriever is None:
                self._retriever = Retriever(self.store, self.embedder)
            return self._retriever

    @property
    def min_score(self) -> float:
        if isinstance(self.embedder, HashingEmbedder):
            return self.settings.rag_min_score_hashing
        return self.settings.rag_min_score

    # -- indexing --------------------------------------------------------------------------
    def process_document(self, data: bytes, meta: DocumentMeta) -> ProcessedDocument:
        """Stages 2-4 without embedding (used for indexing and for the diagnostics views)."""
        timings: dict[str, float] = {}
        start = time.perf_counter()
        parsed = parse_pdf(data, self.settings, self.parsing_mode)
        timings["parsing"] = _ms(start)
        start = time.perf_counter()
        preprocessed = preprocess_document(parsed)
        timings["preprocessing"] = _ms(start)
        start = time.perf_counter()
        chunks = chunk_document(preprocessed, meta, self.settings.chunk_size, self.settings.chunk_overlap)
        timings["chunking"] = _ms(start)
        return ProcessedDocument(parsed, preprocessed, chunks, timings)

    def index_document(self, data: bytes, meta: DocumentMeta) -> IndexingReport:
        processed = self.process_document(data, meta)
        if not processed.chunks:
            raise ValueError("No usable text was found in the document (scanned PDFs are not supported).")
        timings = dict(processed.timings_ms)
        start = time.perf_counter()
        vectors = self.embedder.embed_documents([chunk.embedding_input() for chunk in processed.chunks])
        timings["embedding"] = _ms(start)
        start = time.perf_counter()
        self.store.add_chunks(processed.chunks, vectors)
        timings["indexing"] = _ms(start)
        logger.info("document indexed", extra={"document_id": meta.document_id, "chunks": len(processed.chunks)})
        return IndexingReport(
            document_id=meta.document_id,
            page_count=processed.parsed.page_count,
            table_count=processed.parsed.table_count,
            chunk_count=len(processed.chunks),
            raw_chars=processed.preprocessed.stats["raw_chars"],
            clean_chars=processed.preprocessed.stats["clean_chars"],
            extraction_method=processed.parsed.method,
            parsing_mode=self.parsing_mode,
            timings_ms=timings,
        )

    def delete_document(self, document_id: int) -> None:
        self.store.delete_document(document_id)

    # -- question answering ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int | None = None, mode: str | None = None,
                 document_ids: list[int] | None = None, categories: list[str] | None = None) -> list[RetrievedChunk]:
        return self.retriever.search(query, top_k or self.settings.rag_top_k, mode or self.settings.retrieval_mode,
                                     document_ids, categories)

    def ask(self, question: str, client: LLMClient | None, top_k: int | None = None, mode: str | None = None,
            document_ids: list[int] | None = None, categories: list[str] | None = None,
            history: list[dict] | None = None, task: str = "qa") -> RagResponse:
        top_k = top_k or self.settings.rag_top_k
        mode = mode or self.settings.retrieval_mode
        history = history or []
        timings: dict[str, float] = {}
        total_start = time.perf_counter()

        query = contextualize_query(question, history)
        start = time.perf_counter()
        retrieved = self.retrieve(query, top_k, mode, document_ids, categories)
        timings["retrieval"] = _ms(start)
        scores = [hit.semantic_score for hit in retrieved if hit.semantic_score is not None]
        best = max(scores) if scores else None

        prompt = None
        if not retrieved:
            generated = insufficient_information("No document is indexed for the selected filters.")
        elif best is None or best < self.min_score:
            generated = insufficient_information(
                f"Best similarity {best if best is not None else 'n/a'} is below the threshold {self.min_score}."
            )
        else:
            start = time.perf_counter()
            prompt = build_prompt(question, retrieved, self.settings.rag_max_context_chars, history,
                                  self.settings.rag_history_turns, task)
            timings["augmentation"] = _ms(start)
            start = time.perf_counter()
            generated = generate_answer(prompt, client)
            timings["generation"] = _ms(start)
        timings["total"] = _ms(total_start)
        return RagResponse(
            question=question,
            retrieval_query=query,
            status=generated.status,
            answer=generated.answer,
            generated=generated,
            retrieved=retrieved,
            prompt=prompt,
            best_score=best,
            threshold=self.min_score,
            top_k=top_k,
            retrieval_mode=mode,
            timings_ms=timings,
        )


_pipelines: dict[str, RagPipeline] = {}
_pipelines_lock = threading.Lock()


def get_pipeline(settings: Settings | None = None) -> RagPipeline:
    """Application-wide pipeline for the configured parsing mode and embedding model."""
    settings = settings or get_settings()
    key = f"{settings.vector_store_dir}|{settings.parsing_mode}|{settings.embedding_backend}|{settings.embedding_model}"
    with _pipelines_lock:
        if key not in _pipelines:
            _pipelines[key] = RagPipeline(settings)
        return _pipelines[key]


def reset_pipelines() -> None:
    with _pipelines_lock:
        _pipelines.clear()
