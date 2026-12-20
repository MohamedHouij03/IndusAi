"""Document library: registration (corpus or upload), classification, indexing, inspection and removal."""

from __future__ import annotations

import logging
import re

import pymupdf
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.database import session_scope
from backend.models import Document, utcnow
from backend.rag.chunking import DocumentMeta
from backend.rag.loading import LoadedDocument, load_corpus_documents, load_uploaded_document
from backend.rag.parsing import PdfValidationError, open_pdf, parse_pdf, read_pdf_info, validate_pdf_bytes
from backend.rag.pipeline import get_pipeline
from backend.rag.preprocessing import preprocess_document
from backend.schemas.extraction import CATEGORY_LABELS
from backend.services.classification_service import classify_document
from backend.services.errors import ConflictError, InvalidInputError, NotFoundError
from backend.services.storage import delete_stored_pdf, read_stored_pdf, safe_display_filename, store_pdf

logger = logging.getLogger(__name__)


def _title_from(metadata: dict, filename: str) -> str:
    fallback = re.sub(r"[_-]+", " ", filename.rsplit(".", 1)[0]).strip()
    return ((metadata.get("title") or "").strip() or fallback or "Untitled document")[:300]


def register_document(db: Session, loaded: LoadedDocument, settings: Settings) -> Document:
    """Validate, classify and store a document. Duplicate files (same SHA-256) are rejected."""
    try:
        validate_pdf_bytes(loaded.data, settings.max_upload_bytes)
        metadata, page_count = read_pdf_info(loaded.data, settings.max_pdf_pages)
    except PdfValidationError as exc:
        raise InvalidInputError(str(exc)) from exc
    existing = db.scalars(select(Document).where(Document.sha256 == loaded.sha256)).first()
    if existing is not None:
        raise ConflictError(f"This file is already in the library: '{existing.title}'.", document_id=existing.id)
    title = (loaded.title or _title_from(metadata, loaded.filename))[:300]
    category, source, confidence = loaded.category, "manifest", None
    if category is None:
        parsed = parse_pdf(loaded.data, settings, "text")
        sample = "\n".join(page.text for page in parsed.pages[:3])
        result = classify_document(sample, title, loaded.filename)
        category, source, confidence = result.category.value, "auto", result.confidence
    elif category not in CATEGORY_LABELS:
        raise InvalidInputError(f"Unknown document category: {category}.")
    elif loaded.collection == "uploaded":
        source = "user"
    document = Document(
        document_key=loaded.document_key,
        title=title,
        original_filename=safe_display_filename(loaded.filename),
        stored_filename=store_pdf(settings.documents_dir, loaded.data),
        sha256=loaded.sha256,
        file_size=loaded.size_bytes,
        page_count=page_count,
        category=category,
        category_source=source,
        category_confidence=confidence,
        manufacturer=loaded.manufacturer,
        source_url=loaded.source_url,
        collection=loaded.collection,
        status="pending",
    )
    db.add(document)
    db.commit()
    return document


def register_upload(db: Session, data: bytes, filename: str | None, settings: Settings,
                    category: str | None = None, source_url: str | None = None) -> Document:
    if source_url and not re.match(r"^https?://", source_url):
        raise InvalidInputError("The source URL must start with http:// or https://.")
    loaded = load_uploaded_document(data, safe_display_filename(filename), category, source_url)
    return register_document(db, loaded, settings)


def import_corpus(db: Session, settings: Settings) -> tuple[int, list[str]]:
    """Register the corpus PDFs present locally and not yet in the library."""
    documents, problems = load_corpus_documents(settings.corpus_dir)
    added = 0
    for loaded in documents:
        if db.scalars(select(Document).where(Document.sha256 == loaded.sha256)).first():
            continue
        register_document(db, loaded, settings)
        added += 1
    return added, problems


def _meta(document: Document) -> DocumentMeta:
    return DocumentMeta(
        document_id=document.id,
        document_key=document.document_key,
        filename=document.original_filename,
        title=document.title,
        category=document.category,
        source_url=document.source_url,
        manufacturer=document.manufacturer,
    )


def index_document(document_id: int, settings: Settings) -> None:
    """Parse, preprocess, chunk, embed and store a document (runs as a background task)."""
    with session_scope() as db:
        document = db.get(Document, document_id)
        if document is None:
            return
        document.status = "processing"
        db.commit()
        try:
            data = read_stored_pdf(settings.documents_dir, document.stored_filename)
            report = get_pipeline(settings).index_document(data, _meta(document))
            document.chunk_count = report.chunk_count
            document.table_count = report.table_count
            document.raw_chars = report.raw_chars
            document.clean_chars = report.clean_chars
            document.extraction_method = report.extraction_method
            document.parsing_mode = report.parsing_mode
            document.processing_report = {
                "timings_ms": report.timings_ms,
            }
            document.status = "indexed"
            document.error_message = None
            document.indexed_at = utcnow()
        except Exception as exc:
            logger.exception("document indexing failed", extra={"document_id": document_id})
            document.status = "failed"
            document.error_message = str(exc)[:500]


def index_pending_documents(settings: Settings) -> int:
    """Index documents that are pending, interrupted, or whose vectors are missing in the current collection."""
    with session_scope() as db:
        candidates = [(d.id, d.status) for d in db.scalars(select(Document).where(Document.status != "failed"))]
    if not candidates:
        return 0
    indexed_ids = get_pipeline(settings).store.document_ids()
    count = 0
    for document_id, status in candidates:
        if status in ("pending", "processing") or document_id not in indexed_ids:
            index_document(document_id, settings)
            count += 1
    return count


def list_documents(db: Session, collection: str | None = None, category: str | None = None) -> list[Document]:
    query = select(Document).order_by(Document.collection, Document.title)
    if collection:
        query = query.where(Document.collection == collection)
    if category:
        query = query.where(Document.category == category)
    return list(db.scalars(query))


def get_document(db: Session, document_id: int) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found.")
    return document


def update_document(db: Session, document_id: int, category: str | None, title: str | None,
                    manufacturer: str | None, source_url: str | None) -> tuple[Document, bool]:
    """Edit metadata. Returns (document, needs_reindex): chunk metadata must follow category/title changes."""
    document = get_document(db, document_id)
    needs_reindex = False
    if category is not None and category != document.category:
        if category not in CATEGORY_LABELS:
            raise InvalidInputError(f"Unknown document category: {category}.")
        document.category, document.category_source, document.category_confidence = category, "user", None
        needs_reindex = True
    if title is not None and title.strip() and title.strip() != document.title:
        document.title = title.strip()[:300]
        needs_reindex = True
    if manufacturer is not None:
        document.manufacturer = manufacturer.strip()[:120] or None
    if source_url is not None:
        if source_url and not re.match(r"^https?://", source_url):
            raise InvalidInputError("The source URL must start with http:// or https://.")
        document.source_url = source_url or None
        needs_reindex = True
    if needs_reindex:
        document.status = "pending"
    db.commit()
    return document, needs_reindex


def delete_document(db: Session, document_id: int, settings: Settings) -> None:
    """Remove the vectors, the stored file, the extractions and the database record."""
    document = get_document(db, document_id)
    get_pipeline(settings).delete_document(document.id)
    delete_stored_pdf(settings.documents_dir, document.stored_filename)
    db.delete(document)
    db.commit()


def mark_for_reindex(db: Session, document_id: int) -> Document:
    document = get_document(db, document_id)
    document.status = "pending"
    document.error_message = None
    db.commit()
    return document


def read_document_bytes(document: Document, settings: Settings) -> bytes:
    return read_stored_pdf(settings.documents_dir, document.stored_filename)


def render_page_png(document: Document, settings: Settings, page: int, zoom: float = 1.5) -> bytes:
    """PNG preview of one page, for the extraction review workspace."""
    data = read_document_bytes(document, settings)
    with open_pdf(data, settings.max_pdf_pages) as pdf:
        if not 1 <= page <= pdf.page_count:
            raise InvalidInputError(f"Page {page} does not exist (the document has {pdf.page_count} pages).")
        pixmap = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return pixmap.tobytes("png")


def document_text(document: Document, settings: Settings, stage: str = "preprocessed",
                  parsing_mode: str | None = None) -> dict:
    """Extracted (raw) or preprocessed text, page by page, for inspection and screenshots."""
    data = read_document_bytes(document, settings)
    parsed = parse_pdf(data, settings, parsing_mode or settings.parsing_mode)
    if stage == "raw":
        pages = [{"page": p.number, "method": p.method, "text": p.text, "tables": len(p.tables)} for p in parsed.pages]
        return {"stage": "raw", "parsing_mode": parsed.parsing_mode, "pages": pages, "char_count": parsed.char_count}
    pre = preprocess_document(parsed)
    pages = [{"page": p.number, "text": p.text, "removed_lines": p.removed_lines} for p in pre.pages]
    return {"stage": "preprocessed", "parsing_mode": parsed.parsing_mode, "pages": pages, "char_count": pre.char_count,
            "repeated_lines": pre.repeated_lines, "stats": pre.stats}


def document_tables(document: Document, settings: Settings) -> list[dict]:
    data = read_document_bytes(document, settings)
    parsed = parse_pdf(data, settings, "table_aware")
    return [{"page": t.page, "caption": t.caption, "header": t.header, "rows": t.rows, "markdown": t.as_markdown()}
            for page in parsed.pages for t in page.tables]


def category_counts(db: Session) -> dict[str, int]:
    rows = db.execute(select(Document.category, func.count()).group_by(Document.category)).all()
    return {category: count for category, count in rows}
