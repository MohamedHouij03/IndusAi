from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.api.deps import require_api_key, settings_dependency
from backend.config import Settings
from backend.database import get_db
from backend.rag.pipeline import get_pipeline
from backend.schemas.documents import ChunkRead, DocumentRead, DocumentUpdate, ImportCorpusResponse
from backend.schemas.extraction import CATEGORY_LABELS
from backend.services import document_service
from backend.services.errors import InvalidInputError

router = APIRouter(prefix="/api/documents", tags=["documents"], dependencies=[Depends(require_api_key)])

_PDF_TYPES = ("application/pdf", "application/x-pdf", "application/octet-stream")


@router.get("", response_model=list[DocumentRead])
def list_documents(collection: str | None = None, category: str | None = None, db: Session = Depends(get_db)):
    return document_service.list_documents(db, collection, category)


@router.get("/categories")
def list_categories() -> dict[str, str]:
    return CATEGORY_LABELS


@router.post("", response_model=DocumentRead, status_code=201)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    category: str | None = Form(None),
    source_url: str | None = Form(None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(settings_dependency),
):
    """Upload a PDF. It is validated, classified (unless a category is given), stored and indexed in the background."""
    if file.content_type not in _PDF_TYPES or not (file.filename or "").lower().endswith(".pdf"):
        raise InvalidInputError("Only PDF files are accepted.")
    data = await file.read(settings.max_upload_bytes + 1)
    document = document_service.register_upload(db, data, file.filename, settings, category or None, source_url or None)
    background.add_task(document_service.index_document, document.id, settings)
    return document


@router.post("/import-corpus", response_model=ImportCorpusResponse)
def import_corpus(background: BackgroundTasks, db: Session = Depends(get_db),
                  settings: Settings = Depends(settings_dependency)):
    """Register the corpus PDFs downloaded in corpus/pdfs (scripts/download_corpus.py)."""
    added, problems = document_service.import_corpus(db, settings)
    if added:
        background.add_task(document_service.index_pending_documents, settings)
    return ImportCorpusResponse(added=added, problems=problems,
                                documents=document_service.list_documents(db, "academic_corpus"))


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(document_id: int, db: Session = Depends(get_db)):
    return document_service.get_document(db, document_id)


@router.patch("/{document_id}", response_model=DocumentRead)
def update_document(document_id: int, changes: DocumentUpdate, background: BackgroundTasks,
                    db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    document, needs_reindex = document_service.update_document(db, document_id, changes.category, changes.title,
                                                               changes.manufacturer, changes.source_url)
    if needs_reindex:
        background.add_task(document_service.index_document, document.id, settings)
    return document


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: int, db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    document_service.delete_document(db, document_id, settings)


@router.post("/{document_id}/reindex", response_model=DocumentRead)
def reindex_document(document_id: int, background: BackgroundTasks, db: Session = Depends(get_db),
                     settings: Settings = Depends(settings_dependency)):
    document = document_service.mark_for_reindex(db, document_id)
    background.add_task(document_service.index_document, document.id, settings)
    return document


@router.get("/{document_id}/file")
def download_file(document_id: int, db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    """Original PDF (stored under a random name; the display name is sanitized)."""
    document = document_service.get_document(db, document_id)
    data = document_service.read_document_bytes(document, settings)
    filename = document.original_filename.encode("ascii", "ignore").decode() or "document.pdf"
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{filename}"'})


@router.get("/{document_id}/pages/{page}/image")
def page_image(document_id: int, page: int, zoom: float = Query(1.5, ge=0.5, le=3.0), db: Session = Depends(get_db),
               settings: Settings = Depends(settings_dependency)):
    """PNG rendering of one page (document preview)."""
    document = document_service.get_document(db, document_id)
    return Response(document_service.render_page_png(document, settings, page, zoom), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{document_id}/text")
def document_text(document_id: int, stage: Literal["raw", "preprocessed"] = "preprocessed",
                  parsing_mode: Literal["text", "table_aware"] | None = None,
                  db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    """Stage 2/3 output: extracted (raw) or preprocessed text, page by page."""
    document = document_service.get_document(db, document_id)
    return document_service.document_text(document, settings, stage, parsing_mode)


@router.get("/{document_id}/tables")
def document_tables(document_id: int, db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    document = document_service.get_document(db, document_id)
    return document_service.document_tables(document, settings)


@router.get("/{document_id}/chunks", response_model=list[ChunkRead])
def document_chunks(document_id: int, limit: int = Query(200, ge=1, le=1000), offset: int = Query(0, ge=0),
                    db: Session = Depends(get_db), settings: Settings = Depends(settings_dependency)):
    """Stage 4/6 output: the chunks stored in the vector database for this document, with their metadata."""
    document_service.get_document(db, document_id)
    stored = get_pipeline(settings).store.get_chunks(document_id, limit, offset)
    return [
        ChunkRead(
            chunk_id=item.chunk_id,
            document_id=int(item.metadata["document_id"]),
            page=int(item.metadata["page"]),
            chunk_index=int(item.metadata["chunk_index"]),
            section=item.metadata.get("section") or None,
            char_count=int(item.metadata.get("char_count", len(item.text))),
            contains_table=bool(item.metadata.get("contains_table")),
            parsing_mode=str(item.metadata.get("parsing_mode", "")),
            text=item.text,
            metadata=item.metadata,
        )
        for item in stored
    ]
