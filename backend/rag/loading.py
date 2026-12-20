"""Stage 1 - Loading: read PDF documents from the corpus or from user uploads.

Each loaded document carries the metadata needed downstream for citations: a stable document key,
the original filename, title, category, manufacturer and the original source URL.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"


@dataclass
class LoadedDocument:
    document_key: str
    filename: str
    data: bytes
    title: str | None = None
    category: str | None = None
    manufacturer: str | None = None
    source_url: str | None = None
    collection: str = "uploaded"  # "academic_corpus" or "uploaded"
    notes: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    @property
    def size_bytes(self) -> int:
        return len(self.data)


@dataclass(frozen=True)
class CorpusEntry:
    """One document described in corpus/manifest.json."""

    id: str
    title: str
    manufacturer: str
    filename: str
    category: str
    source_url: str
    page_count: int
    sha256: str | None
    format: str = "PDF"
    language: str = "en"
    notes: str = ""

    def local_path(self, corpus_dir: Path) -> Path:
        return corpus_dir / "pdfs" / self.filename


def document_key_for_upload(data: bytes) -> str:
    """Uploaded documents get a content-derived key, so the same file always has the same key."""
    return f"doc-{hashlib.sha256(data).hexdigest()[:12]}"


def load_corpus_manifest(corpus_dir: Path) -> list[CorpusEntry]:
    """Read the corpus manifest (titles, source URLs, expected page counts and checksums)."""
    path = corpus_dir / MANIFEST_FILENAME
    if not path.is_file():
        return []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    fields = set(CorpusEntry.__dataclass_fields__)
    return [CorpusEntry(**{k: v for k, v in item.items() if k in fields}) for item in manifest["documents"]]


def load_corpus_documents(corpus_dir: Path, verify_checksums: bool = True) -> tuple[list[LoadedDocument], list[str]]:
    """Load every corpus PDF available locally. Returns (documents, problems).

    PDFs are not redistributed in the repository: scripts/download_corpus.py fetches them from the
    manufacturer's official URLs. Missing files or checksum mismatches are reported, never replaced.
    """
    documents: list[LoadedDocument] = []
    problems: list[str] = []
    for entry in load_corpus_manifest(corpus_dir):
        path = entry.local_path(corpus_dir)
        if not path.is_file():
            problems.append(f"{entry.filename}: not downloaded (python scripts/download_corpus.py)")
            continue
        data = path.read_bytes()
        if verify_checksums and entry.sha256 and hashlib.sha256(data).hexdigest() != entry.sha256:
            problems.append(f"{entry.filename}: checksum differs from the manifest (document revised upstream?)")
            continue
        documents.append(
            LoadedDocument(
                document_key=entry.id,
                filename=entry.filename,
                data=data,
                title=entry.title,
                category=entry.category,
                manufacturer=entry.manufacturer,
                source_url=entry.source_url,
                collection="academic_corpus",
                notes=entry.notes,
            )
        )
    return documents, problems


def load_uploaded_document(data: bytes, filename: str, category: str | None = None,
                           source_url: str | None = None) -> LoadedDocument:
    """Wrap an uploaded file (already validated and size-checked by the caller)."""
    return LoadedDocument(
        document_key=document_key_for_upload(data),
        filename=filename,
        data=data,
        category=category,
        source_url=source_url,
        collection="uploaded",
    )
