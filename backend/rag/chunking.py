"""Stage 4 - Chunking and metadata.

Strategy: paragraph-aware, page-bounded chunks of about CHUNK_SIZE characters with CHUNK_OVERLAP
characters of overlap.

* Chunks never cross a page boundary, so every chunk cites exactly one page.
* Paragraphs (text blocks) and table rows are kept whole whenever possible; a paragraph longer than
  1.5 x CHUNK_SIZE is split on sentence boundaries.
* A numbered or upper-case heading starts a new chunk once the current one is half full, so that a
  heading is not separated from its content; the heading in force is stored as `section` metadata.
* When a chunk starts in the middle of a table, the table caption is repeated at its top so that the
  rows remain interpretable ("[Table 4. On/off states]").
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass

from backend.rag.parsing import TextBlock
from backend.rag.preprocessing import PreprocessedDocument

_HEADING = re.compile(r"^(\d+(?:\.\d+)*\.?\s+)?[A-Z][^=≤≥|:;]{2,80}$")
_TOC_ENTRY = re.compile(r"\s\d{1,3}$")


@dataclass(frozen=True)
class DocumentMeta:
    """Document-level metadata copied into every chunk."""

    document_id: int
    document_key: str
    filename: str
    title: str
    category: str
    source_url: str | None = None
    manufacturer: str | None = None


@dataclass
class Chunk:
    chunk_id: str
    document_id: int
    document_key: str
    filename: str
    title: str
    category: str
    page: int
    chunk_index: int
    section: str | None
    text: str
    source_url: str | None
    contains_table: bool
    parsing_mode: str

    @property
    def char_count(self) -> int:
        return len(self.text)

    def metadata(self) -> dict:
        """Flat metadata stored in the vector database (ChromaDB accepts str/int/float/bool only)."""
        data = asdict(self)
        data.pop("text")
        data["char_count"] = self.char_count
        return {key: ("" if value is None else value) for key, value in data.items()}

    def embedding_input(self) -> str:
        """Text sent to the embedding model: title and section give the passage some context."""
        header = f"{self.title}. {self.section or ''}".strip()
        return f"{header}\n{self.text}"


def make_chunk_id(document_key: str, page: int, index: int) -> str:
    """Stable, human-readable chunk identifier, e.g. 'stp60nf06::p4::c12'."""
    return f"{document_key}::p{page}::c{index}"


def is_heading(block: TextBlock, body_size: float) -> bool:
    """A heading is a short single line, set in bold or in a larger font than the body text."""
    text = block.text.strip()
    if block.kind != "text" or "\n" in text or len(text) > 90 or len(text.split()) > 12:
        return False
    if not _HEADING.match(text) or _TOC_ENTRY.search(text):
        return False
    return block.bold or (body_size > 0 and block.font_size >= body_size * 1.15)


def body_font_size(document: PreprocessedDocument) -> float:
    """Most frequent font size, weighted by characters (the size of ordinary paragraphs)."""
    weights: Counter[float] = Counter()
    for page in document.pages:
        for block in page.blocks:
            if block.kind == "text" and block.font_size:
                weights[block.font_size] += len(block.text)
    return weights.most_common(1)[0][0] if weights else 0.0


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    """Split a very long paragraph on sentence boundaries (hard cut when there is none)."""
    parts = []
    while len(text) > size * 1.5:
        cut = text.rfind(". ", 0, size) + 1
        if cut < size // 2:
            cut = size
        parts.append(text[:cut].strip())
        text = text[max(cut - overlap, 1):].lstrip()
    parts.append(text.strip())
    return [part for part in parts if part]


def _overlap_tail(buffer: str, overlap: int) -> str:
    """Last `overlap` characters of a chunk, starting at a word boundary."""
    if overlap <= 0:
        return ""
    tail = buffer[-overlap:]
    return tail[tail.find(" ") + 1:] if " " in tail and len(buffer) > overlap else tail


def chunk_document(document: PreprocessedDocument, meta: DocumentMeta, chunk_size: int, overlap: int) -> list[Chunk]:
    """Split a preprocessed document into chunks carrying their full citation metadata."""
    chunks: list[Chunk] = []
    section: str | None = None
    body_size = body_font_size(document)

    def emit(page: int, text: str, chunk_section: str | None, has_table: bool) -> None:
        text = text.strip()
        if not text:
            return
        index = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(meta.document_key, page, index),
                document_id=meta.document_id,
                document_key=meta.document_key,
                filename=meta.filename,
                title=meta.title,
                category=meta.category,
                page=page,
                chunk_index=index,
                section=chunk_section,
                text=text,
                source_url=meta.source_url,
                contains_table=has_table,
                parsing_mode=document.parsing_mode,
            )
        )

    for page in document.pages:
        buffer, buffer_section, has_table = "", section, False
        current_group: str | None = None
        for block in page.blocks:
            text = block.text.strip()
            if not text:
                continue
            if is_heading(block, body_size):
                section = text
                if buffer and len(buffer) >= chunk_size // 2:
                    emit(page.number, buffer, buffer_section, has_table)
                    buffer, has_table = "", False
                if not buffer:
                    buffer_section = section
            pieces = _split_long(text, chunk_size, overlap) if len(text) > chunk_size * 1.5 else [text]
            for piece in pieces:
                if block.kind == "table_row" and block.group != current_group:
                    # First row of a table in this chunk: write the caption once.
                    piece = f"[{block.group}]\n{piece}"
                    current_group = block.group
                if buffer and len(buffer) + len(piece) + 1 > chunk_size:
                    emit(page.number, buffer, buffer_section, has_table)
                    buffer = _overlap_tail(buffer, overlap)
                    has_table = False
                    buffer_section = section
                    if block.kind == "table_row" and not piece.startswith("["):
                        piece = f"[{block.group} (continued)]\n{piece}"
                buffer = f"{buffer}\n{piece}" if buffer else piece
                has_table = has_table or block.kind == "table_row"
            if block.kind != "table_row":
                current_group = None
        emit(page.number, buffer, buffer_section, has_table)
    return chunks
