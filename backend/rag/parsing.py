"""Stage 2 - Parsing: page-level text extraction from PDFs with PyMuPDF.

Two parsing modes are available (PARSING_MODE):

* ``text``        - baseline: the text blocks of each page in reading order. Tables come out one cell
                    per line, so a row such as "RDS(on) | VGS = 10V, ID = 30A | 0.014 | 0.016 | Ω" is
                    scattered over several lines.
* ``table_aware`` - tables are detected with ``page.find_tables()`` and serialized row by row as
                    "Header: value" pairs; the remaining text blocks are kept as in the baseline.

Scanned PDFs without a text layer are not supported (pages are marked "empty").
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
import pymupdf

from backend.config import Settings

logger = logging.getLogger(__name__)


class PdfValidationError(ValueError):
    """The file is not a PDF we can process (the message is shown to the user)."""


@dataclass
class TextBlock:
    text: str
    kind: str = "text"  # "text" or "table_row"
    group: str | None = None  # table caption for table rows
    y0: float = 0.0
    y1: float = 0.0
    font_size: float = 0.0  # largest font size in the block (points)
    bold: bool = False


@dataclass
class ParsedTable:
    page: int
    caption: str | None
    header: list[str]
    rows: list[list[str]]

    def as_markdown(self) -> str:
        width = max([len(self.header)] + [len(r) for r in self.rows]) if (self.header or self.rows) else 0
        def line(cells: list[str]) -> str:
            cells = cells + [""] * (width - len(cells))
            return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"
        out = [line(self.header), "|" + "---|" * width] + [line(r) for r in self.rows]
        return ((self.caption + "\n") if self.caption else "") + "\n".join(out)


@dataclass
class ParsedPage:
    number: int
    blocks: list[TextBlock]
    method: str  # "text" or "empty"
    tables: list[ParsedTable] = field(default_factory=list)
    height: float = 0.0

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)


@dataclass
class ParsedDocument:
    pages: list[ParsedPage]
    parsing_mode: str
    metadata: dict = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def method(self) -> str:
        methods = {page.method for page in self.pages if page.method != "empty"}
        if not methods:
            return "empty"
        return methods.pop() if len(methods) == 1 else "mixed"

    @property
    def table_count(self) -> int:
        return sum(len(page.tables) for page in self.pages)

    @property
    def char_count(self) -> int:
        return sum(len(page.text) for page in self.pages)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def validate_pdf_bytes(data: bytes, max_bytes: int) -> None:
    if not data:
        raise PdfValidationError("The file is empty.")
    if len(data) > max_bytes:
        raise PdfValidationError(f"The file exceeds the maximum upload size ({max_bytes // (1024 * 1024)} MB).")
    if b"%PDF-" not in data[:1024]:
        raise PdfValidationError("The file is not a valid PDF.")


def open_pdf(data: bytes, max_pages: int) -> pymupdf.Document:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several exception types for corrupt files
        raise PdfValidationError("The PDF is unreadable or corrupted.") from exc
    if document.needs_pass:
        document.close()
        raise PdfValidationError("The PDF is password-protected.")
    if document.page_count == 0:
        document.close()
        raise PdfValidationError("The PDF has no pages.")
    if document.page_count > max_pages:
        document.close()
        raise PdfValidationError(f"The PDF exceeds the maximum number of pages ({max_pages}).")
    return document


def read_pdf_info(data: bytes, max_pages: int) -> tuple[dict, int]:
    """PDF metadata dictionary and page count."""
    document = open_pdf(data, max_pages)
    try:
        return dict(document.metadata or {}), document.page_count
    finally:
        document.close()


def _normalize(text: str) -> str:
    """NFKC turns ligatures (ﬁ), non-breaking spaces and compatibility symbols (Ω U+2126) into plain characters."""
    return unicodedata.normalize("NFKC", text)


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------

_CAPTION = re.compile(r"^\s*Table\s+\d+\.?", re.IGNORECASE)
_NUMERIC = re.compile(r"^[\s±+\-–<>≤≥~.,0-9()]*\d[\s±+\-–<>≤≥~.,0-9()a-zA-Z/%°]*$")

Line = tuple[str, float]  # (text, vertical centre)


def _cell_lines(page: pymupdf.Page, bbox: tuple | None) -> list[Line]:
    """Lines of one table cell with their vertical position.

    Clipping the page keeps subscripts attached to their symbol (V + GS -> VGS).
    """
    if bbox is None:
        return []
    lines: list[Line] = []
    for block in page.get_text("dict", clip=pymupdf.Rect(bbox))["blocks"]:
        for line in block.get("lines", []):
            text = _normalize("".join(span["text"] for span in line["spans"])).strip()
            if not text:
                continue
            y = (line["bbox"][1] + line["bbox"][3]) / 2
            # Subscript spans can form their own line slightly below the main one: re-attach them.
            if lines and abs(lines[-1][1] - y) < 3.5:
                lines[-1] = (f"{lines[-1][0]}{text}", lines[-1][1])
            else:
                lines.append((text, y))
    return lines


def _join(lines: list[Line]) -> str:
    return " ".join(text for text, _ in lines)


_FOOTNOTE = re.compile(r"^\(\d+\)$|^\d\.$")


def _merge_continuations(lines: list[Line]) -> list[Line]:
    """Merge wrapped phrase lines ('Reverse transfer' + 'capacitance') into their first line.

    Short tokens (symbols such as 'tr', units such as 'pF') are never treated as continuations.
    """
    merged: list[Line] = []
    for text, y in lines:
        continuation = text[:1].islower() and len(text) >= 4 and " " in merged[-1][0] if merged else False
        if merged and (continuation or merged[-1][0].endswith(("-", ","))):
            merged[-1] = (f"{merged[-1][0]} {text}", merged[-1][1])
        else:
            merged.append((text, y))
    return merged


def _symbol_anchors(lines: list[Line]) -> list[Line]:
    """Symbol lines of a packed row; footnote markers '(1)' are attached to the preceding symbol."""
    anchors: list[Line] = []
    for text, y in lines:
        if anchors and _FOOTNOTE.match(text):
            anchors[-1] = (f"{anchors[-1][0]} {text}", anchors[-1][1])
        else:
            anchors.append((text, y))
    return anchors


def _expand_packed_row(cells: list[list[Line]], header: list[str]) -> list[list[str]]:
    """Datasheets often pack several parameters in one visual row (Ciss/Coss/Crss sharing conditions).

    When the first column holds n > 1 symbols, every line of the other cells is assigned to the
    symbol at the nearest vertical position; test-condition cells are shared by all the sub-rows.
    """
    anchors = _symbol_anchors(cells[0]) if cells and cells[0] else []
    if len(anchors) <= 1:
        return [[_join(cell) for cell in cells]]
    rows = [[""] * len(cells) for _ in anchors]
    for column, cell in enumerate(cells):
        name = header[column].lower() if column < len(header) else ""
        if column == 0:
            for i, (text, _) in enumerate(anchors):
                rows[i][0] = text
            continue
        if "condition" in name or "test" in name:
            for row in rows:
                row[column] = _join(cell)
            continue
        lines = cell if all(_NUMERIC.match(text) for text, _ in cell) else _merge_continuations(cell)
        for text, y in lines:
            nearest = min(range(len(anchors)), key=lambda i: abs(anchors[i][1] - y))
            rows[nearest][column] = f"{rows[nearest][column]} {text}".strip()
    return rows


def _caption_above(page: pymupdf.Page, rect: pymupdf.Rect) -> str | None:
    """Datasheet table captions ('Table 4. On/off states') usually sit just above the table frame."""
    best: tuple[float, str] | None = None
    for block in page.get_text("blocks"):
        if block[6] != 0:
            continue
        gap = rect.y0 - block[3]
        text = re.sub(r"\s+", " ", _normalize(block[4])).strip()
        if -2 <= gap <= 40 and _CAPTION.match(text) and (best is None or gap < best[0]):
            best = (gap, text)
    return best[1] if best else None


def extract_tables(page: pymupdf.Page, page_number: int) -> list[tuple[ParsedTable, pymupdf.Rect]]:
    """Detect tables on a page and return them with cleaned cells and their bounding boxes."""
    try:
        found = page.find_tables()
    except Exception:  # table detection is best effort
        logger.warning("table detection failed", extra={"page": page_number})
        return []
    results = []
    for table in found.tables:
        rect = pymupdf.Rect(table.bbox)
        raw_rows = [[_cell_lines(page, cell) for cell in row.cells] for row in table.rows]
        raw_rows = [row for row in raw_rows if any(row)]
        if len(raw_rows) < 2:
            continue
        caption = None
        first = " ".join(_join(cell) for cell in raw_rows[0]).strip()
        if _CAPTION.match(first):
            caption = re.sub(r"\s+", " ", first)
            raw_rows = raw_rows[1:]
        caption = caption or _caption_above(page, rect)
        if len(raw_rows) < 2:
            continue
        header = [_join(cell) for cell in raw_rows[0]]
        body = raw_rows[1:]
        # A sub-header row (e.g. "TO-220 | TO-220FP" under "Value") refines the column names.
        if body and not any(body[0][:2]) and any(body[0][2:]):
            sub = [_join(cell) for cell in body[0]]
            header = [f"{h} {s}".strip() if s else h for h, s in zip(header, sub, strict=True)]
            body = body[1:]
        rows: list[list[str]] = []
        for row in body:
            rows.extend(_expand_packed_row(row, header))
        if rows:
            results.append((ParsedTable(page_number, caption, header, rows), rect))
    return results


def serialize_table_row(table: ParsedTable, row: list[str]) -> str:
    """'Symbol: RDS(on) | Parameter: Static drain-source on resistance | Max.: 0.016 | Unit: Ω'."""
    parts = []
    for index, value in enumerate(row):
        value = re.sub(r"\s+", " ", value).strip()
        if not value or value in {"-", "--"}:
            continue
        name = table.header[index].strip() if index < len(table.header) else ""
        parts.append(f"{name}: {value}" if name else value)
    return " | ".join(parts)


# --------------------------------------------------------------------------------------
# Document parsing
# --------------------------------------------------------------------------------------


def _font_info(page: pymupdf.Page) -> dict[int, tuple[float, bool]]:
    """Largest font size and boldness of every text block (used to recognise headings)."""
    info: dict[int, tuple[float, bool]] = {}
    for block in page.get_text("dict")["blocks"]:
        spans = [span for line in block.get("lines", []) for span in line["spans"] if span["text"].strip()]
        if spans:
            size = max(span["size"] for span in spans)
            bold = all((span["flags"] & 16) or "bold" in span["font"].lower() for span in spans)
            info[block["number"]] = (round(size, 1), bold)
    return info


def _text_blocks(page: pymupdf.Page, exclude: list[pymupdf.Rect]) -> list[TextBlock]:
    fonts = _font_info(page)
    blocks = []
    for block in page.get_text("blocks", sort=True):
        if block[6] != 0 or not block[4].strip():
            continue  # image block or empty
        rect = pymupdf.Rect(block[:4])
        if any(rect.intersects(area) and (rect & area).get_area() > 0.5 * rect.get_area() for area in exclude):
            continue
        size, bold = fonts.get(block[5], (0.0, False))
        blocks.append(TextBlock(_normalize(block[4]).strip(), "text", None, block[1], block[3], size, bold))
    return blocks


def parse_pdf(data: bytes, settings: Settings, mode: str | None = None) -> ParsedDocument:
    """Extract every page of a PDF as ordered text blocks (and table rows in table-aware mode)."""
    mode = mode or settings.parsing_mode
    document = open_pdf(data, settings.max_pdf_pages)
    pages: list[ParsedPage] = []
    try:
        metadata = dict(document.metadata or {})
        for number, page in enumerate(document, start=1):
            tables: list[ParsedTable] = []
            table_areas: list[pymupdf.Rect] = []
            table_blocks: list[TextBlock] = []
            if mode == "table_aware":
                for table, rect in extract_tables(page, number):
                    tables.append(table)
                    table_areas.append(rect)
                    label = table.caption or "Table"
                    for row in table.rows:
                        if serialized := serialize_table_row(table, row):
                            table_blocks.append(TextBlock(serialized, "table_row", label, rect.y0, rect.y1))
            blocks = _text_blocks(page, table_areas)
            captions = {table.caption for table in tables if table.caption}
            blocks = [b for b in blocks if re.sub(r"\s+", " ", b.text) not in captions]
            method = "text"
            # Merge text blocks and table rows in vertical reading order (stable for rows of one table).
            ordered = sorted(blocks + table_blocks, key=lambda b: b.y0)
            if not ordered:
                method = "empty"
            pages.append(ParsedPage(number, ordered, method, tables, page.rect.height))
    finally:
        document.close()
    return ParsedDocument(pages=pages, parsing_mode=mode, metadata=metadata)
