"""Stage 3 - Preprocessing: clean parsed pages while preserving technical content.

Industrial PDFs carry noise that hurts retrieval: running headers/footers repeated on every page,
page counters ("4/12"), table-of-contents dot leaders, words hyphenated across lines, paragraphs broken
by the PDF layout, glued values and units ("60V") and legal boilerplate. This module removes or repairs
that noise. Numerical values, symbols (Ω, µ, °C, ±, ≤) and measurement conditions are never altered
apart from inserting a space between a number and its unit.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace

from backend.rag.parsing import ParsedDocument, TextBlock

# Units recognised when separating them from a glued number ("60V" -> "60 V", "0.014Ω" -> "0.014 Ω").
_UNITS = (
    "kV|mV|V|kA|mA|μA|nA|A|kW|mW|W|MΩ|kΩ|mΩ|Ω|nC|μC|pF|nF|μF|ns|μs|ms|MHz|kHz|Hz|mJ|J|°C|V/ns|A/μs|W/°C|°C/W|mm|bar|rpm"
)
_GLUED_UNIT = re.compile(rf"(?<![A-Za-z0-9.])(\d+(?:[.,]\d+)?)({_UNITS})(?![A-Za-z0-9])")
_PAGE_COUNTER = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*(?:/|of)\s*\d{1,4}\s*$", re.IGNORECASE)
_DOT_LEADER = re.compile(r"(?:\s*\.){4,}\s*")
_LONE_NUMBER = re.compile(r"^\s*\d{1,3}\s*$")
_BULLETS = re.compile(r"^[ \t]*[\u25a0\u25a1\u25cf\u2022\u25e6\u25aa\u2023\uf0b7\uf0a7\ufffd]+[ \t]*(?=\S)", re.MULTILINE)
_LEGAL_START = re.compile(r"please read carefully|important notice", re.IGNORECASE)
_DRAWING_ID = re.compile(r"^(?:AM\d{5}v\d|\d{7}_Rev_\w+)$")


@dataclass
class PreprocessedPage:
    number: int
    blocks: list[TextBlock]
    removed_lines: int = 0

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)


@dataclass
class PreprocessedDocument:
    pages: list[PreprocessedPage]
    parsing_mode: str
    repeated_lines: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return sum(len(page.text) for page in self.pages)


def _line_signature(line: str) -> str:
    """Digits are masked so that 'Doc ID 11096 Rev 5 3/12' and '... 4/12' match."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


MARGIN_RATIO = 0.09  # top/bottom band of the page where running headers and footers are printed


def in_margin(block: TextBlock, page_height: float) -> bool:
    if page_height <= 0:
        return False
    return block.y1 <= page_height * MARGIN_RATIO or block.y0 >= page_height * (1 - MARGIN_RATIO)


def detect_repeated_lines(document: ParsedDocument, min_ratio: float = 0.5, min_pages: int = 3,
                          margin_ratio: float = 0.25) -> tuple[set[str], set[str]]:
    """Signatures of running headers/footers.

    Returns (anywhere, margin_only):
    * anywhere    - short lines found on at least `min_ratio` of the pages, wherever they are;
    * margin_only - lines found in the top/bottom margin of at least `margin_ratio` of the pages
                    (removed only when they appear in a margin, so the same text used as a section
                    heading in the body is kept).
    """
    if document.page_count < min_pages:
        return set(), set()
    counts: Counter[str] = Counter()
    margin_counts: Counter[str] = Counter()
    for page in document.pages:
        signatures, margin_signatures = set(), set()
        for block in page.blocks:
            if block.kind != "text":
                continue
            for line in block.text.splitlines():
                if 0 < len(line.strip()) <= 80:
                    signatures.add(_line_signature(line))
                    if in_margin(block, page.height):
                        margin_signatures.add(_line_signature(line))
        counts.update(signatures)
        margin_counts.update(margin_signatures)
    threshold = max(min_pages, int(document.page_count * min_ratio))
    margin_threshold = max(min_pages, int(document.page_count * margin_ratio))
    anywhere = {sig for sig, count in counts.items() if count >= threshold}
    margin_only = {sig for sig, count in margin_counts.items() if count >= margin_threshold}
    return anywhere, margin_only


def normalize_technical_text(text: str) -> str:
    """Normalize spacing and symbols without changing any value."""
    text = text.replace("\u00a0", " ").replace("\u00b5", "\u03bc").replace("\u2126", "\u03a9")
    text = _BULLETS.sub("• ", text)
    text = _GLUED_UNIT.sub(r"\1 \2", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def fix_broken_lines(block: str) -> str:
    """Join the visual line breaks of a paragraph; keep one line per bullet item."""
    block = re.sub(r"(\w)-\n(?=[a-z])", r"\1", block)  # hyphenation of a lower-case word split across lines
    block = re.sub(r"[ \t]*\n[ \t]*(?!•\s)", " ", block)
    return re.sub(r"[ \t]+", " ", block).strip()


def clean_block(block: TextBlock, repeated: set[str], margin_repeated: set[str] = frozenset(),
                in_page_margin: bool = False) -> tuple[TextBlock | None, int]:
    """Return the cleaned block (None if nothing useful remains) and the number of removed lines."""
    if block.kind == "table_row":
        return replace(block, text=normalize_technical_text(block.text)), 0
    kept, removed = [], 0
    for line in block.text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if (
            _line_signature(stripped) in repeated
            or (in_page_margin and _line_signature(stripped) in margin_repeated)
            or _PAGE_COUNTER.match(stripped)
            or _LONE_NUMBER.match(stripped)
            or _DRAWING_ID.match(stripped)
        ):
            removed += 1
            continue
        kept.append(_DOT_LEADER.sub(" ", stripped))
    if not kept:
        return None, removed
    text = normalize_technical_text(fix_broken_lines("\n".join(kept)))
    if len(re.sub(r"[^A-Za-z0-9]", "", text)) < 2:
        return None, removed + len(kept)
    return replace(block, text=text), removed


def preprocess_document(document: ParsedDocument) -> PreprocessedDocument:
    """Apply the cleaning rules to every page of a parsed document."""
    repeated, margin_repeated = detect_repeated_lines(document)
    pages: list[PreprocessedPage] = []
    total_removed = legal_dropped = 0
    for page in document.pages:
        blocks: list[TextBlock] = []
        removed = 0
        for block in page.blocks:
            # Legal boilerplate ("Please read carefully ...") ends the useful content of the page.
            if block.kind == "text" and _LEGAL_START.search(block.text):
                legal_dropped += 1
                break
            cleaned, count = clean_block(block, repeated, margin_repeated, in_margin(block, page.height))
            removed += count
            if cleaned is not None:
                blocks.append(cleaned)
        total_removed += removed
        pages.append(PreprocessedPage(page.number, blocks, removed))
    raw_chars = document.char_count
    result = PreprocessedDocument(pages=pages, parsing_mode=document.parsing_mode, repeated_lines=sorted(repeated | margin_repeated))
    result.stats = {
        "raw_chars": raw_chars,
        "clean_chars": result.char_count,
        "removed_lines": total_removed,
        "repeated_line_patterns": len(repeated | margin_repeated),
        "pages_with_legal_boilerplate": legal_dropped,
    }
    return result
