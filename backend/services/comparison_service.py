"""Technical comparison of documented specifications across several documents.

Specifications come from the validated extraction of each document (or the current draft, or an on-the-fly
rule-based extraction, in that order of preference; the source is reported). Rows are aligned on the
parameter symbol plus the numbers that qualify it (e.g. 'ID' at 25 °C vs 'ID' at 100 °C). Values are shown
with their original unit, qualifier, conditions, package variant and page. A parameter that a document does
not state is marked "Not documented"; values measured under different conditions are flagged as not
directly comparable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.config import Settings
from backend.models import Document
from backend.rag.parsing import parse_pdf
from backend.rag.preprocessing import preprocess_document
from backend.schemas.extraction import TechnicalSpecification
from backend.services import extraction_service
from backend.services.document_service import get_document, read_document_bytes
from backend.services.errors import InvalidInputError


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def spec_key(spec: TechnicalSpecification) -> str:
    """'ID' + numbers of the parameter text: 'id|25' for 'Drain current (continuous) at TC = 25 °C'."""
    symbol = re.sub(r"\s*\(\d\)$", "", spec.symbol or "").strip()
    base = re.sub(r"[^a-z0-9()]", "", _fold(symbol)) if symbol else re.sub(r"[^a-z]", "", _fold(spec.parameter))[:40]
    qualifiers = re.findall(r"\d+(?:\.\d+)?", spec.parameter or "")
    return f"{base}|{'-'.join(qualifiers)}"


def format_value(spec: TechnicalSpecification) -> str:
    parts = []
    for label, value in (("min", spec.value_min), ("typ", spec.value_typ), ("max", spec.value_max)):
        if value:
            parts.append(f"{label} {value}")
    if spec.value:
        parts.append(spec.value)
    text = " / ".join(parts) if parts else "-"
    return f"{text} {spec.unit}".strip() if spec.unit else text


def _norm_conditions(text: str | None) -> str:
    text = re.sub(r"\(see figure \d+\)", "", _fold(text or ""))
    return re.sub(r"[^a-z0-9.=]", "", text)


@dataclass
class DocumentSpecs:
    document: Document
    specs: list[TechnicalSpecification]
    source: str  # approved | draft | rules (not reviewed)


@dataclass
class ComparisonRow:
    key: str
    parameter: str
    symbol: str | None
    cells: dict[int, list[dict]] = field(default_factory=dict)
    comparable: bool = True
    note: str | None = None


def load_specs(db: Session, document: Document, settings: Settings) -> DocumentSpecs:
    data, status = extraction_service.best_extraction_data(db, document.id)
    if data is None:
        pdf = read_document_bytes(document, settings)
        parsed = parse_pdf(pdf, settings, "table_aware")
        result = extraction_service.RuleBasedExtractor().extract(parsed, preprocess_document(parsed),
                                                                 document.category, document.title)
        data, status = result.model_dump(mode="json"), "rules (not reviewed)"
    raw = data.get("specifications") or data.get("measurements") or []
    specs = [TechnicalSpecification.model_validate(item) for item in raw]
    return DocumentSpecs(document, [s for s in specs if s.has_value()], status)


def compare_documents(db: Session, document_ids: list[int], settings: Settings, common_only: bool = True) -> dict:
    if not 2 <= len(set(document_ids)) <= 6:
        raise InvalidInputError("Select between 2 and 6 different documents to compare.")
    loaded = [load_specs(db, get_document(db, document_id), settings) for document_id in dict.fromkeys(document_ids)]
    rows: dict[str, ComparisonRow] = {}
    for item in loaded:
        for spec in item.specs:
            key = spec_key(spec)
            row = rows.setdefault(key, ComparisonRow(key, spec.parameter, spec.symbol))
            row.cells.setdefault(item.document.id, []).append({
                "display": format_value(spec),
                "value": spec.value, "min": spec.value_min, "typ": spec.value_typ, "max": spec.value_max,
                "unit": spec.unit, "conditions": spec.conditions, "variant": spec.variant,
                "page": spec.page, "table": spec.table,
            })
    output_rows = []
    for row in rows.values():
        present = [doc_id for doc_id in row.cells]
        if common_only and len(present) < 2:
            continue
        conditions = {_norm_conditions(c["conditions"]) for cells in row.cells.values() for c in cells}
        units = {(c["unit"] or "").strip() for cells in row.cells.values() for c in cells}
        notes = []
        if len(conditions) > 1:
            row.comparable = False
            notes.append("Test conditions differ between documents: values are not directly comparable.")
        if len(units) > 1:
            notes.append("Units differ: compare after conversion.")
        output_rows.append({
            "key": row.key,
            "parameter": row.parameter,
            "symbol": row.symbol,
            "comparable": row.comparable,
            "note": " ".join(notes) or None,
            "values": {
                str(item.document.id): row.cells.get(item.document.id) or [{"display": "Not documented", "page": None}]
                for item in loaded
            },
        })
    output_rows.sort(key=lambda r: (r["symbol"] or r["parameter"]).lower())
    return {
        "documents": [
            {"id": item.document.id, "title": item.document.title, "filename": item.document.original_filename,
             "source_url": item.document.source_url, "spec_source": item.source, "spec_count": len(item.specs)}
            for item in loaded
        ],
        "rows": output_rows,
        "notice": "Values are shown with their original units and test conditions.",
    }
