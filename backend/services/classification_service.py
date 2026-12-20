"""Document classification into industrial document categories.

Deterministic and explainable: each category has weighted indicator phrases (English and French) that
are searched in the title, file name and first pages. The score of a category is the sum of the weights of
its matched phrases; confidence = best score / (best + second best). Matched phrases are returned so that
the user can see why a category was chosen, and the category can always be corrected manually.
"""

from __future__ import annotations

import re
import unicodedata

from backend.schemas.extraction import ClassificationResult, DocumentCategory

_INDICATORS: dict[DocumentCategory, dict[str, float]] = {
    DocumentCategory.TECHNICAL_DATASHEET: {
        "datasheet": 4, "data sheet": 4, "fiche technique": 4, "absolute maximum ratings": 4,
        "electrical characteristics": 3, "order code": 2, "ordering information": 2, "typ.": 1, "min.": 1,
        "max.": 1, "package mechanical data": 3, "thermal data": 2, "features": 1, "pin configuration": 2,
        "caracteristiques techniques": 2, "specifications": 1,
    },
    DocumentCategory.EQUIPMENT_MANUAL: {
        "user manual": 4, "operating instructions": 4, "instruction manual": 4, "installation manual": 4,
        "manuel d'utilisation": 4, "notice d'utilisation": 4, "manuel": 2, "installation": 1,
        "commissioning": 2, "mise en service": 2, "troubleshooting": 2, "maintenance": 1, "chapter": 1,
    },
    DocumentCategory.MAINTENANCE_REPORT: {
        "maintenance report": 5, "rapport d'intervention": 5, "rapport de maintenance": 5, "work order": 3,
        "intervention": 2, "technician": 2, "technicien": 2, "actions performed": 3, "actions realisees": 3,
        "corrective maintenance": 3, "preventive maintenance": 2,
    },
    DocumentCategory.INSPECTION_REPORT: {
        "inspection report": 5, "rapport d'inspection": 5, "rapport de controle": 4, "inspection": 2,
        "non-conformity": 3, "non-conformite": 3, "audit": 2, "findings": 2, "observations": 1,
    },
    DocumentCategory.OPERATING_PROCEDURE: {
        "operating procedure": 5, "standard operating procedure": 5, "procedure": 2, "mode operatoire": 5,
        "step 1": 2, "etape 1": 2, "work instruction": 4, "instruction de travail": 4,
    },
    DocumentCategory.SAFETY_DOCUMENT: {
        "safety data sheet": 5, "fiche de donnees de securite": 5, "hazard": 2, "danger": 2, "risk assessment": 4,
        "evaluation des risques": 4, "personal protective equipment": 3, "epi": 1, "first aid": 3,
        "lockout": 3, "consignation": 3,
    },
}


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c)).replace("’", "'")


def classify_document(text: str, title: str = "", filename: str = "") -> ClassificationResult:
    """Classify a document from its title, file name and text (the first pages are enough)."""
    haystack = _fold(f"{title}\n{filename}\n{text[:20000]}")
    scores: dict[str, float] = {}
    matched: dict[str, list[str]] = {}
    for category, indicators in _INDICATORS.items():
        score = 0.0
        for phrase, weight in indicators.items():
            if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", haystack):
                score += weight
                matched.setdefault(category.value, []).append(phrase)
        scores[category.value] = score
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_category, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if best < 4:  # too little evidence for any specific category
        return ClassificationResult(category=DocumentCategory.OTHER, confidence=0.0, method="keywords",
                                    scores=scores, matched_keywords=matched.get(best_category, []))
    confidence = round(best / (best + second), 3) if best + second else 0.0
    return ClassificationResult(category=DocumentCategory(best_category), confidence=confidence, method="keywords",
                                scores=scores, matched_keywords=matched.get(best_category, []))
