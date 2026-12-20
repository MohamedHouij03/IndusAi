"""Structured information extracted from industrial documents.

Design rules:
* Every field is optional: a document never has to contain every field, and missing information stays
  null (or an empty list). Values are never invented.
* Technical values keep their original unit, min/typ/max qualifier and measurement conditions.
* Each extracted item records the page where it was found and a short verbatim evidence snippet, so a
  reviewer can check it against the original document.
* Each document category has its own schema (subclass of BaseExtraction) listing the sections relevant
  to that kind of document.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentCategory(StrEnum):
    TECHNICAL_DATASHEET = "technical_datasheet"
    EQUIPMENT_MANUAL = "equipment_manual"
    MAINTENANCE_REPORT = "maintenance_report"
    INSPECTION_REPORT = "inspection_report"
    OPERATING_PROCEDURE = "operating_procedure"
    SAFETY_DOCUMENT = "safety_document"
    OTHER = "other_technical_document"


CATEGORY_LABELS: dict[str, str] = {
    "technical_datasheet": "Technical datasheet",
    "equipment_manual": "Equipment manual",
    "maintenance_report": "Maintenance report",
    "inspection_report": "Inspection report",
    "operating_procedure": "Operating procedure",
    "safety_document": "Safety document",
    "other_technical_document": "Other technical document",
}

_NULL_TOKENS = {"", "null", "none", "n/a", "na", "-", "--", "?", "unknown", "not specified", "not available",
                "not stated", "not mentioned", "non renseigné", "inconnu"}


def clean_text(value: object) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split()).strip(" ;,")
    return None if text.lower() in _NULL_TOKENS else text


class EvidenceItem(BaseModel):
    """A statement taken from the document (fault, precaution, requirement...)."""

    model_config = ConfigDict(extra="ignore")

    text: str
    page: int | None = Field(None, description="1-based page number where the statement appears.")
    evidence: str | None = Field(None, description="Short verbatim quote supporting the statement.")

    @field_validator("text", mode="before")
    @classmethod
    def _text(cls, value: object) -> str:
        return clean_text(value) or ""


class TechnicalSpecification(BaseModel):
    """One documented technical value, e.g. RDS(on) <= 0.016 Ω at VGS = 10 V, ID = 30 A."""

    model_config = ConfigDict(extra="ignore")

    parameter: str = Field(description="Parameter name as written, e.g. 'Static drain-source on resistance'.")
    symbol: str | None = Field(None, description="Symbol as written, e.g. 'RDS(on)'.")
    value_min: str | None = None
    value_typ: str | None = None
    value_max: str | None = None
    value: str | None = Field(None, description="Single rated value when there is no min/typ/max split.")
    unit: str | None = None
    conditions: str | None = Field(None, description="Measurement/test conditions as written.")
    variant: str | None = Field(None, description="Package or model variant the value applies to.")
    table: str | None = None
    page: int | None = None
    evidence: str | None = None

    @field_validator("parameter", mode="before")
    @classmethod
    def _parameter(cls, value: object) -> str:
        return clean_text(value) or ""

    @field_validator("symbol", "value_min", "value_typ", "value_max", "value", "unit", "conditions", "variant",
                     "table", "evidence", mode="before")
    @classmethod
    def _optional(cls, value: object) -> str | None:
        return clean_text(value)

    def has_value(self) -> bool:
        return any((self.value, self.value_min, self.value_typ, self.value_max))


class BaseExtraction(BaseModel):
    """Fields common to every industrial document."""

    model_config = ConfigDict(extra="ignore")

    category: DocumentCategory = DocumentCategory.OTHER
    document_title: str | None = None
    manufacturer: str | None = None
    equipment_name: str | None = None
    model_reference: str | None = None
    document_version: str | None = None
    publication_date: str | None = None
    safety_precautions: list[EvidenceItem] = Field(default_factory=list)
    recommended_actions: list[EvidenceItem] = Field(default_factory=list)

    @field_validator("document_title", "manufacturer", "equipment_name", "model_reference", "document_version",
                     "publication_date", mode="before")
    @classmethod
    def _optional(cls, value: object) -> str | None:
        return clean_text(value)

    @classmethod
    def sections(cls) -> list[str]:
        return [name for name in cls.model_fields if name != "category"]


class TechnicalDatasheetExtraction(BaseExtraction):
    category: Literal[DocumentCategory.TECHNICAL_DATASHEET] = DocumentCategory.TECHNICAL_DATASHEET
    specifications: list[TechnicalSpecification] = Field(default_factory=list)
    operating_conditions: list[EvidenceItem] = Field(default_factory=list)
    applications: list[EvidenceItem] = Field(default_factory=list)


class EquipmentManualExtraction(BaseExtraction):
    category: Literal[DocumentCategory.EQUIPMENT_MANUAL] = DocumentCategory.EQUIPMENT_MANUAL
    specifications: list[TechnicalSpecification] = Field(default_factory=list)
    operating_conditions: list[EvidenceItem] = Field(default_factory=list)
    maintenance_requirements: list[EvidenceItem] = Field(default_factory=list)
    documented_faults: list[EvidenceItem] = Field(default_factory=list)


class MaintenanceReportExtraction(BaseExtraction):
    category: Literal[DocumentCategory.MAINTENANCE_REPORT] = DocumentCategory.MAINTENANCE_REPORT
    report_reference: str | None = None
    intervention_date: str | None = None
    detected_anomalies: list[EvidenceItem] = Field(default_factory=list)
    actions_performed: list[EvidenceItem] = Field(default_factory=list)
    maintenance_requirements: list[EvidenceItem] = Field(default_factory=list)


class InspectionReportExtraction(BaseExtraction):
    category: Literal[DocumentCategory.INSPECTION_REPORT] = DocumentCategory.INSPECTION_REPORT
    report_reference: str | None = None
    inspection_date: str | None = None
    detected_anomalies: list[EvidenceItem] = Field(default_factory=list)
    measurements: list[TechnicalSpecification] = Field(default_factory=list)


class OperatingProcedureExtraction(BaseExtraction):
    category: Literal[DocumentCategory.OPERATING_PROCEDURE] = DocumentCategory.OPERATING_PROCEDURE
    procedure_steps: list[EvidenceItem] = Field(default_factory=list)
    operating_conditions: list[EvidenceItem] = Field(default_factory=list)


class SafetyDocumentExtraction(BaseExtraction):
    category: Literal[DocumentCategory.SAFETY_DOCUMENT] = DocumentCategory.SAFETY_DOCUMENT
    hazards: list[EvidenceItem] = Field(default_factory=list)


class OtherDocumentExtraction(BaseExtraction):
    category: Literal[DocumentCategory.OTHER] = DocumentCategory.OTHER
    specifications: list[TechnicalSpecification] = Field(default_factory=list)
    key_statements: list[EvidenceItem] = Field(default_factory=list)


SCHEMA_BY_CATEGORY: dict[str, type[BaseExtraction]] = {
    "technical_datasheet": TechnicalDatasheetExtraction,
    "equipment_manual": EquipmentManualExtraction,
    "maintenance_report": MaintenanceReportExtraction,
    "inspection_report": InspectionReportExtraction,
    "operating_procedure": OperatingProcedureExtraction,
    "safety_document": SafetyDocumentExtraction,
    "other_technical_document": OtherDocumentExtraction,
}


def schema_for(category: str | None) -> type[BaseExtraction]:
    return SCHEMA_BY_CATEGORY.get(category or "", OtherDocumentExtraction)


def validate_extraction(category: str, data: dict) -> BaseExtraction:
    """Validate (and normalize) extraction data against the schema of its category."""
    payload = {**data, "category": category}
    return schema_for(category).model_validate(payload)


class ClassificationResult(BaseModel):
    category: DocumentCategory
    confidence: float
    method: str
    scores: dict[str, float] = Field(default_factory=dict)
    matched_keywords: list[str] = Field(default_factory=list)
