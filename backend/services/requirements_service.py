"""Requirements analysis: check natural-language technical requirements against documented specifications.

1. Parsing (deterministic): each clause ("drain-source voltage at least 80 V", "RDS(on) <= 20 mΩ") is mapped
   to a parameter (alias dictionary or literal symbol), a comparison operator and a quantity with its unit.
   Clauses that cannot be parsed are reported, never guessed.
2. Validation (deterministic Python, no LLM): the documented value is converted to the requirement's unit
   and compared. The conservative bound is used: the guaranteed maximum for "<=" requirements, the
   guaranteed minimum (or the rating) for ">=" requirements. A typical value alone is not a guarantee and
   gives "insufficient_information".

Statuses: satisfied, not_satisfied, insufficient_information, not_directly_comparable.
Satisfying a few parameters never means that a device is suitable or safe for an application.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

from sqlalchemy.orm import Session

from backend.config import Settings
from backend.schemas.extraction import TechnicalSpecification
from backend.services.comparison_service import format_value, load_specs
from backend.services.document_service import get_document
from backend.services.errors import InvalidInputError
from backend.services.units import Quantity, convert, parse_number, parse_quantity, unit_info

DISCLAIMER = "Checks documented values only; test conditions and package variants are not assessed."

# parameter key -> (accepted symbols, natural-language aliases)
PARAMETERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "drain_source_voltage": (("VDS", "VDSS"), ("drain-source voltage", "drain source voltage", "blocking voltage",
                                               "voltage rating", "breakdown voltage", "tension drain-source", "vds",
                                               "vdss")),
    "on_resistance": (("RDS(on)",), ("on-resistance", "on resistance", "rds(on)", "rdson", "rds on",
                                     "resistance a l'etat passant")),
    "drain_current": (("ID",), ("continuous drain current", "drain current", "continuous current", "current rating",
                                "courant de drain", "courant continu")),
    "pulsed_drain_current": (("IDM",), ("pulsed drain current", "pulsed current", "idm")),
    "power_dissipation": (("PTOT", "Ptot"), ("power dissipation", "total dissipation", "dissipation", "ptot",
                                            "puissance dissipee")),
    "gate_threshold_voltage": (("VGS(th)",), ("gate threshold voltage", "threshold voltage", "vgs(th)", "vth",
                                              "tension de seuil")),
    "gate_source_voltage": (("VGS",), ("gate-source voltage", "gate source voltage", "vgs")),
    "total_gate_charge": (("Qg",), ("total gate charge", "gate charge", "qg", "charge de grille")),
    "input_capacitance": (("Ciss",), ("input capacitance", "ciss", "capacite d'entree")),
    "thermal_resistance_jc": (("Rthj-case", "Rthjc"), ("thermal resistance junction-case", "junction-to-case",
                                                       "junction to case", "rthj-case", "rth(j-c)")),
    "avalanche_energy": (("EAS",), ("avalanche energy", "eas")),
    "junction_temperature": (("Tj",), ("junction temperature", "tj")),
}

_OPERATORS = [
    (">=", r">=|≥|at least|minimum of|min\.?|not less than|no less than|au moins|au minimum|superieure? ou egale? a"),
    ("<=", r"<=|≤|at most|maximum of|max\.?|not more than|no more than|up to|au plus|au maximum|inferieure? ou egale? a"),
    (">", r">|greater than|higher than|above|more than|over|exceeding|superieure? a|plus de"),
    ("<", r"<|less than|lower than|below|under|inferieure? a|moins de"),
    ("==", r"=|equal to|equals|egale? a"),
]
_QTY = r"[-+]?\d+(?:[.,]\d+)?\s*(?:[kmMμunp]?(?:V|A|W|Ω|ohms?|F|C|s|Hz|J)|°C/W|°C|nC|pF|mJ)?(?![A-Za-z])"


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).replace("’", "'")


@dataclass
class Requirement:
    raw: str
    parameter: str | None
    symbols: list[str]
    operator: str | None
    value: float | None
    unit: str | None
    condition_hint: str | None = None
    parse_error: str | None = None


@dataclass
class RequirementCheck:
    requirement: str
    status: str
    documented: str | None = None
    compared_value: str | None = None
    variant: str | None = None
    conditions: str | None = None
    page: int | None = None
    explanation: str = ""


@dataclass
class DocumentAssessment:
    document_id: int
    title: str
    spec_source: str
    checks: list[RequirementCheck] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        return counts


def split_clauses(text: str) -> list[str]:
    parts = re.split(r"[;\n]|,\s*(?=[A-Za-z])|\s+and\s+|\s+et\s+", text)
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def parse_requirement(clause: str) -> Requirement:
    folded = _fold(clause).lower()
    parameter, symbols, position = None, [], -1
    for key, (accepted, aliases) in PARAMETERS.items():
        for alias in sorted(aliases, key=len, reverse=True):
            match = re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", folded)
            if match and (parameter is None or len(alias) > position):
                parameter, symbols, position = key, list(accepted), len(alias)
                break
    if parameter is None:  # literal symbol such as "Coss <= 500 pF"
        match = re.match(r"^\s*([A-Za-z][A-Za-z0-9()\-]{1,15})\s*(?:<=|>=|≤|≥|<|>|=)", clause)
        if match:
            parameter, symbols = match.group(1).lower(), [match.group(1)]
    operator = None
    for symbol, pattern in _OPERATORS:
        if re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", folded):
            operator = symbol
            break
    quantities = re.findall(_QTY, clause.replace("µ", "μ"))
    quantities = [q for q in quantities if parse_number(q) is not None]
    condition_hint = None
    if (match := re.search(r"(?:at|@|a)\s*(?:tc|tcase|tj)?\s*=?\s*(\d+)\s*°?\s*c\b", folded)):
        condition_hint = match.group(1)
        quantities = [q for q in quantities if not re.fullmatch(rf"{condition_hint}\s*°?C?", q.strip())]
    if parameter is None:
        return Requirement(clause, None, [], operator, None, None, condition_hint, "Parameter not recognised.")
    if operator is None:
        return Requirement(clause, parameter, symbols, None, None, None, condition_hint, "No comparison operator found.")
    if not quantities:
        return Requirement(clause, parameter, symbols, operator, None, None, condition_hint, "No numerical value found.")
    quantity = parse_quantity(quantities[-1])
    return Requirement(clause, parameter, symbols, operator, quantity.value if quantity else None,
                       quantity.unit if quantity else None, condition_hint)


def parse_requirements(text: str) -> list[Requirement]:
    if not text or not text.strip():
        raise InvalidInputError("Describe at least one requirement, e.g. 'drain-source voltage at least 80 V'.")
    return [parse_requirement(clause) for clause in split_clauses(text)]


def _matches(spec: TechnicalSpecification, requirement: Requirement) -> bool:
    symbol = re.sub(r"\s*\(\d\)$", "", spec.symbol or "").replace(" ", "").lower()
    return any(symbol == s.replace(" ", "").lower() for s in requirement.symbols)


def _compare(documented: float, operator: str, required: float) -> bool:
    return {">=": documented >= required, "<=": documented <= required, ">": documented > required,
            "<": documented < required, "==": abs(documented - required) <= 1e-9 * max(1.0, abs(required))}[operator]


def check_spec(requirement: Requirement, spec: TechnicalSpecification) -> RequirementCheck:
    base = RequirementCheck(requirement.raw, "insufficient_information", format_value(spec), None, spec.variant,
                            spec.conditions, spec.page)
    if requirement.operator in (">=", ">"):
        raw, label = (spec.value_min, "guaranteed minimum") if spec.value_min else (spec.value, "rated value")
    elif requirement.operator in ("<=", "<"):
        raw, label = (spec.value_max, "guaranteed maximum") if spec.value_max else (spec.value, "rated value")
    else:
        raw, label = spec.value or spec.value_typ, "documented value"
    if raw is None:
        base.explanation = ("Only a typical value is documented; a typical value is not guaranteed."
                            if spec.value_typ else "No usable value is documented.")
        return base
    if "to" in raw.lower() and requirement.operator != "==":  # ranges such as "-55 to 175"
        base.status = "not_directly_comparable"
        base.explanation = f"The documented value is a range ({raw}); check it manually."
        return base
    number = parse_number(raw)
    if number is None:
        base.explanation = f"The documented value '{raw}' is not numerical."
        return base
    documented = Quantity(abs(number) if raw.strip().startswith("±") else number, spec.unit)
    if requirement.unit is None or spec.unit is None:
        base.status = "not_directly_comparable"
        base.explanation = "A unit is missing on the requirement or in the document."
        return base
    converted = convert(documented, requirement.unit)
    if converted is None:
        base.status = "not_directly_comparable"
        base.explanation = f"Units are not compatible ({spec.unit} vs {requirement.unit})."
        return base
    base.compared_value = f"{converted:g} {requirement.unit} ({label})"
    ok = _compare(converted, requirement.operator, requirement.value)
    base.status = "satisfied" if ok else "not_satisfied"
    base.explanation = (f"{label.capitalize()} {converted:g} {requirement.unit} {'meets' if ok else 'does not meet'} "
                        f"the requirement {requirement.operator} {requirement.value:g} {requirement.unit}.")
    return base


def evaluate_requirement(requirement: Requirement, specs: list[TechnicalSpecification]) -> list[RequirementCheck]:
    if requirement.parse_error:
        return [RequirementCheck(requirement.raw, "not_directly_comparable",
                                 explanation=f"Requirement not understood: {requirement.parse_error}")]
    if requirement.unit and unit_info(requirement.unit) is None:
        return [RequirementCheck(requirement.raw, "not_directly_comparable",
                                 explanation=f"Unknown unit '{requirement.unit}'.")]
    candidates = [spec for spec in specs if _matches(spec, requirement)]
    if not candidates:
        return [RequirementCheck(requirement.raw, "insufficient_information",
                                 explanation="This parameter is not documented in the extracted specifications.")]
    notes = ""
    if requirement.condition_hint:
        hinted = [s for s in candidates if requirement.condition_hint in f"{s.parameter} {s.conditions or ''}"]
        candidates = hinted or candidates
    elif len({s.parameter for s in candidates}) > 1:
        standard = [s for s in candidates if re.search(r"\b25\s*°?C", f"{s.parameter} {s.conditions or ''}")]
        if standard:
            candidates = standard
            notes = " Several conditions are documented; the 25 °C rating was used."
    checks = [check_spec(requirement, spec) for spec in candidates]
    for check in checks:
        check.explanation += notes
    return checks


def assess(db: Session, requirements_text: str, document_ids: list[int], settings: Settings) -> dict:
    if not document_ids:
        raise InvalidInputError("Select at least one document.")
    requirements = parse_requirements(requirements_text)
    assessments = []
    for document_id in dict.fromkeys(document_ids):
        loaded = load_specs(db, get_document(db, document_id), settings)
        result = DocumentAssessment(document_id, loaded.document.title, loaded.source)
        for requirement in requirements:
            result.checks.extend(evaluate_requirement(requirement, loaded.specs))
        assessments.append(result)
    return {
        "requirements": [asdict(r) for r in requirements],
        "assessments": [
            {"document_id": a.document_id, "title": a.title, "spec_source": a.spec_source, "summary": a.summary,
             "checks": [asdict(c) for c in a.checks]}
            for a in assessments
        ],
        "disclaimer": DISCLAIMER,
    }
