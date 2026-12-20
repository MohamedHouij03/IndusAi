"""Deterministic parsing and normalization of technical quantities.

Values are converted to the SI base unit of their dimension only for comparisons; the original value and
unit are always kept for display. Unknown units are never guessed: they make a value non-comparable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# unit symbol -> (dimension, factor to base unit, base unit symbol)
_UNITS: dict[str, tuple[str, float, str]] = {}


def _register(dimension: str, base: str, prefixes: dict[str, float], symbol: str) -> None:
    for prefix, factor in prefixes.items():
        _UNITS[f"{prefix}{symbol}"] = (dimension, factor, base)


_SI = {"T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "": 1.0, "m": 1e-3, "μ": 1e-6, "n": 1e-9, "p": 1e-12}
_register("voltage", "V", _SI, "V")
_register("current", "A", _SI, "A")
_register("power", "W", _SI, "W")
_register("resistance", "Ω", _SI, "Ω")
_register("charge", "C", _SI, "C")
_register("capacitance", "F", _SI, "F")
_register("time", "s", _SI, "s")
_register("energy", "J", _SI, "J")
_register("frequency", "Hz", _SI, "Hz")
_register("length", "m", {"k": 1e3, "": 1.0, "c": 1e-2, "m": 1e-3, "μ": 1e-6}, "m")
_UNITS.update({
    "°C": ("temperature", 1.0, "°C"),
    "°C/W": ("thermal_resistance", 1.0, "°C/W"),
    "K/W": ("thermal_resistance", 1.0, "°C/W"),  # a temperature difference of 1 K equals 1 °C
    "W/°C": ("derating", 1.0, "W/°C"),
    "V/ns": ("slew_rate", 1.0, "V/ns"),
    "V/μs": ("slew_rate", 1e-3, "V/ns"),
    "A/μs": ("current_slope", 1.0, "A/μs"),
    "bar": ("pressure", 1e5, "Pa"),
    "Pa": ("pressure", 1.0, "Pa"),
    "kPa": ("pressure", 1e3, "Pa"),
    "MPa": ("pressure", 1e6, "Pa"),
    "rpm": ("rotational_speed", 1.0, "rpm"),
    "%": ("ratio", 1.0, "%"),
    "min": ("time", 60.0, "s"),
    "h": ("time", 3600.0, "s"),
})

_ALIASES = {
    "ohm": "Ω", "ohms": "Ω", "mohm": "mΩ", "kohm": "kΩ", "Mohm": "MΩ", "Ohm": "Ω",
    "uA": "μA", "uF": "μF", "us": "μs", "uC": "μC", "uH": "μH", "uJ": "μJ",
    "degC": "°C", "deg C": "°C", "° C": "°C", "C/W": "°C/W", "sec": "s", "Vdc": "V", "VDC": "V", "Vac": "V",
}

_NUMBER = r"[-+±]?\s?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?"


def normalize_unit(unit: str | None) -> str | None:
    """Canonical spelling of a unit symbol (μ for micro, Ω for ohm); None if empty."""
    if unit is None:
        return None
    unit = unicodedata.normalize("NFKC", unit).strip().replace("µ", "μ").replace("Ω", "Ω")
    unit = re.sub(r"\s+", " ", unit)
    if not unit:
        return None
    return _ALIASES.get(unit, unit)


def unit_info(unit: str | None) -> tuple[str, float, str] | None:
    """(dimension, factor to base, base unit) or None for an unknown unit."""
    unit = normalize_unit(unit)
    return _UNITS.get(unit) if unit else None


def parse_number(text: str | None) -> float | None:
    """First number in a string ('< 0.016' -> 0.016, '±20' -> 20, '11(1)' -> 11). None if absent."""
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", str(text)).replace("–", "-").replace("−", "-")
    match = re.search(_NUMBER, text)
    if not match:
        return None
    token = match.group(0).replace(" ", "").replace(",", ".").lstrip("±+")
    try:
        return float(token)
    except ValueError:
        return None


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str | None

    @property
    def dimension(self) -> str | None:
        info = unit_info(self.unit)
        return info[0] if info else None

    def to_base(self) -> tuple[float, str] | None:
        """Value in the base unit of its dimension, or None if the unit is unknown."""
        info = unit_info(self.unit)
        if info is None:
            return None
        _dimension, factor, base = info
        return self.value * factor, base

    def __str__(self) -> str:
        value = f"{self.value:g}"
        return f"{value} {self.unit}" if self.unit else value


_QUANTITY = re.compile(rf"({_NUMBER})\s*([A-Za-zΩμµ°%/]+(?:/[A-Za-zΩμµ°]+)?)?")


def parse_quantity(text: str | None, default_unit: str | None = None) -> Quantity | None:
    """'0.016 Ω' -> Quantity(0.016, 'Ω'); '60V' -> Quantity(60, 'V'); '42' + default 'A' -> Quantity(42, 'A')."""
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", str(text)).replace("µ", "μ").replace("–", "-")
    match = _QUANTITY.search(text)
    if not match:
        return None
    value = parse_number(match.group(1))
    if value is None:
        return None
    unit = normalize_unit(match.group(2)) if match.group(2) else None
    if unit is not None and unit_info(unit) is None:
        unit = normalize_unit(default_unit) if default_unit else unit
    return Quantity(value, unit or normalize_unit(default_unit))


def convert(quantity: Quantity, target_unit: str) -> float | None:
    """Convert to another unit of the same dimension; None if not convertible."""
    source = unit_info(quantity.unit)
    target = unit_info(target_unit)
    if source is None or target is None or source[0] != target[0] or source[2] != target[2]:
        return None
    return quantity.value * source[1] / target[1]


def comparable(a: Quantity, b: Quantity) -> bool:
    info_a, info_b = unit_info(a.unit), unit_info(b.unit)
    return info_a is not None and info_b is not None and info_a[0] == info_b[0] and info_a[2] == info_b[2]
