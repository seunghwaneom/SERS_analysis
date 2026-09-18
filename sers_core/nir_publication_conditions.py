"""Typed acquisition-condition evidence from ASC headers and compact filenames."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import re
from typing import Final

from .io import read_asc_text
from .nir_publication_types import JsonObject


_CORE_FIELDS: Final = (
    "exposure_time",
    "accumulation_count",
    "laser_power",
    "objective",
    "grating",
    "laser_wavelength",
    "slit_width",
)
_NUMBER_RE: Final = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True, slots=True)
class ConditionEvidence:
    field: str
    source: str
    raw: str
    value: str | int


@dataclass(frozen=True, slots=True)
class AcquisitionSettings:
    exposure_time: str | None
    accumulation_count: int | None
    laser_power: str | None
    objective: str | None
    grating: str | None
    laser_wavelength: str | None
    slit_width: str | None
    evidence: tuple[ConditionEvidence, ...]
    conflicting_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]

    def cohort_signature(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        fields = sorted({item.field for item in self.evidence})
        return tuple(
            (
                field,
                tuple(sorted({str(item.value) for item in self.evidence if item.field == field})),
            )
            for field in fields
        )


def _number_text(raw: str) -> str:
    match = _NUMBER_RE.search(raw)
    return f"{float(match.group()):g}" if match else raw.strip()


def _selected(
    evidence: tuple[ConditionEvidence, ...],
    field: str,
) -> str | int | None:
    matches = tuple(item for item in evidence if item.field == field)
    header = next((item for item in matches if item.source == "asc_header"), None)
    return header.value if header is not None else (matches[0].value if matches else None)


def parse_acquisition_settings(path: Path) -> AcquisitionSettings:
    """Parse explicit condition claims without reconciling or inventing calibration."""
    stem = path.stem
    text, _ = read_asc_text(str(path))
    evidence: list[ConditionEvidence] = []

    filename_patterns = (
        ("exposure_time", re.compile(r"(?i)(?<![\d.])(\d+(?:\.\d+)?)\s*s(?:x\d+)?(?![a-z])"), "s"),
        ("laser_power", re.compile(r"(?i)(?<![\d.])(\d+(?:\.\d+)?)\s*mw\b"), "mW"),
        ("laser_wavelength", re.compile(r"(?i)(?<![\d.])(\d+(?:\.\d+)?)\s*nm\b"), "nm"),
        ("slit_width", re.compile(r"(?i)(?<![\d.])(\d+(?:\.\d+)?)\s*um\b"), "um"),
    )
    for field, pattern, unit in filename_patterns:
        match = pattern.search(stem)
        if match is not None:
            evidence.append(ConditionEvidence(field, "filename", match.group(), f"{_number_text(match.group(1))} {unit}"))

    accumulation = re.search(r"(?i)(?<!\w)(\d+)\s*acc\b", stem)
    compact_accumulation = re.search(r"(?i)(?<![\d.])\d+(?:\.\d+)?\s*s\s*x\s*(\d+)\b", stem)
    accumulation_match = accumulation if accumulation is not None else compact_accumulation
    if accumulation_match is not None:
        evidence.append(ConditionEvidence("accumulation_count", "filename", accumulation_match.group(), int(accumulation_match.group(1))))

    objective = re.search(r"(?i)(?<!\w)(?:x\s*(\d+)|(\d+)\s*x(?:lense?)?)", stem)
    if objective is not None:
        magnification = objective.group(1) or objective.group(2)
        evidence.append(ConditionEvidence("objective", "filename", objective.group(), f"x{magnification}"))
    grating = re.search(r"(?i)(?<!\w)grating\s*([a-z0-9.]+)", stem)
    if grating is not None:
        evidence.append(ConditionEvidence("grating", "filename", grating.group(), grating.group(1)))
    geometry = re.search(r"(?i)(?<!\w)(plate|cell)(?!\w)", stem)
    if geometry is not None:
        evidence.append(ConditionEvidence("sampling_geometry", "filename", geometry.group(), geometry.group(1).lower()))
    reference_candidates = tuple(
        match
        for match in re.finditer(r"(?<!\d)(\d{3,4}(?:_\d+)?)(?!\d)", stem)
        if 900 <= int(match.group(1).split("_", maxsplit=1)[0]) <= 3500
    )
    if reference_candidates:
        reference = reference_candidates[-1]
        evidence.append(ConditionEvidence("reference_window", "filename", reference.group(), reference.group(1)))

    for line in text.splitlines():
        if ":" not in line:
            continue
        raw_key, raw_value = line.split(":", maxsplit=1)
        key = re.sub(r"\s*\([^)]*\)", "", raw_key).strip().casefold()
        value = raw_value.strip()
        if key == "exposure time":
            evidence.append(ConditionEvidence("exposure_time", "asc_header", line.strip(), f"{_number_text(value)} s"))
        if key in {"accumulations", "number of accumulations"}:
            number = Decimal(value) if _NUMBER_RE.fullmatch(value) else None
            accumulation_value = (
                int(number) if number is not None and number == number.to_integral_value() else value
            )
            evidence.append(ConditionEvidence("accumulation_count", "asc_header", line.strip(), accumulation_value))
        if key == "laser power":
            evidence.append(ConditionEvidence("laser_power", "asc_header", line.strip(), f"{_number_text(value)} mW"))
        if key == "objective":
            normalized = value if value.casefold().startswith("x") else f"x{_number_text(value)}"
            evidence.append(ConditionEvidence("objective", "asc_header", line.strip(), normalized))
        if key == "grating":
            evidence.append(ConditionEvidence("grating", "asc_header", line.strip(), value))
        if key == "laser wavelength":
            evidence.append(ConditionEvidence("laser_wavelength", "asc_header", line.strip(), f"{_number_text(value)} nm"))
        if key == "input side slit width":
            evidence.append(ConditionEvidence("slit_width", "asc_header", line.strip(), f"{_number_text(value)} um"))
        if key == "wavelength":
            evidence.append(ConditionEvidence("spectrograph_wavelength", "asc_header", line.strip(), f"{_number_text(value)} nm"))
        if key == "grating groove density":
            evidence.append(ConditionEvidence("grating_groove_density", "asc_header", line.strip(), f"{_number_text(value)} l/mm"))

    frozen_evidence = tuple(evidence)
    selected = {field: _selected(frozen_evidence, field) for field in _CORE_FIELDS}
    conflicts = tuple(
        field
        for field in _CORE_FIELDS
        if len({item.value for item in frozen_evidence if item.field == field}) > 1
    )
    accumulation_value = selected["accumulation_count"]
    selected["accumulation_count"] = accumulation_value if isinstance(accumulation_value, int) else None
    missing = tuple(field for field in _CORE_FIELDS if selected[field] is None)
    return AcquisitionSettings(
        exposure_time=selected["exposure_time"] if isinstance(selected["exposure_time"], str) else None,
        accumulation_count=accumulation_value if isinstance(accumulation_value, int) else None,
        laser_power=selected["laser_power"] if isinstance(selected["laser_power"], str) else None,
        objective=selected["objective"] if isinstance(selected["objective"], str) else None,
        grating=selected["grating"] if isinstance(selected["grating"], str) else None,
        laser_wavelength=selected["laser_wavelength"] if isinstance(selected["laser_wavelength"], str) else None,
        slit_width=selected["slit_width"] if isinstance(selected["slit_width"], str) else None,
        evidence=frozen_evidence,
        conflicting_fields=conflicts,
        missing_fields=missing,
    )


def acquisition_settings_projection(settings: AcquisitionSettings) -> JsonObject:
    return {
        "exposure_time": settings.exposure_time,
        "accumulation_count": settings.accumulation_count,
        "laser_power": settings.laser_power,
        "objective": settings.objective,
        "grating": settings.grating,
        "laser_wavelength": settings.laser_wavelength,
        "slit_width": settings.slit_width,
        "evidence": [
            {"field": item.field, "source": item.source, "raw": item.raw, "value": item.value}
            for item in settings.evidence
        ],
        "conflicting_fields": list(settings.conflicting_fields),
        "missing_fields": list(settings.missing_fields),
    }
