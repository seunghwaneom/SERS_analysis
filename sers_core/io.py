from __future__ import annotations

import hashlib
import io as _text_io
import json
import os
import re
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from .sif_to_asc import Options as SIFOptions

from .constants import DATE_DIR_RE as _DATE_DIR_RE, METAL_DIR_RE as _METAL_DIR_RE
from .nir_publication_types import JsonObject
from .types import (
    CancelCheck,
    ProducerAdmissionBinding,
    SPECTRAL_RECORD_CONTENT_SCHEMA,
    SpectralRecord,
    native_record_content_sha256,
)

_DATE_TIME_RE = re.compile(r"Date and Time:\s+(.*)")
_SPOT_LETTER_RE = re.compile(
    r"(?<![A-Za-z0-9])SPOT(?:[\s_-]*([A-Z])(?:\d+)?|[\s_-]+(\d+)|(\d+))(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_VOLTAGE_DIGITS_PATTERN = r"(?:0|[1-9]\d?)_\d+|\d+(?:\.\d+)?"
_VOLTAGE_RE = re.compile(
    rf"(?P<sign>[+-]?)(?P<digits>{_VOLTAGE_DIGITS_PATTERN})\s*(?P<unit>m?V)(?P<suffix>\d*)",
    re.IGNORECASE,
)
_OCV_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])OCV(?![A-Za-z0-9])", re.IGNORECASE)
_VOLTAGE_TOKEN_RE = re.compile(
    rf"(?<![A-Za-z0-9])([+-]?(?:{_VOLTAGE_DIGITS_PATTERN})\s*m?V\d*)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
MAX_ABS_APPLIED_VOLTAGE_V = 10.0
_SUFFIX_TAG_RE = re.compile(r"(?i)[ _-]+(sig|bgd)$")
_INSTRUMENT_HINT_RE = re.compile(r"(\d+nm|\d+mw|xlense|\d+um|grating\d+|\d+sx\d+|plate|cell)", re.IGNORECASE)
_WAVENUMBER_HINT_RE = re.compile(r"(?<!\d)(\d{3,4})(?:[_-]\d+)?(?!\d)")

_TIME_FORMATS = (
    "%a %b %d %H:%M:%S.%f %Y",
    "%a %b %d %H:%M:%S %Y",
)

#: Fewest finite (wavenumber, intensity) pairs a usable spectrum must carry.
MIN_SPECTRAL_POINTS = 2

#: Marker file written to every P0 run-output folder; prevents re-ingestion.
P0_OUTPUT_MARKER = ".sers_run_output"


class MalformedSpectrumError(ValueError):
    """An ``.asc`` file has too few usable points or non-unique wavenumbers."""


class InputAdmissionError(RuntimeError):
    """A cohort contains excluded source files that require acknowledgement."""


class NoReadableSpectraError(InputAdmissionError):
    """No discovered source file produced a usable spectrum."""


class OutputFolderError(InputAdmissionError):
    """The selected directory is a prior run output and cannot be re-ingested."""


@dataclass(frozen=True, slots=True)
class AdmissionEntry:
    """One discovered source file and its admission outcome."""

    filepath: str
    record: SpectralRecord | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    """Machine-readable source admission ledger.

    Callers must explicitly select ``records`` after requiring a readable,
    complete, or acknowledged-partial cohort.  It intentionally is not a
    sequence, so excluded sources cannot be silently discarded.
    """

    discovered: tuple[str, ...]
    loaded: tuple[AdmissionEntry, ...]
    skipped: tuple[AdmissionEntry, ...]

    def __post_init__(self) -> None:
        discovered = set(self.discovered)
        entries = (*self.loaded, *self.skipped)
        entry_paths = [entry.filepath for entry in entries]
        if len(entry_paths) != len(set(entry_paths)) or set(entry_paths) != discovered:
            raise ValueError("Admission ledger entries must partition discovered files.")
        if any(entry.record is None or entry.reason is not None for entry in self.loaded):
            raise ValueError("Loaded admission entries require a record and no rejection reason.")
        if any(entry.record is not None or not entry.reason for entry in self.skipped):
            raise ValueError("Skipped admission entries require a rejection reason and no record.")

    @property
    def records(self) -> tuple[SpectralRecord, ...]:
        return tuple(entry.record for entry in self.loaded if entry.record is not None)

    @property
    def has_skipped(self) -> bool:
        return bool(self.skipped)

    @property
    def is_empty(self) -> bool:
        return not self.loaded

    def require_readable(self) -> "AdmissionResult":
        if self.is_empty:
            raise NoReadableSpectraError(
                f"No readable .asc spectra were admitted from {len(self.discovered)} discovered file(s)."
            )
        return self

    def require_complete(self, *, acknowledged: bool = False) -> "AdmissionResult":
        self.require_readable()
        if self.has_skipped and not acknowledged:
            details = "\n".join(
                f"{entry.filepath}: {entry.reason}" for entry in self.skipped
            )
            raise InputAdmissionError(
                f"{len(self.skipped)} of {len(self.discovered)} discovered source file(s) were excluded; "
                "set acknowledged=True only after reviewing AdmissionResult.skipped.\n"
                f"{details}"
            )
        return self


#: Label of the explicit user selection that permits technical spectrum analysis
#: of targets whose metal or reference electrode remains unconfirmed.
#: This constant is intentionally exported; UI and tests must match it verbatim.
UNCONFIRMED_ANALYSIS_PERMISSION_LABEL = "미확정 metadata를 유지한 기술적 스펙트럼 분석 허용"

#: Metadata fields whose unconfirmed state triggers the batch gate.
_METADATA_GATE_FIELDS: frozenset[str] = frozenset({"metal_group_path", "reference_electrode"})


@dataclass(frozen=True, slots=True)
class BatchGateEntry:
    """One admitted record with its gate-time state for batch computation.

    ``permitted_unconfirmed`` is True only when the record was allowed to
    proceed solely because the user granted the explicit permission label —
    its metadata remains unconfirmed; nothing here confirms or converts it.
    ``unconfirmed_fields_at_gate`` is a snapshot taken before the gate call
    so downstream code can reproduce audit provenance without re-reading the record.
    """

    record: SpectralRecord
    permitted_unconfirmed: bool
    unconfirmed_fields_at_gate: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BatchGateResult:
    """Partition of admitted records into batch-eligible and not-run.

    Invariant: every record passed to ``filter_batch_for_computation`` appears
    in exactly one of ``eligible`` or ``not_run``, and every ``not_run`` entry
    carries a non-empty reason string.
    """

    eligible: tuple[BatchGateEntry, ...]
    not_run: tuple[tuple[SpectralRecord, str], ...]


def filter_batch_for_computation(
    records: Iterable[SpectralRecord],
    *,
    permit_unconfirmed_analysis: bool,
) -> BatchGateResult:
    """Apply the unconfirmed-metadata gate to a collection of spectral records.

    Targets with unconfirmed ``metal_group_path`` or ``reference_electrode``
    enter computation only when *permit_unconfirmed_analysis* is ``True``
    (i.e. the user explicitly selected ``UNCONFIRMED_ANALYSIS_PERMISSION_LABEL``).
    Records that do not pass the gate are returned in ``BatchGateResult.not_run``
    with a reason that names the blocking fields and the required permission.

    This function never modifies record metadata: ``unconfirmed_fields`` and
    ``reference_electrode`` stay exactly as loaded.  Granting the permission
    does not confirm any metadata field, does not substitute
    candidate-model/source/review/roles approvals, and does not enable
    electrode-reference conversion or metal comparison.
    """
    eligible: list[BatchGateEntry] = []
    not_run: list[tuple[SpectralRecord, str]] = []
    for record in records:
        metadata = getattr(record, "metadata", {}) or {}
        unconfirmed: list[str] = list(metadata.get("unconfirmed_fields") or [])
        blocking = sorted(set(unconfirmed) & _METADATA_GATE_FIELDS)
        if blocking and not permit_unconfirmed_analysis:
            reason = (
                f"unconfirmed_metadata_gate: "
                f"unconfirmed fields {blocking} require explicit permission "
                f"('{UNCONFIRMED_ANALYSIS_PERMISSION_LABEL}') "
                f"to proceed with technical spectrum analysis"
            )
            not_run.append((record, reason))
        else:
            eligible.append(BatchGateEntry(
                record=record,
                permitted_unconfirmed=bool(blocking),
                unconfirmed_fields_at_gate=tuple(unconfirmed),
            ))
    return BatchGateResult(
        eligible=tuple(eligible),
        not_run=tuple(not_run),
    )


@dataclass(frozen=True)
class AscParseCounts:
    """Row tally behind a parsed ``.asc`` body, used for actionable errors."""

    data_rows: int
    valid_points: int
    malformed_rows: int
    non_finite_rows: int


def parse_voltage(voltage_text: str) -> Tuple[float, int]:
    token = (voltage_text or "").strip().upper()
    if not token:
        return 0.0, 0
    if "OCV" in token:
        return 0.0, 0

    match = _VOLTAGE_RE.search(token)
    if not match:
        return 0.0, 0

    sign = -1.0 if match.group("sign") == "-" else 1.0
    digits_raw = match.group("digits")
    if "_" in digits_raw:
        integer_raw, decimal_raw = digits_raw.split("_", 1)
    elif "." in digits_raw:
        integer_raw, decimal_raw = digits_raw.split(".", 1)
    else:
        integer_raw, decimal_raw = digits_raw, ""
    integer = float(integer_raw)
    decimal = float(f"0.{decimal_raw}") if decimal_raw else 0.0
    value = sign * (integer + decimal)
    if match.group("unit").lower() == "mv":
        value /= 1000.0
    suffix_raw = match.group("suffix")
    suffix = int(suffix_raw) if suffix_raw else 0
    return value, suffix


def _potential_tokens(stem: str) -> tuple[str, ...]:
    masked_stem = _SPOT_LETTER_RE.sub(lambda match: " " * len(match.group(0)), stem)
    matches = (
        *((match.start(), match.group(0)) for match in _OCV_TOKEN_RE.finditer(masked_stem)),
        *((match.start(), match.group(1)) for match in _VOLTAGE_TOKEN_RE.finditer(masked_stem)),
    )
    return tuple(token for _, token in sorted(matches, key=lambda item: item[0]))


def _format_voltage_label(value: float) -> str:
    if round(value, 2) == round(value, 6):
        return f"{value:.2f}V"
    formatted = f"{value:.6f}".rstrip("0").rstrip(".")
    return f"{formatted}V"


def extract_voltage_info(filename: str) -> Tuple[float, int, str, str, bool]:
    tokens = _potential_tokens(Path(filename).stem)
    numeric = tuple(token for token in tokens if _VOLTAGE_TOKEN_RE.fullmatch(token))
    ocv_count = len(tokens) - len(numeric)
    if not tokens:
        return 0.0, 0, "none", "unknown", False
    if not numeric:
        return 0.0, 0, "ocv", "OCV", False

    parsed = tuple(parse_voltage(token) for token in numeric)
    first_value, first_suffix = parsed[0]
    if (
        ocv_count
        or any(abs(value) > MAX_ABS_APPLIED_VOLTAGE_V for value, _ in parsed)
        or any(value != first_value or suffix != first_suffix for value, suffix in parsed[1:])
    ):
        return 0.0, 0, "none", "ambiguous", False
    return first_value, first_suffix, "applied", _format_voltage_label(first_value), True


def _read_asc_bytes(filepath: str) -> bytes:
    with open(filepath, "rb") as file:
        return file.read()


def _decode_asc_bytes(
    raw_bytes: bytes,
    encodings: Sequence[str],
    *,
    filepath: str,
) -> Tuple[str, str]:
    last_error: Optional[Exception] = None
    for encoding in encodings:
        try:
            with _text_io.TextIOWrapper(
                _text_io.BytesIO(raw_bytes),
                encoding=encoding,
            ) as file:
                return file.read(), encoding
        except UnicodeDecodeError as error:
            last_error = error
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to read file: {filepath}")


def read_asc_text(filepath: str, encodings: Sequence[str] = ("utf-8", "cp949", "latin-1")) -> Tuple[str, str]:
    if not encodings:
        raise RuntimeError(f"Failed to read file: {filepath}")
    return _decode_asc_bytes(
        _read_asc_bytes(filepath),
        encodings,
        filepath=filepath,
    )


def parse_datetime(content: str) -> Optional[datetime]:
    match = _DATE_TIME_RE.search(content)
    if not match:
        return None

    raw = match.group(1).strip()
    for fmt in _TIME_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def extract_spot_letter(spot_folder: str, filename: str) -> Optional[str]:
    for text in (spot_folder or "", filename or ""):
        match = _SPOT_LETTER_RE.search(text)
        if match:
            token = match.group(1) or match.group(2) or match.group(3)
            if token:
                return token.upper()
    return None


def _extract_um_value(filename: str) -> str:
    match = re.search(r"(\d+)um", filename.lower())
    return f"{match.group(1)}um" if match else "None"


def _extract_metal_from_path(filepath: str) -> str:
    for part in reversed(Path(filepath).parts):
        if _METAL_DIR_RE.fullmatch(part):
            return part
    return "Unknown"


def _extract_date_from_path(filepath: str) -> str:
    for part in reversed(Path(filepath).parts):
        if _DATE_DIR_RE.fullmatch(part):
            return part
    return "Unknown"


def _normalize_stem(filename: str) -> str:
    stem = Path(filename).stem
    return _SUFFIX_TAG_RE.sub("", stem).strip()


def _extract_reference_wavenumber(stem: str) -> Optional[int]:
    candidates: list[tuple[int, int]] = []
    for match in _WAVENUMBER_HINT_RE.finditer(stem):
        value = int(match.group(1))
        if 900 <= value <= 3500:
            candidates.append((match.start(), value))
    if not candidates:
        return None
    return candidates[-1][1]


def _extract_compound_name(stem: str) -> str:
    # Strip recognized conditions before underscores split decimal voltage tokens.
    conditionless = _VOLTAGE_TOKEN_RE.sub(" ", _OCV_TOKEN_RE.sub(" ", stem))
    cleaned = conditionless.replace("_", " ")
    tokens = cleaned.split()
    while tokens and tokens[0].isdigit():
        tokens.pop(0)

    compound_tokens = []
    for token in tokens:
        if _INSTRUMENT_HINT_RE.search(token):
            break
        compound_tokens.append(token)

    if not compound_tokens and tokens:
        compound_tokens = [tokens[0]]

    if not compound_tokens:
        return "Unknown"

    compound = " ".join(compound_tokens).strip()
    parts = compound.split()
    if any(part.lower() == "irsac" for part in parts):
        others = [part for part in parts if part.lower() != "irsac"]
        if others:
            return f"IrSAc ({' '.join(others)})"
        return "IrSAc"
    return compound


def parse_metadata(
    filepath: str,
    filename: str,
    voltage_kind: str,
    voltage_label: str,
    is_voltage_applied: bool,
) -> JsonObject:
    lowered = filename.lower()
    nm_match = re.search(r"(\d+)nm", lowered)
    stem = _normalize_stem(filename)
    return {
        "metal_group_path": _extract_metal_from_path(filepath),
        "date_dir": _extract_date_from_path(filepath),
        "nm_value": nm_match.group(1) if nm_match else "None",
        "um_value": _extract_um_value(filename),
        "method": "plate" if "plate" in lowered else ("cell" if "cell" in lowered else "other"),
        "voltage_kind": voltage_kind,
        "voltage_label": voltage_label,
        "voltage_type": "V" if is_voltage_applied else voltage_label,
        "is_voltage_applied": is_voltage_applied,
        "potential_tokens": list(_potential_tokens(Path(filename).stem)),
        "reference_wavenumber_cm1": _extract_reference_wavenumber(stem),
        "sam_compound": _extract_compound_name(stem),
        "filename_stem": stem,
        # P0 provenance fields: metal_group_path is inferred from the directory path
        # and reference_electrode cannot be detected from filename alone.  Both fields
        # remain unconfirmed until the user explicitly confirms them; no code path may
        # auto-confirm or auto-infer either field.
        "reference_electrode": None,
        "unconfirmed_fields": ["metal_group_path", "reference_electrode"],
        "field_sources": {
            "metal_group_path": "directory_path",
            "reference_electrode": "none",
        },
    }


def _split_spectral_columns(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []
    parts = stripped.split()
    if len(parts) == 1 or ("," in parts[0] or ";" in parts[0]):
        for sep in (",", ";"):
            if sep in stripped:
                return [item.strip() for item in stripped.split(sep) if item.strip()]
    return parts


def parse_wavenumber_intensity_with_counts(
    content: str,
) -> Tuple[np.ndarray, np.ndarray, AscParseCounts]:
    """Parse spectral rows and tally why the rejected ones were rejected.

    A line counts as a data row only once its first token parses as a number,
    so instrument header text is ignored rather than reported as malformed.
    """
    wavenumbers = []
    intensities = []
    data_rows = 0
    malformed_rows = 0
    non_finite_rows = 0
    for line in content.splitlines():
        parts = _split_spectral_columns(line)
        if not parts:
            continue
        try:
            wavenumber = float(parts[0])
        except ValueError:
            continue
        if not wavenumbers and len(parts) > 2:
            try:
                float(parts[1])
            except ValueError:
                continue
        data_rows += 1
        if len(parts) < 2:
            malformed_rows += 1
            continue
        try:
            intensity = float(parts[1])
        except ValueError:
            malformed_rows += 1
            continue
        if not np.isfinite(wavenumber) or not np.isfinite(intensity):
            non_finite_rows += 1
            continue
        wavenumbers.append(wavenumber)
        intensities.append(intensity)

    counts = AscParseCounts(
        data_rows=data_rows,
        valid_points=len(wavenumbers),
        malformed_rows=malformed_rows,
        non_finite_rows=non_finite_rows,
    )
    return np.asarray(wavenumbers, dtype=float), np.asarray(intensities, dtype=float), counts


def parse_wavenumber_intensity(content: str) -> Tuple[np.ndarray, np.ndarray]:
    wavenumbers, intensities, _ = parse_wavenumber_intensity_with_counts(content)
    return wavenumbers, intensities


def _unusable_spectrum_message(filepath: str, counts: AscParseCounts) -> str:
    return (
        f"Unusable .asc spectrum: {filepath} "
        f"(usable points: {counts.valid_points}, required: {MIN_SPECTRAL_POINTS}; "
        f"data rows: {counts.data_rows}, malformed rows: {counts.malformed_rows}, "
        f"non-finite rows: {counts.non_finite_rows})"
    )


def load_spectral_record(filepath: str) -> SpectralRecord:
    return load_spectral_record_source(filepath)[0]


def load_spectral_record_source(filepath: str) -> tuple[SpectralRecord, str]:
    """Return the admitted record and the same decoded buffer used to parse it."""
    if Path(filepath).suffix.lower() != ".asc":
        raise ValueError(f"Unsupported spectral file extension; expected .asc: {filepath}")
    filename = os.path.basename(filepath)
    spot_folder = os.path.basename(os.path.dirname(filepath))
    raw_bytes = _read_asc_bytes(filepath)
    content, encoding = _decode_asc_bytes(
        raw_bytes,
        ("utf-8", "cp949", "latin-1"),
        filepath=filepath,
    )
    timestamp = parse_datetime(content)
    voltage, suffix, voltage_kind, voltage_label, is_voltage_applied = extract_voltage_info(filename)
    ocv_folders = [
        str(parent) for parent in reversed(Path(filepath).absolute().parents)
        if parent.name.strip().casefold() == "ocv"
    ]
    if ocv_folders:
        if any(_VOLTAGE_TOKEN_RE.fullmatch(token) for token in _potential_tokens(Path(filename).stem)):
            voltage, suffix, voltage_kind, voltage_label, is_voltage_applied = (
                0.0, 0, "none", "ambiguous", False,
            )
        elif voltage_label != "ambiguous":
            voltage, suffix, voltage_kind, voltage_label, is_voltage_applied = (
                0.0, 0, "ocv", "OCV", False,
            )
    spot_letter = extract_spot_letter(spot_folder, filename)
    wavenumbers, intensities, counts = parse_wavenumber_intensity_with_counts(content)
    if counts.valid_points < MIN_SPECTRAL_POINTS:
        raise MalformedSpectrumError(_unusable_spectrum_message(filepath, counts))
    if np.unique(wavenumbers).size != wavenumbers.size:
        raise MalformedSpectrumError(
            f"Unusable spectrum {filepath!r}: duplicate wavenumbers are not supported."
        )

    metadata = parse_metadata(
        filepath=filepath,
        filename=filename,
        voltage_kind=voltage_kind,
        voltage_label=voltage_label,
        is_voltage_applied=is_voltage_applied,
    )
    metadata["encoding"] = encoding
    if ocv_folders:
        metadata["ocv_folder_markers"] = ocv_folders
    metadata["asc_parse"] = {
        "data_rows": counts.data_rows,
        "valid_points": counts.valid_points,
        "malformed_rows": counts.malformed_rows,
        "non_finite_rows": counts.non_finite_rows,
    }

    record = SpectralRecord(
        filepath=filepath,
        datetime=timestamp,
        voltage=voltage,
        suffix=suffix,
        spot_folder=spot_folder,
        spot_letter=spot_letter,
        wavenumbers=wavenumbers,
        intensities=intensities,
        metadata=metadata,
    )
    record.admission_binding = ProducerAdmissionBinding(
        record_id=filepath,
        raw_bytes_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        raw_byte_length=len(raw_bytes),
        native_content_schema=SPECTRAL_RECORD_CONTENT_SCHEMA,
        native_content_sha256=native_record_content_sha256(record),
    )
    return record, content


def partial_parse_warnings(records: Iterable[SpectralRecord]) -> tuple[str, ...]:
    rows: list[JsonObject] = []
    for record in sorted(records, key=lambda item: item.filepath):
        counts: object = record.metadata.get("asc_parse")
        match counts:
            case None:
                continue
            case {"data_rows": int(data_rows), "valid_points": int(valid_points),
                  "malformed_rows": int(malformed_rows), "non_finite_rows": int(non_finite_rows)} if all(
                      type(value) is int for value in (data_rows, valid_points, malformed_rows, non_finite_rows)
                  ):
                if malformed_rows or non_finite_rows:
                    rows.append({
                        "filepath": record.filepath,
                        "data_rows": data_rows,
                        "valid_points": valid_points,
                        "malformed_rows": malformed_rows,
                        "non_finite_rows": non_finite_rows,
                    })
            case _:
                raise MalformedSpectrumError(f"Invalid ASC row-count metadata: {record.filepath}")
    if not rows:
        return ()
    shown = rows[:3]
    summary = {
        "affected_records": len(rows),
        "shown_records": len(shown),
        "omitted_records": len(rows) - len(shown),
    }
    return (
        "ASC_ROW_LOSS: " + json.dumps(summary, sort_keys=True),
        *("ASC_ROW_LOSS_RECORD: " + json.dumps(row, ensure_ascii=False, sort_keys=True) for row in shown),
    )


def _iter_spectral_filepaths(base_dir: str, suffixes: frozenset[str]) -> Iterable[str]:
    for root, dirnames, files in os.walk(base_dir):
        # Prune subdirectories that are prior run outputs; their contents are
        # never discovered, so they need no ledger entry.
        dirnames[:] = [
            d for d in dirnames
            if not (Path(root) / d / P0_OUTPUT_MARKER).exists()
        ]
        for name in files:
            if Path(name).suffix.lower() in suffixes:
                yield os.path.join(root, name)


def iter_asc_filepaths(base_dir: str) -> Iterable[str]:
    yield from _iter_spectral_filepaths(base_dir, frozenset({".asc"}))


def _load_spectral_record_result(
    path: str,
    *,
    cancel_check: CancelCheck | None = None,
) -> tuple[str, Optional[SpectralRecord], Optional[Exception]]:
    if cancel_check is not None:
        cancel_check()
    try:
        record = load_spectral_record(path)
    except CancelledError:
        raise
    except Exception as exc:
        if cancel_check is not None:
            cancel_check()
        return path, None, exc
    if cancel_check is not None:
        cancel_check()
    return path, record, None


def load_spectral_data(
    base_dir: str,
    max_workers: int = 1,
    *,
    cancel_check: CancelCheck | None = None,
    sif_options: SIFOptions | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> AdmissionResult:
    if cancel_check is not None:
        cancel_check()
    root_resolved = Path(base_dir).resolve()
    if (root_resolved / P0_OUTPUT_MARKER).exists():
        raise OutputFolderError(
            f"The selected directory is a prior run output and cannot be "
            f"re-ingested as source input: {base_dir}"
        )
    filepaths: list[str] = []
    for path in iter_asc_filepaths(base_dir):
        if cancel_check is not None:
            cancel_check()
        filepaths.append(path)
    mixed_intake = bool(filepaths)
    if not filepaths:
        # The GUI and workflow share this intake path.  Convert into a staged
        # cohort only when the selected tree has no ASC files at all.
        from .sif_auto import convert_missing_asc

        convert_missing_asc(base_dir, cancel_check=cancel_check, options=sif_options)
        filepaths.extend(iter_asc_filepaths(base_dir))
    filepaths.sort()

    loaded: list[AdmissionEntry] = []
    skipped: list[AdmissionEntry] = []

    # An ASC and its same-directory, same-stem SIF represent one observation.
    # Mixed trees still need a ledger entry for every SIF without that ASC;
    # otherwise a partial cohort incorrectly reports complete admission.
    asc_keys = {os.path.normcase(str(Path(path).with_suffix(""))) for path in filepaths}
    pending_sources = []
    for path in _iter_spectral_filepaths(base_dir, frozenset({".sif"})) if mixed_intake else ():
        if cancel_check is not None:
            cancel_check()
        if os.path.normcase(str(Path(path).with_suffix(""))) in asc_keys:
            continue
        pending_sources.append(path)
    represented: set[str] = set()
    if pending_sources:
        from .sif_auto import represented_sif_sources

        represented = represented_sif_sources(
            base_dir, pending_sources, filepaths, cancel_check=cancel_check,
        )
    for path in pending_sources:
        if path in represented:
            continue
        candidate_resolved = Path(path).resolve()
        reason = (
            f"out_of_root_link:{candidate_resolved}"
            if not candidate_resolved.is_relative_to(root_resolved)
            else "sif_missing_asc: No paired ASC was found; this SIF has not been admitted. "
            "Verify its calibration-axis unit (nm or Raman shift) and excitation wavelength, "
            "convert it with sers_core.sif_to_asc into a separate output folder, then load "
            "the complete ASC cohort. No calibration unit was inferred."
        )
        skipped.append(AdmissionEntry(filepath=path, reason=reason))

    discovered = tuple(sorted((*filepaths, *(entry.filepath for entry in skipped))))

    # Separate files whose resolved path leaves the root; never open them.
    to_load: list[str] = []
    for path in filepaths:
        candidate_resolved = Path(path).resolve()
        if not candidate_resolved.is_relative_to(root_resolved):
            skipped.append(AdmissionEntry(
                filepath=path,
                reason=f"out_of_root_link:{candidate_resolved}",
            ))
        else:
            to_load.append(path)

    worker_count = max(1, int(max_workers))
    if progress_callback is not None:
        progress_callback("load", 0, len(to_load))
    if worker_count == 1 or len(to_load) < 2:
        for completed, path in enumerate(to_load, 1):
            if cancel_check is not None:
                cancel_check()
            _, record, error = _load_spectral_record_result(
                path,
                cancel_check=cancel_check,
            )
            if cancel_check is not None:
                cancel_check()
            if error is not None:
                skipped.append(AdmissionEntry(filepath=path, reason=str(error)))
            elif record is not None:
                loaded.append(AdmissionEntry(filepath=path, record=record))
            if progress_callback is not None:
                progress_callback("load", completed, len(to_load))
        skipped.sort(key=lambda entry: entry.filepath)
        return AdmissionResult(discovered, tuple(loaded), tuple(skipped))

    executor = ThreadPoolExecutor(max_workers=worker_count)
    futures = []
    try:
        for path in to_load:
            if cancel_check is not None:
                cancel_check()
            futures.append(
                executor.submit(
                    _load_spectral_record_result,
                    path,
                    cancel_check=cancel_check,
                )
            )
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    try:
        for completed, future in enumerate(futures, 1):
            if cancel_check is not None:
                cancel_check()
            path, record, error = future.result()
            if cancel_check is not None:
                cancel_check()
            if error is not None:
                skipped.append(AdmissionEntry(filepath=path, reason=str(error)))
            elif record is not None:
                loaded.append(AdmissionEntry(filepath=path, record=record))
            if progress_callback is not None:
                progress_callback("load", completed, len(to_load))
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    skipped.sort(key=lambda entry: entry.filepath)
    return AdmissionResult(discovered, tuple(loaded), tuple(skipped))
