"""Source-free per-band validation for checkpoint numerical units."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

from ._cpa_evidence_schema import (
    JsonValue,
    _bool,
    _closed,
    _fail,
    _finite,
    _plain_frozen,
)
from .batch_plan import RecordLedgerEntry
from .cpa_band import BandModelFit, native_band_input_sha256
from .cpa_batch_evidence import (
    CPAExecutionSpec,
    CompletedCPAUnit,
    decode_cc_result,
)
from .types import (
    canonical_json_bytes,
)
from ._cpa_checkpoint_schema import digest, text


@dataclass(frozen=True, slots=True)
class UnitRecordBinding:
    target_id: str
    ledger: RecordLedgerEntry
    dependency: Mapping[str, JsonValue]
    acquisition: Mapping[str, JsonValue]
    cc_input: JsonValue


def _lexical(path: str) -> str:
    return path.replace("\\", "/").casefold()


def _parent(path: str) -> str:
    normalized = path.replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[0] if "/" in normalized else ""


def _basename(path: str) -> str:
    normalized = path.replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[-1]


def _metadata_text(
    metadata: Mapping[str, JsonValue],
    name: str,
) -> str | None:
    value = metadata.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        _fail(f"unit.metadata.{name}", "must be a string when present")
    return value


def _metadata(binding: UnitRecordBinding) -> Mapping[str, JsonValue]:
    value = binding.dependency["metadata"]
    if not isinstance(value, Mapping):
        _fail("unit.dependency.metadata", "must be an object")
    return value


def _metal(
    metadata: Mapping[str, JsonValue],
    source_path: str,
) -> str:
    value = _metadata_text(metadata, "metal_group_path")
    if value is None:
        value = _metadata_text(metadata, "metal_group")
    if value is not None and value:
        return value
    for part in source_path.replace("\\", "/").split("/"):
        if part.casefold() in {"au", "ag"}:
            return part
    return "unknown"


def _spot(
    acquisition: Mapping[str, JsonValue],
    source_path: str,
) -> str:
    value = text(acquisition["spot_folder"], "unit.acquisition.spot_folder")
    return value or _basename(_parent(source_path))


def _fit_input(
    fit: BandModelFit,
    expected_length: int,
    expected_sha256: str,
    location: str,
) -> None:
    if (
        len(fit.x) != expected_length
        or len(fit.raw_y) != expected_length
        or native_band_input_sha256(fit.x, fit.raw_y) != expected_sha256
    ):
        _fail(location, "retained arrays differ from the bound input")


def validate_cc_unit(
    unit: CompletedCPAUnit,
    spec: CPAExecutionSpec,
    binding: UnitRecordBinding,
) -> None:
    result = decode_cc_result(unit.evidence_json)
    effective = _plain_frozen(spec.effective_settings)
    settings = effective["cc_settings"]
    if canonical_json_bytes(asdict(result.settings)) != canonical_json_bytes(settings):
        _fail("CC evidence.settings", "differs from the execution specification")
    acquisition = binding.acquisition
    metadata = _metadata(binding)
    source_path = text(
        acquisition["source_path"],
        "CC acquisition.source_path",
    )
    voltage = _finite(acquisition["voltage"], "CC acquisition.voltage")
    applied = _bool(
        acquisition["is_voltage_applied"],
        "CC acquisition.is_voltage_applied",
    )
    label = _metadata_text(metadata, "voltage_label")
    expected_label = label if label is not None else (
        f"{voltage:g} V" if applied else "OCV"
    )
    if (
        _lexical(result.filepath) != _lexical(source_path)
        or result.voltage != voltage
        or result.is_voltage_applied != applied
        or result.voltage_label != expected_label
        or result.metal != _metal(metadata, source_path)
        or result.spot != _spot(acquisition, source_path)
    ):
        _fail("CC evidence.acquisition", "differs from the frozen acquisition")
    cc_input = _closed(binding.cc_input, "CC input", {
        "native_sha256", "primary_sha256", "primary_length",
        "narrow_sha256", "narrow_length",
    })
    native_sha = digest(cc_input["native_sha256"], "CC input.native_sha256")
    primary_sha = digest(cc_input["primary_sha256"], "CC input.primary_sha256")
    primary_length = _positive_length(
        cc_input["primary_length"],
        "CC input.primary_length",
    )
    if result.input_sha256 != native_sha:
        _fail("CC evidence.input_sha256", "differs from the complete native input")
    if result.status == "failed" or not any(fit.success for fit in result.fits):
        _fail("CC evidence.fits", "requires at least one successful primary fit")
    for index, fit in enumerate(result.fits):
        _fit_input(fit, primary_length, primary_sha, f"CC evidence.fits[{index}]")
    if not result.settings.check_sensitivity:
        if (
            cc_input["narrow_sha256"] is not None
            or cc_input["narrow_length"] is not None
            or result.sensitivity_fits
        ):
            _fail("CC sensitivity", "must be absent when sensitivity is disabled")
        return
    narrow_sha = digest(cc_input["narrow_sha256"], "CC input.narrow_sha256")
    narrow_length = _positive_length(
        cc_input["narrow_length"],
        "CC input.narrow_length",
    )
    narrow_bounds = (
        max(result.settings.bounds_cm1[0], 1940.0),
        min(result.settings.bounds_cm1[1], 2090.0),
    )
    for index, fit in enumerate(result.sensitivity_fits):
        if index % 2 == 0:
            if fit.bounds_cm1 != narrow_bounds or fit.baseline_degree != 1:
                _fail("CC sensitivity", "narrow fit policy differs")
            _fit_input(fit, narrow_length, narrow_sha, "CC sensitivity.narrow")
        else:
            if (
                fit.bounds_cm1 != result.settings.bounds_cm1
                or fit.baseline_degree != 2
            ):
                _fail("CC sensitivity", "quadratic fit policy differs")
            _fit_input(fit, primary_length, primary_sha, "CC sensitivity.primary")


def _positive_length(value: JsonValue, location: str) -> int:
    if type(value) is not int or value < 1:
        _fail(location, "must be a positive integer")
    return value
