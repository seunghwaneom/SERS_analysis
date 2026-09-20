"""Source-I/O-free acquisition bindings for retained CPA statistics."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
import os
from types import MappingProxyType

import numpy as np

from ._cpa_evidence_schema import JsonValue
from ._cpa_statistics_types import BoundRecord, fail
from .batch_plan import FrozenBatchPlan
from .spot_combination import _condition, spot_cohort_id, spot_record_id
from .types import SpectralRecord, canonical_json_bytes, canonical_sha256


def _physical_path(path: str) -> str:
    return os.path.abspath(os.path.normpath(path)).replace("\\", "/").casefold()


def _json_map(value: JsonValue, location: str) -> dict[str, JsonValue]:
    decoded = json.loads(canonical_json_bytes(value))
    if not isinstance(decoded, dict):
        fail(f"{location} must be a JSON object")
    return {str(key): item for key, item in decoded.items()}


def _native_array(values: np.ndarray, location: str) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    if array.ndim != 1 or not np.isfinite(array).all():
        fail(f"{location} must be a finite one-dimensional retained native array")
    return array


def _binding(record: SpectralRecord, target_id: str) -> dict[str, JsonValue]:
    native_x = _native_array(record.wavenumbers, f"{target_id}.wavenumbers")
    native_y = _native_array(record.intensities, f"{target_id}.intensities")
    if native_x.shape != native_y.shape:
        fail(f"{target_id} retained native array shapes differ")
    try:
        kind, applied, voltage = _condition(record)
        condition_reason = None
    except ValueError:
        raw_applied = record.metadata.get("is_voltage_applied")
        raw_kind = record.metadata.get("voltage_kind")
        kind = raw_kind if isinstance(raw_kind, str) else "unknown"
        applied = raw_applied if isinstance(raw_applied, bool) else False
        voltage = float(record.voltage) if np.isfinite(record.voltage) else None
        condition_reason = "nonfinite_or_ambiguous_condition"
    native_xy = np.column_stack((native_x, native_y))
    return {
        "target_id": target_id,
        "source_path": record.filepath,
        "voltage": voltage,
        "voltage_kind": kind,
        "is_voltage_applied": applied,
        "condition_reason": condition_reason,
        "suffix": int(record.suffix),
        "spot_folder": record.spot_folder,
        "spot_letter": record.spot_letter,
        "qualified_spot_id": spot_record_id(record),
        "cohort_id": spot_cohort_id(record),
        "timestamp": record.datetime.isoformat() if record.datetime is not None else None,
        "metadata_sha256": canonical_sha256(record.metadata),
        "native_x_sha256": sha256(native_x.tobytes()).hexdigest(),
        "native_x_shape": list(native_x.shape),
        "native_y_sha256": sha256(native_y.tobytes()).hexdigest(),
        "native_y_shape": list(native_y.shape),
        "native_xy_sha256": sha256(native_xy.astype("<f8", copy=False).tobytes()).hexdigest(),
        "native_xy_shape": list(native_xy.shape),
    }


def acquisition_bindings_for_plan(
    plan: FrozenBatchPlan,
    records: tuple[SpectralRecord, ...],
) -> Mapping[str, JsonValue]:
    """Return ordered target bindings without reading any source path."""
    normalized = tuple(_physical_path(record.filepath) for record in records)
    if len(normalized) != len(set(normalized)):
        fail("Duplicate physical source path in retained acquisition records")
    by_path = dict(zip(normalized, records, strict=True))
    expected_paths = tuple(_physical_path(entry.source_path) for entry in plan.records)
    if set(by_path) != set(expected_paths) or len(records) != len(plan.records):
        fail("Retained acquisition record coverage does not match the frozen plan")
    return MappingProxyType({
        entry.target_id: _binding(by_path[path], entry.target_id)
        for entry, path in zip(plan.records, expected_paths, strict=True)
    })


def _admission_count(
    admission: Mapping[str, JsonValue],
    name: str,
) -> int | None:
    value = admission.get(name)
    reason = admission.get(f"{name}_reason")
    if value is None:
        if not isinstance(reason, str) or not reason.strip():
            fail(f"source_admission.{name} is null without a reason")
        return None
    if type(value) is not int or value < 0:
        fail(f"source_admission.{name} must be a nonnegative integer or null")
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        fail(f"source_admission.{name}_reason must be null or a nonblank string")
    return value


def _validate_source_admission(
    admission: Mapping[str, JsonValue],
    plan: FrozenBatchPlan,
) -> None:
    discovered = _admission_count(admission, "discovered_count")
    admitted = _admission_count(admission, "admitted_count")
    excluded = _admission_count(admission, "excluded_count")
    acknowledged = admission.get("exclusions_acknowledged")
    acknowledgement_reason = admission.get("exclusions_acknowledged_reason")
    if acknowledged is None:
        if not isinstance(acknowledgement_reason, str) or not acknowledgement_reason.strip():
            fail("source_admission.exclusions_acknowledged is null without a reason")
    elif type(acknowledged) is not bool:
        fail("source_admission.exclusions_acknowledged must be boolean or null")
    elif acknowledgement_reason is not None and (
        not isinstance(acknowledgement_reason, str)
        or not acknowledgement_reason.strip()
    ):
        fail(
            "source_admission.exclusions_acknowledged_reason must be null or a nonblank string"
        )
    if admitted is not None and admitted < len(plan.records):
        fail("source_admission.admitted_count cannot be smaller than selected record count")
    if excluded is not None and excluded < len(plan.exclusions):
        fail("source_admission.excluded_count cannot be smaller than the exclusion ledger")
    if discovered is not None and admitted is not None and admitted > discovered:
        fail("source_admission.admitted_count cannot exceed discovered_count")
    if discovered is not None and excluded is not None and excluded > discovered:
        fail("source_admission.excluded_count cannot exceed discovered_count")
    if None not in (discovered, admitted, excluded) \
            and discovered != admitted + excluded:
        fail("source_admission counts must partition discovered_count")


def cpa_statistics_plan_settings(
    plan: FrozenBatchPlan,
    records: tuple[SpectralRecord, ...],
) -> Mapping[str, JsonValue]:
    """Add acquisition bindings while preserving frozen admission provenance.

    Call this on an initial plan, then pass the returned mapping as ``settings``
    when freezing the final plan. Target IDs are source-path identities and remain
    stable across the two freezes. Unknown admission fields stay null and carry
    ``*_reason`` fields rather than being inferred from the selected cohort.
    """
    settings = _json_map(plan.settings, "plan.settings")
    settings["acquisition_bindings"] = acquisition_bindings_for_plan(plan, records)
    if "source_admission" not in settings:
        settings["source_admission"] = {
            "discovered_count": None,
            "discovered_count_reason": "source_admission_not_retained",
            "admitted_count": None,
            "admitted_count_reason": "source_admission_not_retained",
            "excluded_count": None,
            "excluded_count_reason": "source_admission_not_retained",
            "exclusions_acknowledged": None,
            "exclusions_acknowledged_reason": "source_admission_not_retained",
        }
    elif not isinstance(settings["source_admission"], Mapping):
        fail("plan.settings.source_admission must be an object")
    return MappingProxyType(settings)


def validate_acquisition_bindings(
    plan: FrozenBatchPlan,
    records: tuple[SpectralRecord, ...],
) -> tuple[tuple[BoundRecord, ...], Mapping[str, JsonValue]]:
    settings = _json_map(plan.settings, "plan.settings")
    actual_bindings = settings.get("acquisition_bindings")
    admission = settings.get("source_admission")
    if not isinstance(actual_bindings, Mapping):
        fail("plan.settings.acquisition_bindings is required")
    if not isinstance(admission, Mapping):
        fail("plan.settings.source_admission is required")
    _validate_source_admission(admission, plan)
    expected_bindings = acquisition_bindings_for_plan(plan, records)
    if set(actual_bindings) != set(expected_bindings):
        fail("Frozen acquisition binding target coverage is stale")
    records_by_path = {
        _physical_path(record.filepath): record for record in records
    }
    bound = []
    for entry in plan.records:
        record = records_by_path[_physical_path(entry.source_path)]
        expected = expected_bindings[entry.target_id]
        if canonical_sha256(actual_bindings[entry.target_id]) != canonical_sha256(expected):
            fail(f"Stale acquisition binding for {entry.target_id}")
        if canonical_sha256(entry.metadata) != canonical_sha256(record.metadata):
            fail(f"Stale plan metadata acquisition binding for {entry.target_id}")
        try:
            condition = _condition(record)
            condition_reason = None
        except ValueError:
            condition = None
            condition_reason = "nonfinite_or_ambiguous_condition"
        bound.append(BoundRecord(
            entry.target_id,
            record,
            spot_record_id(record),
            spot_cohort_id(record),
            condition,
            condition_reason,
        ))
    return tuple(bound), MappingProxyType(settings)
