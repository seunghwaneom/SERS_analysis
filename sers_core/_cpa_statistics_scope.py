"""Selection and comparability policy for retained CPA statistics."""
from __future__ import annotations

from ._cpa_evidence_schema import JsonValue
from ._cpa_statistics_types import BoundRecord, StatisticsSelection, fail
from .batch_plan import FrozenBatchPlan
from .spot_summary import (
    _PUBLICATION_SHARED_KEYS,
    _SHARED_KEYS,
    _UNVERIFIED_KEYS,
    _metadata_value,
)
from .types import canonical_sha256


def _ordered_spots(bound: tuple[BoundRecord, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.spot_id for item in bound))


def _metadata_reasons(
    selected: tuple[BoundRecord, ...],
) -> tuple[tuple[str, ...], dict[str, list[str]]]:
    reasons: list[str] = []
    metadata_hashes: dict[str, list[str]] = {}
    for key in dict.fromkeys((*_SHARED_KEYS, *_PUBLICATION_SHARED_KEYS)):
        values = []
        conflict = False
        for item in selected:
            try:
                values.append(canonical_sha256(_metadata_value(item.record, key)))
            except ValueError:
                conflict = True
                values.append("direct_publication_conflict")
        distinct = sorted(set(values))
        metadata_hashes[key] = distinct
        if conflict:
            reasons.append(f"conflicting_direct_publication_metadata:{key}")
        elif len(distinct) > 1:
            reasons.append(f"conflicting_acquisition_metadata:{key}")
    return tuple(reasons), metadata_hashes


def _unverified(
    plan: FrozenBatchPlan,
    selected: tuple[BoundRecord, ...],
) -> tuple[JsonValue, ...]:
    rows: list[JsonValue] = []
    records = {item.target_id: item.record for item in selected}
    for entry in plan.records:
        if entry.target_id not in records:
            continue
        record = records[entry.target_id]
        missing = []
        for key in _UNVERIFIED_KEYS:
            try:
                value = _metadata_value(record, key)
            except ValueError:
                continue
            if value is None or (
                isinstance(value, str) and value in ("", "Unknown", "None")
            ):
                missing.append(key)
        fields = tuple(dict.fromkeys((*entry.unconfirmed_fields, *missing)))
        if not fields:
            continue
        rows.append({
            "target_id": entry.target_id,
            "fields": list(fields),
            "permitted_unconfirmed": entry.permitted_unconfirmed,
            "field_sources": record.metadata.get("field_sources"),
        })
    return tuple(rows)


def _electrode_count(
    selected: tuple[BoundRecord, ...],
    plan: FrozenBatchPlan,
) -> tuple[int | None, str | None]:
    entries = {entry.target_id: entry for entry in plan.records}
    values = []
    for item in selected:
        entry = entries[item.target_id]
        if "electrode_id" in entry.unconfirmed_fields:
            return None, "electrode_identity_not_confirmed"
        try:
            value = _metadata_value(item.record, "electrode_id")
        except ValueError:
            return None, "electrode_identity_not_confirmed"
        if value is None or (
            isinstance(value, str) and value in ("", "Unknown", "None")
        ):
            return None, "electrode_identity_not_confirmed"
        values.append(canonical_sha256(value))
    return len(set(values)), None


def select_statistics_records(
    plan: FrozenBatchPlan,
    bound: tuple[BoundRecord, ...],
    selected_spot_ids: tuple[str, ...] | None,
) -> StatisticsSelection:
    catalogue = _ordered_spots(bound)
    requested = catalogue if selected_spot_ids is None else tuple(selected_spot_ids)
    if (
        not requested
        or any(not isinstance(spot, str) or not spot for spot in requested)
        or len(requested) != len(set(requested))
        or bool(set(requested).difference(catalogue))
    ):
        fail("Select at least one known, unique SPOT")
    requested_set = set(requested)
    ordered = tuple(spot for spot in catalogue if spot in requested_set)
    selected = tuple(item for item in bound if item.spot_id in requested_set)
    excluded = tuple(spot for spot in catalogue if spot not in requested_set)
    reasons: list[str] = []
    cohorts = {item.cohort_id for item in selected}
    if len(cohorts) != 1:
        reasons.append("mixed_acquisition_cohorts")
    if any(
        "spot_combination" in item.record.metadata
        or "spot_summary" in item.record.metadata
        for item in selected
    ):
        reasons.append("synthetic_combined_record_not_acquired")
    if any(item.condition is None for item in selected):
        reasons.append("nonfinite_or_ambiguous_condition")
    metadata_reasons, metadata_hashes = _metadata_reasons(selected)
    reasons.extend(metadata_reasons)
    unverified = _unverified(plan, selected)
    electrode_count, electrode_reason = _electrode_count(selected, plan)
    comparability_sha256 = canonical_sha256({
        "selected_spot_ids": list(ordered),
        "selected_target_ids": [item.target_id for item in selected],
        "cohort_ids": sorted(cohorts),
        "shared_metadata_value_sha256": metadata_hashes,
        "unverified_metadata": list(unverified),
    })
    return StatisticsSelection(
        selected,
        ordered,
        excluded,
        not reasons,
        tuple(reasons),
        comparability_sha256,
        unverified,
        electrode_count,
        electrode_reason,
    )
