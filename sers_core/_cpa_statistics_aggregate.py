"""Complete-denominator equal-SPOT aggregation for retained CPA scalars."""
from __future__ import annotations

from collections.abc import Mapping
import math

from ._cpa_evidence_schema import JsonValue
from ._cpa_statistics_types import ModelScope, ScalarEvidence, StatisticsSelection, fail
from .batch_plan import FrozenBatchPlan
from .types import canonical_sha256

MetricKey = tuple[ModelScope, str, int | None]


def _scope_payload(scope: ModelScope) -> dict[str, JsonValue]:
    return {
        "band": scope.band,
        "model_family": scope.family,
        "component_count": scope.component_count,
        "primary_fit_roi_cm1": list(scope.roi_cm1),
        "processing_contract": scope.processing_contract,
        "likelihood": scope.likelihood,
        "fit_strategy": scope.fit_strategy,
    }


def _metric_order(key: MetricKey) -> str:
    scope, observable, component_index = key
    return canonical_sha256({
        **_scope_payload(scope),
        "observable": observable,
        "component_index": component_index,
    })


def _selection_block_reason(selection: StatisticsSelection) -> str | None:
    if selection.compatible:
        return None
    if any("metadata" in reason for reason in selection.reasons):
        return "incompatible_acquisition_metadata"
    return "incompatible_acquisition_scope"


def aggregate_statistics(
    plan: FrozenBatchPlan,
    selection: StatisticsSelection,
    scalars: tuple[ScalarEvidence, ...],
) -> tuple[JsonValue, ...]:
    selected_targets = {item.target_id for item in selection.selected}
    scalar_index: dict[tuple[str, MetricKey], ScalarEvidence] = {}
    keys: set[MetricKey] = set()
    for scalar in scalars:
        if scalar.target_id not in selected_targets:
            continue
        key = (scalar.scope, scalar.observable, scalar.component_index)
        indexed = (scalar.target_id, key)
        if indexed in scalar_index:
            fail(f"Duplicate retained scalar scope for {scalar.target_id}")
        scalar_index[indexed] = scalar
        keys.add(key)
    plan_entries = {entry.target_id: entry for entry in plan.records}
    conditions = sorted(
        {item.condition for item in selection.selected if item.condition is not None},
        key=lambda item: (item[0], item[1], item[2]),
    )
    rows: list[JsonValue] = []
    blocked = _selection_block_reason(selection)
    for key in sorted(keys, key=_metric_order):
        scope, observable, component_index = key
        for condition in conditions:
            expected = tuple(
                item for item in selection.selected
                if item.condition == condition
                and any(band.band == scope.band for band in plan_entries[item.target_id].bands)
            )
            expected_ids = tuple(item.target_id for item in expected)
            replicate_counts = tuple(
                sum(item.spot_id == spot for item in expected)
                for spot in selection.selected_spot_ids
            )
            values: list[float | None] = []
            details: list[JsonValue] = []
            contributing_ids: list[str] = []
            for item in expected:
                scalar = scalar_index.get((item.target_id, key))
                value = scalar.value if scalar is not None else None
                usable = scalar is not None and scalar.eligible and value is not None
                if usable:
                    contributing_ids.append(item.target_id)
                values.append(value if usable else None)
                entry = plan_entries[item.target_id]
                band = next(unit for unit in entry.bands if unit.band == scope.band)
                details.append({
                    "target_id": item.target_id,
                    "qualified_spot_id": item.spot_id,
                    "status": band.status,
                    "status_reason": band.reason,
                    "value": value,
                    "usable": usable,
                    "evidence_reason": None if scalar is None else scalar.reason,
                })
            spot_means: list[float | None] = []
            contributing_spots: list[str] = []
            for spot in selection.selected_spot_ids:
                indexes = [index for index, item in enumerate(expected) if item.spot_id == spot]
                spot_values = [values[index] for index in indexes]
                complete = bool(indexes) and all(value is not None for value in spot_values)
                if complete:
                    mean = math.fsum(value for value in spot_values if value is not None) / len(spot_values)
                    spot_means.append(mean)
                    contributing_spots.append(spot)
                else:
                    spot_means.append(None)
            reason = blocked
            if reason is None and scope.component_count > 1 and component_index is not None \
                    and len(selection.selected_spot_ids) > 1:
                reason = "component_identity_not_established_across_spots"
            if reason is None and any(count == 0 for count in replicate_counts):
                reason = "incomplete_selected_spot_coverage"
            if reason is None and len(contributing_ids) != len(expected_ids):
                reason = "incomplete_selected_record_evidence"
            available = reason is None
            complete_means = [value for value in spot_means if value is not None]
            equal_mean = (
                math.fsum(complete_means) / len(complete_means)
                if available else None
            )
            if available and len(complete_means) >= 2:
                sample_sd = math.sqrt(
                    math.fsum((value - equal_mean) ** 2 for value in complete_means)
                    / (len(complete_means) - 1)
                )
                sample_sd_reason = None
            elif available:
                sample_sd = None
                sample_sd_reason = "single_spot_sd_unavailable"
            else:
                sample_sd = None
                sample_sd_reason = "aggregate_unavailable"
            rows.append({
                **_scope_payload(scope),
                "observable": observable,
                "component_index": component_index,
                "condition": {
                    "kind": condition[0],
                    "applied": condition[1],
                    "voltage": condition[2],
                },
                "availability": "available" if available else "unavailable",
                "reason": reason,
                "expected_record_count": len(expected_ids),
                "contributing_record_count": len(contributing_ids),
                "expected_target_ids": list(expected_ids),
                "contributing_target_ids": contributing_ids,
                "expected_spot_count": len(selection.selected_spot_ids),
                "contributing_spot_count": len(contributing_spots),
                "selected_spot_ids": list(selection.selected_spot_ids),
                "contributing_spot_ids": contributing_spots,
                "replicate_counts": list(replicate_counts),
                "record_values": values,
                "record_evidence": details,
                "spot_means": spot_means,
                "equal_spot_mean": equal_mean,
                "sample_sd": sample_sd,
                "sample_sd_reason": sample_sd_reason,
                "weighting": "ordinary_replicate_mean_then_equal_spot_mean",
            })
    return tuple(rows)
