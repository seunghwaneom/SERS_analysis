"""Retained-evidence descriptive statistics for frozen CPA batches."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from ._cpa_evidence_schema import JsonValue, _frozen_map
from ._cpa_statistics_aggregate import aggregate_statistics
from ._cpa_statistics_bindings import (
    acquisition_bindings_for_plan,
    cpa_statistics_plan_settings,
    validate_acquisition_bindings,
)
from ._cpa_statistics_models import collect_statistics_units
from ._cpa_statistics_scope import select_statistics_records
from ._cpa_statistics_types import CPAStatisticsError, StatisticsSelection, fail
from .batch_plan import FrozenBatchPlan
from .frozen_export import BandResultPayload
from .types import FrozenJsonMap, SpectralRecord, canonical_sha256, freeze_json_mapping

_SCHEMA: Final = "sers-cpa-batch-statistics/v1"
_STATUSES: Final = (
    "not_run",
    "running",
    "completed_eligible",
    "completed_review_required",
    "failed",
    "cancelled",
)


@dataclass(frozen=True, slots=True)
class CPABatchStatistics:
    schema_version: str
    payload: FrozenJsonMap
    statistics_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != _SCHEMA:
            fail(f"Unsupported CPA statistics schema: {self.schema_version}")
        payload = _frozen_map(self.payload, "CPABatchStatistics.payload")
        object.__setattr__(self, "payload", payload)
        if canonical_sha256(payload) != self.statistics_sha256:
            fail("statistics_sha256 does not bind the complete canonical payload")


def _counts(
    plan: FrozenBatchPlan,
    selection: StatisticsSelection,
    settings: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    admission = settings["source_admission"]
    if not isinstance(admission, Mapping):
        fail("Validated source_admission is not an object")
    by_band = {
        band: sum(unit.band == band for entry in plan.records for unit in entry.bands)
        for band in plan.selected_bands
    }
    by_status = {
        status: sum(unit.status == status for entry in plan.records for unit in entry.bands)
        for status in _STATUSES
    }
    by_band_status = {
        band: {
            status: sum(
                unit.band == band and unit.status == status
                for entry in plan.records
                for unit in entry.bands
            )
            for status in _STATUSES
        }
        for band in plan.selected_bands
    }
    conditions = {
        item.condition for item in selection.selected if item.condition is not None
    }
    return {
        "discovered_records": admission["discovered_count"],
        "discovered_records_reason": admission.get("discovered_count_reason"),
        "admitted_records": admission["admitted_count"],
        "admitted_records_reason": admission.get("admitted_count_reason"),
        "intake_excluded_records": admission["excluded_count"],
        "intake_excluded_records_reason": admission.get("excluded_count_reason"),
        "exclusions_acknowledged": admission["exclusions_acknowledged"],
        "exclusions_acknowledged_reason": admission.get(
            "exclusions_acknowledged_reason"
        ),
        "intake_exclusion_ledger_records": len(plan.exclusions),
        "selected_records": len(selection.selected),
        "selected_spots": len(selection.selected_spot_ids),
        "conditions": len(conditions),
        "record_band_units": sum(len(entry.bands) for entry in plan.records),
        "by_band": by_band,
        "by_status": by_status,
        "by_band_status": by_band_status,
        "n_electrodes": selection.n_electrodes,
        "n_electrodes_reason": selection.n_electrodes_reason,
        "native_points_are_acquisitions": False,
        "independent_results_view_means": "independently_inspectable_results_not_electrodes",
    }


def summarize_cpa_batch(
    plan: FrozenBatchPlan,
    band_results: tuple[tuple[str, str, BandResultPayload | None], ...],
    *,
    records: tuple[SpectralRecord, ...],
    selected_spot_ids: tuple[str, ...] | None = None,
) -> CPABatchStatistics:
    """Summarize one frozen CPA ledger using only retained source-bound evidence."""
    if not isinstance(plan, FrozenBatchPlan):
        fail("plan must be a FrozenBatchPlan")
    if not isinstance(records, tuple):
        fail("records must be the retained acquisition tuple")
    if not isinstance(band_results, tuple):
        fail("band_results must be the retained result tuple")
    bound, settings = validate_acquisition_bindings(plan, records)
    selection = select_statistics_records(plan, bound, selected_spot_ids)
    units, scalars = collect_statistics_units(plan, bound, band_results)
    summaries = aggregate_statistics(plan, selection, scalars)
    bindings = settings["acquisition_bindings"]
    cohorts = sorted({item.cohort_id for item in selection.selected})
    dependencies = {
        "plan_id": plan.plan_id,
        "source_manifest_sha256": plan.source_manifest_sha256,
        "settings_sha256": plan.settings_sha256,
        "result_sha256": plan.result_sha256,
        "run_spec_sha256": plan.run_spec_sha256,
        "staged_plan_sha256": plan.staged_plan_sha256,
        "acquisition_bindings_sha256": canonical_sha256(bindings),
        "result_payloads": [
            {
                "target_id": target_id,
                "band": band,
                "payload_sha256": None if payload is None else canonical_sha256(payload.as_dict()),
            }
            for target_id, band, payload in band_results
        ],
    }
    payload = freeze_json_mapping({
        "schema_version": _SCHEMA,
        "dependencies": dependencies,
        "counts": _counts(plan, selection, settings),
        "units": list(units),
        "intake_exclusions": [
            {"source_path": item.source_path, "reason": item.reason}
            for item in plan.exclusions
        ],
        "selection": {
            "selected_spot_ids": list(selection.selected_spot_ids),
            "excluded_spot_ids": list(selection.excluded_spot_ids),
            "cohort_id": cohorts[0] if len(cohorts) == 1 else None,
            "cohort_ids": cohorts,
            "compatible": selection.compatible,
            "reasons": list(selection.reasons),
            "acquisition_comparability_sha256": selection.comparability_sha256,
            "unverified_metadata": list(selection.unverified_metadata),
            "auto_split_performed": False,
        },
        "summaries": list(summaries),
    })
    return CPABatchStatistics(_SCHEMA, payload, canonical_sha256(payload))


__all__ = (
    "CPAStatisticsError",
    "CPABatchStatistics",
    "acquisition_bindings_for_plan",
    "cpa_statistics_plan_settings",
    "summarize_cpa_batch",
)
