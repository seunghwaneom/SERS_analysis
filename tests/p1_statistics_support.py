from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from sers_core._cpa_evidence_schema import JsonValue
from sers_core.batch_plan import (
    BandLedgerEntry,
    BatchExclusion,
    BatchPlanSource,
    FrozenBatchPlan,
    freeze_batch_plan,
)
from sers_core.frozen_export import BandResultPayload, make_band_result_payload
from sers_core.spot_summary import _PUBLICATION_SHARED_KEYS, _SHARED_KEYS
from sers_core.types import FrozenJsonMap, SpectralRecord
from tests.p1_support import scalar_hierarchy_fixture


@dataclass(frozen=True, slots=True)
class StatisticsCase:
    plan: FrozenBatchPlan
    records: tuple[SpectralRecord, ...]
    band_results: tuple[tuple[str, str, BandResultPayload | None], ...]


@dataclass(frozen=True, slots=True)
class PlanFixtureSpec:
    bands: tuple[str, ...]
    exclusions: tuple[BatchExclusion, ...]


class StatisticsResult(Protocol):
    @property
    def payload(self) -> FrozenJsonMap: ...


@dataclass(frozen=True, slots=True)
class CCModelSpec:
    family: str
    component_count: int
    centers: tuple[float, ...]
    bounds_cm1: tuple[float, float] = (1930.0, 2100.0)
    baseline_degree: int = 1
    likelihood: str = "gaussian_counts"
    eligible: bool = True
    run_kind: str = "primary"


def plain(value: JsonValue) -> JsonValue:
    if isinstance(value, tuple):
        if value and all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            for item in value
        ):
            return {key: plain(item) for key, item in value}
        return [plain(item) for item in value]
    return value


def _comparable(records: tuple[SpectralRecord, ...]) -> tuple[SpectralRecord, ...]:
    reference = records[0].metadata
    for record in records:
        metadata = dict(record.metadata)
        for key in dict.fromkeys((*_SHARED_KEYS, *_PUBLICATION_SHARED_KEYS)):
            metadata[key] = reference.get(key)
        record.metadata = metadata
    return records


def _sources(records: tuple[SpectralRecord, ...]) -> tuple[BatchPlanSource, ...]:
    return tuple(
        BatchPlanSource(
            source_path=record.filepath,
            permitted_unconfirmed=True,
            unconfirmed_fields=tuple(record.metadata.get("unconfirmed_fields", ())),
            metadata=record.metadata,
        )
        for record in records
    )


def _freeze(
    records: tuple[SpectralRecord, ...],
    spec: PlanFixtureSpec,
    settings: Mapping[str, JsonValue],
) -> FrozenBatchPlan:
    return freeze_batch_plan(
        sources=_sources(records),
        settings_sha256="5" * 64,
        seed=47,
        revision="p1-statistics-test/v1",
        approvals={"source": True, "candidate_model": True, "review": True, "roles": True},
        unconfirmed_analysis_permitted=True,
        bands=spec.bands,
        settings=settings,
        staged_plan_sha256="6" * 64 if "CN" in spec.bands else None,
        exclusions=spec.exclusions,
    )


def statistics_plan(
    records: tuple[SpectralRecord, ...],
    *,
    bands: tuple[str, ...] = ("CC",),
    exclusions: tuple[BatchExclusion, ...] = (),
) -> FrozenBatchPlan:
    from sers_core.cpa_statistics import cpa_statistics_plan_settings

    spec = PlanFixtureSpec(bands, exclusions)
    seed = _freeze(records, spec, {
        "fixture": "statistics",
        "source_admission": {
            "discovered_count": len(records) + len(exclusions),
            "admitted_count": len(records),
            "excluded_count": len(exclusions),
            "exclusions_acknowledged": True,
        },
    })
    settings = cpa_statistics_plan_settings(seed, records)
    return _freeze(records, spec, settings)


def complete_plan(plan: FrozenBatchPlan) -> FrozenBatchPlan:
    return replace(plan, records=tuple(
        replace(
            entry,
            status="completed_eligible",
            reason=None,
            bands=tuple(BandLedgerEntry(band.band, "completed_eligible") for band in entry.bands),
            global_eligible=True,
            exportable=True,
        )
        for entry in plan.records
    ))


def scalar_case(
    root: Path,
    *,
    exclusions: tuple[BatchExclusion, ...] = (),
    status_overrides: dict[tuple[int, str], tuple[str, str | None]] | None = None,
) -> StatisticsCase:
    fixture = scalar_hierarchy_fixture(root)
    records = _comparable(fixture.records)
    plan = statistics_plan(records, exclusions=exclusions)
    payloads = {
        str(Path(record.filepath).resolve()).casefold(): payload
        for record, (_, _, payload) in zip(records, fixture.band_results, strict=True)
    }
    overrides = status_overrides or {}
    ledger = []
    results: list[tuple[str, str, BandResultPayload | None]] = []
    by_path = {
        str(Path(record.filepath).resolve()).casefold(): index
        for index, record in enumerate(records)
    }
    for entry in plan.records:
        index = by_path[entry.source_path.casefold()]
        status, reason = overrides.get((index, "CC"), ("completed_eligible", None))
        payload = payloads[entry.source_path.casefold()] if status.startswith("completed_") else None
        band = BandLedgerEntry("CC", status, reason)
        ledger.append(replace(
            entry,
            status=status,
            reason=reason,
            bands=(band,),
            global_eligible=status.startswith("completed_"),
            exportable=status == "completed_eligible",
        ))
        results.append((entry.target_id, "CC", payload))
    return StatisticsCase(replace(plan, records=tuple(ledger)), records, tuple(results))


def cc_payload(record: SpectralRecord, specs: tuple[CCModelSpec, ...]) -> BandResultPayload:
    fits = []
    sensitivity = []
    for spec in specs:
        widths = [18.84] * spec.component_count
        heights = [1.0] * spec.component_count
        areas = [20.0] * spec.component_count
        fit = {
            "choice": {
                "family": spec.family,
                "component_count": spec.component_count,
                "key": f"{spec.family}/{spec.component_count}",
            },
            "run_kind": spec.run_kind,
            "bounds_cm1": list(spec.bounds_cm1),
            "baseline_degree": spec.baseline_degree,
            "likelihood": spec.likelihood,
            "eligible": spec.eligible,
            "success": True,
            "flags": [],
            "centers_cm1": list(spec.centers),
            "fwhm_cm1": widths,
            "heights_counts": heights,
            "component_areas": areas,
            "band_area": float(sum(areas)),
            "band_centroid_cm1": float(np.mean(spec.centers)),
            "component_labels": [f"branch-{index + 1}" for index in range(spec.component_count)],
            "component_identity_status": "tracked_post_fit",
        }
        (fits if spec.run_kind == "primary" else sensitivity).append(fit)
    x = np.asarray(record.wavenumbers, dtype=float)
    y = np.asarray(record.intensities, dtype=float)
    return make_band_result_payload(
        x=x,
        raw_y=y,
        fitted_y=y,
        components=(np.zeros_like(x),),
        residuals=np.zeros_like(x),
        model_evidence={"fits": fits, "sensitivity_fits": sensitivity},
        provenance={"origin": "fixed_retained_scalar_evidence"},
    )


def with_cc_payloads(
    case: StatisticsCase,
    specs_by_record: tuple[tuple[CCModelSpec, ...], ...],
) -> StatisticsCase:
    records_by_path = {
        str(Path(record.filepath).resolve()).casefold(): record for record in case.records
    }
    specs_by_path = {
        str(Path(record.filepath).resolve()).casefold(): specs
        for record, specs in zip(case.records, specs_by_record, strict=True)
    }
    results = tuple(
        (
            entry.target_id,
            "CC",
            cc_payload(
                records_by_path[entry.source_path.casefold()],
                specs_by_path[entry.source_path.casefold()],
            ),
        )
        for entry in case.plan.records
    )
    return replace(case, band_results=results)


def summaries(
    result: StatisticsResult,
    observable: str,
) -> list[Mapping[str, JsonValue]]:
    payload = plain(result.payload)
    if not isinstance(payload, Mapping):
        raise AssertionError("statistics payload is not an object")
    raw_rows = payload["summaries"]
    if not isinstance(raw_rows, list):
        raise AssertionError("statistics summaries are not an array")
    rows = [row for row in raw_rows if isinstance(row, Mapping)]
    return [row for row in rows if row["observable"] == observable]
