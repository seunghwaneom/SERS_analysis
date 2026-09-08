"""Scoped publication-review data derived from the typed numerical aggregate."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final, Literal, assert_never

from sers_core.nir_publication_plot_types import PublicationFigureAsset
from sers_core.nir_publication_result import (
    PublicationFitVariant,
    PublicationQuantificationResult,
    PublicationRecordFailure,
    PublicationRecordRegionResult,
)

PublicationReviewStatus = Literal["supported", "withheld", "failed"]
PublicationReviewKind = Literal["cohort", "region", "record", "variant", "failure"]

FIGURE_GROUPS: Final[tuple[tuple[str, str], ...]] = (
    ("potential-overlays-heatmaps", "Spectra"),
    ("fit-diagnostics", "Fits"),
    ("quantities-vs-potential", "Quantities"),
    ("relative-comparisons", "Comparisons"),
    ("model-baseline-sensitivity", "Sensitivity"),
)
_STATUS_PRIORITY: Final[dict[PublicationReviewStatus, int]] = {
    "supported": 0,
    "withheld": 1,
    "failed": 2,
}


@dataclass(frozen=True, slots=True)
class PublicationReviewScope:
    cohort_id: str
    region_id: str
    record_id: str


@dataclass(frozen=True, slots=True)
class PublicationReviewEntry:
    entry_id: str
    parent_id: str
    kind: PublicationReviewKind
    label: str
    status: PublicationReviewStatus
    reasons: tuple[str, ...]
    scope: PublicationReviewScope | None
    failure: PublicationRecordFailure | None = None


def _comparison_identity(record: PublicationRecordRegionResult) -> tuple[str, ...]:
    identity = record.identity
    return (
        identity.experiment,
        identity.condition,
        identity.molecule,
        identity.date,
        repr(record.region.bounds_cm1),
    )


def scoped_result(
    result: PublicationQuantificationResult,
    scope: PublicationReviewScope,
) -> PublicationQuantificationResult:
    """Retain the selected cohort plus source-compatible comparison cohorts."""
    selected = next(
        record
        for record in result.records
        if record.cohort_id == scope.cohort_id
        and record.region.region_id == scope.region_id
        and record.record_id == scope.record_id
    )
    comparison_identity = _comparison_identity(selected)
    records = tuple(
        record
        for record in result.records
        if (
            record.cohort_id == scope.cohort_id
            and record.region.region_id == scope.region_id
        )
        or _comparison_identity(record) == comparison_identity
    )
    return replace(result, records=records)


def displayed_assets(
    assets: tuple[PublicationFigureAsset, ...],
    scope: PublicationReviewScope,
) -> tuple[PublicationFigureAsset, ...]:
    """Choose one exact asset per group for the selected review scope."""
    selected: list[PublicationFigureAsset] = []
    for group_id, _label in FIGURE_GROUPS:
        candidates = tuple(asset for asset in assets if asset.group_id == group_id)
        if group_id == "relative-comparisons":
            matches = tuple(
                asset
                for asset in candidates
                if scope.cohort_id in asset.cohort_ids
                and scope.region_id in asset.region_ids
            )
        else:
            matches = tuple(
                asset
                for asset in candidates
                if asset.cohort_ids == (scope.cohort_id,)
                and asset.region_ids == (scope.region_id,)
            )
        if matches:
            selected.append(matches[0])
    return tuple(selected)


def release_assets(assets: tuple[PublicationFigureAsset, ...]) -> None:
    """Close only figures owned by one rendered review selection."""
    import matplotlib.pyplot as plt
    from sers_core.plotting import MATPLOTLIB_LOCK

    with MATPLOTLIB_LOCK:
        for asset in assets:
            plt.close(asset.figure)
            asset.figure.clear()


def _variant_status(
    variant: PublicationFitVariant,
) -> tuple[PublicationReviewStatus, tuple[str, ...]]:
    match variant.operational_validity.status:
        case "fit_failed" | "not_attempted":
            return "failed", variant.operational_validity.reasons
        case "fit_succeeded":
            supported = tuple(
                component
                for component in variant.components
                if component.validity.status == "supported"
            )
            if supported:
                return "supported", ()
            reasons = tuple(
                dict.fromkeys(
                    reason
                    for component in variant.components
                    for reason in component.validity.reasons
                )
            )
            return "withheld", reasons or ("no_publication_supported_component",)
        case unreachable:
            assert_never(unreachable)


def _record_status(
    record: PublicationRecordRegionResult,
) -> tuple[PublicationReviewStatus, tuple[str, ...]]:
    if record.published_variant_id is not None:
        return "supported", ()
    variants = tuple(_variant_status(variant) for variant in record.variants)
    if variants and all(status == "failed" for status, _reasons in variants):
        return "failed", tuple(
            dict.fromkeys(reason for _status, reasons in variants for reason in reasons)
        )
    return "withheld", ("no_supported_publication_variant",)


def _group_status(
    children: tuple[tuple[PublicationReviewStatus, tuple[str, ...]], ...],
) -> tuple[PublicationReviewStatus, tuple[str, ...]]:
    status, _reasons = max(children, key=lambda child: _STATUS_PRIORITY[child[0]])
    reasons = tuple(
        dict.fromkeys(
            reason
            for child_status, child_reasons in children
            if child_status == status
            for reason in child_reasons
        )
    )
    return status, reasons


def review_entries(
    result: PublicationQuantificationResult,
) -> tuple[PublicationReviewEntry, ...]:
    """Build the cohort/region/record/variant evidence hierarchy."""
    grouped: dict[str, dict[str, list[tuple[int, PublicationRecordRegionResult]]]] = {}
    for record_index, record in enumerate(result.records):
        grouped.setdefault(record.cohort_id, {}).setdefault(
            record.region.region_id, []
        ).append((record_index, record))

    entries: list[PublicationReviewEntry] = []
    for cohort_index, (cohort_id, regions) in enumerate(grouped.items()):
        cohort_entry = f"cohort:{cohort_index}"
        cohort_children = tuple(
            _record_status(record)
            for records in regions.values()
            for _record_index, record in records
        )
        cohort_status, cohort_reasons = _group_status(cohort_children)
        first_record = next(record for records in regions.values() for _index, record in records)
        entries.append(PublicationReviewEntry(
            cohort_entry, "", "cohort", cohort_id, cohort_status, cohort_reasons,
            PublicationReviewScope(
                first_record.cohort_id,
                first_record.region.region_id,
                first_record.record_id,
            ),
        ))
        for region_index, (region_id, records) in enumerate(regions.items()):
            region_entry = f"region:{cohort_index}:{region_index}"
            region_children = tuple(_record_status(record) for _index, record in records)
            region_status, region_reasons = _group_status(region_children)
            first_region_record = records[0][1]
            entries.append(PublicationReviewEntry(
                region_entry, cohort_entry, "region", region_id,
                region_status, region_reasons,
                PublicationReviewScope(cohort_id, region_id, first_region_record.record_id),
            ))
            for record_index, record in records:
                scope = PublicationReviewScope(cohort_id, region_id, record.record_id)
                record_status, record_reasons = _record_status(record)
                record_entry = f"record:{record_index}"
                entries.append(PublicationReviewEntry(
                    record_entry, region_entry, "record", record.record_id,
                    record_status, record_reasons, scope,
                ))
                for variant_index, variant in enumerate(record.variants):
                    status, reasons = _variant_status(variant)
                    entries.append(PublicationReviewEntry(
                        f"variant:{record_index}:{variant_index}", record_entry,
                        "variant", variant.variant_id, status, reasons, scope,
                    ))
    for failure_index, failure in enumerate(result.failures):
        entries.append(PublicationReviewEntry(
            f"failure:{failure_index}", "", "failure",
            f"{failure.record_id} [{failure.diagnostic_state}]",
            "failed", failure.reasons, None, failure,
        ))
    return tuple(entries)
