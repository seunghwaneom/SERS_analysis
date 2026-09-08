"""Shared publication plotting selection, identity, and styling."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import assert_never

from matplotlib.figure import Figure

from .nir_publication_quantity_types import PublicationComponent
from .nir_publication_result import (
    PublicationComponentResult,
    PublicationFitVariant,
    PublicationQuantificationResult,
    PublicationRecordRegionResult,
)
from .types import FitResult
from .visuals import VisualStyle


@dataclass(frozen=True, slots=True)
class RecordGroup:
    cohort_id: str
    region_id: str
    records: tuple[PublicationRecordRegionResult, ...]

    @property
    def scope_id(self) -> str:
        return f"cohort:{self.cohort_id}:region:{self.region_id}"


@dataclass(frozen=True, slots=True)
class PublishedComponentView:
    record: PublicationRecordRegionResult
    variant: PublicationFitVariant
    component: PublicationComponentResult
    quantity: PublicationComponent
    fit: FitResult


def record_groups(
    result: PublicationQuantificationResult,
) -> tuple[RecordGroup, ...]:
    grouped: dict[
        tuple[str, str],
        list[PublicationRecordRegionResult],
    ] = {}
    for record in result.records:
        key = (record.cohort_id, record.region.region_id)
        grouped.setdefault(key, []).append(record)
    return tuple(
        RecordGroup(cohort_id, region_id, tuple(sorted(records, key=lambda record: (not has_applied_potential(record), record.identity.potential_value_v if has_applied_potential(record) else 0.0, record.record_id))))
        for (cohort_id, region_id), records in sorted(grouped.items())
    )


def published_variant(
    record: PublicationRecordRegionResult,
) -> PublicationFitVariant | None:
    if record.published_variant_id is None:
        return None
    return next(
        (
            variant
            for variant in record.variants
            if variant.variant_id == record.published_variant_id
        ),
        None,
    )


def diagnostic_variant(
    record: PublicationRecordRegionResult,
) -> PublicationFitVariant | None:
    selected = next(
        (
            variant
            for variant in record.variants
            if variant.role == "selected_candidate"
            and variant.fit is not None
        ),
        None,
    )
    if selected is not None:
        return selected
    return next(
        (variant for variant in record.variants if variant.fit is not None),
        None,
    )


def published_components(
    record: PublicationRecordRegionResult,
) -> tuple[PublishedComponentView, ...]:
    variant = published_variant(record)
    if variant is None or variant.fit is None or variant.quantities is None:
        return ()
    views: list[PublishedComponentView] = []
    for component in variant.components:
        match component.validity.status:
            case "supported":
                index = component.quantity_index
                views.append(
                    PublishedComponentView(
                        record,
                        variant,
                        component,
                        variant.quantities.components[index],
                        variant.fit,
                    )
                )
            case "withheld" | "unavailable":
                continue
            case unreachable:
                assert_never(unreachable)
    return tuple(views)


def has_applied_potential(record: PublicationRecordRegionResult) -> bool:
    potential = record.identity.potential_value_v
    return record.identity.potential_kind == "applied" and potential is not None and isfinite(potential)


def compact_record_label(
    record: PublicationRecordRegionResult,
) -> str:
    identity = record.identity
    return (
        f"spot {identity.physical_spot} scan {identity.repeated_scan}"
        f" / {identity.potential_label}"
    )


def configure_figure(
    figure: Figure,
    style: VisualStyle,
    figure_gid: str,
) -> None:
    figure.set_gid(figure_gid)
    figure.patch.set_facecolor(style.background)
    for axis in figure.axes:
        axis.set_facecolor(style.axes_background)
        axis.tick_params(colors=style.text, labelsize=style.tick_size)
        axis.xaxis.label.set_color(style.text)
        axis.yaxis.label.set_color(style.text)
        axis.title.set_color(style.text)
        axis.grid(color=style.grid, alpha=style.grid_alpha, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(style.edge)
