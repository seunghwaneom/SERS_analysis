"""Frozen-rule relative comparisons across compatible source cohorts."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from textwrap import fill
from typing import assert_never

from matplotlib.figure import Figure

from .general_sers_publication_types import PublicationRatioCovariance
from .nir_publication_plot_common import (
    PublishedComponentView, configure_figure, published_components, has_applied_potential,
)
from .nir_publication_plot_types import PublicationFigureAsset, PublicationPlotRow
from .nir_publication_result import (
    PublicationQuantificationResult,
    PublicationRecordRegionResult,
)
from .visuals import VisualStyle


@dataclass(frozen=True, slots=True)
class ComparisonScope:
    scope_id: str
    records: tuple[PublicationRecordRegionResult, ...]

    @property
    def cohort_ids(self) -> tuple[str, ...]:
        return tuple(sorted({record.cohort_id for record in self.records}))

    @property
    def region_ids(self) -> tuple[str, ...]:
        return tuple(sorted({record.region.region_id for record in self.records}))


def comparison_scopes(
    result: PublicationQuantificationResult,
) -> tuple[ComparisonScope, ...]:
    grouped: dict[tuple[str, ...], list[PublicationRecordRegionResult]] = {}
    for record in result.records:
        identity = record.identity
        key = (
            identity.experiment,
            identity.condition,
            identity.molecule,
            identity.date,
            repr(record.region.bounds_cm1),
        )
        grouped.setdefault(key, []).append(record)
    return tuple(
        ComparisonScope(f"comparison:{index}", tuple(records))
        for index, (_key, records) in enumerate(sorted(grouped.items()))
    )


def _unsupported_reasons(scope: ComparisonScope) -> tuple[str, ...]:
    reasons: set[str] = set()
    if len(scope.cohort_ids) > 1 and any(
        value.strip().casefold() in {"", "unknown", "not recorded"}
        for record in scope.records
        for value in (
            record.identity.experiment, record.identity.condition,
            record.identity.molecule, record.identity.date,
        )
    ):
        reasons.add("comparison_identity_unavailable")
    for record in scope.records:
        settings = record.identity.acquisition_settings
        if settings.missing_fields:
            reasons.add("missing_acquisition_settings")
        if settings.conflicting_fields:
            reasons.add("conflicting_acquisition_settings")
    signatures = {
        record.identity.acquisition_settings.cohort_signature()
        for record in scope.records
    }
    if len(signatures) != 1:
        reasons.add("incompatible_acquisition_settings")
    return tuple(sorted(reasons))


def _common_reference(
    scope: ComparisonScope,
) -> float | None:
    by_cohort: dict[str, set[float]] = defaultdict(set)
    for record in scope.records:
        by_cohort.setdefault(record.cohort_id, set())
        if (
            has_applied_potential(record)
            and published_components(record)
        ):
            by_cohort[record.cohort_id].add(record.identity.potential_value_v)
    if not by_cohort:
        return None
    common = set.intersection(*by_cohort.values())
    if not common:
        return None
    if 0.0 in common:
        return 0.0

    def reference_key(potential: float) -> tuple[float, str, float]:
        earliest = min(
            record.identity.acquisition
            for record in scope.records
            if record.identity.potential_value_v == potential
        )
        return abs(potential), earliest, potential

    return min(common, key=reference_key)




def _ratio_uncertainty(
    view,
    reference_view,
    quantity: str,
    ratio_covariances: tuple[PublicationRatioCovariance, ...],
) -> tuple[float | None, str | None, str | None]:
    quantity_name = "height" if quantity == "relative_height" else "area"
    identity = (
        view.record.record_id,
        view.variant.variant_id,
        view.component.component_id,
        reference_view.record.record_id,
        reference_view.variant.variant_id,
        reference_view.component.component_id,
        quantity_name,
    )
    numerator_errors = view.quantity.standard_errors
    reference_errors = reference_view.quantity.standard_errors
    if identity[:3] == identity[3:6]:
        if numerator_errors is None or reference_errors is None:
            return None, None, "component_quantity_variance_unavailable"
        return 0.0, "conditional_local", None
    covariance = next(
        (item.covariance for item in ratio_covariances if item.identity == identity),
        None,
    )
    if covariance is None:
        return None, None, "cross_record_quantity_covariance_unavailable"
    if numerator_errors is None or reference_errors is None:
        return None, None, "component_quantity_variance_unavailable"
    index = 2 if quantity_name == "height" else 3
    numerator = (
        view.quantity.height if quantity_name == "height" else view.quantity.area
    )
    denominator = (
        reference_view.quantity.height
        if quantity_name == "height"
        else reference_view.quantity.area
    )
    numerator_variance = numerator_errors[index] ** 2
    reference_variance = reference_errors[index] ** 2
    terms = (
        numerator_variance / denominator ** 2,
        numerator ** 2 * reference_variance / denominator ** 4,
        -2.0 * numerator * covariance / denominator ** 3,
    )
    variance = sum(terms)
    tolerance = 32.0 * 2.220446049250313e-16 * max(
        *(abs(term) for term in terms), 1.0
    )
    if variance < -tolerance:
        raise ValueError("Ratio covariance produces materially negative variance.")
    return sqrt(max(variance, 0.0)), "conditional_local", None


def _unavailable_rows(
    scope: ComparisonScope,
    source: PublishedComponentView | PublicationRecordRegionResult,
    reasons: tuple[str, ...],
) -> tuple[PublicationPlotRow, ...]:
    match source:
        case PublishedComponentView():
            view, record = source, source.record
        case PublicationRecordRegionResult():
            view, record = None, source
        case unreachable:
            assert_never(unreachable)
    component_id = None if view is None else view.component.component_id
    variant_id = None if view is None else view.variant.variant_id
    potential = record.identity.potential_value_v if has_applied_potential(record) else None
    return tuple(PublicationPlotRow(
        group_id="relative-comparisons", scope_id=scope.scope_id,
        cohort_id=record.cohort_id, region_id=record.region.region_id,
        record_id=record.record_id, variant_id=variant_id,
        component_id=component_id,
        quantity_index=None if view is None else view.component.quantity_index,
        physical_spot=record.identity.physical_spot,
        repeated_scan=record.identity.repeated_scan,
        potential_v=potential, series_kind="relative_unavailable",
        quantity=quantity, x=potential, y=None, value=None,
        standard_error=None, units="1", uncertainty_kind=None,
        publication_status=None if view is None else view.component.validity.status,
        operational_status=None if view is None else view.variant.operational_validity.status,
        role=None if view is None else view.variant.role,
        baseline_method=None if view is None else view.variant.baseline_method,
        reference_record_id=None, reference_variant_id=None,
        reference_component_id=None, reference_potential_v=None,
        comparison_status="unsupported", failure_reasons=reasons,
        artist_gid=(
            f"relative-comparisons:{scope.scope_id}:{record.cohort_id}:"
            f"{record.region.region_id}:{record.record_id}:"
            f"{variant_id}:{component_id}:{quantity}:unavailable"
        ),
        uncertainty_unavailable_reason=reasons[0],
    ) for quantity in ("relative_height", "relative_area"))


def _status_label(row: PublicationPlotRow) -> str:
    return fill(
        f"{row.record_id} | region={row.region_id} | "
        f"component={row.component_id or 'unavailable'} | quantity={row.quantity} | "
        f"reason={','.join(row.failure_reasons)}",
        width=100, break_long_words=True, break_on_hyphens=False,
    )


def build_relative_comparison(
    result: PublicationQuantificationResult,
    scope: ComparisonScope,
    style: VisualStyle,
    ratio_covariances: tuple[PublicationRatioCovariance, ...] = (),
) -> PublicationFigureAsset:
    group_id = "relative-comparisons"
    rows: list[PublicationPlotRow] = []
    global_reasons = _unsupported_reasons(scope)
    by_region: dict[str, list[PublicationRecordRegionResult]] = defaultdict(list)
    for record in scope.records:
        views = published_components(record)
        reasons = global_reasons
        if not reasons and not has_applied_potential(record):
            reasons = ("potential_metadata_unavailable",)
        if not reasons and not views:
            reasons = ("published_component_unavailable",)
        if reasons:
            for source in views or (record,):
                rows.extend(_unavailable_rows(scope, source, reasons))
        else:
            by_region[record.region.region_id].append(record)

    for region_id, region_records in sorted(by_region.items()):
        reference_potential = _common_reference(
            ComparisonScope(scope.scope_id, tuple(region_records))
        )
        if reference_potential is None:
            for record in region_records:
                for view in published_components(record):
                    rows.extend(_unavailable_rows(
                        scope, view, ("no_common_validated_reference",),
                    ))
            continue
        by_cohort: dict[str, list[PublishedComponentView]] = defaultdict(list)
        for record in region_records:
            by_cohort[record.cohort_id].extend(published_components(record))
        for cohort_id, cohort_views in sorted(by_cohort.items()):
            component_ids = sorted({view.component.component_id for view in cohort_views})
            for component_id in component_ids:
                selected = sorted(
                    (view for view in cohort_views if view.component.component_id == component_id),
                    key=lambda view: (view.record.identity.potential_value_v, view.record.record_id),
                )
                references = tuple(
                    view for view in selected
                    if view.record.identity.potential_value_v == reference_potential
                )
                if not references:
                    for view in selected:
                        rows.extend(_unavailable_rows(
                            scope, view, ("matching_within_region_reference_unavailable",),
                        ))
                    continue
                reference = min(
                    references,
                    key=lambda view: (view.record.identity.acquisition, view.record.record_id),
                )
                for quantity in ("relative_height", "relative_area"):
                    reference_value = (
                        reference.quantity.height if quantity == "relative_height"
                        else reference.quantity.area
                    )
                    gid = f"{group_id}:{scope.scope_id}:{cohort_id}:{region_id}:{component_id}:{quantity}"
                    for view in selected:
                        value = (
                            view.quantity.height if quantity == "relative_height"
                            else view.quantity.area
                        )
                        ratio = value / reference_value
                        error, kind, reason = _ratio_uncertainty(
                            view, reference, quantity, ratio_covariances,
                        )
                        rows.append(PublicationPlotRow(
                            group_id, scope.scope_id, cohort_id, region_id,
                            view.record.record_id, view.variant.variant_id,
                            component_id, view.component.quantity_index,
                            view.record.identity.physical_spot,
                            view.record.identity.repeated_scan,
                            view.record.identity.potential_value_v,
                            quantity, quantity, view.record.identity.potential_value_v,
                            ratio, ratio, error, "1", kind,
                            view.component.validity.status,
                            view.variant.operational_validity.status,
                            view.variant.role, view.variant.baseline_method,
                            reference.record.record_id, reference.variant.variant_id,
                            reference.component.component_id, reference_potential,
                            "supported", (), gid,
                            uncertainty_unavailable_reason=reason,
                        ))

    status_rows = [row for row in rows if row.comparison_status == "unsupported"]
    if status_rows:
        status_labels = [_status_label(row) for row in status_rows]
        line_count = sum(label.count("\n") + 1 for label in status_labels)
        status_height = max(1.5, 0.25 * line_count)
        figure = Figure(figsize=(8.8, 5.2 + status_height))
        grid = figure.add_gridspec(2, 2, height_ratios=(5.2, status_height))
        height_axis = figure.add_subplot(grid[0, 0])
        area_axis = figure.add_subplot(grid[0, 1])
        status_axis = figure.add_subplot(grid[1, :])
        position = 0
        for row, label in zip(status_rows, status_labels, strict=True):
            status_axis.text(
                0.01, position, label, ha="left", va="top",
                fontsize=max(style.tick_size - 1, 6), color=style.warning,
                gid=row.artist_gid,
            )
            position += label.count("\n") + 1
        status_axis.set(xlim=(0.0, 1.0), ylim=(position + 0.25, -0.75), xticks=(), yticks=())
        status_axis.grid(False)
        status_axis.set_title("Unavailable comparisons - retained identities and reasons", loc="left")
    else:
        figure = Figure(figsize=(8.8, 5.2))
        height_axis, area_axis = figure.subplots(1, 2)

    plotted: dict[str, list[PublicationPlotRow]] = defaultdict(list)
    for row in rows:
        if row.comparison_status == "supported":
            plotted[row.artist_gid].append(row)
    color_keys = sorted({
        (series[0].cohort_id, series[0].region_id, series[0].component_id)
        for series in plotted.values()
    })
    colors = {key: style.raw_palette[index % len(style.raw_palette)]
              for index, key in enumerate(color_keys)}
    axes = {"relative_height": height_axis, "relative_area": area_axis}
    for gid, series in sorted(plotted.items()):
        first = series[0]
        axis = axes[first.quantity]
        color = colors[(first.cohort_id, first.region_id, first.component_id)]
        label = fill(
            f"{first.cohort_id} / {first.region_id} / {first.component_id} / "
            f"spot {first.physical_spot} scan {first.repeated_scan} / "
            f"ref {first.reference_potential_v:g} V",
            width=46, break_long_words=True, break_on_hyphens=False,
        )
        axis.plot([row.x for row in series], [row.value for row in series],
                  marker="o", color=color, label=label, gid=gid)
        for row in series:
            if row.standard_error is not None:
                axis.errorbar(row.x, row.value, yerr=row.standard_error,
                              fmt="none", ecolor=color, capsize=3)
    for axis, label in ((height_axis, "Relative height (1)"), (area_axis, "Relative area (1)")):
        axis.set(xlabel="Applied potential (V)", ylabel=label)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.axhline(1.0, color=style.muted_text, linestyle=":", linewidth=0.8)
            axis.legend(
                handles, labels, fontsize=style.legend_fontsize,
                loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0,
            )
        else:
            axis.set_title("Relative comparison unavailable")
            axis.set_axis_off()
    unavailable_uncertainty = sum(
        row.comparison_status == "supported" and row.uncertainty_unavailable_reason is not None
        for row in rows
    )
    title = "Relative changes / conditional local +/- 1 SE where covariance is available"
    if unavailable_uncertainty:
        title += (f"\nUncertainty unavailable for {unavailable_uncertainty} ratio(s): "
                  "cross-record covariance not supplied")
    if status_rows:
        title += f"\nUnavailable comparisons retained: {len(status_rows)}"
    figure.suptitle(title)
    configure_figure(figure, style, f"{group_id}:{scope.scope_id}")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return PublicationFigureAsset(
        group_id, scope.scope_id, scope.cohort_ids, scope.region_ids,
        figure, tuple(rows), len(rows) - len(status_rows), len(status_rows),
        result.diagnostic_sha256, result.protocol_sha256,
        result.corpus_manifest_sha256, result.source_tree_sha256,
    )
