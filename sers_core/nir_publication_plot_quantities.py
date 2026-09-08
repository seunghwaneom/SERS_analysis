"""Supported publication quantity trends."""
from __future__ import annotations

from collections import defaultdict
from typing import Final

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from .nir_publication_plot_common import (
    PublishedComponentView,
    RecordGroup,
    configure_figure,
    published_components,
    has_applied_potential,
)
from .nir_publication_plot_types import PublicationFigureAsset, PublicationPlotRow
from .nir_publication_result import PublicationQuantificationResult
from .visuals import VisualStyle


QUANTITIES: Final = ("center", "fwhm", "height", "area")


def _values(
    view: PublishedComponentView,
    quantity: str,
) -> tuple[float, float]:
    values = (
        view.quantity.center_cm1,
        view.quantity.fwhm_cm1,
        view.quantity.height,
        view.quantity.area,
    )
    errors = view.quantity.standard_errors
    assert errors is not None
    index = QUANTITIES.index(quantity)
    return values[index], errors[index]


def build_quantities(
    result: PublicationQuantificationResult,
    group: RecordGroup,
    style: VisualStyle,
) -> PublicationFigureAsset | None:
    group_id = "quantities-vs-potential"
    views = tuple(
        view for record in group.records for view in published_components(record)
    )
    if not views:
        return None
    missing_potential = tuple(
        view for view in views if not has_applied_potential(view.record)
    )
    figure = Figure(figsize=(10.0, 10.0 if missing_potential else 7.2))
    if missing_potential:
        grid = figure.add_gridspec(
            4, 2, height_ratios=(3.0, 1.55, 3.0, 1.55),
        )
        axes = tuple(
            figure.add_subplot(grid[(index // 2) * 2, index % 2])
            for index in range(len(QUANTITIES))
        )
        categorical_axes = tuple(
            figure.add_subplot(grid[(index // 2) * 2 + 1, index % 2])
            for index in range(len(QUANTITIES))
        )
    else:
        axes = tuple(figure.subplots(2, 2).flat)
        categorical_axes = (None,) * len(QUANTITIES)
    rows: list[PublicationPlotRow] = []
    intensity_units = str(
        views[0].record.record.metadata.get("intensity_units", "unknown")
    )
    units = {
        "center": "cm^-1",
        "fwhm": "cm^-1",
        "height": intensity_units,
        "area": f"{intensity_units} cm^-1",
    }
    grouped: dict[str, list[PublishedComponentView]] = defaultdict(list)
    for view in views:
        grouped[view.component.component_id].append(view)
    missing_positions = {
        (
            view.record.record_id,
            view.record.region.region_id,
            view.component.component_id,
        ): index
        for index, view in enumerate(sorted(
            missing_potential,
            key=lambda item: (
                item.record.record_id,
                item.record.region.region_id,
                item.component.component_id,
            ),
        ))
    }
    for quantity, axis, categorical_axis in zip(
        QUANTITIES, axes, categorical_axes, strict=True,
    ):
        for index, (component_id, series) in enumerate(sorted(grouped.items())):
            applied = sorted(
                (view for view in series if has_applied_potential(view.record)),
                key=lambda item: float(item.record.identity.potential_value_v),
            )
            categorical = sorted(
                (view for view in series if not has_applied_potential(view.record)),
                key=lambda item: missing_positions[(
                    item.record.record_id,
                    item.record.region.region_id,
                    item.component.component_id,
                )],
            )
            gid = f"{group_id}:{group.scope_id}:{component_id}:{quantity}"
            categorical_gid = f"{gid}:missing-potential"
            color = style.raw_palette[index % len(style.raw_palette)]
            if applied:
                x_values = np.asarray(
                    [item.record.identity.potential_value_v for item in applied],
                    dtype=float,
                )
                paired = [_values(item, quantity) for item in applied]
                y_values = np.asarray([value for value, _error in paired])
                errors = np.asarray([error for _value, error in paired])
                axis.plot(x_values, y_values, marker="o", color=color, gid=gid)
                axis.errorbar(
                    x_values, y_values, yerr=errors, fmt="none",
                    ecolor=color, capsize=3,
                )
            if categorical:
                assert categorical_axis is not None
                paired = [_values(item, quantity) for item in categorical]
                category_values = np.asarray([value for value, _error in paired])
                category_errors = np.asarray([error for _value, error in paired])
                category_positions = np.asarray([
                    missing_positions[(
                        item.record.record_id,
                        item.record.region.region_id,
                        item.component.component_id,
                    )]
                    for item in categorical
                ])
                categorical_axis.errorbar(
                    category_values,
                    category_positions,
                    xerr=category_errors,
                    fmt="o",
                    color=color,
                    ecolor=color,
                    capsize=3,
                    gid=categorical_gid,
                )
            for view in series:
                value, error = _values(view, quantity)
                potential = view.record.identity.potential_value_v
                has_potential = has_applied_potential(view.record)
                rows.append(PublicationPlotRow(
                    group_id, group.scope_id, view.record.cohort_id,
                    group.region_id, view.record.record_id,
                    view.variant.variant_id, component_id,
                    view.component.quantity_index,
                    view.record.identity.physical_spot,
                    view.record.identity.repeated_scan,
                    potential if has_potential else None,
                    quantity, quantity,
                    potential if has_potential else None,
                    value, value, error, units[quantity],
                    view.variant.quantities.uncertainty_kind,
                    view.component.validity.status,
                    view.variant.operational_validity.status,
                    view.variant.role, view.variant.baseline_method,
                    None, None, None, None,
                    None if has_potential else "unsupported",
                    () if has_potential else ("potential_metadata_unavailable",),
                    gid if has_potential else categorical_gid,
                    uncertainty_unavailable_reason=(
                        view.variant.quantities.uncertainty_unavailable_reason
                    ),
                ))
        axis.set(
            xlabel="Applied potential (V)",
            ylabel=f"{quantity} ({units[quantity]})",
            title=f"{quantity} / conditional local +/- 1 SE",
        )
        if not any(has_applied_potential(view.record) for view in views):
            axis.text(
                0.5, 0.5, "Voltage trend unavailable\npotential_metadata_unavailable",
                ha="center", va="center", transform=axis.transAxes,
                color=style.warning,
            )
            axis.set_axis_off()
        if categorical_axis is not None:
            ordered_missing = sorted(
                missing_potential,
                key=lambda item: missing_positions[(
                    item.record.record_id,
                    item.record.region.region_id,
                    item.component.component_id,
                )],
            )
            categorical_axis.set(
                xlabel=f"{quantity} ({units[quantity]})",
                yticks=np.arange(len(ordered_missing)),
                yticklabels=[
                    f"{view.record.record_id} / {view.record.region.region_id} / "
                    f"{view.component.component_id}"
                    for view in ordered_missing
                ],
            )
            categorical_axis.set_title(
                "Potential not recorded", fontsize=style.subtitle_size,
            )
            categorical_axis.margins(x=0.25, y=0.45)
            categorical_axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            for view in ordered_missing:
                value, error = _values(view, quantity)
                categorical_axis.annotate(
                    f"{value:.6g} +/- {error:.3g}",
                    (value, missing_positions[(
                        view.record.record_id,
                        view.record.region.region_id,
                        view.component.component_id,
                    )]),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=max(6, style.tick_size - 1),
                    color=style.text,
                )
            categorical_axis.grid(axis="x", color=style.grid,
                                  alpha=style.grid_alpha, linewidth=0.7)
            categorical_axis.grid(axis="y", visible=False)
    represented = {
        (view.record.record_id, view.record.region.region_id) for view in views
    }
    excluded = len(group.records) - len(represented)
    missing_voltage = len(missing_potential)
    figure.suptitle(
        f"Supported publication quantities: included={len(views)}, "
        f"excluded={excluded}, voltage unavailable={missing_voltage}"
    )
    configure_figure(figure, style, f"{group_id}:{group.scope_id}")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    return PublicationFigureAsset(
        group_id, group.scope_id, (group.cohort_id,), (group.region_id,),
        figure, tuple(rows), len(views), excluded,
        result.diagnostic_sha256, result.protocol_sha256,
        result.corpus_manifest_sha256, result.source_tree_sha256,
    )

