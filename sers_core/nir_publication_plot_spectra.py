"""Potential overlays, aligned heatmaps, and fit diagnostics."""
from __future__ import annotations

from dataclasses import dataclass

from matplotlib.figure import Figure
import numpy as np

from .nir_publication_plot_common import (
    RecordGroup,
    compact_record_label,
    configure_figure,
    diagnostic_variant,
)
from .nir_publication_plot_types import (
    PublicationFigureAsset,
    PublicationPlotRow,
)
from .nir_publication_result import (
    PublicationFitVariant,
    PublicationQuantificationResult,
    PublicationRecordRegionResult,
    PublicationStatus,
)
from .visuals import VisualStyle


@dataclass(frozen=True, slots=True)
class DiagnosticRecord:
    record: PublicationRecordRegionResult
    variant: PublicationFitVariant


def _diagnostic_records(
    group: RecordGroup,
) -> tuple[DiagnosticRecord, ...]:
    return tuple(
        DiagnosticRecord(record, variant)
        for record in group.records
        if (variant := diagnostic_variant(record)) is not None
    )


def _status(
    variant: PublicationFitVariant,
) -> PublicationStatus | None:
    if not variant.components:
        return None
    statuses = {component.validity.status for component in variant.components}
    return "supported" if statuses == {"supported"} else "withheld"


def _row(
    item: DiagnosticRecord,
    group_id: str,
    scope_id: str,
    series_kind: str,
    gid: str,
    x: float,
    y: float,
) -> PublicationPlotRow:
    identity = item.record.identity
    return PublicationPlotRow(
        group_id=group_id,
        scope_id=scope_id,
        cohort_id=item.record.cohort_id,
        region_id=item.record.region.region_id,
        record_id=item.record.record_id,
        variant_id=item.variant.variant_id,
        component_id=None,
        quantity_index=None,
        physical_spot=identity.physical_spot,
        repeated_scan=identity.repeated_scan,
        potential_v=identity.potential_value_v,
        series_kind=series_kind,
        quantity=None,
        x=x,
        y=y,
        value=y,
        standard_error=None,
        units=str(item.record.record.metadata.get("intensity_units", "unknown")),
        uncertainty_kind=(
            None
            if item.variant.quantities is None
            else item.variant.quantities.uncertainty_kind
        ),
        publication_status=_status(item.variant),
        operational_status=item.variant.operational_validity.status,
        role=item.variant.role,
        baseline_method=item.variant.baseline_method,
        reference_record_id=None,
        reference_variant_id=None,
        reference_component_id=None,
        reference_potential_v=None,
        comparison_status=None,
        failure_reasons=tuple(dict.fromkeys((*item.variant.operational_validity.reasons, *(reason for component in item.variant.components for reason in component.validity.reasons)))),
        artist_gid=gid,
    )


def _common_grid(
    items: tuple[DiagnosticRecord, ...],
) -> np.ndarray:
    grids = tuple(item.variant.fit.x_corrected for item in items)
    first = grids[0]
    if all(np.array_equal(first, grid) for grid in grids[1:]):
        return np.asarray(first, dtype=float)
    lower = max(float(grid[0]) for grid in grids)
    upper = min(float(grid[-1]) for grid in grids)
    count = max(len(grid) for grid in grids)
    return np.linspace(lower, upper, count)


def build_overlay_heatmap(
    result: PublicationQuantificationResult,
    group: RecordGroup,
    style: VisualStyle,
) -> PublicationFigureAsset | None:
    group_id = "potential-overlays-heatmaps"
    items = tuple(
        item
        for item in _diagnostic_records(group)
        if item.variant.fit.x_corrected is not None
        and item.variant.fit.y_corrected is not None
    )
    if not items:
        return None
    figure = Figure(figsize=(10.4, 4.9))
    overlay, heatmap = figure.subplots(1, 2)
    rows: list[PublicationPlotRow] = []
    grid = _common_grid(items)
    matrix: list[np.ndarray] = []
    units = str(items[0].record.record.metadata.get("intensity_units", "unknown"))
    for index, item in enumerate(items):
        fit = item.variant.fit
        gid = f"{group_id}:{group.scope_id}:{item.record.record_id}:corrected"
        overlay.plot(
            fit.x_corrected,
            fit.y_corrected,
            color=style.raw_palette[index % len(style.raw_palette)],
            linewidth=style.line_width,
            label=compact_record_label(item.record),
            gid=gid,
        )
        rows.extend(
            _row(item, group_id, group.scope_id, "corrected_spectrum", gid, float(x), float(y))
            for x, y in zip(fit.x_corrected, fit.y_corrected, strict=True)
        )
        mapped = (
            np.asarray(fit.y_corrected, dtype=float)
            if np.array_equal(fit.x_corrected, grid)
            else np.interp(grid, fit.x_corrected, fit.y_corrected)
        )
        matrix.append(mapped)
        map_gid = f"{group_id}:{group.scope_id}:heatmap"
        rows.extend(
            _row(item, group_id, group.scope_id, "heatmap_corrected", map_gid, float(x), float(y))
            for x, y in zip(grid, mapped, strict=True)
        )
    image = heatmap.imshow(
        np.vstack(matrix),
        aspect="auto",
        origin="lower",
        extent=(float(grid[0]), float(grid[-1]), -0.5, len(matrix) - 0.5),
        cmap="viridis",
    )
    image.set_gid(f"{group_id}:{group.scope_id}:heatmap")
    heatmap.set_yticks(range(len(items)), [item.record.identity.potential_label for item in items])
    heatmap.set_title("Native grid" if all(np.array_equal(item.variant.fit.x_corrected, grid) for item in items) else "Display-only grid interpolation")
    figure.colorbar(image, ax=heatmap, label=f"Corrected intensity ({units})")
    overlay.set(
        xlabel="Raman shift (cm^-1)",
        ylabel=f"Corrected intensity ({units})",
    )
    heatmap.set(
        xlabel="Raman shift (cm^-1)",
        ylabel="Spectrum row (1)",
    )
    overlay.legend(fontsize=style.legend_fontsize)
    excluded = len(group.records) - len(items)
    figure.suptitle(
        f"Potential spectra: included={len(items)}, excluded={excluded}"
    )
    configure_figure(figure, style, f"{group_id}:{group.scope_id}")
    figure.tight_layout()
    return PublicationFigureAsset(
        group_id, group.scope_id, (group.cohort_id,), (group.region_id,),
        figure, tuple(rows), len(items), excluded,
        result.diagnostic_sha256, result.protocol_sha256,
        result.corpus_manifest_sha256, result.source_tree_sha256,
    )


def build_fit_diagnostics(
    result: PublicationQuantificationResult,
    group: RecordGroup,
    style: VisualStyle,
) -> PublicationFigureAsset | None:
    group_id = "fit-diagnostics"
    items = _diagnostic_records(group)
    if not items:
        return None
    figure = Figure(figsize=(9.2, 8.4))
    signal_axis, corrected_axis, residual_axis = figure.subplots(
        3, 1, sharex=True, gridspec_kw={"height_ratios": (2.0, 2.0, 1.0)},
    )
    rows: list[PublicationPlotRow] = []
    units = str(items[0].record.record.metadata.get("intensity_units", "unknown"))
    for index, item in enumerate(items):
        fit = item.variant.fit
        color = style.raw_palette[index % len(style.raw_palette)]
        series = (
            ("raw_spectrum", item.record.record.wavenumbers, item.record.record.intensities, signal_axis),
            ("corrected_spectrum", fit.x_corrected, fit.y_corrected, corrected_axis),
            ("baseline", fit.x_corrected, fit.baseline, signal_axis),
            ("fit", fit.x_roi, fit.fitted_y, corrected_axis),
            (
                "residual",
                fit.x_roi,
                None if fit.y_roi is None or fit.fitted_y is None else fit.y_roi - fit.fitted_y,
                residual_axis,
            ),
        )
        for series_kind, x_values, y_values, axis in series:
            if x_values is None or y_values is None:
                continue
            gid = f"{group_id}:{group.scope_id}:{item.record.record_id}:{series_kind}"
            axis.plot(
                x_values,
                y_values,
                color=color,
                linewidth=style.line_width,
                linestyle="--" if series_kind in {"baseline", "fit"} else "-",
                label=f"{compact_record_label(item.record)} / {series_kind}",
                gid=gid,
            )
            rows.extend(
                _row(item, group_id, group.scope_id, series_kind, gid, float(x), float(y))
                for x, y in zip(x_values, y_values, strict=True)
            )
    signal_axis.set(ylabel=f"Raw intensity ({units})")
    corrected_axis.set(ylabel=f"Corrected intensity ({units})")
    residual_axis.axhline(0.0, color=style.muted_text, linewidth=0.8)
    residual_axis.set(
        xlabel="Raman shift (cm^-1)",
        ylabel=f"Residual ({units})",
    )
    signal_axis.legend(fontsize=style.legend_fontsize)
    corrected_axis.legend(fontsize=style.legend_fontsize)
    excluded = len(group.records) - len(items)
    figure.suptitle(
        f"Fit diagnostics: included={len(items)}, excluded={excluded}"
    )
    configure_figure(figure, style, f"{group_id}:{group.scope_id}")
    figure.tight_layout()
    return PublicationFigureAsset(
        group_id, group.scope_id, (group.cohort_id,), (group.region_id,),
        figure, tuple(rows), len(items), excluded,
        result.diagnostic_sha256, result.protocol_sha256,
        result.corpus_manifest_sha256, result.source_tree_sha256,
    )
