"""Reviewed Panel A figure preparation and immutable package publication."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import asdict, dataclass, field
import errno
from hashlib import sha256
import io
import os
import math
from pathlib import Path
import re
import shutil
import tempfile
from types import MappingProxyType
from typing import Literal

from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D
from matplotlib import __version__ as matplotlib_version
import numpy as np

from ._atomic_publication import _atomic_rename_noreplace
from ._reviewed_uncertainty import a_row_uncertainty
from ._reviewed_package_io import (
    MANIFEST_NAME,
    ReviewedPackageAsset,
    ReviewedPackageReferences,
    asset_descriptors,
    canonical_equal,
    decode_manifest,
    read_package_file,
    require_canonical,
    require_closed,
    require_int,
    require_list,
    require_literal,
    require_number,
    require_package_root,
    require_sha256,
    require_text,
    verify_csv_header,
    verify_inventory,
)
from .nir_publication_quantities import publication_quantities
from .display_formatting import format_measurement
from .fit_status import FitQuantificationStatus, final_fit_status
from .plotting import (
    COMPONENT_LINESTYLES, MATPLOTLIB_LOCK, _result_intensity_units, component_curve,
)
from .publication_export import FixedPageSpec, export_fixed_page_figure
from .reporting import (
    AReference,
    AReferenceBundle,
    build_a_references,
    validate_a_evidence_reference,
    validate_a_result_reference,
)
from .types import AnalysisResult, FitResult, PeakComponentFit, canonical_json_bytes, canonical_sha256
from .visuals import PublicationStyle, publication_rc_context


AFigureId = Literal[
    "native_fit_residual",
    "potential_position_intensity",
    "area_fwhm",
]
_RECEIPT_FIELDS = frozenset({
    "schema_version",
    "domain",
    "result_sha256",
    "evidence_sha256",
    "result_review_sha256",
    "prepared_sha256",
    "data_sha256",
    "destination",
    "reviewer",
    "reviewed_at",
})
_ROW_COLUMNS = (
    "series",
    "region_id",
    "record_id",
    "model_id",
    "component_index",
    "potential_v",
    "x",
    "y",
    "standard_error",
    "uncertainty_status",
    "unavailable_reason",
    "status",
    "track_id",
    "uncertainty_method",
    "uncertainty_kind",
    "uncertainty_scope",
    "confidence_level",
    "scale_factor",
)
_A_DATA_SCHEMA_VERSION = "sers-reviewed-a-data/v2"
_A_PACKAGE_SCHEMA_V1 = "sers-reviewed-a-package/v1"
_A_PACKAGE_SCHEMA = "sers-reviewed-a-package/v2"
_A_SUMMARY_NAME = "summary_ko.csv"
_A_SUMMARY_COLUMNS = (
    "전위 (V)", "계열", "값 (계열 단위)", "표준오차 (계열 단위)",
    "상태", "기록", "영역", "성분", "가로축 (cm⁻¹ 또는 V)",
)
_A_SUMMARY_SERIES = {
    "observed": ("관측 (단위 미확인)", 0),
    "model": ("모델 (단위 미확인)", 0),
    "residual": ("잔차 (단위 미확인)", 0),
    "component": ("성분 신호 (단위 미확인)", 0),
    "center_cm1": ("중심 (cm⁻¹)", 2),
    "height": ("높이 (단위 미확인)", 0),
    "area": ("면적 (단위 미확인·cm⁻¹)", 1),
    "fwhm_cm1": ("반치폭 (cm⁻¹)", 2),
}


@dataclass(frozen=True, slots=True)
class AFigureSelection:
    """Closed selected A figure and ordered numerical scope."""

    figure_id: AFigureId
    region_id: str
    model_id: str
    record_ids: tuple[str, ...]
    component_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.figure_id not in {
            "native_fit_residual",
            "potential_position_intensity",
            "area_fwhm",
        }:
            raise ValueError("Unsupported reviewed A figure ID.")
        for name in ("region_id", "model_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Reviewed A selection {name} must be nonblank.")
        records = tuple(self.record_ids)
        components = tuple(self.component_indices)
        if (
            not records
            or len(records) != len(set(records))
            or any(not isinstance(item, str) or not item for item in records)
        ):
            raise ValueError("Reviewed A record scope must be unique and ordered.")
        if (
            not components
            or len(components) != len(set(components))
            or any(type(item) is not int or item < 0 for item in components)
        ):
            raise ValueError("Reviewed A component scope must be unique and nonnegative.")
        if self.figure_id == "native_fit_residual" and len(records) != 1:
            raise ValueError("Reviewed A native figure requires one record.")
        object.__setattr__(self, "record_ids", records)
        object.__setattr__(self, "component_indices", components)

    def to_dict(self) -> dict[str, object]:
        return {
            "figure_id": self.figure_id,
            "region_id": self.region_id,
            "model_id": self.model_id,
            "record_ids": list(self.record_ids),
            "component_indices": list(self.component_indices),
        }


@dataclass(frozen=True, slots=True)
class AFigureRow:
    """One immutable numeric point consumed by the reviewed renderer and CSV."""

    series: str
    region_id: str
    record_id: str
    model_id: str
    component_index: int | None
    potential_v: float | None
    x: float
    y: float
    standard_error: float | None
    uncertainty_status: str
    unavailable_reason: str | None
    status: str
    track_id: str | None
    # Registry-typed labels of the stored 1 SE (SPEC-UPDATE-001, D-4).  They are
    # derived, never passed, so a row cannot disagree with its legacy status.
    uncertainty_method: str | None = field(init=False)
    uncertainty_kind: str = field(init=False)
    uncertainty_scope: str | None = field(init=False)
    confidence_level: float | None = field(init=False)
    scale_factor: float | None = field(init=False)

    def __post_init__(self) -> None:
        for name in ("x", "y", "potential_v", "standard_error"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Reviewed A row {name} must be finite.")
        typed = a_row_uncertainty(
            self.series,
            self.uncertainty_status,
            self.standard_error,
            self.unavailable_reason,
        )
        object.__setattr__(self, "uncertainty_method", typed.method)
        object.__setattr__(self, "uncertainty_kind", typed.kind)
        object.__setattr__(self, "uncertainty_scope", typed.scope)
        object.__setattr__(self, "confidence_level", typed.confidence_level)
        object.__setattr__(self, "scale_factor", typed.scale_factor)


@dataclass(frozen=True, slots=True)
class PreparedAFigureAsset:
    format: str
    data: bytes
    sha256: str = field(init=False)
    byte_length: int = field(init=False)

    def __post_init__(self) -> None:
        if self.format not in {"pdf", "png", "svg"}:
            raise ValueError("Prepared A asset format is unsupported.")
        if type(self.data) is not bytes:
            raise TypeError("Prepared A asset data must be immutable bytes.")
        object.__setattr__(self, "sha256", sha256(self.data).hexdigest())
        object.__setattr__(self, "byte_length", len(self.data))

    def to_dict(self) -> dict[str, object]:
        return {
            "format": self.format,
            "sha256": self.sha256,
            "byte_length": self.byte_length,
        }


def _spec_dict(spec: FixedPageSpec) -> dict[str, object]:
    return {
        "width_mm": spec.width_mm,
        "height_mm": spec.height_mm,
        "dpi": spec.dpi,
        "formats": list(spec.formats),
        "pixel_size": list(spec.pixel_size),
        "png_density_ppm": spec.png_density_ppm,
        "renderer_revision": "sers-reviewed-a/v2",
        "matplotlib_version": matplotlib_version,
        "style_policy": "PublicationStyle/v1",
    }


@dataclass(frozen=True, slots=True)
class PreparedAFigure:
    """Immutable A figure bytes and the exact rows used to draw them."""

    selection: AFigureSelection
    spec: FixedPageSpec
    result_ref: AReference
    evidence_ref: AReference
    rows: tuple[AFigureRow, ...]
    assets: tuple[PreparedAFigureAsset, ...]
    prepared_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        references = AReferenceBundle(self.result_ref, self.evidence_ref)
        rows = tuple(self.rows)
        assets = tuple(self.assets)
        if not rows or any(not isinstance(row, AFigureRow) for row in rows):
            raise ValueError("Prepared A figure requires immutable numeric rows.")
        if (
            any(not isinstance(asset, PreparedAFigureAsset) for asset in assets)
            or len({asset.format for asset in assets}) != len(assets)
            or {asset.format for asset in assets} != set(self.spec.formats)
        ):
            raise ValueError("Prepared A assets differ from the fixed-page formats.")
        object.__setattr__(self, "result_ref", references.result_ref)
        object.__setattr__(self, "evidence_ref", references.evidence_ref)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "assets", assets)
        descriptor = {
            "selection": self.selection.to_dict(),
            "spec": _spec_dict(self.spec),
            "result_sha256": self.result_ref.sha256,
            "evidence_sha256": self.evidence_ref.sha256,
            "rows": [asdict(row) for row in rows],
            "assets": [asset.to_dict() for asset in assets],
        }
        object.__setattr__(
            self,
            "prepared_sha256",
            canonical_sha256(descriptor),
        )

    def asset(self, format: str) -> bytes:
        for asset in self.assets:
            if asset.format == format:
                return asset.data
        raise KeyError(format)

    def to_dict(self) -> dict[str, object]:
        return {
            "selection": self.selection.to_dict(),
            "spec": _spec_dict(self.spec),
            "result_sha256": self.result_ref.sha256,
            "evidence_sha256": self.evidence_ref.sha256,
            "row_count": len(self.rows),
            "assets": [asset.to_dict() for asset in self.assets],
            "prepared_sha256": self.prepared_sha256,
        }


def _check_cancel(cancel_check: Callable[[], object] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise InterruptedError("Reviewed A publication was cancelled.")


def _model_id(fit: FitResult) -> str:
    return f"{fit.model_family}/{len(fit.components)}"


def _resolved_fits(
    result: AnalysisResult,
    selection: AFigureSelection,
) -> tuple[FitResult, ...]:
    regions = [
        region
        for region in result.region_results
        if region.region.region_id == selection.region_id
    ]
    if len(regions) != 1:
        raise ValueError("Reviewed A selection does not identify one resolved region.")
    selected: list[FitResult] = []
    for record_id in selection.record_ids:
        matches = [
            fit
            for fit in regions[0].fits
            if fit.filepath == record_id and _model_id(fit) == selection.model_id
        ]
        if len(matches) != 1 or not matches[0].success:
            raise ValueError("Reviewed A selection does not identify one successful fit.")
        if any(index >= len(matches[0].components) for index in selection.component_indices):
            raise ValueError("Reviewed A component scope exceeds the selected model.")
        selected.append(matches[0])
    return tuple(selected)


def _parameter_error(component: PeakComponentFit, suffix: str) -> float | None:
    for uncertainty in component.standard_errors:
        if uncertainty.name.endswith(suffix):
            value = float(uncertainty.standard_error)
            return value if math.isfinite(value) and value >= 0 else None
    return None


def _applied_potential(fit: FitResult) -> float | None:
    """A finite storage placeholder is not an applied potential."""
    return (
        float(fit.voltage)
        if fit.is_voltage_applied and fit.voltage is not None and math.isfinite(fit.voltage)
        else None
    )


def _selected_center_quantification(
    result: AnalysisResult, selection: AFigureSelection,
) -> FitQuantificationStatus | None:
    """Read selected assessment and final-fit warnings without reassessing."""
    region = next(
        (item for item in result.region_results
         if item.region.region_id == selection.region_id), None,
    )
    if region is None:
        return None
    recommendation = region.recommendation
    assessment = next(
        (item for item in recommendation.assessments
         if f"{item.choice.family}/{item.choice.component_count}" == selection.model_id),
        None,
    )
    return final_fit_status(
        _resolved_fits(result, selection), assessment, recommendation.recommendation,
    )


def _resolved_rows(
    result: AnalysisResult,
    selection: AFigureSelection,
) -> tuple[AFigureRow, ...]:
    rows: list[AFigureRow] = []
    for fit in _resolved_fits(result, selection):
        voltage = _applied_potential(fit)
        if selection.figure_id == "native_fit_residual":
            if fit.x_roi is None or fit.y_roi is None or fit.fitted_y is None:
                raise ValueError("Reviewed A resolved fit arrays are unavailable.")
            x = np.asarray(fit.x_roi, dtype=float)
            observed = np.asarray(fit.y_roi, dtype=float)
            model = np.asarray(fit.fitted_y, dtype=float)
            if x.ndim != 1 or observed.shape != x.shape or model.shape != x.shape:
                raise ValueError("Reviewed A resolved fit arrays do not align.")
            for series, values in (
                ("observed", observed),
                ("model", model),
                ("residual", observed - model),
            ):
                rows.extend(
                    AFigureRow(
                        series=series,
                        region_id=selection.region_id,
                        record_id=fit.filepath,
                        model_id=selection.model_id,
                        component_index=None,
                        potential_v=voltage,
                        x=float(xx),
                        y=float(yy),
                        standard_error=None,
                        uncertainty_status="not_applicable",
                        unavailable_reason=None,
                        status="fit_success",
                        track_id=None,
                    )
                    for xx, yy in zip(x, values, strict=True)
                )
            for component_index in selection.component_indices:
                curve = component_curve(fit, fit.components[component_index], x)
                rows.extend(
                    AFigureRow(
                        series="component",
                        region_id=selection.region_id,
                        record_id=fit.filepath,
                        model_id=selection.model_id,
                        component_index=component_index,
                        potential_v=voltage,
                        x=float(xx),
                        y=float(yy),
                        standard_error=None,
                        uncertainty_status="not_applicable",
                        unavailable_reason=None,
                        status="fit_success",
                        track_id=f"{fit.spot_folder}|{fit.components[component_index].component_id}",
                    )
                    for xx, yy in zip(x, curve, strict=True)
                )
            continue
        if voltage is None:
            raise ValueError("Potential-dependent figures require selected applied-potential records.")
        quantities = (
            publication_quantities(fit, fit.region_bounds_cm1)
            if selection.figure_id == "area_fwhm"
            else None
        )
        for component_index in selection.component_indices:
            component = fit.components[component_index]
            if selection.figure_id == "potential_position_intensity":
                values = (
                    (
                        "center_cm1",
                        component.center_cm1,
                        _parameter_error(component, "center_cm1"),
                    ),
                    (
                        "height",
                        component.height,
                        _parameter_error(component, "height"),
                    ),
                )
                reason = "parameter_standard_error_unavailable"
            else:
                assert quantities is not None
                quantity = quantities.components[component_index]
                errors = quantity.standard_errors
                values = (
                    ("area", quantity.area, None if errors is None else errors[3]),
                    ("fwhm_cm1", quantity.fwhm_cm1, None if errors is None else errors[1]),
                )
                reason = (
                    quantities.uncertainty_unavailable_reason
                    or "conditional_local_uncertainty_unavailable"
                )
            for series, value, standard_error in values:
                rows.append(AFigureRow(
                    series=series,
                    region_id=selection.region_id,
                    record_id=fit.filepath,
                    model_id=selection.model_id,
                    component_index=component_index,
                    potential_v=voltage,
                    x=voltage,
                    y=float(value),
                    standard_error=standard_error,
                    uncertainty_status=(
                        "conditional_local_1se"
                        if standard_error is not None
                        else "unavailable"
                    ),
                    unavailable_reason=None if standard_error is not None else reason,
                    status="fit_success",
                    track_id=f"{fit.spot_folder}|{component.component_id}",
                ))
    return tuple(rows)


def _wrap_to_width(text: str, fontsize: float, max_width: float, renderer) -> str:
    """Greedy word wrap measured with the renderer, not a glyph-width guess.

    File names are single long tokens without spaces, so a token wider than
    the line is split at the last character that still fits.
    """
    font = FontProperties(size=fontsize)

    def width(value: str) -> float:
        return renderer.get_text_width_height_descent(value, font, ismath=False)[0]

    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            candidate = f"{line} {word}" if line else word
            if width(candidate) <= max_width:
                line = candidate
                continue
            if line:
                lines.append(line)
            while width(word) > max_width and len(word) > 1:
                cut = len(word) - 1
                while cut > 1 and width(word[:cut]) > max_width:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
            line = word
        lines.append(line)
    return "\n".join(lines)


def _render_figure(
    selection: AFigureSelection,
    rows: Sequence[AFigureRow],
    spec: FixedPageSpec,
    *,
    intensity_units: str | None = None,
    center_quantification: FitQuantificationStatus | None = None,
) -> Figure:
    unit_label = (intensity_units or "units unknown").replace(" ", "\n")
    centers_withheld = (
        selection.figure_id == "potential_position_intensity"
        and center_quantification is not None
        and center_quantification.center_quantification == "withheld"
    )
    figure = Figure(figsize=spec.figsize, constrained_layout=True, facecolor="white")
    figure.get_layout_engine().set(rect=(0.0, 0.14, 1.0, 0.80))
    if selection.figure_id == "native_fit_residual":
        fit_axis, residual_axis = figure.subplots(
            2,
            1,
            sharex=True,
            gridspec_kw={"height_ratios": (3, 1)},
        )
        styles = {
            "observed": {"color": "#6B7775", "linewidth": 0.8},
            "model": {"color": "#163A37", "linewidth": 1.1},
        }
        for series, style in styles.items():
            selected = [row for row in rows if row.series == series]
            fit_axis.plot(
                [row.x for row in selected],
                [row.y for row in selected],
                label=series,
                **style,
            )
        for component_index in selection.component_indices:
            selected = [
                row
                for row in rows
                if row.series == "component"
                and row.component_index == component_index
            ]
            fit_axis.plot(
                [row.x for row in selected],
                [row.y for row in selected],
                linestyle="--",
                linewidth=0.8,
                label=f"component {component_index + 1}",
            )
        residual = [row for row in rows if row.series == "residual"]
        residual_axis.plot(
            [row.x for row in residual],
            [row.y for row in residual],
            color="#3B528B",
            linewidth=0.8,
        )
        residual_axis.axhline(0, color="#666666", linewidth=0.8, linestyle=":")
        fit_axis.set_ylabel(f"Intensity\n({unit_label})")
        residual_axis.set_ylabel(f"Residual\n({unit_label})")
        residual_axis.set_xlabel("Raman shift (cm$^{-1}$)")
        fit_axis.legend(fontsize=7)
    else:
        # Short labels: a rotated label longer than its axis overlaps the
        # neighbouring panel on narrow single-column pages.
        series_names = (
            ("center_cm1", "Center\n(cm$^{-1}$)"),
            ("height", f"Height\n({unit_label})"),
        ) if selection.figure_id == "potential_position_intensity" else (
            ("area", f"ROI area\n({unit_label}$\\cdot$\ncm$^{{-1}}$)"),
            ("fwhm_cm1", "FWHM\n(cm$^{-1}$)"),
        )
        publication_style = PublicationStyle(font_size=8.0)
        markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
        line_styles = ("-", *COMPONENT_LINESTYLES)
        spot_ids = sorted({
            (row.track_id or row.record_id).rsplit("|", 1)[0] for row in rows
        })
        spot_styles = {
            spot: (
                publication_style.palette[index % len(publication_style.palette)],
                markers[index % len(markers)],
            )
            for index, spot in enumerate(spot_ids)
        }
        axes = figure.subplots(2, 1, sharex=True)
        for axis, (series, label) in zip(axes, series_names, strict=True):
            selected = [row for row in rows if row.series == series]
            for component_index in selection.component_indices:
                component_rows = [
                    row
                    for row in selected
                    if row.component_index == component_index
                ]
                tracks = sorted({
                    row.track_id or row.record_id for row in component_rows
                })
                for track in tracks:
                    tracked = sorted(
                        (
                            row
                            for row in component_rows
                            if (row.track_id or row.record_id) == track
                        ),
                        key=lambda row: (row.x, row.record_id),
                    )
                    color, marker = spot_styles[track.rsplit("|", 1)[0]]
                    axis.plot(
                        [row.x for row in tracked],
                        [row.y for row in tracked],
                        linewidth=0.8,
                        color=color,
                        marker=marker,
                        markersize=4,
                        linestyle=("None" if centers_withheld and series == "center_cm1"
                                   else line_styles[component_index % len(line_styles)]),
                        gid=f"track:{component_index}:{track}",
                    )
                    uncertain = [
                        row for row in tracked if row.standard_error is not None
                    ]
                    if uncertain:
                        axis.errorbar(
                            [row.x for row in uncertain],
                            [row.y for row in uncertain],
                            yerr=[row.standard_error for row in uncertain],
                            fmt="none",
                            capsize=2,
                            linewidth=0.8,
                            color=color,
                            label=f"se:{component_index}:{track}",
                        )
            axis.set_ylabel(label)
            axis.ticklabel_format(axis="y", useOffset=False, style="plain")
            axis.grid(color="#d9e2ec", linewidth=0.8)
        # Colour/marker identify SPOT; line style identifies component.
        # Factor the keys instead of repeating every SPOT/component pair.
        handles = [
            Line2D(
                [], [], color=color, marker=marker, markersize=4, linewidth=0.8,
                linestyle=(
                    line_styles[selection.component_indices[0] % len(line_styles)]
                    if len(selection.component_indices) == 1 else "None"
                ),
                label=spot,
            )
            for spot, (color, marker) in spot_styles.items()
        ]
        if len(selection.component_indices) > 1:
            handles.extend(
                Line2D(
                    [], [], color=publication_style.edge, linewidth=0.8,
                    linestyle=line_styles[index % len(line_styles)],
                    label=f"component {index + 1}",
                )
                for index in sorted(selection.component_indices)
            )
        axes[0].legend(
            handles=handles,
            fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01),
            ncol=min(2 if spec.width_mm < 100 else 3, len(handles)),
            frameon=False, borderaxespad=0,
        )
        figure.align_ylabels(axes)
        axes[-1].set_xlabel("Potential (V)")
        if spec.width_mm < 100:
            axes[-1].locator_params(axis="x", nbins=4)
    title = f"{selection.region_id} / {selection.model_id}"
    if selection.figure_id == "native_fit_residual":
        source = Path(selection.record_ids[0])
        title += f" / {source.parent.name}/{source.name}"
    FigureCanvasAgg(figure)
    measure = figure.canvas.get_renderer()
    line_width = 0.96 * figure.bbox.width
    title_artist = figure.suptitle(
        _wrap_to_width(title, 8, line_width, measure), fontsize=8,
    )
    quantification_note = (
        "Center quantification withheld; diagnostic points only, no center trajectory.\n"
        + "Reasons: " + ", ".join(dict.fromkeys(center_quantification.reasons)) + ".\n"
        if centers_withheld and center_quantification is not None else ""
    )
    caption = _wrap_to_width(
        quantification_note
        + "Conditional local errors (1 SE); unavailable uncertainty is not zero.\n"
        "Descriptive fitted response, not a mechanism claim. Exact rows and status "
        "accompany this figure.",
        7, line_width, measure,
    )
    caption_artist = figure.text(
        0.02, 0.02, caption,
        fontsize=7, va="bottom",
    )
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    inverse = figure.transFigure.inverted()
    caption_bounds = caption_artist.get_window_extent(renderer).transformed(inverse)
    bottom = max(0.14, caption_bounds.y1 + 7 / 72 * 25.4 / spec.height_mm)
    if bottom >= 0.94:
        figure.clear()
        figure.set_canvas(None)
        raise ValueError("Reviewed A caption leaves no fixed-page plotting area.")
    # Constrained layout already reserves room for the suptitle inside the
    # rect, so the rect reaches the page top instead of stopping at 0.94.
    figure.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom))
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = [axis.get_tightbbox(renderer) for axis in figure.axes]
    boxes.extend(artist.get_window_extent(renderer) for artist in (title_artist, caption_artist))
    for box in boxes:
        bounds = box.transformed(inverse)
        if bounds.x0 < -1e-6 or bounds.y0 < -1e-6 or bounds.x1 > 1 + 1e-6 or bounds.y1 > 1 + 1e-6:
            figure.clear()
            figure.set_canvas(None)
            raise ValueError("Reviewed A figure exceeds its fixed-page layout.")
    if selection.figure_id != "native_fit_residual":
        # Two stacked panels too short for their rotated labels run them together.
        upper, lower = (axis.yaxis.label.get_window_extent(renderer) for axis in figure.axes)
        if upper.overlaps(lower):
            figure.clear()
            raise ValueError(
                f"Figure height {spec.height_mm:g} mm is too small: the two axis labels "
                "overlap. Increase the figure height (mm) and prepare again."
            )
    return figure


def prepare_a_figure(
    result: AnalysisResult,
    references: AReferenceBundle,
    selection: AFigureSelection,
    spec: FixedPageSpec,
    *,
    cancel_check: Callable[[], object] | None = None,
    previous: PreparedAFigure | None = None,
) -> PreparedAFigure:
    """Prepare reviewed A bytes from one current frozen result without refitting."""
    _check_cancel(cancel_check)
    if not isinstance(result, AnalysisResult):
        raise TypeError("Reviewed A preparation requires AnalysisResult.")
    if not isinstance(references, AReferenceBundle):
        raise TypeError("Reviewed A preparation requires AReferenceBundle.")
    if not isinstance(selection, AFigureSelection):
        raise TypeError("Reviewed A preparation requires AFigureSelection.")
    if not isinstance(spec, FixedPageSpec):
        raise TypeError("Reviewed A preparation requires FixedPageSpec.")
    current = build_a_references(result)
    if (
        current.result_ref.sha256 != references.result_ref.sha256
        or current.evidence_ref.sha256 != references.evidence_ref.sha256
    ):
        raise ValueError("Reviewed A references do not bind the current result.")
    if previous is not None:
        if (previous.selection != selection
            or previous.result_ref.sha256 != references.result_ref.sha256
            or previous.evidence_ref.sha256 != references.evidence_ref.sha256):
            raise ValueError("Previous prepared rows are not bound to this selection and result.")
        potentials = {fit.filepath: _applied_potential(fit)
                      for fit in _resolved_fits(result, selection)}
        if (selection.figure_id != "native_fit_residual"
                and any(value is None for value in potentials.values())):
            raise ValueError("Potential-dependent figures require selected applied-potential records.")
        if any(row.record_id not in potentials
               or row.potential_v != potentials[row.record_id]
               or (selection.figure_id != "native_fit_residual" and row.x != row.potential_v)
               for row in previous.rows):
            raise ValueError("Previous prepared rows have inconsistent applied-potential coordinates.")
        rows = previous.rows
    else:
        rows = _resolved_rows(result, selection)
    _check_cancel(cancel_check)
    assets: list[PreparedAFigureAsset] = []
    with MATPLOTLIB_LOCK, publication_rc_context(PublicationStyle(font_size=8.0)):
        figure = _render_figure(
            selection, rows, spec, intensity_units=_result_intensity_units(result),
            center_quantification=_selected_center_quantification(result, selection),
        )
        try:
            with tempfile.TemporaryDirectory(
                prefix=".reviewed-a-figure-"
            ) as temporary:
                paths = export_fixed_page_figure(
                    figure,
                    Path(temporary) / "figure",
                    spec,
                )
                _check_cancel(cancel_check)
                assets.extend(
                    PreparedAFigureAsset(extension, paths[extension].read_bytes())
                    for extension in spec.formats
                )
        finally:
            figure.clear()
            figure.set_canvas(None)
    _check_cancel(cancel_check)
    return PreparedAFigure(
        selection=selection,
        spec=spec,
        result_ref=references.result_ref,
        evidence_ref=references.evidence_ref,
        rows=rows,
        assets=tuple(assets),
    )


@dataclass(frozen=True, slots=True)
class PreparedAFigureData:
    """Immutable CSV companion bound to one prepared A figure."""

    prepared: PreparedAFigure
    csv_bytes: bytes = field(init=False, repr=False)
    csv_sha256: str = field(init=False)
    byte_length: int = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.prepared, PreparedAFigure):
            raise TypeError("Prepared A data requires PreparedAFigure.")
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(_ROW_COLUMNS)
        for row in self.prepared.rows:
            values = asdict(row)
            writer.writerow([values[column] for column in _ROW_COLUMNS])
        payload = stream.getvalue().encode("utf-8")
        object.__setattr__(self, "csv_bytes", payload)
        object.__setattr__(self, "csv_sha256", sha256(payload).hexdigest())
        object.__setattr__(self, "byte_length", len(payload))

    @property
    def result_sha256(self) -> str:
        return self.prepared.result_ref.sha256

    @property
    def evidence_sha256(self) -> str:
        return self.prepared.evidence_ref.sha256

    @property
    def prepared_sha256(self) -> str:
        return self.prepared.prepared_sha256

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _A_DATA_SCHEMA_VERSION,
            "columns": list(_ROW_COLUMNS),
            "row_count": len(self.prepared.rows),
            "byte_length": self.byte_length,
            "sha256": self.csv_sha256,
            "result_sha256": self.result_sha256,
            "evidence_sha256": self.evidence_sha256,
            "prepared_sha256": self.prepared_sha256,
        }


def prepare_a_figure_data(prepared: PreparedAFigure) -> PreparedAFigureData:
    """Create the exact immutable CSV companion for a prepared A figure."""
    return PreparedAFigureData(prepared)


def _validated_receipt(
    receipt: Mapping[str, object],
    prepared: PreparedAFigure,
    data: PreparedAFigureData,
    destination: Path,
) -> dict[str, object]:
    if not isinstance(receipt, Mapping) or set(receipt) != _RECEIPT_FIELDS:
        raise ValueError("Reviewed A receipt does not match the closed schema.")
    expected = {
        "schema_version": "sers-reviewed-figure-approval/v1",
        "domain": "A",
        "result_sha256": prepared.result_ref.sha256,
        "evidence_sha256": prepared.evidence_ref.sha256,
        "prepared_sha256": prepared.prepared_sha256,
        "data_sha256": data.csv_sha256,
        "destination": str(destination),
    }
    if any(receipt[name] != value for name, value in expected.items()):
        raise ValueError("Reviewed A receipt binding is stale.")
    review_digest = receipt["result_review_sha256"]
    if (
        not isinstance(review_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", review_digest) is None
    ):
        raise ValueError("Reviewed A result-review identity is invalid.")
    for name in ("reviewer", "reviewed_at"):
        value = receipt[name]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Reviewed A receipt {name} must be text or null.")
    return {name: receipt[name] for name in (
        "schema_version",
        "domain",
        "result_sha256",
        "evidence_sha256",
        "result_review_sha256",
        "prepared_sha256",
        "data_sha256",
        "destination",
        "reviewer",
        "reviewed_at",
    )}


def _summary_ko_bytes(rows: Sequence[AFigureRow]) -> bytes:
    """Project sealed plotted rows as display values, without changing machine data."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(_A_SUMMARY_COLUMNS)
    for row in rows:
        series, precision = _A_SUMMARY_SERIES[row.series]
        value, error = format_measurement(row.y, row.standard_error)
        if row.standard_error is None:
            value = f"{row.y:z.{precision}f}"
        writer.writerow((
            "" if row.potential_v is None else f"{row.potential_v:.3f}",
            series,
            value,
            "불확도 없음" if error == "unavailable" else error,
            "피팅 완료" if row.status == "fit_success" else row.status,
            row.record_id,
            row.region_id,
            "" if row.component_index is None else str(row.component_index + 1),
            f"{row.x:.3f}" if row.series in {"center_cm1", "height", "area", "fwhm_cm1"}
            else f"{row.x:.2f}",
        ))
    return stream.getvalue().encode("utf-8-sig")


def _asset_descriptor(path: str, payload: bytes) -> dict[str, object]:
    return {
        "path": path,
        "byte_length": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }


def save_reviewed_a_package(
    prepared: PreparedAFigure,
    data: PreparedAFigureData,
    receipt: Mapping[str, object],
    destination: str | Path,
    *,
    cancel_check: Callable[[], object] | None = None,
    before_commit: Callable[[], object] | None = None,
) -> Path:
    """Publish exact prepared bytes through an atomic no-replace directory commit."""
    if not isinstance(prepared, PreparedAFigure):
        raise TypeError("Reviewed A save requires PreparedAFigure.")
    if not isinstance(data, PreparedAFigureData) or data.prepared is not prepared:
        raise ValueError("Reviewed A data does not bind the exact prepared figure.")
    raw_output = Path(destination).expanduser()
    if os.path.lexists(raw_output):
        raise FileExistsError(f"Reviewed A destination already exists: {raw_output}")
    output = raw_output.resolve(strict=False)
    validated_receipt = _validated_receipt(receipt, prepared, data, output)
    _check_cancel(cancel_check)
    if output.exists() or output.is_symlink():
        raise FileExistsError(
            errno.EEXIST,
            "Reviewed A destination already exists",
            str(output),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    assets: dict[str, bytes] = {
        f"figure.{asset.format}": asset.data
        for asset in prepared.assets
    }
    assets["plotted-data.csv"] = data.csv_bytes
    assets[_A_SUMMARY_NAME] = _summary_ko_bytes(prepared.rows)
    manifest = {
        "schema_version": _A_PACKAGE_SCHEMA,
        "domain": "A",
        "references": {
            "result": prepared.result_ref.to_dict(),
            "evidence": prepared.evidence_ref.to_dict(),
        },
        "selection": prepared.selection.to_dict(),
        "spec": _spec_dict(prepared.spec),
        "prepared": prepared.to_dict(),
        "data": data.to_dict(),
        "receipt": validated_receipt,
        "assets": [
            _asset_descriptor(name, payload)
            for name, payload in assets.items()
        ],
    }
    manifest_bytes = canonical_json_bytes(manifest)
    stage = Path(tempfile.mkdtemp(
        prefix=f".reviewed-a-staging-{output.name}-",
        dir=output.parent,
    ))
    committed = False
    try:
        for name, payload in assets.items():
            (stage / name).write_bytes(payload)
        (stage / "manifest.json").write_bytes(manifest_bytes)
        _check_cancel(cancel_check)
        if before_commit is not None:
            before_commit()
        _check_cancel(cancel_check)
        for name, payload in assets.items():
            if (stage / name).read_bytes() != payload:
                raise ValueError("Reviewed A staging asset changed before commit.")
        if (stage / "manifest.json").read_bytes() != manifest_bytes:
            raise ValueError("Reviewed A staging manifest changed before commit.")
        try:
            _atomic_rename_noreplace(stage, output)
        except OSError as error:
            if output.exists() or output.is_symlink():
                raise FileExistsError(
                    errno.EEXIST,
                    "Reviewed A destination already exists",
                    str(output),
                ) from error
            raise
        committed = True
    finally:
        if not committed and stage.exists():
            shutil.rmtree(stage)
    return output / "manifest.json"


_A_PACKAGE_KEYS = frozenset({
    "schema_version",
    "domain",
    "references",
    "selection",
    "spec",
    "prepared",
    "data",
    "receipt",
    "assets",
})
_A_PACKAGE_REFERENCE_KEYS = frozenset({"result", "evidence"})
_A_PACKAGE_SELECTION_KEYS = frozenset({
    "figure_id",
    "region_id",
    "model_id",
    "record_ids",
    "component_indices",
})
_A_PACKAGE_SPEC_KEYS = frozenset({
    "width_mm",
    "height_mm",
    "dpi",
    "formats",
    "pixel_size",
    "png_density_ppm",
    "renderer_revision",
    "matplotlib_version",
    "style_policy",
})
_A_PACKAGE_PREPARED_KEYS = frozenset({
    "selection",
    "spec",
    "result_sha256",
    "evidence_sha256",
    "row_count",
    "assets",
    "prepared_sha256",
})
_A_PACKAGE_PREPARED_ASSET_KEYS = frozenset({"format", "sha256", "byte_length"})
_A_PACKAGE_ASSET_KEYS = frozenset({"path", "byte_length", "sha256"})
_A_PACKAGE_DATA_NAME = "plotted-data.csv"
# Every renderer revision a v1 package writer has emitted (f529d59, 1d78085).
_A_PACKAGE_RENDERER_REVISIONS = frozenset({"sers-reviewed-a/v1", "sers-reviewed-a/v2"})
_A_PACKAGE_FORMATS = frozenset({"pdf", "png", "svg"})
_A_PACKAGE_V1_ASSET_NAMES = frozenset(
    {f"figure.{name}" for name in _A_PACKAGE_FORMATS} | {_A_PACKAGE_DATA_NAME}
)
_A_PACKAGE_V2_ASSET_NAMES = _A_PACKAGE_V1_ASSET_NAMES | {_A_SUMMARY_NAME}
# Data-descriptor versions accepted inside a v1 package: {version: (keys, columns)}.
# The columns are literal so a later writer column change cannot redefine v1.
_A_PACKAGE_DATA_DESCRIPTORS: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {
    "sers-reviewed-a-data/v1": (
        frozenset({
            "schema_version",
            "columns",
            "row_count",
            "byte_length",
            "sha256",
            "result_sha256",
            "evidence_sha256",
            "prepared_sha256",
        }),
        (
            "series",
            "region_id",
            "record_id",
            "model_id",
            "component_index",
            "potential_v",
            "x",
            "y",
            "standard_error",
            "uncertainty_status",
            "unavailable_reason",
            "status",
            "track_id",
        ),
    ),
    "sers-reviewed-a-data/v2": (
        frozenset({
            "schema_version",
            "columns",
            "row_count",
            "byte_length",
            "sha256",
            "result_sha256",
            "evidence_sha256",
            "prepared_sha256",
        }),
        (
            "series",
            "region_id",
            "record_id",
            "model_id",
            "component_index",
            "potential_v",
            "x",
            "y",
            "standard_error",
            "uncertainty_status",
            "unavailable_reason",
            "status",
            "track_id",
            "uncertainty_method",
            "uncertainty_kind",
            "uncertainty_scope",
            "confidence_level",
            "scale_factor",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class ReviewedAPackageView:
    """Validated read-only view of one published reviewed A package.

    The view grants no current reuse authority: ``recorded_destination`` is
    the path recorded at approval time, not a check against the current
    location.  ``prepared_sha256`` seals the plotted rows, which the package
    does not carry, so the reader verifies its cross-field bindings only and
    ``prepared_sha256_recomputed`` is always False.
    """

    schema_version: str
    domain: str
    manifest_sha256: str
    references: ReviewedPackageReferences[AReference]
    selection: AFigureSelection
    matplotlib_version: str
    receipt: Mapping[str, object]
    assets: Mapping[str, ReviewedPackageAsset]
    recorded_destination: str
    prepared_sha256: str
    data_sha256: str
    row_count: int
    prepared_sha256_recomputed: bool = False


def _a_package_selection(value: object) -> AFigureSelection:
    data = require_closed(value, _A_PACKAGE_SELECTION_KEYS, "selection", error=ValueError)
    record_ids = require_list(data["record_ids"], "selection.record_ids", error=ValueError)
    components = require_list(
        data["component_indices"], "selection.component_indices", error=ValueError,
    )
    try:
        selection = AFigureSelection(
            figure_id=data["figure_id"],
            region_id=data["region_id"],
            model_id=data["model_id"],
            record_ids=tuple(record_ids),
            component_indices=tuple(components),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"Reviewed package selection is invalid: {error}") from error
    if not canonical_equal(selection.to_dict(), data):
        raise ValueError("Reviewed package selection is not in its closed form.")
    return selection


def _a_package_spec(value: object) -> FixedPageSpec:
    data = require_closed(value, _A_PACKAGE_SPEC_KEYS, "spec", error=ValueError)
    width_mm = require_number(data["width_mm"], "spec.width_mm", error=ValueError)
    height_mm = require_number(data["height_mm"], "spec.height_mm", error=ValueError)
    dpi = require_int(data["dpi"], "spec.dpi", error=ValueError, minimum=1)
    formats = require_list(data["formats"], "spec.formats", error=ValueError)
    if any(type(item) is not str for item in formats):
        raise ValueError("Reviewed package spec.formats must contain text.")
    pixel_size = require_list(data["pixel_size"], "spec.pixel_size", error=ValueError)
    if len(pixel_size) != 2:
        raise ValueError("Reviewed package spec.pixel_size must have two entries.")
    for index, item in enumerate(pixel_size):
        require_int(item, f"spec.pixel_size[{index}]", error=ValueError, minimum=1)
    require_int(data["png_density_ppm"], "spec.png_density_ppm", error=ValueError, minimum=1)
    # The renderer revision must be one a v1 writer emitted; the Matplotlib
    # version is a recorded fact of a historical package and is not pinned.
    revision = data["renderer_revision"]
    if type(revision) is not str or revision not in _A_PACKAGE_RENDERER_REVISIONS:
        raise ValueError(
            f"Reviewed package spec.renderer_revision is not a known revision: {revision!r}."
        )
    require_text(data["matplotlib_version"], "spec.matplotlib_version", error=ValueError)
    try:
        page = FixedPageSpec(width_mm, height_mm, dpi, tuple(formats))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Reviewed package spec is not a fixed page: {error}") from error
    expected = {
        **_spec_dict(page),
        "renderer_revision": data["renderer_revision"],
        "matplotlib_version": data["matplotlib_version"],
    }
    if not canonical_equal(expected, data):
        raise ValueError("Reviewed package spec disagrees with its fixed-page geometry.")
    return page


def _a_package_prepared_assets(value: object) -> dict[str, tuple[str, int]]:
    rows = require_list(value, "prepared.assets", error=ValueError)
    assets: dict[str, tuple[str, int]] = {}
    for index, entry in enumerate(rows):
        where = f"prepared.assets[{index}]"
        row = require_closed(entry, _A_PACKAGE_PREPARED_ASSET_KEYS, where, error=ValueError)
        name = row["format"]
        if type(name) is not str or name not in _A_PACKAGE_FORMATS:
            raise ValueError(f"Reviewed package {where}.format is unsupported.")
        if name in assets:
            raise ValueError(f"Reviewed package prepared.assets lists {name} more than once.")
        assets[name] = (
            require_sha256(row["sha256"], f"{where}.sha256", error=ValueError),
            require_int(row["byte_length"], f"{where}.byte_length", error=ValueError),
        )
    return assets


def _a_package_data(value: object) -> dict[str, object]:
    version = value.get("schema_version") if type(value) is dict else None
    if type(version) is not str or version not in _A_PACKAGE_DATA_DESCRIPTORS:
        raise ValueError(f"Unsupported reviewed A data descriptor schema_version: {version!r}.")
    keys, columns = _A_PACKAGE_DATA_DESCRIPTORS[version]
    data = require_closed(value, keys, "data", error=ValueError)
    if not canonical_equal(data["columns"], list(columns)):
        raise ValueError("Reviewed package data.columns differ from the descriptor version.")
    require_int(data["row_count"], "data.row_count", error=ValueError, minimum=1)
    require_int(data["byte_length"], "data.byte_length", error=ValueError)
    for name in ("sha256", "result_sha256", "evidence_sha256", "prepared_sha256"):
        require_sha256(data[name], f"data.{name}", error=ValueError)
    return data


def _a_package_receipt(value: object) -> dict[str, object]:
    receipt = require_closed(value, _RECEIPT_FIELDS, "receipt", error=ValueError)
    require_literal(
        receipt["schema_version"],
        "sers-reviewed-figure-approval/v1",
        "receipt.schema_version",
        error=ValueError,
    )
    require_literal(receipt["domain"], "A", "receipt.domain", error=ValueError)
    for name in (
        "result_sha256",
        "evidence_sha256",
        "result_review_sha256",
        "prepared_sha256",
        "data_sha256",
    ):
        require_sha256(receipt[name], f"receipt.{name}", error=ValueError)
    require_text(receipt["destination"], "receipt.destination", error=ValueError)
    # Same rule as the A writer's receipt validation: any text or null.
    for name in ("reviewer", "reviewed_at"):
        value = receipt[name]
        if value is not None and type(value) is not str:
            raise ValueError(f"Reviewed package receipt.{name} must be text or null.")
    return receipt


def _a_package_references(value: object) -> ReviewedPackageReferences[AReference]:
    references = require_closed(value, _A_PACKAGE_REFERENCE_KEYS, "references", error=ValueError)
    try:
        result = validate_a_result_reference(references["result"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Reviewed package references.result is invalid: {error}") from error
    try:
        evidence = validate_a_evidence_reference(references["evidence"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Reviewed package references.evidence is invalid: {error}") from error
    try:
        # The bundle enforces the evidence -> result link and cross-projection checks.
        bundle = AReferenceBundle(result, evidence)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Reviewed package references do not link: {error}") from error
    return ReviewedPackageReferences(bundle.result_ref, bundle.evidence_ref)


def _require_equal(values: Sequence[tuple[str, object]], subject: str) -> None:
    reference_location, reference_value = values[0]
    for location, value in values[1:]:
        if value != reference_value:
            raise ValueError(
                f"Reviewed package {location} does not match {reference_location} ({subject})."
            )


def load_reviewed_a_package(path: str | Path) -> ReviewedAPackageView:
    """Read and validate one published reviewed A package directory source-free.

    ``path`` is the package root directory (the parent of the ``manifest.json``
    returned by ``save_reviewed_a_package``).  Only the manifest and its
    listed assets are read; no raw source, renderer, or fitter is touched and
    nothing is written.  Any violation raises ``ValueError`` and no partial
    view is returned.
    """
    root = require_package_root(path, error=ValueError)
    raw = read_package_file(root, MANIFEST_NAME, error=ValueError)
    manifest = decode_manifest(raw, error=ValueError)
    schema = manifest.get("schema_version")
    if type(schema) is not str or schema not in {_A_PACKAGE_SCHEMA_V1, _A_PACKAGE_SCHEMA}:
        raise ValueError(f"Unsupported reviewed A package schema_version: {schema!r}.")
    if manifest.get("domain") != "A":
        raise ValueError(f"Reviewed A package domain must be 'A': {manifest.get('domain')!r}.")
    require_closed(manifest, _A_PACKAGE_KEYS, "manifest", error=ValueError)
    selection = _a_package_selection(manifest["selection"])
    page = _a_package_spec(manifest["spec"])
    prepared = require_closed(
        manifest["prepared"], _A_PACKAGE_PREPARED_KEYS, "prepared", error=ValueError,
    )
    if not canonical_equal(prepared["selection"], manifest["selection"]):
        raise ValueError("Reviewed package prepared.selection differs from selection.")
    if not canonical_equal(prepared["spec"], manifest["spec"]):
        raise ValueError("Reviewed package prepared.spec differs from spec.")
    for name in ("result_sha256", "evidence_sha256", "prepared_sha256"):
        require_sha256(prepared[name], f"prepared.{name}", error=ValueError)
    row_count = require_int(prepared["row_count"], "prepared.row_count", error=ValueError, minimum=1)
    figures = _a_package_prepared_assets(prepared["assets"])
    data = _a_package_data(manifest["data"])
    receipt = _a_package_receipt(manifest["receipt"])
    assets = asset_descriptors(
        manifest["assets"],
        _A_PACKAGE_ASSET_KEYS,
        _A_PACKAGE_V2_ASSET_NAMES if schema == _A_PACKAGE_SCHEMA else _A_PACKAGE_V1_ASSET_NAMES,
        "assets",
        error=ValueError,
    )
    require_canonical(manifest, raw, error=ValueError)
    references = _a_package_references(manifest["references"])

    _require_equal((
        ("references.result.sha256", references.result.sha256),
        ("prepared.result_sha256", prepared["result_sha256"]),
        ("data.result_sha256", data["result_sha256"]),
        ("receipt.result_sha256", receipt["result_sha256"]),
    ), "result binding")
    _require_equal((
        ("references.evidence.sha256", references.evidence.sha256),
        ("prepared.evidence_sha256", prepared["evidence_sha256"]),
        ("data.evidence_sha256", data["evidence_sha256"]),
        ("receipt.evidence_sha256", receipt["evidence_sha256"]),
    ), "evidence binding")
    _require_equal((
        ("prepared.prepared_sha256", prepared["prepared_sha256"]),
        ("data.prepared_sha256", data["prepared_sha256"]),
        ("receipt.prepared_sha256", receipt["prepared_sha256"]),
    ), "prepared binding")
    _require_equal((
        ("data.sha256", data["sha256"]),
        ("receipt.data_sha256", receipt["data_sha256"]),
    ), "data binding")
    _require_equal((
        ("prepared.row_count", row_count),
        ("data.row_count", data["row_count"]),
    ), "row count")
    if len(figures) != len(page.formats) or set(figures) != set(page.formats):
        raise ValueError("Reviewed package prepared.assets formats differ from spec.formats.")
    expected_names = {f"figure.{name}" for name in figures} | {_A_PACKAGE_DATA_NAME}
    if schema == _A_PACKAGE_SCHEMA:
        expected_names.add(_A_SUMMARY_NAME)
    if set(assets) != expected_names:
        raise ValueError(
            "Reviewed package assets do not list exactly the prepared figures and "
            f"{_A_PACKAGE_DATA_NAME}."
        )
    for name, (digest, byte_length) in figures.items():
        listed = assets[f"figure.{name}"]
        if (listed.sha256, listed.byte_length) != (digest, byte_length):
            raise ValueError(f"Reviewed package figure.{name} differs from prepared.assets.")
    listed = assets[_A_PACKAGE_DATA_NAME]
    if (listed.sha256, listed.byte_length) != (data["sha256"], data["byte_length"]):
        raise ValueError(f"Reviewed package {_A_PACKAGE_DATA_NAME} differs from data.")
    verify_inventory(root, assets, error=ValueError)
    if schema == _A_PACKAGE_SCHEMA:
        summary = read_package_file(root, _A_SUMMARY_NAME, error=ValueError)
        expected_header = ("\ufeff" + ",".join(_A_SUMMARY_COLUMNS) + "\r\n").encode("utf-8")
        if not summary.startswith(expected_header):
            raise ValueError("Reviewed package summary_ko.csv BOM or header differs from v2.")
    verify_csv_header(
        root, _A_PACKAGE_DATA_NAME, data["columns"], data["sha256"], error=ValueError,
    )
    return ReviewedAPackageView(
        schema_version=schema,
        domain="A",
        manifest_sha256=sha256(raw).hexdigest(),
        references=references,
        selection=selection,
        matplotlib_version=manifest["spec"]["matplotlib_version"],
        receipt=MappingProxyType(dict(receipt)),
        assets=MappingProxyType(dict(assets)),
        recorded_destination=receipt["destination"],
        prepared_sha256=prepared["prepared_sha256"],
        data_sha256=data["sha256"],
        row_count=row_count,
    )
