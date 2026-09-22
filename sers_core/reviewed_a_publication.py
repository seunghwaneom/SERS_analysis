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
from typing import Literal

from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import __version__ as matplotlib_version
import numpy as np

from ._atomic_publication import _atomic_rename_noreplace
from .nir_publication_quantities import publication_quantities
from .plotting import MATPLOTLIB_LOCK, component_curve
from .publication_export import FixedPageSpec, export_fixed_page_figure
from .reporting import AReference, AReferenceBundle, build_a_references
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
)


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

    def __post_init__(self) -> None:
        for name in ("x", "y", "potential_v", "standard_error"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Reviewed A row {name} must be finite.")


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


def _resolved_rows(
    result: AnalysisResult,
    selection: AFigureSelection,
) -> tuple[AFigureRow, ...]:
    rows: list[AFigureRow] = []
    for fit in _resolved_fits(result, selection):
        voltage = float(fit.voltage) if fit.voltage is not None and math.isfinite(fit.voltage) else None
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
) -> Figure:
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
        fit_axis.set_ylabel("Intensity")
        residual_axis.set_ylabel("Residual")
        residual_axis.set_xlabel("Raman shift (cm$^{-1}$)")
        fit_axis.legend(fontsize=7)
    else:
        # Short labels: a rotated label longer than its axis overlaps the
        # neighbouring panel on narrow single-column pages.
        series_names = (
            ("center_cm1", "Center\n(cm$^{-1}$)"),
            ("height", "Height"),
        ) if selection.figure_id == "potential_position_intensity" else (
            ("area", "ROI area"),
            ("fwhm_cm1", "FWHM\n(cm$^{-1}$)"),
        )
        axes = figure.subplots(2, 1, sharex=True)
        for axis, (series, label) in zip(axes, series_names, strict=True):
            selected = [row for row in rows if row.series == series]
            for component_index in selection.component_indices:
                component_rows = [
                    row
                    for row in selected
                    if row.component_index == component_index
                ]
                axis.scatter(
                    [row.x for row in component_rows],
                    [row.y for row in component_rows],
                    s=18,
                    label=f"component {component_index + 1}",
                )
                tracks = sorted({
                    row.track_id
                    for row in component_rows
                    if row.track_id is not None
                })
                for track in tracks:
                    tracked = sorted(
                        (
                            row
                            for row in component_rows
                            if row.track_id == track
                        ),
                        key=lambda row: (row.x, row.record_id),
                    )
                    axis.plot(
                        [row.x for row in tracked],
                        [row.y for row in tracked],
                        linewidth=0.8,
                    )
                uncertain = [
                    row
                    for row in component_rows
                    if row.standard_error is not None
                ]
                if uncertain:
                    axis.errorbar(
                        [row.x for row in uncertain],
                        [row.y for row in uncertain],
                        yerr=[row.standard_error for row in uncertain],
                        fmt="none",
                        capsize=2,
                        linewidth=0.8,
                    )
            axis.set_ylabel(label)
            axis.ticklabel_format(axis="y", useOffset=False, style="plain")
            axis.grid(color="#d9e2ec", linewidth=0.8)
        # Both panels share the component markers, so one legend suffices.
        axes[0].legend(
            fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01),
            ncol=min(2, len(selection.component_indices)),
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
    caption = _wrap_to_width(
        "Conditional local errors (1 SE); unavailable uncertainty is not zero.\n"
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
        rows = previous.rows
    else:
        rows = _resolved_rows(result, selection)
    _check_cancel(cancel_check)
    assets: list[PreparedAFigureAsset] = []
    with MATPLOTLIB_LOCK, publication_rc_context(PublicationStyle(font_size=8.0)):
        figure = _render_figure(selection, rows, spec)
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
            "schema_version": "sers-reviewed-a-data/v1",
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
    manifest = {
        "schema_version": "sers-reviewed-a-package/v1",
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
