from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
from typing import Callable, Mapping, Sequence

from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
import numpy as np

from .nir_publication_export import _publish_files
from .nir_publication_quantities import publication_quantities
from .nir_publication_quantity_types import PublicationQuantityError
from .plotting import COMPONENT_COLORS, MATPLOTLIB_LOCK, component_curve
from .publication_metadata import parse_experimental_metadata
from .types import AnalysisResult, FitResult, RegionAnalysisResult, SpectralRecord


@dataclass(frozen=True)
class StarkFigureProfile:
    width_mm: float = 180.0
    height_mm: float = 145.0
    font_size: float = 8.0
    dpi: int = 300
    atlas_records_per_page: int = 6

    def __post_init__(self):
        if not all(np.isfinite(value) and value > 0 for value in
                   (self.width_mm, self.height_mm, self.font_size, self.dpi)):
            raise ValueError("Figure dimensions, font size and dpi must be positive.")
        if self.atlas_records_per_page not in (2, 4, 6, 8):
            raise ValueError("Atlas page size must be 2, 4, 6 or 8 records.")


@dataclass(frozen=True)
class StarkFigureAsset:
    panel_id: str
    region_id: str
    figure: Figure
    source_rows: tuple[dict[str, object], ...]
    caption: str
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def table_sha256(self) -> str:
        return hashlib.sha256(_json(self.source_rows).encode("utf-8")).hexdigest()


@dataclass
class _FitView:
    record: SpectralRecord
    fit: FitResult | None
    key: str
    status: str
    reason: str | None
    x: np.ndarray
    raw: np.ndarray
    native_indices: np.ndarray
    analysis_y: np.ndarray | None = None
    normalization: str = "unknown"
    baseline: np.ndarray | None = None
    fit_indices: np.ndarray | None = None
    residual: np.ndarray | None = None
    standardized: np.ndarray | None = None
    noise_reason: str | None = None
    preprocessing_difference: bool = False

    @property
    def score(self):
        return None if self.standardized is None else float(np.sqrt(np.mean(self.standardized**2)))


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _finite(value) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


def _potential(record: SpectralRecord) -> float | None:
    if record.metadata.get("is_voltage_applied") is False:
        return None
    return _finite(record.voltage)


def _spot(record: SpectralRecord) -> str:
    return record.spot_folder or record.spot_letter or "unknown"


def _metadata(record: SpectralRecord) -> dict[str, object]:
    declared = parse_experimental_metadata(record.metadata.get("publication_metadata"),
                                          observed_potential_v=_potential(record)).to_dict()
    return {**declared, "observed_spot_label": _spot(record), "record_id": record.filepath,
            "row_kind": "acquisition_metadata", "independent_unit_count": None,
            "independent_unit_count_reason": "not_established_by_figure"}


def _native_indices(full: np.ndarray, subset: np.ndarray) -> np.ndarray:
    if full.ndim != 1 or subset.ndim != 1 or np.any(np.diff(full) <= 0):
        raise ValueError("Native grids must be one-dimensional and strictly increasing.")
    indices = np.searchsorted(full, subset)
    if np.any(indices >= len(full)) or not np.array_equal(full[indices], subset):
        raise ValueError("Fit coordinates must be an exact native-grid subset; interpolation is forbidden.")
    return indices


def _view(record: SpectralRecord, fit: FitResult | None, bounds: tuple[float, float], working: SpectralRecord | None) -> _FitView:
    full_x = np.asarray(record.wavenumbers, dtype=float)
    full_y = np.asarray(record.intensities, dtype=float)
    if full_x.shape != full_y.shape or full_x.ndim != 1 or not np.all(np.isfinite(full_x)):
        raise ValueError("Raw spectrum coordinates and intensities must have matching native rows.")
    roi = (full_x >= bounds[0]) & (full_x <= bounds[1])
    indices = np.flatnonzero(roi)
    key = record.filepath + "|" + (fit.global_fit_id or "individual" if fit is not None else "not_fitted")
    view = _FitView(record, fit, key, "excluded_not_fitted" if fit is None else
                    "fit_success" if fit.success else "fit_failed", None if fit and fit.success else
                    "not_fitted" if fit is None else fit.error or "fit_failed",
                    full_x[roi], full_y[roi], indices)
    if working is not None:
        working_x = np.asarray(working.wavenumbers, dtype=float)
        positions = _native_indices(working_x, view.x)
        view.analysis_y = np.asarray(working.intensities, dtype=float)[positions]
        view.normalization = str(working.metadata.get("normalization", "not_declared"))
    if fit is None:
        return view
    if fit.x_corrected is not None and fit.baseline is not None:
        context_x = np.asarray(fit.x_corrected, dtype=float)
        baseline = np.asarray(fit.baseline, dtype=float)
        context_indices = _native_indices(full_x, context_x)
        if baseline.shape != context_x.shape:
            raise ValueError("Baseline does not match its native context grid.")
        positions = _native_indices(context_x, view.x)
        view.baseline = baseline[positions]
        if fit.y_corrected is not None:
            corrected = np.asarray(fit.y_corrected, dtype=float)
            if corrected.shape != baseline.shape:
                raise ValueError("Corrected signal does not match the baseline grid.")
            view.preprocessing_difference = not np.allclose(
                corrected + baseline, full_y[context_indices], rtol=1e-10, atol=1e-10, equal_nan=True)
    if not fit.success:
        return view
    if fit.x_roi is None or fit.y_roi is None or fit.fitted_y is None:
        view.status, view.reason = "fit_curve_unavailable", "fit_curve_arrays_missing"
        return view
    fitted_x = np.asarray(fit.x_roi, dtype=float)
    observed = np.asarray(fit.y_roi, dtype=float)
    fitted = np.asarray(fit.fitted_y, dtype=float)
    if observed.shape != fitted_x.shape or fitted.shape != fitted_x.shape or not len(fitted_x):
        raise ValueError("Fit curves must have matching nonempty native rows.")
    view.fit_indices = _native_indices(view.x, fitted_x)
    view.residual = observed - fitted
    sigma = None if fit.sigma is None else np.asarray(fit.sigma, dtype=float)
    if sigma is None or sigma.shape != fitted_x.shape or not np.all(np.isfinite(sigma) & (sigma > 0)):
        view.noise_reason = "positive_fit_noise_unavailable"
    elif not np.all(np.isfinite(view.residual)):
        view.noise_reason = "nonfinite_fit_residual"
    else:
        view.standardized = view.residual / sigma
    return view


def _display(value, length=42):
    text = str(value)
    return text if len(text) <= length else text[:length - 1] + "…"


def _figure(profile: StarkFigureProfile, title: str, *, height_mm=None) -> Figure:
    figure = Figure(figsize=(profile.width_mm / 25.4, (height_mm or profile.height_mm) / 25.4),
                    constrained_layout=True, facecolor="white")
    figure.suptitle(_display(title, 82), fontsize=profile.font_size + 2, fontweight="bold")
    return figure


def _finish(figure: Figure, profile: StarkFigureProfile):
    for axis in figure.axes:
        axis.tick_params(labelsize=profile.font_size)
        axis.xaxis.label.set_size(profile.font_size)
        axis.yaxis.label.set_size(profile.font_size)
        axis.title.set_size(profile.font_size + 0.5)
        axis.spines[["top", "right"]].set_visible(False)
    figure.set_dpi(profile.dpi)


def _row(view: _FitView, series: str, x=None, y=None, **extra) -> dict[str, object]:
    return {"record_id": view.record.filepath, "fit_id": view.key, "row_kind": series,
            "observed_spot_label": _spot(view.record), "potential_v": _potential(view.record),
            "x": _finite(x), "y": _finite(y), "status": view.status,
            "failure_reason": view.reason, **extra}


def _line(axis, rows, view, series, x, y, *, native_indices=None, **style):
    gid = f"{view.key}:{series}"
    axis.plot(x, y, gid=gid, **style)
    for point, (xx, yy) in enumerate(zip(x, y, strict=True)):
        rows.append(_row(view, series, xx, yy, artist_gid=gid,
                         point_index=point,
                         native_index=None if native_indices is None else int(native_indices[point]),
                         unavailable_reason=None if np.isfinite(yy) else "nonfinite_source_value"))


def _colors(records):
    potentials = sorted({_potential(record) for record in records} - {None})
    minimum, maximum = (potentials[0], potentials[-1]) if potentials else (0., 1.)
    if minimum == maximum:
        minimum, maximum = minimum - .5, maximum + .5
    norm = Normalize(minimum, maximum)
    cmap = LinearSegmentedColormap.from_list("stark_voltage", colormaps["viridis"](np.linspace(.08, .85, 256)))
    return lambda record: "#707070" if _potential(record) is None else cmap(norm(_potential(record))), ScalarMappable(norm=norm, cmap=cmap)


def _m1(records, views, region, profile):
    fig = _figure(profile, f"M1 | Measurement overview | {region.region.region_id}")
    raw_axis, roi_axis, matrix_axis, metadata_axis = fig.subplots(2, 2).ravel()
    rows: list[dict[str, object]] = []
    color, scalar = _colors(records)
    views_by_record = {view.record.filepath: view for view in views}
    for record in records:
        view = views_by_record[record.filepath]
        _line(raw_axis, rows, view, "raw_native", record.wavenumbers, record.intensities,
              native_indices=np.arange(len(record.wavenumbers)), color=color(record), lw=.6, alpha=.6)
        _line(roi_axis, rows, view, "raw_native_roi", view.x, view.raw,
              native_indices=view.native_indices, color=color(record), lw=.75, alpha=.7)
        rows.append(_metadata(record))
    raw_axis.axvspan(*region.region.bounds_cm1, color="#888888", alpha=.15)
    for axis, title in ((raw_axis, "A  Raw spectra"), (roi_axis, "B  Selected ROI")):
        axis.set(title=title, xlabel="Raman shift (cm⁻¹)", ylabel="Raw intensity (a.u.)")
    fig.colorbar(scalar, ax=[raw_axis, roi_axis], label="Potential (V; reference in metadata)", fraction=.04)
    spots = sorted({_spot(record) for record in records})
    potentials = sorted({_potential(record) for record in records} - {None})
    if any(_potential(record) is None for record in records):
        potentials.append(None)
    matrix = np.zeros((len(spots), len(potentials)), dtype=int)
    for i, spot in enumerate(spots):
        for j, potential in enumerate(potentials):
            ids = [r.filepath for r in records if _spot(r) == spot and _potential(r) == potential]
            matrix[i, j] = len(ids)
            rows.append({"row_kind": "observed_count", "observed_spot_label": spot,
                         "potential_v": potential, "count": len(ids), "record_ids": ids,
                         "zero_meaning": "no_record_observed_not_proof_of_planned_measurement"})
    if matrix.size:
        matrix_axis.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
        matrix_axis.set_xticks(range(len(potentials)), ["unknown" if u is None else f"{u:g}" for u in potentials])
        matrix_axis.set_yticks(range(len(spots)), [Path(spot).name or spot for spot in spots])
        for (i, j), count in np.ndenumerate(matrix):
            matrix_axis.text(j, i, str(count), ha="center", va="center", fontsize=profile.font_size,
                             color="white" if count > matrix.max() / 2 else "#111111")
    matrix_axis.set(title="C  Observed records per cell", xlabel="Potential (V)", ylabel="Observed spot label")
    declared = [_metadata(record) for record in records]
    refs = sorted({row["reference_scale"] for row in declared if row["reference_scale"] is not None})
    unknown_ref = sum(row["reference_scale"] is None for row in declared)
    time_n = sum(row["acquisition_time"] is not None for row in declared)
    electrode_n = sum(row["electrode_id"] is not None for row in declared)
    status_counts = {status: sum(v.status == status for v in views) for status in sorted({v.status for v in views})}
    metadata_axis.set_axis_off()
    metadata_axis.text(0, .98, "D  Acquisition information\n\n"
        f"{len(records)} observed records; {len(spots)} observed spot labels\n"
        f"Reference: {', '.join(refs) or 'unknown'}\nReference unknown: {unknown_ref}/{len(records)}\n"
        f"Declared acquisition time: {time_n}/{len(records)}\nDeclared electrode membership: {electrode_n}/{len(records)}\n"
        "Independent experiment count: not established\n\n" + "\n".join(f"{key}: {value}" for key, value in status_counts.items()),
        va="top", fontsize=profile.font_size, linespacing=1.45)
    caption = ("Native raw spectra and the selected ROI are displayed without resampling or normalization. "
               "Cells count observed records, including failed or excluded fits; empty cells do not establish planned missing acquisitions. "
               "Spot labels do not establish independent electrodes. Undeclared time, reference and hierarchy remain unknown; no acquisition sequence is invented.")
    _finish(fig, profile)
    return StarkFigureAsset("M1", region.region.region_id, fig, tuple(rows), caption,
                            {"record_ids": [r.filepath for r in records], "status_counts": status_counts,
                             "normalization": "none", "grid": "native", "independent_unit_count": None})


def _fit_panel(fig, axes, view, rows, profile, component_colors, title):
    raw_axis, axis, residual_axis = axes
    _line(raw_axis, rows, view, "raw_native_roi", view.x, view.raw, native_indices=view.native_indices,
          color="#242424", lw=.8, label="raw")
    raw_axis.set_ylabel("Raw (a.u.)")
    if view.analysis_y is not None:
        _line(axis, rows, view, "analysis_signal_native_roi", view.x, view.analysis_y,
              native_indices=view.native_indices, color="#242424", lw=.8, label="analysis signal")
    fit = view.fit
    if view.baseline is not None:
        _line(axis, rows, view, "baseline_native", view.x, view.baseline, native_indices=view.native_indices,
              color="#999999", lw=1, label="baseline")
    if view.status == "fit_success" and view.fit_indices is not None:
        x = view.x[view.fit_indices]
        baseline = None if view.baseline is None else view.baseline[view.fit_indices]
        indices = view.native_indices[view.fit_indices]
        if baseline is not None:
            _line(axis, rows, view, "model_plus_baseline_analysis_scale", x, fit.fitted_y + baseline,
                  native_indices=indices, color="#B2182B", lw=1.2, label="model + baseline")
            for component in fit.components:
                _line(axis, rows, view, f"component_plus_baseline_analysis_scale:{component.component_id}", x,
                      component_curve(fit, component, x) + baseline, native_indices=indices,
                      color=component_colors[component.component_id], ls="--", lw=.9,
                      label=f"{_display(component.component_id, 18)} + baseline")
        else:
            axis.text(.02, .04, "Baseline-restored model unavailable: baseline missing", transform=axis.transAxes,
                      fontsize=profile.font_size - 1, color="#B2182B")
        if view.standardized is not None:
            _line(residual_axis, rows, view, "standardized_residual", x, view.standardized,
                  native_indices=indices, color="#3B528B", lw=.8)
            residual_axis.set_ylabel("Residual / σ")
            noise_label = "estimated σ" if "estimated" in fit.likelihood else "σ: " + _display(fit.likelihood, 22)
            residual_axis.text(.02, .95, noise_label, transform=residual_axis.transAxes, va="top",
                               fontsize=profile.font_size - 1, bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none"})
        else:
            _line(residual_axis, rows, view, "unstandardized_residual", x, view.residual,
                  native_indices=indices, color="#3B528B", lw=.8)
            residual_axis.set_ylabel("Residual (a.u.)")
            residual_axis.text(.02, .90, "σ unavailable", transform=residual_axis.transAxes, va="top", fontsize=profile.font_size - 1)
        residual_axis.axhline(0, color="#555555", lw=.6, ls=":")
    else:
        residual_axis.text(.5, .5, view.reason or view.status, transform=residual_axis.transAxes,
                           ha="center", va="center", fontsize=profile.font_size, wrap=True)
        residual_axis.set_ylabel("Unavailable")
        residual_axis.set_yticks([])
        residual_axis.spines["left"].set_visible(False)
    score_label = "RMS unavailable" if view.score is None else f"RMS(r/σ) = {view.score:.3g}"
    u = _potential(view.record)
    raw_axis.set_title(f"{title} | {_display(Path(_spot(view.record)).name, 18)}\nU = {'unknown' if u is None else f'{u:g} V'}; {score_label}", loc="left")
    raw_axis.tick_params(labelbottom=False)
    axis.tick_params(labelbottom=False)
    axis.set_ylabel("Analysis intensity")
    residual_axis.set_xlabel("Raman shift (cm⁻¹)")
    rows.append(_status_row(view))


def _status_row(view):
    fit = view.fit
    return _row(view, "fit_status", residual_score=view.score,
                noise_provenance=None if fit is None else fit.likelihood,
                noise_unavailable_reason=view.noise_reason,
                preprocessing_difference=view.preprocessing_difference, normalization=view.normalization,
                shape_sharing=None if fit is None else fit.fit_strategy,
                covariance_status="unavailable" if fit is None or fit.covariance is None else "provided")


def _fit_asset(panel_id, views, region, profile, colors, *, titles=None, metadata=None):
    rows: list[dict[str, object]] = []
    pairs = max(1, (len(views) + 1) // 2)
    height = max(profile.height_mm, pairs * 88.)
    fig = _figure(profile, f"{panel_id} | Fit and residual review | {region.region.region_id}", height_mm=height)
    grid = fig.add_gridspec(pairs * 3, 2, height_ratios=[1, 2.5, 1] * pairs)
    for index, view in enumerate(views):
        pair, column = divmod(index, 2)
        raw = fig.add_subplot(grid[3 * pair, column])
        top = fig.add_subplot(grid[3 * pair + 1, column], sharex=raw)
        bottom = fig.add_subplot(grid[3 * pair + 2, column], sharex=raw)
        _fit_panel(fig, (raw, top, bottom), view, rows, profile, colors,
                   titles[index] if titles else f"Record {index + 1}")
    if not views:
        axis = fig.add_subplot(grid[:, :]); axis.set_axis_off()
        axis.text(.5, .5, "No record available", ha="center", va="center")
    legend_entries = {}
    for axis in fig.axes:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            legend_entries.setdefault(label, handle)
    if legend_entries:
        fig.legend(list(legend_entries.values()), list(legend_entries), loc="outside lower center",
                   ncols=min(3, len(legend_entries)), fontsize=max(6, profile.font_size - 1), frameon=False)
    caption = ("Original raw spectra are shown separately from the analysis signal because preprocessing may normalize intensity. "
               "Analysis signal, baseline and baseline-restored model use original measured coordinates. "
               "Model plus baseline remains on the analysis intensity scale. Component lines each include the baseline and must not be summed directly. Residuals use the fitted baseline-corrected signal; "
               "standardization divides by the producer's recorded σ (likelihood and availability are in source data). "
               "Preprocessing differences from raw are recorded. No fit or unavailable noise is displayed as a zero residual. "
               "Global-voltage fits share shape by model constraint; their constant shape is not evidence of experimental stability. "
               "Missing covariance means unavailable uncertainty, not zero uncertainty.")
    _finish(fig, profile)
    return StarkFigureAsset(panel_id, region.region.region_id, fig, tuple(rows), caption,
                            {"record_ids": [v.record.filepath for v in views], "fit_ids": [v.key for v in views], **(metadata or {})})


def _shape_rows(views, bounds):
    rows = []
    for view in views:
        fit = view.fit
        if fit is None or not fit.success:
            rows.append(_row(view, "shape_unavailable", unavailable_reason=view.reason))
            continue
        try:
            quantities = publication_quantities(fit, bounds)
        except PublicationQuantityError as exc:
            rows.append(_row(view, "shape_unavailable", unavailable_reason=exc.reason))
            continue
        areas = np.asarray([q.area for q in quantities.components])
        total_area = float(np.sum(areas))
        for index, (component, quantity) in enumerate(zip(fit.components, quantities.components, strict=True)):
            errors = quantity.standard_errors
            asymmetry = component.asymmetry if fit.model_family == "asymmetric_pseudo_voigt" else 0.
            asymmetry_se = None
            if fit.model_family == "asymmetric_pseudo_voigt" and fit.covariance is not None and quantities.uncertainty_kind == "conditional_local":
                parameter = fit.parameter_order.index(f"component_{index}.asymmetry")
                variance = float(fit.covariance[parameter, parameter])
                asymmetry_se = float(np.sqrt(variance)) if np.isfinite(variance) and variance >= 0 else None
            fraction = quantity.area / total_area if total_area > 0 else None
            fraction_se = None
            if fraction is not None and quantities.derived_covariance is not None:
                gradient = np.zeros(4 * len(areas))
                gradient[3::4] = -quantity.area / total_area**2
                gradient[4 * index + 3] += 1 / total_area
                variance = float(gradient @ quantities.derived_covariance @ gradient)
                if variance >= 0 and np.isfinite(variance):
                    fraction_se = float(np.sqrt(variance))
            definitions = (
                ("center_cm1", quantity.center_cm1, None if errors is None else errors[0], "cm⁻¹", "component_model_maximum"),
                ("fwhm_cm1", quantity.fwhm_cm1, None if errors is None else errors[1], "cm⁻¹", "continuous_model_half_maximum_crossing_distance"),
                ("height", quantity.height, None if errors is None else errors[2], "a.u.", "component_model_maximum_intensity_above_baseline"),
                ("area", quantity.area, None if errors is None else errors[3], "a.u. cm⁻¹", "continuous_component_integral_over_declared_roi"),
                ("asymmetry", asymmetry, asymmetry_se, "dimensionless", "model_width_parameter_a_in_sigma(x)=sigma*(1+a*tanh((x-center)/sigma));symmetric_model_implies_zero"),
                ("component_fraction", fraction, fraction_se, "dimensionless", "component_roi_model_area/sum_all_component_roi_model_areas"),
            )
            for name, value, se, units, definition in definitions:
                rows.append(_row(view, "shape_quantity", component_id=component.component_id, quantity=name,
                                 value=_finite(value), standard_error=_finite(se), units=units, definition=definition,
                                 uncertainty_kind="conditional_local_1se" if se is not None else "unavailable",
                                 uncertainty_unavailable_reason=None if se is not None else quantities.uncertainty_unavailable_reason or "shape_interval_not_produced",
                                 roi_lower_cm1=float(bounds[0]), roi_upper_cm1=float(bounds[1]),
                                 shape_sharing=fit.fit_strategy, center_definition="component_model_maximum",
                                 model_family=fit.model_family, variant_id="selected_public_pipeline_fit",
                                 fraction_denominator=total_area if name == "component_fraction" else None))
    return rows


def _shape_asset(views, region, profile, colors, challenger_rows):
    rows = _shape_rows(views, region.region.bounds_cm1)
    fig = _figure(profile, f"M2 | Shape versus potential | {region.region.region_id}")
    axes = fig.subplots(2, 2).ravel()
    labels = (("fwhm_cm1", "FWHM (cm⁻¹)"), ("area", "ROI model area (a.u. cm⁻¹)"),
              ("asymmetry", "Model asymmetry parameter"), ("component_fraction", "ROI component area fraction"))
    spots = sorted({_spot(view.record) for view in views})
    markers = ("o", "s", "^", "D", "v", "P", "X", "*")
    for axis, (quantity, label) in zip(axes, labels, strict=True):
        for component_id in colors:
            for spot_index, spot in enumerate(spots):
                selected = [row for row in rows if row.get("quantity") == quantity and row.get("component_id") == component_id
                            and row["observed_spot_label"] == spot and row["potential_v"] is not None and row["value"] is not None]
                selected.sort(key=lambda row: (row["potential_v"], row["record_id"], row["fit_id"]))
                if not selected:
                    continue
                x = [row["potential_v"] for row in selected]; y = [row["value"] for row in selected]
                gid = f"shape:{quantity}:{component_id}:{spot}"
                axis.plot(x, y, color=colors[component_id], marker=markers[spot_index % len(markers)],
                          lw=.7, ms=3, gid=gid, label=f"{_display(component_id, 18)}; {_display(Path(spot).name, 18)}")
                for row in selected:
                    row["artist_gid"] = gid
                    if row["standard_error"] is not None:
                        axis.errorbar(row["potential_v"], row["value"], yerr=row["standard_error"],
                                      color=colors[component_id], lw=.6, capsize=1.5)
        axis.set(xlabel="Potential (V)", ylabel=label)
        if not axis.lines:
            axis.text(.5, .5, "Shape quantity unavailable", transform=axis.transAxes, ha="center")
    handles, names = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, loc="outside lower center", ncols=min(3, len(names)),
                   fontsize=max(5.5, profile.font_size - 1.5), frameon=False)
    caption = ("FWHM uses continuous half-height crossings; component areas integrate the continuous model over the declared ROI, "
               "not an infinite or native-grid sum. Fractions divide by the sum of component model areas over that same ROI. "
               "Asymmetry is the empirical model width parameter; the symmetric family fixes it to zero. "
               "Bars, where available, are ±1 conditional local SE; missing covariance is not zero. "
               "Lines connect observations only. Shared shape is a fit constraint, not evidence of shape stability. "
               "Centers remain free by record. These model parameters are not chemical species assignments.")
    _finish(fig, profile)
    return StarkFigureAsset("M2-shape", region.region.region_id, fig, tuple(rows), caption,
                            {"record_ids": [v.record.filepath for v in views], "shape_constraint": "see_each_source_row",
                             "challenger_display": "separate_panels" if challenger_rows else "not_supplied"})



def _challenger_assets(summaries, region, profile):
    """Draw declared challenger quantities, without equating them with primary quantities."""
    assets = []
    matching = [dict(item) for item in summaries if item.get("region_id", region.region.region_id) == region.region.region_id]
    grouped = {}
    for item in matching:
        variant_id = item.get("variant_id")
        if not isinstance(variant_id, str) or not variant_id:
            raise ValueError("Challenger rows require a declared variant_id.")
        if item.get("producer_id") != "native_spectral_challenger/v1":
            raise ValueError("Challenger rows require the explicit native_spectral_challenger/v1 producer.")
        group = grouped.setdefault(variant_id, {"summary": None, "shapes": []})
        if "shapes" in item:
            if group["summary"] is not None:
                raise ValueError("Duplicate challenger summary identity.")
            group["summary"] = item
            group["shapes"].extend(dict(row) for row in item["shapes"])
        else:
            group["shapes"].append(item)
    labels = (("fwhm_cm1", "FWHM (cm⁻¹)"), ("area", "Native ROI area (a.u. cm⁻¹)"),
              ("asymmetry_parameter", "Model asymmetry parameter"), ("component_fraction", "Native ROI area fraction"))
    for index, (variant_id, group) in enumerate(sorted(grouped.items())):
        summary = group["summary"] or {"variant_id": variant_id, "producer_id": "native_spectral_challenger/v1",
            "fit_success": None, "failure_reasons": ["fit_status_not_supplied"], "shape_scope": None}
        source = [{**summary, "row_kind": "challenger_summary"}]
        shapes = [{**row, "row_kind": "challenger_shape", "variant_id": variant_id,
                   "producer_id": summary["producer_id"], "fit_success": summary["fit_success"],
                   "shape_scope": summary.get("shape_scope"), "standard_error": None,
                   "uncertainty_unavailable_reason": "shape_intervals_not_produced_by_challenger"} for row in group["shapes"]]
        for shape in shapes:
            expected = (("fwhm_cm1", "fwhm_definition", "full_model_half_maximum_roots"),
                        ("area", "area_definition", "trapezoid_on_native_observed_ROI"),
                        ("component_fraction", "fraction_denominator", "sum_of_component_native_ROI_areas"))
            if any(shape.get(value) is not None and shape.get(definition) != required for value, definition, required in expected):
                raise ValueError("Challenger quantity definition is absent or unsupported.")
        source.extend(shapes)
        _json(source)
        panel_id = f"M2-challenger-{index + 1:03d}"
        fig = _figure(profile, f"M2 | Challenger shape | {_display(variant_id, 35)}")
        axes = fig.subplots(2, 2).ravel()
        component_ids = sorted({str(row["component_id"]) for row in shapes})
        scopes = sorted({str(row.get("observed_spot_label", "unknown")) for row in shapes})
        for axis, (quantity, label) in zip(axes, labels, strict=True):
            for component_index, component_id in enumerate(component_ids):
                for spot in scopes:
                    selected = [row for row in shapes if str(row["component_id"]) == component_id
                        and str(row.get("observed_spot_label", "unknown")) == spot
                        and row.get("potential_v") is not None and row.get(quantity) is not None]
                    selected.sort(key=lambda row: (row["potential_v"], row["record_id"]))
                    if not selected:
                        continue
                    gid = f"challenger:{variant_id}:{component_id}:{spot}:{quantity}"
                    # Points avoid asserting continuity between records whose spot membership is unknown.
                    axis.plot([row["potential_v"] for row in selected], [row[quantity] for row in selected],
                        ls="none", marker="o" if summary["fit_success"] else "x", ms=3,
                        color=COMPONENT_COLORS[component_index % len(COMPONENT_COLORS)], gid=gid,
                        label=f"{_display(component_id, 20)}; {_display(spot, 18)}")
                    for row in selected:
                        row.setdefault("artist_gids", {})[quantity] = gid
            axis.set(xlabel="Potential (V)", ylabel=label)
            if not axis.lines:
                axis.text(.5, .5, "Challenger quantity unavailable", transform=axis.transAxes, ha="center", fontsize=profile.font_size)
        handles, names = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, names, loc="outside lower center", ncols=min(3, len(names)), fontsize=profile.font_size - 1, frameon=False)
        state = "eligible" if summary["fit_success"] else "ineligible or unknown status"
        axes[0].text(.02, .97, f"{summary.get('shape_scope') or 'scope unknown'}; {state}",
                     transform=axes[0].transAxes, va="top", fontsize=profile.font_size - 1,
                     bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
        caption = ("Native spectral challenger producer; this is distinct from the selected public pipeline. "
            "FWHM is the full-model half-maximum root distance. Area is the trapezoid integral on the observed native ROI, "
            "and fractions divide by the sum of those component native ROI areas. These areas are not the primary continuous-model ROI integrals. "
            "No source curve is resampled. Matrix-shared shape is a model constraint; voltage-linear and record-free shapes are separate candidates. "
            "Points show declared challenger values; crosses retain ineligible or unknown fits. Missing shape covariance is not a zero interval. "
            f"Variant: {variant_id}. Scope: {summary.get('shape_scope')}. Failures: {summary.get('failure_reasons', [])}.")
        _finish(fig, profile)
        assets.append(StarkFigureAsset(panel_id, region.region.region_id, fig, tuple(source), caption,
            {"variant_id": variant_id, "producer_id": summary["producer_id"], "fit_success": summary["fit_success"],
             "shape_scope": summary.get("shape_scope"), "area_definition": "trapezoid_on_native_observed_ROI"}))
    return assets


def _groups(result, region_id):
    records = tuple(sorted(result.raw_records, key=lambda record: record.filepath))
    if len({record.filepath for record in records}) != len(records):
        raise ValueError("Figure input raw record IDs must be unique.")
    if not records:
        raise ValueError("M1/M2 require the original raw spectra.")
    working = {record.filepath: record for record in result.records}
    regions = [r for r in result.region_results if region_id is None or r.region.region_id == region_id]
    if region_id is not None and not regions:
        raise ValueError(f"Unknown region: {region_id}")
    for region in regions:
        fits_by_record: dict[str, list[FitResult]] = {}
        for fit in region.fits:
            fits_by_record.setdefault(fit.filepath, []).append(fit)
        if set(fits_by_record) - {record.filepath for record in records}:
            raise ValueError("Fit source IDs are absent from raw spectra.")
        views = [_view(record, fit, region.region.bounds_cm1, working.get(record.filepath)) for record in records
                 for fit in fits_by_record.get(record.filepath, [None])]
        if len({view.key for view in views}) != len(views):
            raise ValueError("Duplicate fit identities in figure input.")
        yield records, region, views


def build_stark_fit_figures(result: AnalysisResult, *, region_id: str | None = None,
                            include_atlas: bool = True, profile: StarkFigureProfile | None = None,
                            challenger_rows: Sequence[Mapping[str, object]] = (),
                            panel_ids: Sequence[str] | None = None) -> tuple[StarkFigureAsset, ...]:
    profile = profile or StarkFigureProfile()
    requested = None if panel_ids is None else set(panel_ids)
    if requested is not None and any(p not in {"P0", "M1", "M2", "M2-shape", "M2-challenger", "S1"} and not re.fullmatch(r"(?:S1|M2-challenger)-\d{3}", p) for p in requested):
        raise ValueError("Unknown fit figure panel ID.")
    def wanted(panel):
        return requested is None or panel in requested or (panel.startswith("S1-") and "S1" in requested) or (panel.startswith("M2-challenger-") and "M2-challenger" in requested)
    if challenger_rows and region_id is None and len(result.region_results) > 1 and any("region_id" not in row for row in challenger_rows):
        raise ValueError("Challengers require region_id for multiple-region input.")
    assets = []
    with MATPLOTLIB_LOCK:
        for records, region, views in _groups(result, region_id):
            component_ids = sorted({c.component_id for v in views if v.fit for c in v.fit.components})
            colors = {cid: COMPONENT_COLORS[i % len(COMPONENT_COLORS)] for i, cid in enumerate(component_ids)}
            if wanted("P0") and (requested is not None or any("endpoint_leveling" in r.metadata for r in result.records)):
                from .stark_preprocessing_evidence import build_preprocessing_asset
                assets.append(build_preprocessing_asset(result, region, profile))
            if wanted("M1"):
                assets.append(_m1(records, views, region, profile))
            eligible = sorted((v for v in views if v.score is not None), key=lambda v: (v.score, v.key))
            if len(eligible) == 1:
                chosen, titles = eligible, ["Only eligible residual"]
            elif eligible:
                chosen = [eligible[(len(eligible) - 1) // 2], eligible[-1]]
                titles = ["Median residual", "Worst residual"]
            else:
                chosen, titles = views[:2], ["No ranked fit"] * min(2, len(views))
            if wanted("M2"):
                assets.append(_fit_asset("M2", chosen, region, profile, colors, titles=titles,
                    metadata={"selection_rule": "sort(RMS((corrected_y-model)/sigma),fit_id); lower median and maximum",
                              "selection_eligible_count": len(eligible), "selection_unavailable_count": len(views) - len(eligible)}))
            if wanted("M2-shape"):
                assets.append(_shape_asset(views, region, profile, colors, challenger_rows))
            if challenger_rows and (requested is None or any(p.startswith("M2-challenger") for p in requested)):
                assets.extend(a for a in _challenger_assets(challenger_rows, region, profile) if wanted(a.panel_id))
            if include_atlas:
                page_size = profile.atlas_records_per_page
                for start in range(0, len(views), page_size):
                    page_id = f"S1-{start // page_size + 1:03d}"
                    if not wanted(page_id):
                        continue
                    assets.append(_fit_asset(page_id, views[start:start + page_size], region, profile, colors,
                                             metadata={"coverage": "all_observed_records_including_failed_and_excluded"}))
        for asset in assets:
            _json(asset.source_rows)
            _json(asset.metadata)
    return tuple(assets)


def _series_rows(view, series, x, y, native_indices):
    return [_row(view, series, xx, yy, point_index=i, native_index=int(native_indices[i]),
                 unavailable_reason=None if np.isfinite(yy) else "nonfinite_source_value")
            for i, (xx, yy) in enumerate(zip(x, y, strict=True))]


def stark_fit_source_tables(result: AnalysisResult, *, region_id: str | None = None) -> dict[str, tuple[dict[str, object], ...]]:
    tables = {key: [] for key in ("acquisition_metadata", "native_spectra", "fit_spectra", "centers_shape", "fit_status")}
    seen_raw = set()
    for records, region, views in _groups(result, region_id):
        region_rows = []
        for view in views:
            record = view.record
            if record.filepath not in seen_raw:
                tables["acquisition_metadata"].append(_metadata(record))
                tables["native_spectra"].extend(_series_rows(view, "raw_native", record.wavenumbers,
                    record.intensities, np.arange(len(record.wavenumbers))))
                seen_raw.add(record.filepath)
            region_rows.extend(_series_rows(view, "raw_native_roi", view.x, view.raw, view.native_indices))
            if view.analysis_y is not None:
                region_rows.extend(_series_rows(view, "analysis_signal_native_roi", view.x, view.analysis_y, view.native_indices))
            if view.baseline is not None:
                region_rows.extend(_series_rows(view, "baseline_native", view.x, view.baseline, view.native_indices))
            fit = view.fit
            if view.fit_indices is not None:
                x, indices = view.x[view.fit_indices], view.native_indices[view.fit_indices]
                series = [("observed_corrected", fit.y_roi), ("model_corrected", fit.fitted_y),
                          ("residual_corrected", view.residual)]
                if view.standardized is not None:
                    series.extend((("standardized_residual", view.standardized), ("sigma", fit.sigma)))
                if view.baseline is not None:
                    baseline = view.baseline[view.fit_indices]
                    series.append(("model_plus_baseline_analysis_scale", fit.fitted_y + baseline))
                    series.extend((f"component_plus_baseline_analysis_scale:{c.component_id}", component_curve(fit, c, x) + baseline)
                                  for c in fit.components)
                for name, y in series:
                    region_rows.extend(_series_rows(view, name, x, y, indices))
            tables["fit_status"].append({**_status_row(view), "region_id": region.region.region_id})
        tables["fit_spectra"].extend({**row, "region_id": region.region.region_id} for row in region_rows)
        tables["centers_shape"].extend({**row, "region_id": region.region.region_id} for row in _shape_rows(views, region.region.bounds_cm1))
    from .stark_preprocessing_evidence import preprocessing_source_tables
    tables.update(preprocessing_source_tables(result, region_id=region_id))
    result_tables = {key: tuple(rows) for key, rows in tables.items()}
    _json(result_tables)
    return result_tables


def export_stark_fit_assets(assets: Sequence[StarkFigureAsset], output_dir: str | Path,
                            *, profile: StarkFigureProfile | None = None,
                            cancel_check: Callable[[], bool] | None = None,
                            progress_callback: Callable[[str, int, int], None] | None = None) -> Path:
    """Save staged format files, then publish atomically after the final cancel check.

    Progress counts staged format files, not publication completion. Cancellation
    is cooperative between format saves; an active Matplotlib save finishes first.
    """
    def check_cancel():
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Figure export cancelled.")

    total = max(1, 5 * len(assets))
    def progress(message, done):
        if progress_callback is not None:
            progress_callback(message, done, total)

    check_cancel()
    progress("Preparing publication figures", 0)
    check_cancel()
    profile = profile or StarkFigureProfile()
    destination = Path(output_dir).expanduser().resolve(strict=False)
    if os.path.lexists(destination):
        raise FileExistsError(f"Figure destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.stark-", dir=destination.parent) as temp:
        temporary = Path(temp)
        files, entries = [], []
        with MATPLOTLIB_LOCK:
            for index, asset in enumerate(assets):
                check_cancel()
                panel_slug = re.sub(r"[^A-Za-z0-9_-]", "_", asset.panel_id)[:32]
                stem = f"{index + 1:03d}-{panel_slug}-{hashlib.sha256(asset.region_id.encode()).hexdigest()[:10]}"
                for suffix in ("pdf", "svg", "png"):
                    check_cancel()
                    path = temporary / f"{stem}.{suffix}"
                    asset.figure.savefig(path, dpi=profile.dpi, facecolor="white")
                    files.append(path.name)
                    progress(f"Saved {asset.panel_id} {suffix.upper()}", len(files))
                check_cancel()
                table_path = temporary / f"{stem}.csv"
                fieldnames = sorted({key for row in asset.source_rows for key in row})
                with table_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows({key: _json(value) if isinstance(value, (list, dict, tuple)) else value
                                      for key, value in row.items()} for row in asset.source_rows)
                files.append(table_path.name)
                progress(f"Saved {asset.panel_id} source CSV", len(files))
                check_cancel()
                caption_path = temporary / f"{stem}-caption.txt"
                caption_path.write_text(asset.caption + "\n", encoding="utf-8")
                files.append(caption_path.name)
                progress(f"Saved {asset.panel_id} caption", len(files))
                entries.append({"panel_id": asset.panel_id, "region_id": asset.region_id, "stem": stem,
                                "table_sha256": asset.table_sha256, "table_rows": len(asset.source_rows),
                                "physical_size_mm": [float(v * 25.4) for v in asset.figure.get_size_inches()],
                                "caption": asset.caption, "metadata": asset.metadata})
        check_cancel()
        manifest = {"schema_version": 1, "type": "stark_fit_figure_export", "figures": entries,
                    "assets": [{"path": name, "sha256": hashlib.sha256((temporary / name).read_bytes()).hexdigest()} for name in files]}
        (temporary / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8")
        progress("Publishing publication figures", len(files))
        check_cancel()
        _publish_files(temporary, destination, tuple(files))
    return destination / "manifest.json"
