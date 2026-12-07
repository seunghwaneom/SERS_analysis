from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from threading import RLock
from textwrap import fill
import hashlib
import json
from pathlib import Path
import os
import re
import secrets
import shutil
import stat
from typing import Any, Callable, cast

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, to_rgba
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Patch
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .analysis import _linear_fit_with_scores, compute_correlated_slope_inference
from .chart_theme import COMPONENT_SERIES_COLORS, SERIES_CYCLE
from .config import validate_resolved_analysis_plan
from .display_formatting import (
    format_measurement,
    format_millivolt,
    format_wavenumber,
    voltage_axis_limits,
    voltage_colour_position,
    voltage_palette_index,
)
from .models import asymmetric_pseudo_voigt, pseudo_voigt
from .publication_export import export_publication_figure
from .nir_publication_plot import (
    build_nir_publication_figures as _build_nir_publication_figures,
)
from .nir_publication_plot_types import PublicationFigureAsset
from .nir_publication_export import export_nir_publication_figures as _export_nir_publication_figures
from .nir_publication_result import PublicationQuantificationResult
from .types import (
    AnalysisResult,
    FitResult,
    GalleryBuildResult,
    GalleryManifestEntry,
    GalleryOmission,
    MANDATORY_GALLERY_FIGURE_NAMES,
    MatrixFitProvenance,
    OPTIONAL_GALLERY_FIGURE_NAMES,
    PeakComponentFit,
    RegionAnalysisResult,
    ResolvedAnalysisPlan,
    SpectralRecord,
    SpotSlopeResult,
    canonical_json_bytes,
)
from .visuals import VisualStyle, get_visual_style
from .workspace_ux import result_intensity_unit

# One lock shared by native canvases, notebook rendering, and the Agg worker.
MATPLOTLIB_LOCK = RLock()
_HEADLESS_FIGURES: ContextVar[bool] = ContextVar("sers_headless_figures", default=False)
COMPONENT_COLORS = COMPONENT_SERIES_COLORS
COMPONENT_LINESTYLES = ("--", "-.", ":")
JOINT_GALLERY_FIGURE_NAMES = ("joint-component-overlay", "joint-center-voltage")


@contextmanager
def headless_figures():
    """Create only object-oriented figures in this thread; never change backends."""
    token = _HEADLESS_FIGURES.set(True)
    try:
        yield
    finally:
        _HEADLESS_FIGURES.reset(token)



def _serialized_matplotlib(function):
    @wraps(function)
    def render(*args, **kwargs):
        with MATPLOTLIB_LOCK:
            return function(*args, **kwargs)
    return render


def _serialized_matplotlib_iterator(function):
    @wraps(function)
    def render(*args, **kwargs):
        iterator = function(*args, **kwargs)
        try:
            while True:
                with MATPLOTLIB_LOCK:
                    try:
                        item = next(iterator)
                    except StopIteration:
                        return
                yield item
                del item
        finally:
            with MATPLOTLIB_LOCK:
                iterator.close()
    return render


def _figure(**kwargs) -> Figure:
    figure = Figure(**kwargs)
    FigureCanvasAgg(figure)
    return figure


def _close_figure(figure: Figure) -> None:
    """Release figure artists without relying on pyplot global state."""
    figure.clear()


def _subplots(nrows=1, ncols=1, *, squeeze=True, sharex=False, sharey=False,
              gridspec_kw=None, **kwargs):
    figure = _figure(**kwargs)
    return figure, figure.subplots(nrows, ncols, squeeze=squeeze, sharex=sharex,
                                  sharey=sharey, gridspec_kw=gridspec_kw)


@_serialized_matplotlib
def build_nir_publication_figures(
    result: PublicationQuantificationResult,
    *,
    style: VisualStyle | None = None,
) -> tuple[PublicationFigureAsset, ...]:
    """Build all exact-table-backed NIR publication figure groups."""
    visual = (
        style
        if style is not None
        else get_visual_style("paper", "light", export=True)
    )
    return _build_nir_publication_figures(result, visual)


@_serialized_matplotlib
def export_nir_publication_figures(
    assets: tuple[PublicationFigureAsset, ...], output_dir: str | Path,
) -> Path:
    """Export exact NIR publication assets through the plotting surface."""
    return _export_nir_publication_figures(assets, output_dir)


#: One colour and marker per SPOT letter A-G, shared by display figures. The
#: first six colours match the publication palette order; G uses dark grey
#: instead of the low-contrast yellow.
SPOT_COLORS = SERIES_CYCLE
SPOT_MARKERS = ("o", "s", "^", "D", "v", "P", "X")

# Smoothly ordered colours in fixed -1000..1000 mV, 50 mV steps.
# The same potential keeps its colour when datasets or display ranges change.
VOLTAGE_COLORS = tuple(tuple(colour) for colour in mpl.colormaps["turbo"](np.linspace(0, 1, 41)))


def spot_style(spot: str) -> tuple[str, str]:
    """Fixed (colour, marker) for a SPOT id such as "A", "SPOT A" or "SPOTA1"."""
    match = re.search(r"SPOT\s*([A-Za-z])", spot) or re.match(r"\s*([A-Za-z])", spot)
    index = (ord(match.group(1).upper()) - ord("A")) if match else sum(map(ord, spot))
    return SPOT_COLORS[index % len(SPOT_COLORS)], SPOT_MARKERS[index % len(SPOT_MARKERS)]


def component_style(index: int) -> dict[str, object]:
    return {"color": COMPONENT_COLORS[index % len(COMPONENT_COLORS)],
            "ls": COMPONENT_LINESTYLES[index % len(COMPONENT_LINESTYLES)],
            "label": f"P{index + 1}"}


CM_INV = "cm⁻¹"
CENTER_VOLTAGE_MANIFEST_FILENAME = ".center_voltage_manifest.json"
CENTER_VOLTAGE_MANIFEST_SCHEMA_VERSION = "sers-center-voltage-manifest/v1"


def _result_intensity_units(result: AnalysisResult) -> str | None:
    """Use recorded preprocessing, never an inferred scale of the plotted values."""
    normalization: object = None
    for plan in (result.plan, result.draft):
        if plan is None:
            continue
        provenance = dict(plan.preprocessing_provenance)
        if "normalization" in provenance:
            normalization = provenance["normalization"]
            break
    else:
        if isinstance(result.diagnostics, Mapping):
            normalization = result.diagnostics.get("normalization")
    if normalization == "none":
        units = result_intensity_unit(
            result.raw_records,
            (fit.filepath for region in result.region_results for fit in region.fits),
        )
        return "units unknown" if units == "단위 미상" else units
    if normalization in ("background_match", "minmax"):
        return "normalized units"
    return None


def _with_intensity_units(quantity: str, units: str | None) -> str:
    return quantity if units in (None, "units unknown", "단위 미상") else f"{quantity} ({units})"


def voltage_label(voltage: float, voltage_domain: tuple[float, float] | None) -> str:
    """Figure text in volts by default, or in mV once a shared domain is supplied."""
    return f"{voltage:g} V" if voltage_domain is None else format_millivolt(voltage)


def voltage_colour(voltage: float, domain: tuple[float, float] | None = None) -> tuple[float, ...]:
    """Fixed ordered 50 mV colours, independent of the measured axis domain."""
    if domain is not None:
        voltage_colour_position(voltage, domain)  # Validate coverage, without rescaling colour.
    index = voltage_palette_index(voltage)
    if index is None:
        return (0.5, 0.5, 0.5, 1.0)
    return to_rgba(VOLTAGE_COLORS[index])


def shared_voltage_colorbar(figure: Figure, axis: Axes, voltages, domain: tuple[float, float],
                            *, label: str, **kwargs: Any):
    """Discrete key for measured potentials using the fixed voltage palette."""
    values = np.asarray(sorted(set(voltages)), dtype=float)
    colors = ListedColormap([voltage_colour(value, domain) for value in values])
    if len(values) == 1:
        boundaries = np.array([values[0] - 0.025, values[0] + 0.025])
    else:
        boundaries = np.r_[values[0] - (values[1] - values[0]) / 2,
                           (values[:-1] + values[1:]) / 2,
                           values[-1] + (values[-1] - values[-2]) / 2]
    return figure.colorbar(
        ScalarMappable(norm=BoundaryNorm(boundaries, colors.N), cmap=colors), ax=axis,
        boundaries=boundaries, values=values, ticks=values,
        spacing="uniform", drawedges=True, label=label,
        format=FuncFormatter(lambda value, _position: format_millivolt(value, unit=False)),
        **kwargs,
    )


class _OneDecimalLocator(MaxNLocator):
    """Never places cm-1 ticks closer together than one-decimal labels can show."""

    def tick_values(self, vmin, vmax):
        ticks = super().tick_values(vmin, vmax)
        if ticks.size < 2 or ticks[1] - ticks[0] >= 0.1 - 1e-9:
            return ticks
        lower, upper = sorted((vmin, vmax))
        return np.arange(np.ceil(lower * 10 - 1e-9), np.floor(upper * 10 + 1e-9) + 1) / 10


def wavenumber_axis_labels(axis: Axes, which: str = "x") -> None:
    """One-decimal cm-1 tick labels; plotted coordinates stay native."""
    ticker, limits, set_limits = ((axis.xaxis, axis.get_xlim(), axis.set_xlim) if which == "x"
                                  else (axis.yaxis, axis.get_ylim(), axis.set_ylim))
    low, high = sorted(limits)
    if high - low < 0.2:  # Keep at least two distinct one-decimal ticks in view.
        middle = (low + high) / 2
        set_limits(middle - 0.1, middle + 0.1)
    # Fixed bins: "auto" budgets for shorter labels than "2200.0" and crowds them.
    # No 2.5 step: a 0.25 tick cannot be labelled truthfully at one decimal.
    ticker.set_major_locator(_OneDecimalLocator(nbins=6, steps=[1, 2, 5, 10]))
    ticker.set_major_formatter(FuncFormatter(lambda value, _position: format_wavenumber(value)))


def millivolt_axis_labels(axis: Axes, which: str = "x") -> None:
    """mV tick labels over coordinates that remain in volts."""
    (axis.xaxis if which == "x" else axis.yaxis).set_major_formatter(
        FuncFormatter(lambda value, _position: format_millivolt(value, unit=False)))


def intensity_axis_label(result: AnalysisResult, quantity: str = "Intensity") -> str:
    """Label native or normalized intensities only when provenance identifies them."""
    return _with_intensity_units(quantity, _result_intensity_units(result))


def _finite_number(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _cancel(cancel_check: Callable[[], object] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise RuntimeError("Plot operation cancelled.")


def _has_figure_budget(
    figures: dict[object, Figure],
    max_figures: int | None,
) -> bool:
    return max_figures is None or len(figures) < max_figures


def _sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    byte_size = 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            byte_size += len(block)
            digest.update(block)
    return byte_size, digest.hexdigest()


def _remove_export_tree(path: Path, *, ignore_errors: bool = False) -> None:
    def retry_readonly_remove(function: Callable[[str], object], failed_path: str, _error: object) -> None:
        try:
            failed = Path(failed_path)
            failed.chmod(failed.stat().st_mode | stat.S_IWUSR)
            function(failed_path)
        except OSError:
            if not ignore_errors:
                raise

    try:
        shutil.rmtree(path, onerror=retry_readonly_remove)
    except OSError:
        if not ignore_errors:
            raise


def _center_voltage_manifest_path(directory: Path) -> Path:
    return directory / CENTER_VOLTAGE_MANIFEST_FILENAME


def _load_center_voltage_manifest(directory: Path) -> dict[str, dict[str, object]] | None:
    path = _center_voltage_manifest_path(directory)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != CENTER_VOLTAGE_MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported center-voltage manifest schema: {path.name}")
    if data.get("type") != "center_voltage_plots":
        raise ValueError(f"Unsupported center-voltage manifest type: {path.name}")
    assets = data.get("assets")
    if not isinstance(assets, list):
        raise ValueError(f"Invalid center-voltage manifest assets: {path.name}")
    manifest: dict[str, dict[str, object]] = {}
    seen_names: set[str] = set()
    for asset in assets:
        if not isinstance(asset, dict):
            raise ValueError(f"Invalid center-voltage manifest asset: {path.name}")
        asset_path = asset.get("path")
        asset_sha = asset.get("sha256")
        asset_size = asset.get("byte_size")
        if (
            not isinstance(asset_path, str)
            or re.fullmatch(r"[A-Za-z0-9._-]+_voltage\.(png|pdf)", asset_path) is None
            or Path(asset_path).name != asset_path
        ):
            raise ValueError(f"Invalid center-voltage manifest asset path: {path.name}")
        extension = Path(asset_path).suffix[1:]
        if asset.get("format", extension) != extension:
            raise ValueError(f"Invalid center-voltage manifest asset format: {path.name}")
        if not isinstance(asset_sha, str) or re.fullmatch(r"[0-9a-f]{64}", asset_sha) is None:
            raise ValueError(f"Invalid center-voltage manifest asset hash: {path.name}")
        if not isinstance(asset_size, int) or asset_size < 0:
            raise ValueError(f"Invalid center-voltage manifest asset size: {path.name}")
        normalized_name = asset_path.casefold()
        if normalized_name in seen_names:
            raise ValueError(f"Duplicate center-voltage manifest asset: {asset_path}")
        seen_names.add(normalized_name)
        manifest[asset_path] = {"sha256": asset_sha, "byte_size": asset_size}
    return manifest


def _require_resolved_result(result: AnalysisResult) -> ResolvedAnalysisPlan:
    if result.draft is not None or not isinstance(result.plan, ResolvedAnalysisPlan):
        raise ValueError("Plots require a resolved analysis plan.")
    return validate_resolved_analysis_plan(result.plan)


def _fit_xy(fit: FitResult) -> tuple[np.ndarray, np.ndarray] | None:
    for x_value, y_value in (
        (fit.x_corrected, fit.y_corrected),
        (fit.x_roi, fit.y_roi),
    ):
        if x_value is None or y_value is None:
            continue
        x = np.asarray(x_value, dtype=float)
        y = np.asarray(y_value, dtype=float)
        if x.ndim == y.ndim == 1 and x.size == y.size and x.size > 2:
            return x, y
    return None


def _fit_curve_xy(
    fit: FitResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if fit.fitted_y is None:
        return None
    fitted = np.asarray(fit.fitted_y, dtype=float)
    if fitted.ndim != 1 or fitted.size <= 2:
        return None

    if fit.x_roi is not None and fit.y_roi is not None:
        x_roi = np.asarray(fit.x_roi, dtype=float)
        y_roi = np.asarray(fit.y_roi, dtype=float)
        if x_roi.ndim == y_roi.ndim == 1 and x_roi.size == y_roi.size == fitted.size:
            return x_roi, y_roi, fitted

    if (
        fit.x_corrected is not None
        and fit.y_corrected is not None
        and fit.fit_mask is not None
    ):
        x_corrected = np.asarray(fit.x_corrected, dtype=float)
        y_corrected = np.asarray(fit.y_corrected, dtype=float)
        fit_mask = np.asarray(fit.fit_mask, dtype=bool)
        if (
            x_corrected.ndim == y_corrected.ndim == fit_mask.ndim == 1
            and x_corrected.size == y_corrected.size == fit_mask.size
            and np.count_nonzero(fit_mask) == fitted.size
        ):
            return x_corrected[fit_mask], y_corrected[fit_mask], fitted

    if fit.x_corrected is not None and fit.y_corrected is not None:
        x_corrected = np.asarray(fit.x_corrected, dtype=float)
        y_corrected = np.asarray(fit.y_corrected, dtype=float)
        if (
            x_corrected.ndim == y_corrected.ndim == 1
            and x_corrected.size == y_corrected.size == fitted.size
        ):
            return x_corrected, y_corrected, fitted
    return None


def component_curve(fit: FitResult, component: object, x: np.ndarray) -> np.ndarray:
    from .models import evaluate_component

    return evaluate_component(x, component, fit.model_family)


_component_curve = component_curve

def _center_standard_error(component: PeakComponentFit) -> float | None:
    for uncertainty in component.standard_errors:
        if uncertainty.name.endswith("center_cm1"):
            value = float(uncertainty.standard_error)
            if np.isfinite(value) and value >= 0.0:
                return value
    return None


def _legend_unique(axis, *, fontsize: int = 7) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    if unique:
        axis.legend(unique.values(), unique.keys(), fontsize=fontsize)


def _evidence_lines(
    plan: ResolvedAnalysisPlan,
    region_id: str,
    fit: FitResult,
) -> list[str]:
    baseline = plan.acquisition_profile.discovery.baseline
    lines = [f"Baseline: {baseline.method} ({baseline.provider} {baseline.provider_version})"]
    challenge = plan.acquisition_profile.discovery.challengers
    methods = challenge.methods if challenge.enabled else ()
    lines.append("Sensitivity challengers: " + (", ".join(methods) if methods else "no challengers"))
    flags = sorted(
        {
            flag
            for component in fit.components
            for candidate in plan.candidates.candidates
            if candidate.candidate_id == component.candidate_id
            for flag in candidate.flags
        }
    )
    if flags:
        lines.append("Candidate flags: " + ", ".join(flags))
    recommendation = next(item for item in plan.recommendations if item.region_id == region_id)
    decision = next(item for item in plan.final_decisions if item.region_id == region_id)
    residual_flags = sorted(
        {
            flag
            for assessment in recommendation.assessments
            if assessment.choice == decision.choice
            for residual in assessment.residuals
            for flag in residual.flags
        }
    )
    if residual_flags:
        lines.append("Residual flags: " + ", ".join(residual_flags))
    rmse = _finite_number(fit.rmse)
    if rmse is not None:
        lines.append(f"Residual RMSE: {rmse:g}")
    return lines


def _valid_fits(
    result: AnalysisResult,
    cancel_check: Callable[[], object] | None,
):
    _require_resolved_result(result)
    for region_result in result.region_results:
        _cancel(cancel_check)
        for fit in region_result.fits:
            _cancel(cancel_check)
            if fit.success and fit.components and _fit_xy(fit) is not None:
                yield region_result.region.region_id, fit


@_serialized_matplotlib
def build_staged_fit_overlay_figures(
    result: AnalysisResult,
    *,
    group: str = "all",
    cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None,
    headless: bool = False,
) -> dict[tuple[str, str], Figure]:
    figures = {}
    try:
        for key, figure in iter_staged_fit_overlay_figures(
            result, group=group, cancel_check=cancel_check,
            max_figures=max_figures, headless=headless,
        ):
            figures[key] = figure
        return figures
    except BaseException:
        _close_gallery_figures(figures)
        raise


@_serialized_matplotlib_iterator
def iter_staged_fit_overlay_figures(
    result: AnalysisResult,
    *,
    group: str = "all",
    cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None,
    headless: bool = False,
):
    del group
    plan = _require_resolved_result(result)
    figure_factory = Figure if headless else _figure
    produced: set[tuple[str, str]] = set()
    current: Figure | None = None
    try:
        for region_id, fit in _valid_fits(result, cancel_check):
            if not _has_figure_budget(produced, max_figures):
                break
            values = _fit_xy(fit)
            if values is None:
                continue
            x, y = values
            current = figure_factory(figsize=(8.4, 6.2))
            overlay, residual = current.subplots(
                2,
                1,
                squeeze=True,
                gridspec_kw={"height_ratios": (3.0, 1.0)},
            )
            overlay.plot(x, y, color="black", lw=1.1, label="corrected data")
            total = np.zeros_like(x)
            for component_index, component in enumerate(fit.components):
                curve = component_curve(fit, component, x)
                total += curve
                overlay.plot(x, curve, lw=1.2, **component_style(component_index))
            prediction = (
                np.asarray(fit.fitted_y, dtype=float)
                if fit.fitted_y is not None and np.asarray(fit.fitted_y).size == x.size
                else total
            )
            overlay.plot(x, prediction, color="tab:red", lw=1.6, label="total fit")
            residual.plot(x, y - prediction, color="tab:purple", lw=1.0, label="residual")
            residual.axhline(0.0, color="gray", lw=0.8, ls=":")
            current.suptitle(f"{region_id} — {Path(fit.filepath).name}", y=0.98)
            overlay.set_ylabel(intensity_axis_label(result, "Corrected intensity"))
            residual.set_xlabel(f"Raman shift ({CM_INV})")
            residual.set_ylabel(intensity_axis_label(result, "Residual"))
            current.text(
                0.11,
                0.02,
                "  ·  ".join(_evidence_lines(plan, region_id, fit)),
                va="bottom",
                fontsize=8,
                color="#334155",
            )
            overlay.grid(axis="y", color="#d9e2ec", lw=0.6, alpha=0.7)
            residual.grid(axis="y", color="#d9e2ec", lw=0.6, alpha=0.7)
            _legend_unique(overlay)
            _legend_unique(residual)
            current.subplots_adjust(left=0.11, right=0.97, top=0.90, bottom=0.18, hspace=0.12)
            _cancel(cancel_check)
            key = (region_id, fit.filepath)
            if key in produced:
                raise ValueError(f"Duplicate fit plot identity: {key!r}")
            produced.add(key)
            completed = current
            current = None
            yield key, completed
            del completed
        return
    except BaseException:
        if current is not None:
            _close_figure(current)
        raise


@_serialized_matplotlib
def build_staged_center_voltage_figures(
    result: AnalysisResult,
    *, group: str = "all", cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None, headless: bool = False,
) -> dict[tuple[str, str], Figure]:
    figures = {}
    try:
        for key, figure in iter_staged_center_voltage_figures(
            result, group=group, cancel_check=cancel_check, max_figures=max_figures, headless=headless,
        ):
            figures[key] = figure
        return figures
    except BaseException:
        for figure in figures.values():
            _close_figure(figure)
        raise


@_serialized_matplotlib_iterator
def iter_staged_center_voltage_figures(
    result: AnalysisResult,
    *,
    group: str = "all",
    cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None,
    headless: bool = False,
):
    del group
    _require_resolved_result(result)
    figure_factory = Figure if headless else _figure
    trend_diagnostics = {
        (identity[0], identity[4], identity[5]): diagnostic
        for region_result in result.region_results
        for identity, diagnostic in _region_center_trends(region_result).items()
    }
    measurements: dict[
        tuple[str, str],
        list[tuple[float, float, str | None, float | None, str]],
    ] = defaultdict(list)
    quality: dict[str, dict[str, int]] = defaultdict(lambda: {"failed": 0, "excluded": 0})
    figure_count = 0
    current: Figure | None = None
    try:
        for region_result in result.region_results:
            _cancel(cancel_check)
            region_id = region_result.region.region_id
            region_quality = quality[region_id]
            for fit in region_result.fits:
                _cancel(cancel_check)
                if not fit.success:
                    region_quality["failed"] += 1
                    continue
                if (
                    not fit.is_voltage_applied
                    or not np.isfinite(fit.voltage)
                    or not fit.components
                ):
                    region_quality["excluded"] += 1
                    continue
                included = False
                for component in fit.components:
                    if not np.isfinite(component.center_cm1):
                        continue
                    grouping = _fit_spot_identity(fit) if fit.fit_strategy == "global_voltage_set" else (
                        fit.spot_folder
                        or fit.spot_letter
                        or component.candidate_id
                        or "ungrouped"
                    )
                    measurements[(region_id, component.component_id)].append(
                        (
                            float(fit.voltage),
                            float(component.center_cm1),
                            component.candidate_id,
                            _center_standard_error(component),
                            str(grouping),
                        )
                    )
                    included = True
                if not included:
                    region_quality["excluded"] += 1
        if not measurements:
            if not (max_figures is None or figure_count < max_figures):
                return
            current = figure_factory(figsize=(7.0, 4.2))
            axis = current.subplots()
            axis.set_axis_off()
            axis.set_title("No center-vs-voltage plot available")
            status_lines = ["No plottable applied-voltage centers were found."]
            for region_id in sorted(quality):
                status_lines.append(
                    f"{region_id}: failed={quality[region_id]['failed']}, excluded={quality[region_id]['excluded']}"
                )
            axis.text(
                0.02,
                0.52,
                "\n".join(status_lines),
                transform=axis.transAxes,
                va="center",
                ha="left",
                fontsize=9.5,
                color="#334155",
            )
            completed = current
            current = None
            figure_count += 1
            yield ("status", "no-plottable"), completed
            del completed
            return
        plottable_regions = {region_id for region_id, _component_id in measurements}
        for missing_region_id in sorted(set(quality) - plottable_regions):
            if not (max_figures is None or figure_count < max_figures):
                return
            _cancel(cancel_check)
            current = figure_factory(figsize=(7.0, 4.2))
            axis = current.subplots()
            axis.set_axis_off()
            axis.set_title(
                f"{missing_region_id} — no center-vs-voltage plot available"
            )
            axis.text(
                0.02,
                0.52,
                "No plottable applied-voltage centers were found.\n"
                f"{missing_region_id}: failed={quality[missing_region_id]['failed']}, "
                f"excluded={quality[missing_region_id]['excluded']}",
                transform=axis.transAxes,
                va="center",
                ha="left",
                fontsize=9.5,
                color="#334155",
            )
            _cancel(cancel_check)
            completed = current
            current = None
            figure_count += 1
            yield (missing_region_id, "status"), completed
            del completed
        for key in sorted(measurements):
            if not (max_figures is None or figure_count < max_figures):
                break
            _cancel(cancel_check)
            region_id, component_id = key
            values = sorted(measurements[key], key=lambda item: item[0])
            voltages = np.asarray([item[0] for item in values], dtype=float)
            centers = np.asarray([item[1] for item in values], dtype=float)
            errors = np.asarray(
                [np.nan if item[3] is None else item[3] for item in values],
                dtype=float,
            )
            current = figure_factory(figsize=(7.6, 4.8))
            axis = current.subplots()
            groups = sorted({item[4] for item in values})
            colors = mpl.colormaps["tab10"]
            displayed_error_count = 0
            displayed_center_count = 0
            summary = [
                "  ·  ".join(
                    (
                        f"n={voltages.size}",
                        f"failed={quality[region_id]['failed']}",
                        f"excluded={quality[region_id]['excluded']}",
                        "fit-center covariance "
                        f"SE={np.count_nonzero(np.isfinite(errors))}/{voltages.size}",
                    )
                )
            ]
            for group_index, group_label in enumerate(groups):
                indices = np.asarray(
                    [item[4] == group_label for item in values],
                    dtype=bool,
                )
                group_voltages = voltages[indices]
                group_centers = centers[indices]
                group_errors = errors[indices]
                diagnostic = trend_diagnostics.get((region_id, component_id, group_label))
                if diagnostic is not None:
                    group_voltages = diagnostic["voltages"]
                    group_centers = diagnostic["centers"]
                    group_errors = diagnostic["center_standard_errors"]
                    if group_errors is None:
                        group_errors = np.full(group_voltages.size, np.nan)
                displayed_error_count += int(np.count_nonzero(np.isfinite(group_errors)))
                displayed_center_count += int(group_voltages.size)
                color = colors(group_index % 10)
                label = "center observations" if len(groups) == 1 else f"observations — {group_label}"
                axis.scatter(
                    group_voltages,
                    group_centers,
                    color=color,
                    s=36,
                    zorder=3,
                    label=label,
                )
                uncertainty_indices = np.isfinite(group_errors)
                if np.any(uncertainty_indices):
                    axis.errorbar(
                        group_voltages[uncertainty_indices],
                        group_centers[uncertainty_indices],
                        yerr=group_errors[uncertainty_indices],
                        fmt="none",
                        ecolor=color,
                        elinewidth=1.0,
                        capsize=3,
                        alpha=0.8,
                        label=(
                            "fit-center covariance uncertainty (±1 SE)"
                            if group_index == 0
                            else "_nolegend_"
                        ),
                    )
                group_summary = [f"{group_label}: n={group_voltages.size}"]
                unique_group_voltages = np.unique(group_voltages)
                if unique_group_voltages.size >= 2:
                    if np.all(np.isfinite(group_errors)) and np.all(group_errors > 0.0):
                        fit_weights = 1.0 / group_errors
                        weight_disclosure = "weights=1/fit-center covariance SE"
                    else:
                        fit_weights = None
                        weight_disclosure = "weights=none (unweighted)"
                    if diagnostic is not None:
                        scores = dict(diagnostic)
                        scores["r2"] = np.nan if scores["r2"] is None else scores["r2"]
                        scores["outlier_count"] = 0
                        weight_disclosure = "full center covariance (GLS)" if diagnostic["method"] == "correlated_gls" else "descriptive OLS; covariance unavailable"
                    else:
                        scores = _linear_fit_with_scores(
                            group_voltages, group_centers, weights=fit_weights,
                        )
                    slope = scores["slope"]
                    intercept = scores["intercept"]
                    grid = np.linspace(float(np.min(group_voltages)), float(np.max(group_voltages)), 100)
                    axis.plot(
                        grid,
                        slope * grid + intercept,
                        color=color,
                        lw=1.4,
                        ls="--",
                        label=(
                            ("GLS trend" if diagnostic is not None and diagnostic["method"] == "correlated_gls" else "least-squares trend")
                            if len(groups) == 1
                            else f"{'GLS' if diagnostic is not None and diagnostic['method'] == 'correlated_gls' else 'least-squares'} trend — {group_label}"
                        ),
                    )
                    group_summary.extend(
                        (
                            weight_disclosure,
                            f"slope={slope:.3g} {CM_INV}/V",
                            f"{'unweighted R²' if diagnostic is not None else 'R²'}={scores['r2']:.3f}"
                            if np.isfinite(scores["r2"])
                            else "R²=undefined",
                            f"{'center residual RMSE' if diagnostic is not None else 'RMSE'}={scores['rmse']:.3g} {CM_INV}",
                            "no center clipping" if diagnostic is not None else f"sigma-clipped={scores['outlier_count']}",
                        )
                    )
                    if diagnostic is not None and diagnostic["trend_q_per_dof"] is not None:
                        group_summary.append(f"trend Q/dof={diagnostic['trend_q_per_dof']:.3g} (descriptive)")
                else:
                    group_summary.append("trend=not estimated (needs ≥2 distinct voltages)")
                if len(group_summary) > 2:
                    summary.extend(
                        (
                            "  ·  ".join(group_summary[:2]),
                            "    " + "  ·  ".join(group_summary[2:]),
                        )
                    )
                else:
                    summary.append("  ·  ".join(group_summary))
            summary[0] = (
                f"n={displayed_center_count}  ·  failed={quality[region_id]['failed']}  ·  "
                f"excluded={quality[region_id]['excluded']}  ·  "
                f"fit-center covariance SE={displayed_error_count}/{displayed_center_count}"
            )
            component_label = (
                f"peak ≈ {np.median(centers):.1f} {CM_INV}"
                if any(identity[:2] == (region_id, component_id) for identity in trend_diagnostics)
                else component_id
            )
            axis.set_title(f"{region_id} / {component_label} center vs voltage")
            axis.set_xlabel("Voltage (V)")
            axis.set_ylabel(f"Peak center ({CM_INV})")
            figure_height = 4.8 + 0.18 * max(0, len(summary) - 1)
            current.set_size_inches(7.6, figure_height, forward=True)
            current.text(
                0.11,
                0.025,
                "\n".join(summary),
                va="bottom",
                fontsize=8.2,
                color="#334155",
                linespacing=1.2,
            )
            axis.grid(color="#d9e2ec", lw=0.7, alpha=0.8)
            _legend_unique(axis, fontsize=8)
            footer_height = 0.65 + 0.18 * len(summary)
            current.subplots_adjust(
                left=0.12,
                right=0.97,
                top=0.88,
                bottom=min(0.58, footer_height / figure_height),
            )
            _cancel(cancel_check)
            completed = current
            current = None
            figure_count += 1
            yield key, completed
            del completed
        return
    except BaseException:
        if current is not None:
            _close_figure(current)
        raise


def count_staged_fit_overlay_figures(
    result: AnalysisResult,
    *,
    cancel_check: Callable[[], object] | None = None,
) -> int:
    return sum(1 for _region_id, _fit in _valid_fits(result, cancel_check))


def _voltage_set_label(fit: FitResult) -> str:
    if fit.global_fit_id:
        return f"global-{fit.global_fit_id}"
    if fit.spot_folder:
        return fit.spot_folder
    parent = Path(fit.filepath).parent
    return str(parent) if str(parent) not in ("", ".") else "ungrouped"


def _compact_display_label(value: object, limit: int) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    retained_tail = 12
    return f"{text[:limit - retained_tail - 1]}…{text[-retained_tail:]}"


def group_voltage_fits(result: AnalysisResult, *, global_only: bool = False,
                       cancel_check=None) -> dict[tuple[str, str], tuple[FitResult, ...]]:
    """Index usable voltage sets once; figure builders reuse this index."""
    grouped: dict[tuple[str, str], list[FitResult]] = defaultdict(list)
    for region in result.region_results:
        _cancel(cancel_check)
        for fit in region.fits:
            if (fit.success and fit.components and fit.is_voltage_applied
                    and np.isfinite(fit.voltage) and _fit_xy(fit) is not None
                    and (not global_only or fit.fit_strategy == "global_voltage_set")):
                grouped[(region.region.region_id, _voltage_set_label(fit))].append(fit)
    return {key: tuple(sorted(fits, key=lambda fit: (float(fit.voltage), fit.filepath)))
            for key, fits in sorted(grouped.items())}


def center_covariance_index(region: RegionAnalysisResult) -> dict:
    """Exact canonical identities only; ambiguous provenance is unavailable."""
    indexed = {}
    ambiguous = set()
    choice = _gallery_choice_id(region)
    eligible_identities = {
        (row[0], _fit_spot_identity(row[-1]), float(np.float64(row[-1].voltage)).hex(),
         row[-1].filepath, component.candidate_id, component.component_id)
        for row in _gallery_representative_rows(region) for component in row[-1].components
    }
    for provenance in _region_fit_provenances(region):
        covariance = provenance.center_covariance
        if (covariance is None or provenance.choice_id != choice
                or provenance.fit_status != "fit_success" or not provenance.used_all_active_native_points):
            continue
        for position, entry in enumerate(covariance.order):
            if entry.identity not in eligible_identities:
                continue
            if entry.identity in indexed:
                ambiguous.add(entry.identity)
            else:
                indexed[entry.identity] = (covariance, position)
    for identity in ambiguous:
        indexed.pop(identity, None)
    return indexed


def center_difference_standard_error(indexed, left_fit: FitResult, left_component,
                                     right_fit: FitResult, right_component) -> float | None:
    """SE(left - right), including their full native-fit cross covariance."""
    def identity(fit, component):
        return (fit.global_fit_id, _fit_spot_identity(fit), float(np.float64(fit.voltage)).hex(),
                fit.filepath, component.candidate_id, component.component_id)
    left = indexed.get(identity(left_fit, left_component))
    right = indexed.get(identity(right_fit, right_component))
    if left is None or right is None or left[0] is not right[0]:
        return None
    covariance, i = left
    j = right[1]
    values = covariance.values
    variance = float(values[i, i] + values[j, j] - 2.0 * values[i, j])
    tolerance = np.finfo(float).eps * 32 * max(abs(values[i, i]), abs(values[j, j]), 1.0)
    if not np.isfinite(variance) or variance < -tolerance:
        return None
    return float(np.sqrt(max(variance, 0.0)))


def _errorbar_available(axis, x, y, standard_errors, *, color):
    errors = np.asarray([np.nan if value is None else value for value in standard_errors])
    available = np.isfinite(errors)
    if np.any(available):
        axis.errorbar(np.asarray(x)[available], np.asarray(y)[available], yerr=errors[available],
                      fmt="none", color=color, capsize=2, lw=0.8)
    return int(np.count_nonzero(available))


def _plot_shift_trend(axis, voltages, shifts, *, color, label):
    """Descriptive OLS of potential means, without clipping or a forced origin."""
    finite = np.isfinite(voltages) & np.isfinite(shifts)
    levels = np.unique(voltages[finite])
    if levels.size < 2:
        return
    means = np.asarray([np.mean(shifts[finite & (voltages == level)]) for level in levels])
    scores = _linear_fit_with_scores(levels, means, sigma_clip=np.inf)
    if scores["rank"] < 2:
        return
    grid = np.asarray([levels[0], levels[-1]])
    axis.plot(
        grid, scores["intercept"] + scores["slope"] * grid,
        color=color, lw=1.25, ls="-", gid="relative-shift-ols",
        label=f"OLS {label}: {scores['slope']:.3g} {CM_INV}/V",
    )


def _fit_chi_square(fit: FitResult) -> float | None:
    """Per-record native residual sum using the stored fit noise, not global dof."""
    values = _fit_curve_xy(fit) if fit.success else None
    if values is None or fit.sigma is None:
        return None
    _x, observed, fitted = values
    sigma = np.asarray(fit.sigma, dtype=float)
    if (sigma.shape != observed.shape or not np.all(np.isfinite(sigma))
            or not np.all(sigma > 0)
            or not np.all(np.isfinite(observed)) or not np.all(np.isfinite(fitted))):
        return None
    with np.errstate(over="ignore"):
        chi_square = float(np.sum(((observed - fitted) / sigma) ** 2))
    return chi_square if np.isfinite(chi_square) else None


@_serialized_matplotlib
def build_staged_voltage_set_summary_figures(
    result: AnalysisResult,
    *,
    group: str = "all",
    cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None,
    region_ids: tuple[str, ...] | None = None,
    global_only: bool = False,
    _grouped_fits: Mapping | None = None,
    voltage_domain: tuple[float, float] | None = None,
) -> dict[tuple[str, str], Figure]:
    del group
    _require_resolved_result(result)
    voltage_axis_label = "Voltage (V)" if voltage_domain is None else "Voltage (mV)"
    allowed_regions = None if region_ids is None else frozenset(region_ids)
    indexed_groups = (_grouped_fits if _grouped_fits is not None else
                      group_voltage_fits(result, global_only=global_only, cancel_check=cancel_check))
    grouped = {key: fits for key, fits in indexed_groups.items()
               if allowed_regions is None or key[0] in allowed_regions}
    covariance_indices = {region.region.region_id: center_covariance_index(region)
                          for region in result.region_results if allowed_regions is None
                          or region.region.region_id in allowed_regions}

    figures: dict[tuple[str, str], Figure] = {}
    current: Figure | None = None
    try:
        for (region_id, set_label), fits in sorted(grouped.items()):
            if not _has_figure_budget(figures, max_figures):
                break
            _cancel(cancel_check)
            voltages = np.asarray([fit.voltage for fit in fits], dtype=float)
            if np.unique(voltages).size < 2:
                continue
            ordered = sorted(fits, key=lambda item: (float(item.voltage), item.filepath))
            component_ids = tuple(component.component_id for component in ordered[0].components)
            component_count = len(component_ids)
            if component_count == 0:
                continue
            if any(len(fit.components) != component_count for fit in ordered):
                continue

            columns = 3 if component_count >= 2 else 2
            current, axes = _subplots(2, columns, figsize=(4.1 * columns, 7.3),
                                      squeeze=False, constrained_layout=True)
            stack_axis = axes[0][0]
            shift_axis = axes[0][1]
            height_axis = axes[1][0]
            quality_axis = axes[1][1]
            separation_axis = axes[0][2] if component_count >= 2 else None
            if component_count >= 2:
                map_axis = axes[1][2]
            else:
                map_axis = None

            colors = mpl.colormaps["viridis"]
            voltage_values = np.asarray([fit.voltage for fit in ordered], dtype=float)
            voltage_norm = Normalize(float(np.min(voltage_values)), float(np.max(voltage_values)))
            covariance_index = covariance_indices[region_id]
            spot_series = [(spot, np.asarray([i for i, fit in enumerate(ordered)
                                             if _fit_spot_identity(fit) == spot], dtype=int))
                           for spot in sorted({_fit_spot_identity(fit) for fit in ordered})]
            max_span = max(
                (
                    float(np.ptp(np.asarray(_fit_xy(fit)[1], dtype=float)))
                    for fit in ordered
                    if _fit_xy(fit) is not None
                ),
                default=1.0,
            )
            offset_step = max(max_span * 0.24, 1e-9)
            for index, fit in enumerate(ordered):
                curve_values = _fit_curve_xy(fit)
                values = curve_values[:2] if curve_values is not None else _fit_xy(fit)
                if values is None:
                    continue
                x, y = values
                color = (colors(voltage_norm(float(fit.voltage))) if voltage_domain is None
                         else voltage_colour(float(fit.voltage), voltage_domain))
                offset = index * offset_step
                stack_axis.plot(
                    x,
                    y + offset,
                    color=color,
                    lw=0.6, marker=".", markersize=2,
                    alpha=0.75,
                    label="_nolegend_", gid="observed",
                )
                if curve_values is not None:
                    stack_axis.plot(
                        x,
                        curve_values[2] + offset,
                        color=color,
                        lw=1.35,
                        ls="-",
                        label="_nolegend_", gid="fit",
                    )
            stack_axis.set_title("Corrected stacked overlay + fit")
            stack_axis.set_xlabel(f"Raman shift ({CM_INV})")
            stack_axis.set_ylabel(intensity_axis_label(result, "Offset corrected intensity"))
            stack_axis.legend(handles=(
                Line2D([], [], color="#334155", marker=".", lw=0.6, label="observed"),
                Line2D([], [], color="#334155", lw=1.35, label="fit"),
            ), fontsize=7, loc="upper left")
            if voltage_domain is None:
                current.colorbar(ScalarMappable(norm=voltage_norm, cmap=colors), ax=stack_axis,
                                 fraction=0.046, pad=0.04, label="Voltage (V)")
            else:
                shared_voltage_colorbar(current, stack_axis, np.unique(voltage_values), voltage_domain,
                                        label=voltage_axis_label, fraction=0.046, pad=0.04)

            shift_available = shift_total = 0
            references = []
            for component_index in range(component_count):
                centers = np.asarray([fit.components[component_index].center_cm1 for fit in ordered])
                heights = np.asarray([fit.components[component_index].height for fit in ordered])
                style = component_style(component_index)
                for spot, indices in spot_series:
                    reference_index = int(indices[np.argmin(np.abs(voltage_values[indices]))])
                    if component_index == 0:
                        references.append(f"{spot}: {voltage_label(voltage_values[reference_index], voltage_domain)}")
                    shifts = centers[indices] - centers[reference_index]
                    label = f"P{component_index + 1} · {np.median(centers[indices]):.1f} {CM_INV}"
                    if len(spot_series) > 1:
                        label += f" · {spot}"
                    shift_axis.plot(voltage_values[indices], shifts, marker="o", lw=1.2,
                                    color=style["color"], ls="none", label=label)
                    trend_label = f"P{component_index + 1}"
                    if len(spot_series) > 1:
                        trend_label += f" · {spot}"
                    _plot_shift_trend(shift_axis, voltage_values[indices], shifts,
                                      color=style["color"], label=trend_label)
                    errors = [center_difference_standard_error(
                        covariance_index, ordered[i], ordered[i].components[component_index],
                        ordered[reference_index], ordered[reference_index].components[component_index],
                    ) for i in indices]
                    shift_available += _errorbar_available(shift_axis, voltage_values[indices], shifts,
                                                           errors, color=style["color"])
                    shift_total += len(indices)
                    height_axis.plot(voltage_values[indices], heights[indices], marker="o", lw=1.2,
                                     color=style["color"], ls=style["ls"], label=label)
            shift_axis.axhline(0.0, color="gray", lw=0.8, ls=":")
            shift_axis.set_title("Relative peak shift (±1 SE)")
            shift_axis.set_xlabel(voltage_axis_label)
            shift_axis.set_ylabel(f"Δ center ({CM_INV})")
            height_axis.set_title("Peak height")
            height_axis.set_xlabel(voltage_axis_label)
            height_axis.set_ylabel(intensity_axis_label(result, "Height"))

            chi_square_values = np.asarray([_fit_chi_square(fit) for fit in ordered], dtype=float)
            for spot_index, (spot, indices) in enumerate(spot_series):
                quality_axis.plot(voltage_values[indices], chi_square_values[indices], marker="o",
                                  color=COMPONENT_COLORS[spot_index % len(COMPONENT_COLORS)],
                                  lw=1.2, label=f"Spot {_compact_display_label(spot, 22)}",
                                  gid="fit-chi-square")
            quality_axis.set_title("Fit quality")
            quality_axis.set_xlabel(voltage_axis_label)
            quality_axis.set_ylabel("χ²")
            missing_chi_square = int(np.count_nonzero(~np.isfinite(chi_square_values)))
            if missing_chi_square:
                quality_axis.text(0.04, 0.95, f"χ² unavailable: {missing_chi_square}",
                                  transform=quality_axis.transAxes, va="top", fontsize=7)

            separation_available = separation_total = 0
            if separation_axis is not None:
                for component_index in range(component_count - 1):
                    separations = np.asarray(
                        [
                            fit.components[component_index + 1].center_cm1
                            - fit.components[component_index].center_cm1
                            for fit in ordered
                        ],
                        dtype=float,
                    )
                    style = component_style(component_index)
                    for spot, indices in spot_series:
                        label = f"P{component_index + 2} − P{component_index + 1}"
                        if len(spot_series) > 1:
                            label += f" · {spot}"
                        separation_axis.plot(voltage_values[indices], separations[indices], marker="o",
                                             lw=1.2, color=style["color"], ls=style["ls"], label=label)
                        errors = [center_difference_standard_error(
                            covariance_index, ordered[i], ordered[i].components[component_index + 1],
                            ordered[i], ordered[i].components[component_index]) for i in indices]
                        separation_available += _errorbar_available(
                            separation_axis, voltage_values[indices], separations[indices], errors,
                            color=style["color"])
                        separation_total += len(indices)
                separation_axis.set_title("Adjacent peak separation (±1 SE)")
                separation_axis.set_xlabel(voltage_axis_label)
                separation_axis.set_ylabel(f"Separation ({CM_INV})")

            if map_axis is not None:
                first_curve = _fit_curve_xy(ordered[0])
                if first_curve is None:
                    map_axis.set_axis_off()
                    first_curve = None
                common_x = None if first_curve is None else first_curve[0]
                fitted_rows: list[np.ndarray] = []
                mapped_fits: list[FitResult] = []
                for fit in ordered:
                    curve_values = _fit_curve_xy(fit)
                    if curve_values is None or common_x is None:
                        continue
                    fit_x, _fit_y, fitted_y = curve_values
                    if np.array_equal(fit_x, common_x):
                        fitted_rows.append(fitted_y)
                    else:
                        fitted_rows.append(np.interp(common_x, fit_x, fitted_y))
                    mapped_fits.append(fit)
                if fitted_rows and common_x is not None:
                    image = map_axis.imshow(
                        np.vstack(fitted_rows),
                        aspect="auto",
                        origin="lower",
                        extent=(
                            float(common_x[0]),
                            float(common_x[-1]),
                            -0.5,
                            len(fitted_rows) - 0.5,
                        ),
                        cmap="viridis",
                    )
                    current.colorbar(
                        image, ax=map_axis, fraction=0.046, pad=0.04,
                        label=intensity_axis_label(result, "Fitted intensity"),
                    )
                    map_axis.set_title("fitted intensity map")
                    map_axis.set_xlabel(f"Raman shift ({CM_INV})")
                    row_ticks = np.unique(np.linspace(0, len(fitted_rows) - 1,
                                                     min(10, len(fitted_rows)), dtype=int))
                    map_axis.set_yticks(row_ticks, [
                        f"{_compact_display_label(_fit_spot_identity(mapped_fits[i]), 14)} · {voltage_label(mapped_fits[i].voltage, voltage_domain)}"
                        for i in row_ticks
                    ], fontsize=7)
                    map_axis.set_ylabel("Spectrum (spot · voltage)")
                else:
                    map_axis.set_axis_off()

            strategy = (
                "Global voltage-set fit"
                if any(fit.fit_strategy == "global_voltage_set" for fit in ordered)
                else "Individual fit summary"
            )
            if voltage_domain is not None:
                wavenumber_axis_labels(stack_axis)
                wavenumber_axis_labels(shift_axis, "y")
                for axis in (shift_axis, height_axis, quality_axis):
                    millivolt_axis_labels(axis)
                    axis.set_xlim(voltage_axis_limits(voltage_domain))
                if separation_axis is not None:
                    wavenumber_axis_labels(separation_axis, "y")
                    millivolt_axis_labels(separation_axis)
                    separation_axis.set_xlim(voltage_axis_limits(voltage_domain))
                if map_axis is not None:
                    wavenumber_axis_labels(map_axis)
            spot_label = ", ".join(sorted({_fit_spot_identity(fit) for fit in ordered}))
            current.suptitle(
                f"{_compact_display_label(region_id, 30)} / "
                f"spots {_compact_display_label(spot_label, 30)} · {strategy}",
            )
            for axis in current.axes:
                if axis.has_data():
                    axis.grid(color="#d9e2ec", lw=0.65, alpha=0.75)
                    _legend_unique(axis, fontsize=7)
            unavailable = shift_total + separation_total - shift_available - separation_available
            footer = ("Reference per spot: " + "; ".join(references)
                      + " · Error bars: local-linear ±1 SE, full center covariance")
            if unavailable:
                footer += f" · SE unavailable: {unavailable}"
            footer += "\nLines: descriptive OLS of potential means; no clipping; free intercept"
            footer += " · χ² = Σ[(observed − fit)/σ]², stored fit σ; not reduced"
            current.text(0.08, 0.02, footer, fontsize=7, color="#475569", wrap=True)
            current.get_layout_engine().set(rect=(0.01, 0.07, 0.98, 0.91),
                                            h_pad=0.08, w_pad=0.08, hspace=0.08, wspace=0.06)
            key = (
                (region_id, "global-fit-voltage-set")
                if any(fit.fit_strategy == "global_voltage_set" for fit in ordered)
                else (region_id, f"voltage-set-{_safe_part(set_label)}")
            )
            if key in figures:
                key = (region_id, f"{key[1]}-{_safe_part(set_label)}")
            figures[key] = current
            current = None
        return figures
    except BaseException:
        if current is not None:
            _close_figure(current)
        for figure in figures.values():
            _close_figure(figure)
        raise


@_serialized_matplotlib
def build_staged_global_fit_voltage_figures(
    result: AnalysisResult,
    *,
    group: str = "all",
    cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None,
    region_ids: tuple[str, ...] | None = None,
    _grouped_fits: Mapping[tuple[str, str], tuple[FitResult, ...]] | None = None,
) -> dict[tuple[str, str], Figure]:
    return {
        key: figure
        for key, figure in build_staged_voltage_set_summary_figures(
            result,
            group=group,
            cancel_check=cancel_check,
            max_figures=max_figures,
            region_ids=region_ids,
            global_only=True,
            _grouped_fits=_grouped_fits,
        ).items()
        if key[1].startswith("global-fit-voltage-set")
    }


def _safe_part(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    if not safe:
        raise ValueError("Plot filename parts must contain a safe character.")
    return safe


def _center_voltage_plot_name(group: str, region_id: str, component_id: str) -> str:
    if region_id == "status" and component_id == "no-plottable":
        return f"{_safe_part(group)}_status_no_plottable_voltage.png"
    return f"{_safe_part(group)}_{_safe_part(region_id)}_{_safe_part(component_id)}_voltage.png"


def export_staged_center_voltage_plots(
    result: AnalysisResult,
    output_dir: str | Path,
    *,
    group: str = "all",
    cancel_check: Callable[[], object] | None = None,
) -> dict[tuple[str, str], Path]:
    _require_resolved_result(result)
    keys = set()
    region_ids = set()
    for region in result.region_results:
        region_id = region.region.region_id
        region_ids.add(region_id)
        for fit in region.fits:
            if fit.success and fit.is_voltage_applied and np.isfinite(fit.voltage):
                keys.update((region_id, component.component_id) for component in fit.components
                            if np.isfinite(component.center_cm1))
    if keys:
        keys.update((region_id, "status") for region_id in region_ids - {key[0] for key in keys})
    else:
        keys.add(("status", "no-plottable"))
    figures = iter_staged_center_voltage_figures(
        result, group=group, cancel_check=cancel_check, headless=True)
    destination = Path(output_dir).resolve(strict=False)
    stage = destination.parent / f".{destination.name}.staging-{secrets.token_hex(8)}"
    backup = destination.parent / f".{destination.name}.backup-{secrets.token_hex(8)}"
    names: dict[tuple[str, str], str] = {}
    used_names: set[str] = set()
    for region_id, component_id in sorted(keys):
        name = _center_voltage_plot_name(group, region_id, component_id)
        if name.casefold() in used_names:
            raise ValueError(f"Plot filename collision: {name}")
        used_names.update(Path(name).with_suffix(extension).name.casefold()
                          for extension in (".png", ".pdf"))
        names[(region_id, component_id)] = name
    promoted = False
    try:
        _cancel(cancel_check)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.copytree(destination, stage)
        else:
            stage.mkdir()
        existing_manifest = _load_center_voltage_manifest(stage)
        manifest_assets = existing_manifest or {}
        manifest_assets_by_name = {
            name.casefold(): entry for name, entry in manifest_assets.items()
        }
        for existing in stage.iterdir():
            if existing.name == CENTER_VOLTAGE_MANIFEST_FILENAME:
                continue
            if existing.name.casefold() in used_names and not existing.is_file():
                raise ValueError(f"Plot filename collision: {existing.name}")
            if not existing.is_file():
                continue
            manifest_entry = manifest_assets_by_name.get(existing.name.casefold())
            if existing.name.casefold() in used_names:
                if manifest_entry is None:
                    raise ValueError(f"Plot filename collision: {existing.name}")
                _size, digest = _sha256_file(existing)
                if digest != manifest_entry["sha256"]:
                    raise ValueError(f"Managed plot changed outside export: {existing.name}")
                existing.unlink()
                continue
            if manifest_entry is not None:
                _size, digest = _sha256_file(existing)
                if digest == manifest_entry["sha256"]:
                    existing.unlink()
        saved_assets: list[dict[str, object]] = []
        for key, figure in figures:
            try:
                _cancel(cancel_check)
                destination_path = stage / names[key]
                with MATPLOTLIB_LOCK:
                    # Keep diagnostic prose verbatim in each companion's caption,
                    # rather than shrinking it into an unreadable fixed-page footer.
                    caption = "\n".join(text.get_text() for text in figure.texts)
                    for text in tuple(figure.texts):
                        text.remove()
                    figure.set_layout_engine("constrained")
                    for axis in figure.axes:
                        axis.set_title(fill(axis.get_title(), 85), fontsize=9)
                        axis.tick_params(labelsize=8)
                        axis.xaxis.label.set_fontsize(9)
                        axis.yaxis.label.set_fontsize(9)
                        for text in axis.texts:
                            text.set_text("\n".join(fill(line, 85) for line in text.get_text().splitlines()))
                            text.set_fontsize(9)
                        legend = axis.get_legend()
                        if legend is not None:
                            handles, labels = axis.get_legend_handles_labels()
                            legend.remove()
                            figure.legend(handles, [fill(label, 85) for label in labels],
                                          loc="outside upper center", fontsize=8)
                    companions = export_publication_figure(
                        figure, destination_path.with_suffix(""), column="double",
                    )
            finally:
                with MATPLOTLIB_LOCK:
                    _close_figure(figure)
                    figure.clear()
            region_id, component_id = key
            for extension, companion in companions.items():
                byte_size, digest = _sha256_file(companion)
                saved_assets.append(
                    {
                        "path": companion.name,
                        "format": extension,
                        "byte_size": byte_size,
                        "sha256": digest,
                        "region_id": region_id,
                        "component_id": component_id,
                        "caption": caption,
                    }
                )
            _cancel(cancel_check)
        manifest = {
            "schema_version": CENTER_VOLTAGE_MANIFEST_SCHEMA_VERSION,
            "type": "center_voltage_plots",
            "group": group,
            "assets": sorted(saved_assets, key=lambda item: str(item["path"])),
        }
        _center_voltage_manifest_path(stage).write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        if destination.exists():
            os.replace(destination, backup)
        os.replace(stage, destination)
        promoted = True
        if backup.exists():
            _remove_export_tree(backup)
        return {key: destination / name for key, name in names.items()}
    finally:
        figures.close()
        if stage.exists():
            _remove_export_tree(stage, ignore_errors=True)
        if not promoted and backup.exists() and not destination.exists():
            os.replace(backup, destination)


def _scientific_style(style: VisualStyle | None) -> VisualStyle:
    return style if style is not None else get_visual_style("report", "light", export=True)


def _style_scientific_figure(figure: Figure, style: VisualStyle) -> None:
    figure.patch.set_facecolor(style.background)
    for axis in figure.axes:
        axis.set_facecolor(style.axes_background)
        axis.tick_params(colors=style.text, labelsize=style.tick_size)
        axis.xaxis.label.set_color(style.text)
        axis.yaxis.label.set_color(style.text)
        axis.title.set_color(style.text)
        for spine in axis.spines.values():
            spine.set_color(style.edge)


def _draw_manual_qa_fixture_family(axis: Any, figure_key: str) -> None:
    axis.set_facecolor("#fbfdff")
    axis.tick_params(labelsize=6)
    axis.grid(alpha=0.18, linestyle=":")
    if figure_key == "voltage-matrix-qc":
        cells = (
            (0.0, 1.0, "OBS", "o", "#2f855a"), (1.0, 1.0, "DUP×2", "s", "#b7791f"),
            (2.0, 1.0, "OBS", "o", "#2f855a"), (0.0, 0.0, "OBS", "o", "#2f855a"),
            (1.0, 0.0, "MISS", "X", "#c53030"), (2.0, 0.0, "OBS", "o", "#2f855a"),
        )
        for voltage, spot, label, marker, color in cells:
            axis.scatter([voltage], [spot], marker=marker, s=58, c=[color],
                         edgecolors="#1f2933", linewidths=0.7, zorder=3)
            axis.annotate(label, (voltage, spot), xytext=(0, 8),
                          textcoords="offset points", ha="center", fontsize=5.8)
        axis.set_xticks((0.0, 1.0, 2.0), ("0 V", "1 V", "2 V"))
        axis.set_yticks((0.0, 1.0), ("spot B", "spot A"))
        axis.set(xlim=(-0.42, 2.42), ylim=(-0.55, 1.55), xlabel="Voltage (V)", ylabel="Spot")
        return
    if figure_key == "global-model-evidence":
        labels, positions = ("PV 1", "PV 2", "asym 1"), (0.0, 1.0, 2.0)
        axis.barh([y - 0.16 for y in positions], (1.0, 0.0, 2.2), height=0.26,
                  color="#2563eb", edgecolor="#1f2933", linewidth=0.5, label="ΔAICc")
        axis.barh([y + 0.16 for y in positions], (1.35, 0.45, 2.8), height=0.26,
                  color="#f59e0b", edgecolor="#1f2933", linewidth=0.5, hatch="//", label="ΔBIC")
        statuses = ("★ selected", "○ eligible", "X ineligible")
        for y_value, marker, label, color in zip(
            positions, ("*", "o", "X"), statuses,
            ("#16a34a", "#16a34a", "#dc2626"), strict=True,
        ):
            axis.scatter([-0.42], [y_value], marker=marker, s=70, c=[color],
                         edgecolors="#1f2933", zorder=4, label=label)
        axis.set_yticks(positions, tuple(f"{name}  {status}" for name, status in zip(labels, statuses, strict=True)))
        axis.invert_yaxis()
        axis.axvline(0.0, color="#1f2933", lw=0.75, ls=":", label="zero reference")
        axis.set(xlim=(-0.68, 3.25), xlabel="Δ score  (solid = AICc; hatched = BIC; lower is better)")
        return
    if figure_key == "spot-slope-small-multiples":
        axis.set(xlim=(-0.1, 2.1), ylim=(0.0, 1.0), xlabel="Voltage (V)",
                 ylabel="Separated spot trends")
        axis.set_yticks(())
        axis.grid(False)
        for bounds, spot, centers, marker, line_style, slope, status in (
            ((0.08, 0.48, 0.38, 0.40), "spot A", (1000.00, 1000.24, 1000.48), "o", "-", "+0.24", "included"),
            ((0.54, 0.48, 0.38, 0.40), "spot B", (999.92, 1000.06, 1000.18), "X", ":", "+0.13", "descriptive"),
        ):
            panel = axis.inset_axes(bounds)
            panel.plot((0.0, 1.0, 2.0), centers, marker=marker, lw=1.15,
                       ls=line_style, label=f"{spot} · {status}")
            panel.set_title(f"{spot} · slope {slope}", fontsize=5, pad=1)
            panel.set_xticks((0.0, 1.0, 2.0), ("0", "1", "2"))
            panel.tick_params(labelsize=4.5)
            panel.grid(alpha=0.18, linestyle=":")
        axis.text(0.03, 0.05, "slope: A +0.24 · B +0.13 cm⁻¹/V · solid ○ / dotted X", transform=axis.transAxes,
                  fontsize=5.8, va="bottom")
        return
    if figure_key == "aggregate-slope-forest":
        for y_value, slope, interval, marker in zip((2.0, 1.0), (0.24, 0.13),
                                                     ((0.16, 0.32), (0.08, 0.18)),
                                                     ("o", "s"), strict=True):
            lower, upper = interval
            axis.errorbar([slope], [y_value], xerr=[[slope - lower], [upper - slope]],
                          fmt=marker, capsize=3, color="#2563eb", ecolor="#2563eb",
                          markeredgecolor="#1f2933", lw=1.1, label="spot interval")
        axis.hlines(0.0, 0.13, 0.30, color="#16a34a", lw=1.6, label="mean interval")
        axis.plot([0.21], [0.0], marker="D", markersize=6.5, color="#16a34a",
                  markeredgecolor="#1f2933", label="aggregate")
        axis.axvline(0.0, color="#1f2933", lw=0.75, ls="--", label="zero slope reference")
        axis.set_yticks((2.0, 1.0, 0.0), ("spot A", "spot B", "aggregate"))
        axis.set(xlim=(-0.05, 0.38), xlabel="Slope (cm⁻¹ / V)")
        return
    if figure_key == "representative-fit-residual":
        x_values = np.linspace(990.0, 1040.0, 25)
        fitted = 0.55 + 0.34 * np.exp(-((x_values - 1013.0) / 12.0) ** 2)
        observed = fitted + 0.018 * np.sin(x_values)
        axis.set_frame_on(False)
        axis.set_xticks(())
        axis.set_yticks(())
        axis.grid(False)
        fit_axis = axis.inset_axes((0.10, 0.43, 0.84, 0.46))
        fit_axis.plot(x_values, observed, marker=".", lw=0.9, color="#1f2933", label="observed")
        fit_axis.plot(x_values, fitted, lw=1.4, color="#2563eb", label="global fit")
        fit_axis.set_ylabel("Intensity", fontsize=6)
        fit_axis.tick_params(labelbottom=False, labelsize=5)
        fit_axis.grid(alpha=0.18, linestyle=":")
        fit_axis.legend(loc="upper right", fontsize=5, frameon=False)
        residual_axis = axis.inset_axes((0.10, 0.08, 0.84, 0.24))
        residual_axis.plot(x_values, observed - fitted, marker=".", lw=0.75,
                           color="#7c2d12", label="residual")
        residual_axis.axhline(0.0, color="#1f2933", lw=0.75, ls="--", label="zero residual")
        residual_axis.set(xlabel="Raman shift (cm⁻¹)", ylabel="Residual")
        residual_axis.tick_params(labelsize=5)
        residual_axis.grid(alpha=0.18, linestyle=":")
        return
    if figure_key == "global-fit-voltage-set":
        x_values = np.linspace(990.0, 1040.0, 25)
        axis.set_frame_on(False)
        axis.set_xticks(())
        axis.set_yticks(())
        axis.grid(False)
        traces_axis = axis.inset_axes((0.08, 0.12, 0.52, 0.76))
        for voltage, offset, marker in zip((0, 1, 2), (0.0, 0.28, 0.56), ("o", "s", "^"), strict=True):
            fitted = offset + 0.05 + 0.22 * np.exp(-((x_values - 1013.0) / 12.0) ** 2)
            traces_axis.plot(x_values, fitted + 0.012 * np.sin(x_values), marker=marker, markevery=5,
                             lw=0.7, ls=":", label=f"{voltage} V observed")
            traces_axis.plot(x_values, fitted, lw=1.15, label=f"{voltage} V fit")
        traces_axis.set(xlabel="Raman shift", ylabel="Offset intensity")
        traces_axis.tick_params(labelsize=4.8)
        traces_axis.grid(alpha=0.18, linestyle=":")
        trend_axis = axis.inset_axes((0.68, 0.54, 0.26, 0.34))
        trend_axis.plot((0, 1, 2), (1000.0, 1000.2, 1000.4), marker="o", lw=0.8)
        trend_axis.set_title("center trend", fontsize=5)
        trend_axis.tick_params(labelsize=4.5)
        quality_axis = axis.inset_axes((0.68, 0.14, 0.26, 0.24))
        quality_axis.bar((0, 1, 2), (0.12, 0.08, 0.10), color="#64748b", hatch="//", edgecolor="#1f2933")
        quality_axis.set(xlabel="RMSE", ylabel="error")
        quality_axis.tick_params(labelsize=4.5)
        return
    if figure_key == "joint-component-overlay":
        x_values = np.linspace(990.0, 1040.0, 101)
        components = (
            0.34 * np.exp(-((x_values - 1007.0) / 5.5) ** 2),
            0.25 * np.exp(-((x_values - 1021.0) / 7.0) ** 2),
        )
        total = components[0] + components[1]
        axis.plot(x_values, total + 0.008 * np.sin(x_values), ".", color="#64748b",
                  markersize=2, label="observed")
        axis.plot(x_values, total, color="#1f2933", lw=1.2, label="joint fit")
        for index, (component, color) in enumerate(
            zip(components, ("#2563eb", "#f59e0b"), strict=True), start=1
        ):
            axis.plot(x_values, component, color=color, lw=1.0, ls="--",
                      label=f"component {index}")
        axis.set(xlabel="Raman shift (cm⁻¹)", ylabel="Component intensity")
        axis.legend(fontsize=5, frameon=False)
        return
    if figure_key == "joint-center-voltage":
        axis.set_frame_on(False)
        axis.set_xticks(())
        axis.set_yticks(())
        axis.grid(False)
        voltages = np.asarray((0.0, 1.0, 2.0))
        for index, (center, slope, color) in enumerate(
            ((1007.0, 0.24, "#2563eb"), (1021.0, 0.13, "#f59e0b"))
        ):
            panel = axis.inset_axes((0.13, 0.56 - index * 0.45, 0.80, 0.34))
            panel.errorbar(voltages, center + slope * voltages, yerr=0.08,
                           fmt="o-", lw=1.0, capsize=2, color=color)
            panel.set_title(f"Component {index + 1}", fontsize=6, pad=2)
            panel.set_ylabel("Center (cm⁻¹)", fontsize=5)
            panel.tick_params(labelsize=5)
            panel.yaxis.get_offset_text().set_fontsize(5)
            panel.grid(alpha=0.18, linestyle=":")
            if index == 1:
                panel.set_xlabel("Voltage (V)", fontsize=5)
        return
    raise ValueError(f"Unknown manual QA figure key: {figure_key}")


def _choice_label(choice: object) -> str:
    family = str(getattr(choice, "family", "unknown")).replace("_", " ")
    component_count = getattr(choice, "component_count", "?")
    return f"{family} · {component_count} component{'s' if component_count != 1 else ''}"


@_serialized_matplotlib
def build_voltage_matrix_qc_figure(
    region_result: RegionAnalysisResult,
    *,
    style: VisualStyle | None = None,
) -> Figure:
    visual = _scientific_style(style)
    matrices = tuple(sorted(region_result.voltage_matrices, key=lambda item: item.matrix_id))
    columns = max(1, len(matrices))
    figure, axes = _subplots(
        1,
        columns,
        figsize=(max(8.4, 5.2 * columns), 5.4),
        squeeze=False,
        constrained_layout=True,
    )
    try:
        if not matrices:
            axis = axes[0, 0]
            axis.set_axis_off()
            axis.text(
                0.5,
                0.56,
                "No voltage matrices available",
                ha="center",
                va="center",
                color=visual.text,
                fontsize=visual.title_size,
                weight="bold",
                transform=axis.transAxes,
            )
            axis.text(
                0.5,
                0.43,
                "missing · failed · ineligible states remain explicit",
                ha="center",
                va="center",
                color=visual.muted_text,
                fontsize=visual.subtitle_size,
                transform=axis.transAxes,
            )
        for axis, matrix in zip(axes.flat, matrices):
            cells = tuple(
                sorted(
                    matrix.qc_cells,
                    key=lambda cell: (cell.spot_id, float(cell.voltage)),
                )
            )
            spots = tuple(sorted({cell.spot_id for cell in cells}))
            spot_positions = {spot_id: index for index, spot_id in enumerate(spots)}
            status_style = {
                "observed": ("o", visual.success, "OBS"),
                "duplicate_replicate": ("s", visual.warning, "×n"),
                "missing_expected_voltage": ("X", visual.error, "MISS"),
            }
            for cell in cells:
                marker, color, text_code = status_style[cell.status]
                y_value = spot_positions[cell.spot_id]
                axis.scatter(
                    [cell.voltage],
                    [y_value],
                    marker=marker,
                    s=105,
                    c=[color],
                    edgecolors=visual.text,
                    linewidths=0.75,
                    zorder=3,
                )
                label = str(len(cell.record_ids)) if cell.status == "duplicate_replicate" else text_code
                axis.annotate(
                    label,
                    (cell.voltage, y_value),
                    xytext=(0, 11),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=visual.text,
                )
            axis.set_yticks(range(len(spots)), spots or ("no QC cells",))
            axis.set_xlabel("Voltage (V)")
            axis.set_ylabel("Spot")
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
            eligibility = "eligible" if matrix.status == "global_eligible" else "ineligible"
            axis.set_title(
                f"{Path(matrix.canonical_parent).name or matrix.canonical_parent}\n"
                f"{eligibility} · {matrix.status}",
                fontsize=visual.subtitle_size,
            )
        for axis in axes.flat[len(matrices) :]:
            axis.set_axis_off()

        failed_count = sum(
            assessment.fit_status == "fit_failed"
            for assessment in region_result.recommendation.assessments
        )
        ineligible_count = sum(
            matrix.status != "global_eligible" for matrix in region_result.voltage_matrices
        )
        handles = [
            Line2D([], [], marker="o", linestyle="None", color=visual.success, markeredgecolor=visual.text, label="observed (OBS)"),
            Line2D([], [], marker="s", linestyle="None", color=visual.warning, markeredgecolor=visual.text, label="duplicate replicate (×n)"),
            Line2D([], [], marker="X", linestyle="None", color=visual.error, markeredgecolor=visual.text, label="missing expected voltage (MISS)"),
            Line2D([], [], marker="P", linestyle="None", color=visual.error, markeredgecolor=visual.text, label=f"failed model fits ({failed_count})"),
            Line2D([], [], marker="v", linestyle="None", color=visual.muted_text, markeredgecolor=visual.text, label=f"ineligible matrices ({ineligible_count})"),
        ]
        figure.legend(
            handles=handles,
            loc="outside lower center",
            ncols=min(3, len(handles)),
            fontsize=visual.legend_fontsize,
            frameon=False,
        )
        figure.suptitle(
            f"{region_result.region.region_id} · voltage matrix QC",
            fontsize=visual.title_size,
            color=visual.text,
            weight="bold",
        )
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


_MODEL_EVIDENCE_FIGURE_WIDTH_IN = 9.4
_MODEL_EVIDENCE_ROW_IN = 0.5
# Detail table columns as (header, left edge, width) in fractions of the table width.
_MODEL_EVIDENCE_TABLE_COLUMNS = (
    ("Model", 0.0, 0.26), ("AICc", 0.26, 0.185), ("ΔAICc", 0.445, 0.185),
    ("BIC", 0.63, 0.185), ("ΔBIC", 0.815, 0.185),
)


@dataclass(frozen=True, slots=True)
class _ModelEvidenceRow:
    label: str
    status: str
    selected: bool
    eligible: bool
    delta_aicc: float | None
    delta_bic: float | None


@dataclass(frozen=True, slots=True)
class _ModelEvidenceCell:
    x: float
    y: float
    text: str
    emphasis: str


@dataclass(frozen=True, slots=True)
class _ModelEvidenceLayout:
    rows: tuple[_ModelEvidenceRow, ...]
    header: str
    cells: tuple[_ModelEvidenceCell, ...]
    rules: tuple[tuple[float, str], ...]
    table_units: float
    chart_in: float
    table_in: float


def _chars_that_fit(width_in: float, fontsize: float) -> int:
    """Conservative character capacity of a text span (average glyph ≈ 0.64 em)."""
    return max(8, int(width_in * 72.0 / (fontsize * 0.64)))


def _wrap_cell(text: str, capacity: int) -> str:
    return fill(text, width=capacity, break_long_words=True, break_on_hyphens=False)


def _minimum_finite(values: tuple[float | None, ...]) -> float | None:
    finite = [value for value in values if value is not None]
    return min(finite) if finite else None


def _score_text(value: float | None) -> str:
    return "Unavailable" if value is None else repr(value)


def _delta_text(delta: float | None, *, full_precision: bool = False) -> str:
    if delta is None:
        return "Unavailable"
    if delta == 0:
        return "0 (min)"
    return f"+{delta!r}" if full_precision else f"+{delta:.6g}"


def _minimum_line(metric: str, values: tuple[float | None, ...], labels: tuple[str, ...]) -> str:
    minimum = _minimum_finite(values)
    if minimum is None:
        return f"Minimum finite {metric}: unavailable"
    holders = [label for value, label in zip(values, labels, strict=True) if value == minimum]
    tie = " (exact tie)" if len(holders) > 1 else ""
    return f"Minimum finite {metric}: {minimum!r} · {', '.join(holders)}{tie}"


def _model_evidence_layout(region_result: RegionAnalysisResult, visual: VisualStyle) -> _ModelEvidenceLayout:
    """Lay out the paired delta chart and the detail table without drawing.

    Deltas are measured from each metric's minimum finite score over every supplied
    assessment (never from the recommendation or the selected model) and ties are
    exact. Non-finite scores stay unavailable: no bar, no delta, no fabricated zero.
    """
    assessments = tuple(region_result.recommendation.assessments)
    decision = region_result.final_decision
    recommended = region_result.recommendation.recommendation
    labels = tuple(_choice_label(item.choice) for item in assessments)
    aicc_values = tuple(_finite_number(item.aicc) for item in assessments)
    bic_values = tuple(_finite_number(item.bic) for item in assessments)
    min_aicc, min_bic = _minimum_finite(aicc_values), _minimum_finite(bic_values)
    table_width_in = _MODEL_EVIDENCE_FIGURE_WIDTH_IN - 0.5
    full_capacity = _chars_that_fit(table_width_in, visual.tick_size)
    capacities = [_chars_that_fit(width * table_width_in, visual.tick_size) for _name, _left, width in _MODEL_EVIDENCE_TABLE_COLUMNS]
    rows: list[_ModelEvidenceRow] = []
    cells: list[_ModelEvidenceCell] = []
    rules: list[tuple[float, str]] = []
    cursor = 1.2
    for name, left, _width in _MODEL_EVIDENCE_TABLE_COLUMNS:
        cells.append(_ModelEvidenceCell(left, cursor, name, "header"))
    cursor += 1.25
    rules.append((cursor, "strong"))
    cursor += 0.35
    for item, label, aicc, bic in zip(assessments, labels, aicc_values, bic_values, strict=True):
        selected = item.choice == decision.choice
        emphasis = "selected" if selected else ("eligible" if item.eligible else "ineligible")
        delta_aicc = None if aicc is None or min_aicc is None else aicc - min_aicc
        delta_bic = None if bic is None or min_bic is None else bic - min_bic
        score_texts = (
            _score_text(aicc), _delta_text(delta_aicc, full_precision=True),
            _score_text(bic), _delta_text(delta_bic, full_precision=True),
        )
        wrapped = [
            "\n".join(_wrap_cell(part, capacities[0]) for part in label.split(" · ")),
            *(_wrap_cell(text, capacity) for text, capacity in zip(score_texts, capacities[1:], strict=True)),
        ]
        for (_name, left, _width), text in zip(_MODEL_EVIDENCE_TABLE_COLUMNS, wrapped, strict=True):
            cells.append(_ModelEvidenceCell(left, cursor, text, emphasis))
        cursor += max(text.count("\n") + 1 for text in wrapped) + 0.25
        selection = []
        if recommended is not None and item.choice == recommended:
            selection.append("pooled recommendation")
        if selected:
            selection.append(f"selected for analysis ({decision.origin.replace('_', ' ')})")
        fit_status = "unavailable" if item.fit_status is None else item.fit_status
        for text in (
            f"Eligibility: {'eligible' if item.eligible else 'ineligible'} · "
            f"Selection: {'; '.join(selection) or 'not selected'} · Fit status: {fit_status}",
            "Rejection reasons: " + ("; ".join(item.rejection_reasons) or "none"),
        ):
            detail = _wrap_cell(text, full_capacity)
            cells.append(_ModelEvidenceCell(0.012, cursor, detail, "detail"))
            cursor += detail.count("\n") + 1 + 0.15
        cursor += 0.2
        rules.append((cursor, "soft"))
        cursor += 0.45
        status = " · ".join((["selected for analysis"] if selected else []) + ["eligible" if item.eligible else "ineligible"])
        rows.append(_ModelEvidenceRow(label, status, selected, item.eligible, delta_aicc, delta_bic))
    selected_label = f"{_choice_label(decision.choice)} ({decision.origin.replace('_', ' ')})"
    header_capacity = _chars_that_fit(_MODEL_EVIDENCE_FIGURE_WIDTH_IN - 0.3, visual.subtitle_size)
    header = "\n".join(_wrap_cell(line, header_capacity) for line in (
        _minimum_line("AICc", aicc_values, labels),
        _minimum_line("BIC", bic_values, labels),
        f"Selected for analysis: {selected_label}",
    ))
    header_in = (header.count("\n") + 1) * visual.subtitle_size * 1.35 / 72.0 + 0.2
    chart_in = _MODEL_EVIDENCE_ROW_IN * (len(rows) + 1) + header_in + 0.8
    table_in = cursor * visual.tick_size * 1.4 / 72.0 + 0.25
    return _ModelEvidenceLayout(tuple(rows), header, tuple(cells), tuple(rules), cursor, chart_in, table_in)


def _draw_model_evidence_chart(axis: Axes, layout: _ModelEvidenceLayout, visual: VisualStyle) -> None:
    rows = layout.rows
    y = np.arange(len(rows), dtype=float)
    series = (
        (-0.18, visual.accent, None, tuple(row.delta_aicc for row in rows)),
        (0.18, visual.accent_alt, "//", tuple(row.delta_bic for row in rows)),
    )
    finite = [delta for *_style, deltas in series for delta in deltas if delta is not None]
    span = max(finite) if finite else 0.0
    axis.set_xlim(0.0, span * 1.25 if span > 0 else 1.0)
    for offset, color, hatch, deltas in series:
        positions = [(y[index] + offset, delta) for index, delta in enumerate(deltas)]
        axis.barh(
            [position for position, delta in positions if delta is not None],
            [delta for _position, delta in positions if delta is not None],
            height=0.32, color=color, edgecolor=visual.text, linewidth=0.6, hatch=hatch,
        )
        for position, delta in positions:
            axis.annotate(
                "unavailable" if delta is None else _delta_text(delta),
                (0.0 if delta is None else delta, position), xytext=(4, 0), textcoords="offset points",
                va="center", ha="left", fontsize=visual.legend_fontsize,
                color=visual.muted_text if delta is None else visual.text,
                style="italic" if delta is None else "normal",
            )
    axis.set_yticks(y, [f"{row.label}\n{row.status}" for row in rows])
    for label, row in zip(axis.get_yticklabels(), rows, strict=True):
        label.set_fontweight("bold" if row.selected else "normal")
        label.set_color(visual.text if row.eligible else visual.muted_text)
    axis.set_ylim(len(rows) - 0.5, -1.1)
    axis.set_xlabel("Δ from each metric's minimum finite score in this region (lower is better)")
    axis.axvline(0.0, color=visual.text, lw=0.9, linestyle=":")
    axis.grid(axis="x", color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
    axis.legend(
        handles=[
            Patch(facecolor=visual.accent, edgecolor=visual.text, linewidth=0.6, label="ΔAICc"),
            Patch(facecolor=visual.accent_alt, edgecolor=visual.text, linewidth=0.6, hatch="//", label="ΔBIC"),
        ],
        loc="upper right", ncol=2, frameon=False, fontsize=visual.legend_fontsize,
    )


def _draw_model_evidence_table(axis: Axes, layout: _ModelEvidenceLayout, visual: VisualStyle) -> None:
    axis.set_axis_off()
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(layout.table_units, 0.0)
    for cell in layout.cells:
        axis.text(
            cell.x, cell.y, cell.text, va="top", ha="left", fontsize=visual.tick_size, linespacing=1.15,
            weight="bold" if cell.emphasis in {"header", "selected"} else "normal",
            color=visual.muted_text if cell.emphasis in {"ineligible", "detail"} else visual.text,
        )
    for position, strength in layout.rules:
        strong = strength == "strong"
        axis.axhline(position, color=visual.text if strong else visual.edge, lw=0.8 if strong else 0.7)


@_serialized_matplotlib
def build_global_model_evidence_figure(
    region_result: RegionAnalysisResult,
    *,
    style: VisualStyle | None = None,
) -> Figure:
    visual = _scientific_style(style)
    layout = _model_evidence_layout(region_result, visual) if region_result.recommendation.assessments else None
    height_in = 4.8 if layout is None else 0.45 + layout.chart_in + layout.table_in
    figure = _figure(figsize=(_MODEL_EVIDENCE_FIGURE_WIDTH_IN, height_in), constrained_layout=True)
    try:
        if layout is None:
            axis = figure.subplots()
            axis.set_axis_off()
            axis.text(0.5, 0.55, "No pooled model evidence available", ha="center", va="center", transform=axis.transAxes)
            axis.text(0.5, 0.43, region_result.recommendation.rationale, ha="center", va="center", color=visual.muted_text, transform=axis.transAxes)
        else:
            chart, table = figure.subfigures(2, 1, hspace=0.0, height_ratios=(layout.chart_in, layout.table_in))
            for part in (chart, table):
                part.set_facecolor("none")
            chart.suptitle(layout.header, x=0.01, ha="left", fontsize=visual.subtitle_size, color=visual.muted_text)
            _draw_model_evidence_chart(chart.subplots(), layout, visual)
            _draw_model_evidence_table(table.subplots(), layout, visual)
        figure.suptitle(
            f"{region_result.region.region_id} · pooled global model evidence",
            fontsize=visual.title_size,
            color=visual.text,
            weight="bold",
        )
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def _region_fit_provenances(region_result: RegionAnalysisResult) -> tuple[MatrixFitProvenance, ...]:
    if region_result.final_fit_provenance:
        return region_result.final_fit_provenance
    return tuple(
        provenance
        for assessment in region_result.recommendation.assessments
        for provenance in assessment.matrix_fit_provenance
    )


def _region_center_trends(region_result: RegionAnalysisResult) -> dict[tuple[str, ...], dict[str, Any]]:
    if not region_result.spot_slopes:
        return {}
    choice = region_result.final_decision.choice
    diagnostics: dict[tuple[str, ...], dict[str, Any]] = {}
    compute_correlated_slope_inference(
        region_result.region.region_id,
        f"{choice.family}_{choice.component_count}",
        region_result.fits,
        _region_fit_provenances(region_result),
        diagnostic_collector=diagnostics,
    )
    return diagnostics


def _fit_spot_identity(fit: FitResult) -> str:
    if fit.spot_letter:
        return str(fit.spot_letter)
    if fit.spot_folder:
        return str(fit.spot_folder)
    return Path(fit.filepath).parent.name


def _globally_fitted_center_points(
    region_result: RegionAnalysisResult,
    slope: SpotSlopeResult,
) -> tuple[tuple[float, float], ...]:
    provenances: tuple[MatrixFitProvenance, ...] = tuple(
        provenance
        for provenance in _region_fit_provenances(region_result)
        if provenance.fit_status == "fit_success"
        and provenance.matrix_id == slope.matrix_id
        and provenance.choice_id == slope.selected_choice_id
    )
    if len(provenances) != 1:
        return ()

    provenance = provenances[0]
    rows = tuple(
        row
        for row in provenance.objective_row_ids
        if row[0] == slope.matrix_id and row[1] == slope.spot_id
    )
    points: list[tuple[float, float]] = []
    for matrix_id, spot_id, voltage_hex, record_id in rows:
        matching_fits = tuple(
            fit
            for fit in region_result.fits
            if fit.success
            and fit.fit_strategy == "global_voltage_set"
            and fit.global_fit_id == matrix_id
            and fit.filepath == record_id
            and fit.is_voltage_applied
            and np.isfinite(fit.voltage)
            and float(np.float64(fit.voltage)).hex() == voltage_hex
            and _fit_spot_identity(fit) == spot_id
        )
        if len(matching_fits) != 1:
            return ()
        matching_components = tuple(
            component
            for component in matching_fits[0].components
            if component.candidate_id == slope.candidate_id
            and component.component_id == slope.component_id
            and np.isfinite(component.center_cm1)
        )
        if len(matching_components) != 1:
            return ()
        points.append(
            (float.fromhex(voltage_hex), float(matching_components[0].center_cm1))
        )

    if len({voltage for voltage, _center in points}) != slope.voltage_count:
        return ()
    return tuple(sorted(points))


def _slope_peak_label(
    region_result: RegionAnalysisResult,
    candidate_id: str,
    component_id: str,
) -> str:
    name = region_result.final_decision.peak_name(component_id)
    if name:
        return name
    matched = [
        (index + 1, component.center_cm1)
        for fit in region_result.fits
        if fit.success
        for index, component in enumerate(fit.components)
        if component.candidate_id == candidate_id
        and component.component_id == component_id
        and np.isfinite(component.center_cm1)
    ]
    if matched:
        center = float(np.median([value for _index, value in matched]))
        return f"Peak ≈ {center:.1f} {CM_INV} · component {matched[0][0]}"
    candidates = region_result.region.candidate_ids
    label = f"Peak {candidates.index(candidate_id) + 1}" if candidate_id in candidates else "Peak"
    lower, upper = region_result.region.bounds_cm1
    return f"{label} · region {lower:g}–{upper:g} {CM_INV}"


@_serialized_matplotlib
def build_spot_slope_small_multiples_figure(
    region_result: RegionAnalysisResult,
    *,
    style: VisualStyle | None = None,
) -> Figure:
    visual = _scientific_style(style)
    slopes = tuple(sorted(region_result.spot_slopes, key=lambda item: (item.candidate_id, item.component_id, item.spot_id)))
    diagnostics = _region_center_trends(region_result)
    columns = min(3, max(1, len(slopes)))
    rows = max(1, int(np.ceil(len(slopes) / columns)))
    figure, axes = _subplots(
        rows * 3,
        columns,
        figsize=(4.8 * columns, 7.3 * rows),
        squeeze=False,
        gridspec_kw={"height_ratios": [3.0, 1.0, 0.95] * rows},
        constrained_layout=True,
    )
    try:
        if not slopes:
            axis = axes[0, 0]
            axis.set_axis_off()
            axes[1, 0].set_axis_off()
            axes[2, 0].set_axis_off()
            axis.text(0.5, 0.55, "No spot-slope results available", ha="center", va="center", transform=axis.transAxes)
            axis.text(0.5, 0.43, "slope_ci_unavailable", ha="center", va="center", color=visual.muted_text, transform=axis.transAxes)
        for axis, residual_axis, stats_axis, slope in zip(axes[::3].flat, axes[1::3].flat, axes[2::3].flat, slopes):
            points = _globally_fitted_center_points(region_result, slope)
            diagnostic = diagnostics.get(slope.identity)
            display_slope = None
            diagnostic_text = ""
            voltage_count = 0
            residual_axis.set_axis_off()
            stats_axis.set_axis_off()
            if points:
                voltage, center = np.asarray(points, dtype=float).T
                if diagnostic is not None:
                    if len(points) > len(diagnostic["voltages"]):
                        axis.scatter(voltage, center, s=16, alpha=0.35, color=visual.muted_text, label="individual fitted centers")
                    voltage, center = diagnostic["voltages"], diagnostic["centers"]
                voltage_count = len(np.unique(voltage))
                axis.plot(
                    voltage,
                    center,
                    marker="o" if slope.status == "slope_included" else "X",
                    linestyle="None",
                    color=visual.accent if slope.status == "slope_included" else visual.warning,
                    markeredgecolor=visual.text,
                    lw=visual.line_width,
                    label="globally fitted center" if slope.status == "slope_included" else "descriptive center trend",
                )
                if diagnostic is not None:
                    errors = diagnostic["center_standard_errors"]
                    if errors is not None:
                        axis.errorbar(voltage, center, yerr=errors, fmt="none", color=visual.accent, capsize=3, label="center uncertainty (±1 SE)")
                zero = np.flatnonzero(voltage == 0.0)
                if zero.size == 1 and np.any(voltage != 0.0):
                    reference = float(center[zero[0]])
                    display_slope = float(np.dot(voltage, center - reference) / np.dot(voltage, voltage))
                    residuals = center - (reference + display_slope * voltage)
                    grid = np.unique(np.append(np.linspace(float(np.min(voltage)), float(np.max(voltage)), 100), 0.0))
                    axis.plot(grid, reference + display_slope * grid, linestyle="-", color=visual.accent_alt, label="0 V-fixed OLS (display-only)")
                    residual_axis.set_axis_on()
                    residual_axis.axhline(0.0, color=visual.muted_text, lw=0.8)
                    residual_axis.plot(voltage, residuals, marker="o", linestyle="None", color=visual.accent)
                    residual_axis.set_xlabel("Voltage (V)")
                    residual_axis.set_ylabel(f"Center residual ({CM_INV})", fontsize=8)
                    residual_axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
                    total_variation = float(np.sum((center - np.mean(center)) ** 2))
                    r2 = 1.0 - float(residuals @ residuals) / total_variation if total_variation > 0.0 else None
                    diagnostic_text = f"\ncenter residual RMSE: {np.sqrt(np.mean(residuals ** 2)):.3g} {CM_INV}"
                    diagnostic_text += "\nunweighted R²: " + ("undefined" if r2 is None else f"{r2:.3f}")
                    diagnostic_text += " (descriptive)"
            else:
                axis.text(0.5, 0.55, "No matched globally fitted centers", ha="center", va="center", transform=axis.transAxes)
            axis.set_xlabel("Voltage (V)")
            axis.set_ylabel(f"Raman center ({CM_INV})")
            peak_label = _slope_peak_label(region_result, slope.candidate_id, slope.component_id)
            axis.set_title(f"Spot {slope.spot_id}\n{peak_label}", fontsize=visual.subtitle_size)
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            slope_text = "unavailable" if display_slope is None else f"{display_slope:.4g} {CM_INV}/V"
            uncertainty = "slope uncertainty: not estimated (display-only)"
            if display_slope is None:
                diagnostic_text = "\nrequires one exact 0 V center and a nonzero voltage"
            stats_axis.text(
                0.02,
                0.98,
                f"slope: {slope_text}\nvalid voltages: {voltage_count} · method: 0 V-fixed OLS\n{uncertainty}{diagnostic_text}",
                transform=stats_axis.transAxes,
                va="top",
                fontsize=7.2,
                color=visual.text,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": visual.panel_background, "edgecolor": visual.edge, "alpha": 0.92},
            )
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
            axis.margins(y=0.08)
            _legend_unique(axis, fontsize=visual.legend_fontsize)
        for family in (axes[::3], axes[1::3]):
            populated_axes = [axis for axis in family.flat if axis.has_data()]
            if populated_axes:
                limits = [axis.get_ylim() for axis in populated_axes]
                shared_limits = (
                    min(lower for lower, _upper in limits),
                    max(upper for _lower, upper in limits),
                )
                padding = 0.05 * (shared_limits[1] - shared_limits[0])
                for axis in populated_axes:
                    axis.set_ylim(shared_limits[0] - padding, shared_limits[1] + padding)
        for axis, residual_axis, stats_axis in list(zip(axes[::3].flat, axes[1::3].flat, axes[2::3].flat))[len(slopes) :]:
            axis.set_axis_off()
            residual_axis.set_axis_off()
            stats_axis.set_axis_off()
        shared_legend = {}
        for axis in axes[::3].flat:
            handles, labels = axis.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                shared_legend.setdefault(label, handle)
            if axis.get_legend() is not None:
                axis.get_legend().remove()
        if shared_legend:
            figure.legend(
                shared_legend.values(), shared_legend.keys(), loc="outside lower center",
                ncol=min(columns, len(shared_legend)), fontsize=8, frameon=False,
            )
        figure.suptitle(
            "Peak center trends and spot slopes",
            fontsize=visual.title_size,
            color=visual.text,
            weight="bold",
        )
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def peak_vs_potential_summary(
    region_result: RegionAnalysisResult, result: AnalysisResult | None = None,
) -> dict[str, Any]:
    """Per-component centre-vs-potential points, SPOT lines and the registered all-SPOT slope.

    Display only: SPOT lines are the per-SPOT trend diagnostics, the all-SPOT slope is the
    registered aggregate, and its line passes through the mean of every plotted point.
    """
    from .fit_status import descriptive_final_fit_status

    decision = region_result.final_decision
    choice = decision.choice if decision is not None else None
    assessment = next((item for item in region_result.recommendation.assessments
                       if item.choice == choice), None)
    selected_fits = tuple(
        fit for fit in region_result.fits
        if fit.is_voltage_applied
        and (fit.fit_strategy == "global_voltage_set" or not region_result.voltage_matrices)
        and choice is not None and fit.model_family == choice.family
        and (not fit.success or len(fit.components) == choice.component_count)
    )
    status = (descriptive_final_fit_status(
        selected_fits, assessment, region_result.recommendation.recommendation,
    ) if assessment is not None or selected_fits else None)
    diagnostics = _region_center_trends(region_result)
    aggregates = {(item.candidate_id, item.component_id): item for item in region_result.aggregate_slopes}
    keys = sorted({(item.candidate_id, item.component_id) for item in region_result.spot_slopes},
                  key=lambda key: (_component_position(region_result, *key) or 10**6, key))
    refit = spot_mean_refit_centres(result, region_result) if result is not None else None
    components: list[dict[str, Any]] = []
    for rank, (candidate_id, component_id) in enumerate(keys):
        spots: list[dict[str, Any]] = []
        for slope in sorted((item for item in region_result.spot_slopes
                             if (item.candidate_id, item.component_id) == (candidate_id, component_id)),
                            key=lambda item: item.spot_id):
            diagnostic = diagnostics.get(slope.identity)
            if diagnostic is not None:
                voltages = np.asarray(diagnostic["voltages"], dtype=float)
                centers = np.asarray(diagnostic["centers"], dtype=float)
            else:
                points = _globally_fitted_center_points(region_result, slope)
                voltages, centers = (np.asarray(points, dtype=float).T if points
                                     else (np.empty(0), np.empty(0)))
            spots.append({
                "spot_id": slope.spot_id, "voltages": voltages, "centers": centers,
                "slope": slope.slope, "standard_error": slope.standard_error, "status": slope.status,
                "intercept": None if diagnostic is None else float(diagnostic["intercept"]),
                "line_slope": None if diagnostic is None else float(diagnostic["slope"]),
                "r2": None if diagnostic is None else diagnostic["r2"],
            })
        all_v = np.concatenate([item["voltages"] for item in spots]) if spots else np.empty(0)
        all_c = np.concatenate([item["centers"] for item in spots]) if spots else np.empty(0)
        aggregate = aggregates.get((candidate_id, component_id))
        mean_slope = None if aggregate is None else aggregate.mean_slope
        intercept = (float(all_c.mean() - mean_slope * all_v.mean())
                     if mean_slope is not None and all_v.size else None)
        r2_values = [float(item["r2"]) for item in spots if item["r2"] is not None]
        spot_slopes = [float(item["slope"]) for item in spots
                       if item["slope"] is not None and np.isfinite(item["slope"])]
        slope_sd = float(np.std(spot_slopes, ddof=1)) if len(spot_slopes) > 1 else None
        ols_slopes = [value for value in (_spot_ols_slope(item) for item in spots) if value is not None]
        ols_sd = float(np.std(ols_slopes, ddof=1)) if len(ols_slopes) > 1 else None
        components.append({
            "candidate_id": candidate_id, "component_id": component_id,
            "position": _component_position(region_result, candidate_id, component_id),
            "label": _slope_peak_label(region_result, candidate_id, component_id),
            "spots": spots, "aggregate_slope": mean_slope,
            "aggregate_standard_error": None if aggregate is None else aggregate.standard_error,
            "aggregate_method": None if aggregate is None else aggregate.method,
            "aggregate_status": None if aggregate is None else aggregate.status,
            "aggregate_reason": None if aggregate is None else aggregate.uncertainty_unavailable_reason,
            "valid_spot_count": None if aggregate is None else aggregate.valid_spot_count,
            "total_spot_count": None if aggregate is None else aggregate.total_spot_count,
            "between_spot_sd": None if aggregate is None else aggregate.between_spot_sd,
            "intercept_at_0v": intercept,
            "median_spot_r2": float(np.median(r2_values)) if r2_values else None,
            "spot_slope_mean": float(np.mean(spot_slopes)) if spot_slopes else None,
            "spot_slope_sd": slope_sd,
            "spot_slope_se": None if slope_sd is None else slope_sd / float(np.sqrt(len(spot_slopes))),
            "spot_slope_n": len(spot_slopes),
            "spot_mean_centre_fit": _spot_mean_centre_fit(spots),
            "spot_ols_slope_mean": float(np.mean(ols_slopes)) if ols_slopes else None,
            "spot_ols_slope_sd": ols_sd,
            "spot_ols_slope_se": None if ols_sd is None else ols_sd / float(np.sqrt(len(ols_slopes))),
            "spot_ols_slope_n": len(ols_slopes),
            "spot_mean_refit": _spot_mean_refit_fit(refit, component_id, rank, len(keys)),
            "spot_mean_refit_free": _spot_mean_refit_fit(refit, component_id, rank, len(keys), "free_rows"),
            "spot_mean_centroid": (_spot_mean_refit_fit(refit, component_id, rank, len(keys), "centroid_rows")
                                   if len(keys) == 1 else None),
        })
    return {
        "region_id": region_result.region.region_id,
        "model": _model_label(region_result),
        "center_quantification": status.center_quantification if status else "unavailable",
        "withheld_reasons": status.reasons if status else (),
        "components": components, "display_only": True,
        "spot_mean_refit": None if refit is None else {
            key: value for key, value in refit.items() if key not in ("rows", "free_rows", "centroid_rows")},
    }


def _spot_mean_centre_fit(spots: list[dict[str, Any]]) -> dict[str, Any]:
    """OLS of the equal-weight SPOT mean of fitted centres against potential.

    Replicates are averaged within a SPOT first; only potentials present for every
    plotted SPOT are used, so each mean point has the same SPOT composition.
    """
    per_spot: list[dict[float, float]] = []
    for spot in spots:
        grouped: dict[float, list[float]] = {}
        for voltage, center in zip(spot["voltages"], spot["centers"]):
            if np.isfinite(voltage) and np.isfinite(center):
                grouped.setdefault(float(voltage), []).append(float(center))
        if grouped:
            per_spot.append({voltage: float(np.mean(values)) for voltage, values in grouped.items()})
    common = sorted(set.intersection(*(set(item) for item in per_spot))) if per_spot else []
    voltages = np.asarray(common, dtype=float)
    centers = np.asarray([np.mean([item[voltage] for item in per_spot]) for voltage in common], dtype=float)
    center_sd = np.asarray([
        np.std([item[voltage] for item in per_spot], ddof=1) if len(per_spot) > 1 else np.nan
        for voltage in common
    ], dtype=float)
    fit: dict[str, Any] = {"voltages": voltages, "centers": centers, "spot_count": len(per_spot),
                           "center_sd": center_sd,
                           "potential_count": len(common), "slope": None, "standard_error": None,
                           "intercept": None, "r2": None,
                           "reason": None if len(common) >= 3 else "fewer than 3 common potentials"}
    fit.update(_ols_centre_slope(voltages, centers))
    return fit


def _spot_ols_slope(spot: Mapping[str, Any]) -> float | None:
    """Unweighted OLS slope of one SPOT's plotted centres (replicates averaged per potential)."""
    grouped: dict[float, list[float]] = {}
    for voltage, center in zip(spot["voltages"], spot["centers"]):
        if np.isfinite(voltage) and np.isfinite(center):
            grouped.setdefault(float(voltage), []).append(float(center))
    voltages = np.asarray(sorted(grouped), dtype=float)
    return _ols_centre_slope(voltages, np.asarray([np.mean(grouped[v]) for v in voltages]))["slope"]


def _ols_centre_slope(voltages: np.ndarray, centers: np.ndarray) -> dict[str, Any]:
    fit: dict[str, Any] = {"slope": None, "standard_error": None, "intercept": None, "r2": None,
                           "reason": None if len(voltages) >= 3 else "fewer than 3 potentials"}
    if len(voltages) < 3 or float(np.ptp(voltages)) == 0.0:
        fit["reason"] = fit["reason"] or "no potential spread"
        return fit
    slope, intercept = np.polyfit(voltages, centers, 1)
    residuals = centers - (intercept + slope * voltages)
    sxx = float(np.sum((voltages - voltages.mean()) ** 2))
    sst = float(np.sum((centers - centers.mean()) ** 2))
    ssr = float(np.sum(residuals ** 2))
    fit.update(slope=float(slope), intercept=float(intercept),
               standard_error=float(np.sqrt(ssr / (len(voltages) - 2) / sxx)),
               r2=None if sst == 0.0 else 1.0 - ssr / sst)
    return fit


_SPOT_MEAN_REFIT_CACHE: dict[tuple[int, str], tuple[Any, dict[str, Any]]] = {}
SHARED_SHAPE_RESIDUAL_LIMIT = 1.2


def _refit_row(voltage: float, item: Any) -> dict[str, Any]:
    ordered = sorted(item.components, key=lambda component: component.center_cm1)
    return {"voltage": voltage, "success": bool(item.success), "error": item.error,
            "centers": tuple(float(component.center_cm1) for component in ordered),
            "component_ids": tuple(component.component_id for component in ordered),
            "warnings": tuple(item.warnings)}


SHARED_SHAPE_RESIDUAL_METRIC = (
    "per-potential RMSE_joint / RMSE_free, RMSE = sqrt(RSS / N) over the fit-window points, "
    "unweighted (sigma is constant within a potential, so it equals the sigma-weighted ratio), "
    "no degrees-of-freedom correction; warning when the maximum over potentials exceeds the limit")


def _fit_residual(item: Any) -> tuple[np.ndarray, np.ndarray] | None:
    values = _fit_curve_xy(item) if item.success else None
    if values is None:
        return None
    x, observed, fitted = values
    return x, observed - fitted


def spot_mean_refit_centres(result: AnalysisResult, region_result: RegionAnalysisResult) -> dict[str, Any]:
    """Refit the SPOT-mean corrected spectrum over potential with the region's selected model.

    Display only. Replicates are averaged within SPOT, each SPOT is divided by its
    within-SPOT scale (as in the SPOT-mean view) and SPOTs are averaged equally on the
    native grid. ``rows``: one joint fit over all potentials sharing the shape (width,
    mixing, asymmetry) with a centre and height per potential, as in the registered
    voltage-set fits. ``free_rows``: diagnostic fit of each potential with a free shape.
    ``centroid_rows``: intensity centroid in the fixed fit window (auxiliary observable).
    ``shape_sharing_warning`` is set when the joint fit's per-potential RMSE exceeds the free
    fit's by more than ``SHARED_SHAPE_RESIDUAL_LIMIT`` at any potential (provisional warning line;
    it never marks (b) representative).
    Registered fits, slopes and exports are untouched.
    """
    from .fitters import RegionModelInput, StagedRegionFitter
    from .preprocess import first_difference_mad_sigma
    from .types import SpectralRecord, freeze_json_mapping

    region_id = region_result.region.region_id
    decision = region_result.final_decision
    key = (id(region_result), region_id)
    cached = _SPOT_MEAN_REFIT_CACHE.get(key)
    if cached is not None and cached[0] is region_result:
        return cached[1]
    out: dict[str, Any] = {"display_only": True, "rows": [], "free_rows": [], "centroid_rows": [],
                           "residual_rows": [], "model": None, "reason": None, "spot_count": 0,
                           "shared_shape": False, "shape_sharing_warning": True, "residual_ratio_max": None,
                           "residual_limit": SHARED_SHAPE_RESIDUAL_LIMIT,
                           "residual_metric": SHARED_SHAPE_RESIDUAL_METRIC, "residual_totals": None,
                           "fit_settings": "StagedRegionFitter defaults; joint voltage-set fit, shape shared"}
    if result.plan is None or decision is None:
        out["reason"] = "no resolved plan or final model"
        return out
    choice = decision.choice
    out["model"] = f"{choice.family} K={choice.component_count}"
    view = spot_mean_voltage_view(result, region_id)
    spots, scales = view["common_spots"], view["spot_scales"]
    out["spot_count"] = len(spots)
    fits = [fit for (key_region, _label), group in group_voltage_fits(result, global_only=True).items()
            if key_region == region_id for fit in group
            if fit.x_corrected is not None and fit.y_corrected is not None and fit.fit_mask is not None]
    record_ids, xs, ys, masks, sigmas, voltages = [], [], [], [], [], []
    for voltage in sorted({float(fit.voltage) for fit in fits}):
        means, grid, mask = [], None, None
        for spot in spots:
            group = [fit for fit in fits if float(fit.voltage) == voltage and _fit_spot_identity(fit) == spot]
            if not group:
                means = []
                break
            x0 = np.asarray(group[0].x_corrected, dtype=float)
            if any(not np.array_equal(np.asarray(fit.x_corrected, dtype=float), x0) for fit in group) \
                    or (grid is not None and not np.array_equal(x0, grid)):
                means = []
                break
            grid = x0
            fit_mask = np.logical_and.reduce([np.asarray(fit.fit_mask, dtype=bool) for fit in group])
            mask = fit_mask if mask is None else mask & fit_mask
            means.append(np.mean([np.asarray(fit.y_corrected, dtype=float) for fit in group], axis=0) / scales[spot])
        if not means or grid is None or mask is None or not np.any(mask):
            failed = {"voltage": voltage, "success": False, "centers": (),
                      "component_ids": (), "error": "SPOT mean unavailable on a shared native grid"}
            for name in ("rows", "free_rows", "centroid_rows"):
                out[name].append(dict(failed))
            continue
        mean = np.mean(means, axis=0)
        record_ids.append(f"spot-mean/{voltage:+.4f}V")
        xs.append(grid)
        ys.append(mean)
        masks.append(mask)
        sigmas.append(np.full(mean.shape, first_difference_mad_sigma(mean[mask]), dtype=np.float64))
        voltages.append(voltage)
    if record_ids:
        candidates = {item.candidate_id: item for item in result.plan.candidates.candidates}
        inputs = RegionModelInput(
            record_ids=tuple(record_ids), filepaths=tuple(record_ids), x_values=tuple(xs),
            corrected_y_values=tuple(ys), fit_masks=tuple(masks), sigma_values=tuple(sigmas),
            baseline_values=tuple(np.zeros_like(item) for item in xs),
            selected_candidates=tuple(candidates[item] for item in region_result.region.candidate_ids
                                      if item in candidates),
            baseline_provenance=freeze_json_mapping({"method": "spot_mean_of_corrected_spectra"}),
        )
        records = {
            record_id: SpectralRecord(filepath=record_id, datetime=None, voltage=voltage, suffix=0,
                                      spot_folder="spot-mean", spot_letter="spot-mean",
                                      wavenumbers=x, intensities=y)
            for record_id, voltage, x, y in zip(record_ids, voltages, xs, ys)}
        from .fitters import BACKGROUND_MODES

        profile = result.plan.acquisition_profile
        fitter = StagedRegionFitter(region_result.region, profile)
        shared = fitter.fit_voltage_sets(inputs, choice, records)
        free = StagedRegionFitter(region_result.region, profile).fit(inputs, choice)
        shape_size = choice.component_count * (3 if choice.family == "asymmetric_pseudo_voigt" else 2)
        background_size = BACKGROUND_MODES.index(fitter.residual_background)
        record_size = max((len(item.parameter_order) for item in free), default=0)
        out["shared_shape"] = all(item.fit_strategy == "global_voltage_set" for item in shared)
        ratios: list[float] = []
        for voltage, x, y, mask, shared_item, free_item in zip(voltages, xs, ys, masks, shared, free):
            out["rows"].append(_refit_row(voltage, shared_item))
            out["free_rows"].append(_refit_row(voltage, free_item))
            weights = np.clip(y[mask], 0.0, None)
            total = float(np.sum(weights))
            out["centroid_rows"].append({
                "voltage": voltage, "success": total > 0.0, "error": None if total > 0.0 else "no positive intensity",
                "centers": (float(np.sum(x[mask] * weights) / total),) if total > 0.0 else (),
                "component_ids": ()})
            shared_res, free_res = _fit_residual(shared_item), _fit_residual(free_item)
            row: dict[str, Any] = {"voltage": voltage, "noise_sigma": float(sigmas[len(out["residual_rows"])][0])}
            for name, values in (("shared", shared_res), ("free", free_res)):
                row[f"{name}_x"] = None if values is None else values[0]
                row[f"{name}_residual"] = None if values is None else values[1]
                row[f"{name}_n"] = None if values is None else int(values[1].size)
                row[f"{name}_rss"] = None if values is None else float(np.sum(values[1] ** 2))
                row[f"{name}_rms"] = None if values is None else float(np.sqrt(np.mean(values[1] ** 2)))
            ratio = (row["shared_rms"] / row["free_rms"]
                     if row["shared_rms"] is not None and row["free_rms"] else float("inf"))
            row["rmse_ratio"] = ratio
            out["residual_rows"].append(row)
            ratios.append(ratio)
        out["residual_ratio_max"] = max(ratios) if ratios else None
        out["shape_sharing_warning"] = not (out["shared_shape"] and ratios
                                            and max(ratios) <= SHARED_SHAPE_RESIDUAL_LIMIT)
        rows = out["residual_rows"]
        if rows and all(row["shared_rss"] is not None and row["free_rss"] is not None for row in rows):
            count = len(rows)
            n_points = sum(row["shared_n"] for row in rows)
            rss_joint, rss_free = sum(row["shared_rss"] for row in rows), sum(row["free_rss"] for row in rows)
            p_joint = count * (record_size - shape_size + background_size) + shape_size
            p_free = count * (record_size + background_size)
            out["residual_totals"] = {
                "potentials": count, "n_points": n_points, "weighting": "unweighted (constant sigma per potential)",
                "joint": {"rss": rss_joint, "rmse": float(np.sqrt(rss_joint / n_points)), "parameters": p_joint,
                          "residual_sd_dof": float(np.sqrt(rss_joint / (n_points - p_joint)))
                          if n_points > p_joint else None},
                "free": {"rss": rss_free, "rmse": float(np.sqrt(rss_free / n_points)), "parameters": p_free,
                         "residual_sd_dof": float(np.sqrt(rss_free / (n_points - p_free)))
                         if n_points > p_free else None},
                "rss_ratio": rss_joint / rss_free if rss_free > 0.0 else None,
            }
    for name in ("rows", "free_rows", "centroid_rows", "residual_rows"):
        out[name].sort(key=lambda row: row["voltage"])
    if not out["rows"]:
        out["reason"] = "no corrected spectra with fit masks for the SPOT mean"
    if len(_SPOT_MEAN_REFIT_CACHE) > 16:
        _SPOT_MEAN_REFIT_CACHE.clear()
    _SPOT_MEAN_REFIT_CACHE[key] = (region_result, out)
    return out


def _spot_mean_refit_fit(refit: dict[str, Any] | None, component_id: str, rank: int, count: int,
                         rows: str = "rows") -> dict[str, Any] | None:
    """OLS of one component's refit centre against potential (matched by id, else by centre rank)."""
    if refit is None:
        return None
    voltages, centers = [], []
    for row in refit[rows]:
        if not row["success"] or not row["centers"]:
            continue
        if component_id in row["component_ids"]:
            centers.append(row["centers"][row["component_ids"].index(component_id)])
        elif len(row["centers"]) == count:
            centers.append(row["centers"][rank])
        else:
            continue
        voltages.append(row["voltage"])
    fit: dict[str, Any] = {"voltages": np.asarray(voltages, dtype=float),
                           "centers": np.asarray(centers, dtype=float),
                           "potential_count": len(voltages),
                           "failed_potentials": sum(1 for row in refit[rows] if not row["success"]),
                           "shared_shape": refit["shared_shape"],
                           "shape_sharing_warning": refit["shape_sharing_warning"],
                           "residual_ratio_max": refit["residual_ratio_max"]}
    fit.update(_ols_centre_slope(fit["voltages"], fit["centers"]))
    if refit["reason"] is not None:
        fit["reason"] = refit["reason"]
    return fit


def _slope_definition_lines(item: Mapping[str, Any]) -> list[str]:
    unit = f"{CM_INV}/V"
    if item.get("spot_ols_slope_mean") is None:
        first = "(a) mean of per-SPOT OLS slopes: unavailable"
    else:
        mean_text, sd_text = format_measurement(item["spot_ols_slope_mean"], item["spot_ols_slope_sd"])
        first = (f"(a) mean of per-SPOT OLS slopes: {mean_text}"
                 + ("" if item["spot_ols_slope_sd"] is None
                    else f" ± {sd_text} SD (SE {item['spot_ols_slope_se']:.2g})")
                 + f" {unit}, n={item['spot_ols_slope_n']}"
                 + ("" if item["spot_slope_mean"] is None
                    else f" · registered GLS mean {item['spot_slope_mean']:.3g}"))
    refit = item.get("spot_mean_refit")
    second = (None if refit is None
              else f"(b) SPOT-mean joint refit, shape shared: {' ± '.join(format_measurement(refit['slope'], refit['standard_error']))}"
              f" SE {unit}" + ("" if refit["r2"] is None else f", R² {refit['r2']:.3f}")
              if refit["slope"] is not None
              else f"(b) SPOT-mean joint refit: unavailable ({refit['reason']})")
    extra = []
    if refit is not None and refit["slope"] is not None and refit["shape_sharing_warning"]:
        extra.append("    (b) shape-sharing fit warning (SPOT-mean spectrum) · not adopted as representative")
        extra.append("        " + ("shape could not be shared" if not refit["shared_shape"] else
                                   f"max RMSE ratio joint/free {refit['residual_ratio_max']:.2f}× > "
                                   f"{SHARED_SHAPE_RESIDUAL_LIMIT:g}× (provisional line)"))
    elif refit is not None and refit["slope"] is not None:
        extra.append(f"    (b) max RMSE ratio joint/free {refit['residual_ratio_max']:.2f}× ≤ "
                     f"{SHARED_SHAPE_RESIDUAL_LIMIT:g}× (warning line only)")
    for key, name in (("spot_mean_refit_free", "(b, diagnostic) free-shape refit per potential"),
                      ("spot_mean_centroid", "centroid in fixed window (auxiliary)")):
        value = item.get(key)
        if value is not None and value["slope"] is not None:
            extra.append(f"{name}: {' ± '.join(format_measurement(value['slope'], value['standard_error']))} SE {unit}")
    fit = item["spot_mean_centre_fit"]
    prime = (f"(b′) mean of SPOT fitted centres (OLS): {' ± '.join(format_measurement(fit['slope'], fit['standard_error']))} SE {unit}"
             + ("" if fit["r2"] is None else f", R² {fit['r2']:.3f}")
             if fit["slope"] is not None else f"(b′) mean of SPOT fitted centres: unavailable ({fit['reason']})")
    aggregate_text, aggregate_error_text = format_measurement(
        item["aggregate_slope"], item["aggregate_standard_error"],
    )
    third = ("(c) registered all-SPOT slope: unavailable: " + str(item["aggregate_reason"] or "no estimate")
             if item["aggregate_slope"] is None
             else f"(c) registered all-SPOT slope: {aggregate_text}"
             + ("" if item["aggregate_standard_error"] is None
                else f" ± {aggregate_error_text} SE")
             + f" {unit}" + (f" · {item['aggregate_method']}" if item["aggregate_method"] else ""))
    return [line for line in (first, second, *extra, prime, third) if line is not None]


@_serialized_matplotlib
def build_peak_vs_potential_figure(
    region_result: RegionAnalysisResult, *, result: AnalysisResult | None = None,
    style: VisualStyle | None = None,
) -> Figure:
    """Per component: SPOT trends followed by mean centres with between-SPOT SD."""
    visual = _scientific_style(style)
    summary = peak_vs_potential_summary(region_result, result)
    components = summary["components"]
    withheld = summary["center_quantification"] != "allowed"
    rows = max(1, 2 * len(components))
    figure, axes = _subplots(rows, 1, figsize=(8.4, 7.4 * len(components) + 1.4 if components else 5.8),
                             gridspec_kw={"height_ratios": [4.4, 3.0] * len(components) if components else [1]},
                             squeeze=False,
                             constrained_layout=True)
    try:
        if not components:
            axes[0, 0].set_axis_off()
            axes[0, 0].text(0.5, 0.5, "No centre-vs-potential results available", ha="center",
                            va="center", transform=axes[0, 0].transAxes)
        spot_ids = sorted({spot["spot_id"] for item in components for spot in item["spots"]})
        palette = mpl.colormaps["viridis"](np.linspace(0.0, 0.85, max(1, len(spot_ids))))
        colors = dict(zip(spot_ids, palette))
        for index, item in enumerate(components):
            axis, mean_axis = axes[2 * index:2 * index + 2, 0]
            for spot in item["spots"]:
                if not spot["voltages"].size:
                    continue
                color = colors[spot["spot_id"]]
                axis.plot(spot["voltages"], spot["centers"], marker="o", linestyle="None",
                          color=color, markeredgecolor=visual.text, markersize=5,
                          label=f"SPOT {spot['spot_id']}")
                if spot["line_slope"] is not None:
                    grid = np.linspace(float(spot["voltages"].min()), float(spot["voltages"].max()), 50)
                    axis.plot(grid, spot["intercept"] + spot["line_slope"] * grid, color=color,
                              lw=1.0, alpha=0.7)
            all_v = np.concatenate([spot["voltages"] for spot in item["spots"]])
            all_c = np.concatenate([spot["centers"] for spot in item["spots"]])
            grid = np.linspace(float(all_v.min()), float(all_v.max()), 50) if all_v.size else all_v
            fit = item["spot_mean_centre_fit"]
            if fit["voltages"].size:
                axis.plot(fit["voltages"], fit["centers"], marker="D", linestyle="None", markersize=5.5,
                          color=visual.muted_text, markeredgecolor=visual.text, zorder=5,
                          label="(b′) mean of SPOT centres")
            refit = item.get("spot_mean_refit")
            if refit is not None and refit["voltages"].size:
                axis.plot(refit["voltages"], refit["centers"], marker="s", linestyle="None", markersize=6.5,
                          color=visual.accent, markeredgecolor=visual.text, zorder=6,
                          label="(b) SPOT-mean joint refit centre (shared shape)")
            free_fit = item.get("spot_mean_refit_free")
            if free_fit is not None and free_fit["voltages"].size:
                axis.plot(free_fit["voltages"], free_fit["centers"], marker="x", linestyle="None", markersize=6,
                          color=visual.muted_text, zorder=5, label="(b, diagnostic) free-shape refit centre")
            if refit is not None and refit["slope"] is not None:
                axis.plot(grid, refit["intercept"] + refit["slope"] * grid, color=visual.accent, lw=2.0,
                          linestyle="-.", zorder=4, label="(b) refit line")
            if item.get("spot_ols_slope_mean") is not None and all_v.size:
                axis.plot(grid, all_c.mean() + item["spot_ols_slope_mean"] * (grid - all_v.mean()),
                          color=visual.accent_alt, lw=2.0, linestyle=":", zorder=4,
                          label="(a) mean of per-SPOT OLS slopes")
            if item["aggregate_slope"] is not None and all_v.size:
                axis.plot(grid, item["intercept_at_0v"] + item["aggregate_slope"] * grid,
                          color=visual.error if withheld else visual.text, lw=2.4,
                          linestyle="--" if withheld else "-", zorder=4,
                          label="(c) registered all-SPOT")
            axis.text(0.01, 0.98, "\n".join(_slope_definition_lines(item)), transform=axis.transAxes,
                      va="top", fontsize=8.2, weight="bold",
                      color=visual.error if withheld else visual.text,
                      bbox={"boxstyle": "round,pad=0.35", "facecolor": visual.panel_background,
                            "edgecolor": visual.error if withheld else visual.edge, "alpha": 0.95})
            lines = [f"SPOTs: {item['valid_spot_count']}/{item['total_spot_count']} valid"
                     + ("" if item["between_spot_sd"] is None
                        else f" · between-SPOT SD {item['between_spot_sd']:.3g} {CM_INV}/V")]
            if item["intercept_at_0v"] is not None:
                lines.append(f"centre at 0 V (line through mean point): {item['intercept_at_0v']:.2f} {CM_INV}")
            if item["median_spot_r2"] is not None:
                lines.append(f"median per-SPOT R² (unweighted): {item['median_spot_r2']:.3f}")
            if withheld:
                lines.append("centres withheld: descriptive only, not a conclusion")
            axis.text(0.01, 0.02, "\n".join(lines), transform=axis.transAxes, va="bottom", fontsize=7.2,
                      color=visual.error if withheld else visual.text,
                      bbox={"boxstyle": "round,pad=0.3", "facecolor": visual.panel_background,
                            "edgecolor": visual.error if withheld else visual.edge, "alpha": 0.92})
            axis.set_title(item["label"], fontsize=visual.subtitle_size)
            axis.set_xlabel("Potential (V)")
            axis.set_ylabel(f"Peak centre ({CM_INV})")
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.margins(y=0.6)
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
            mean_axis.sharex(axis)
            if fit["voltages"].size:
                # Points stay unconnected: the trend is the (b′) OLS line, not a polyline.
                mean_axis.errorbar(
                    fit["voltages"], fit["centers"], yerr=fit["center_sd"],
                    fmt="o", color=visual.accent, ecolor=visual.accent, markeredgecolor=visual.text,
                    markersize=6, elinewidth=1.1, capsize=3.5, alpha=0.9, zorder=5,
                    label="Mean SPOT centre ± 1 SD",
                )
            else:
                mean_axis.text(0.5, 0.5, "No common potentials across SPOTs",
                               ha="center", va="center", transform=mean_axis.transAxes)
            if fit["slope"] is not None:
                mean_grid = np.linspace(float(fit["voltages"].min()), float(fit["voltages"].max()), 50)
                mean_axis.plot(mean_grid, fit["intercept"] + fit["slope"] * mean_grid, color=visual.success,
                               lw=2.2, zorder=4, label="(b′) OLS line of SPOT-mean centres")
                slope_text = (f"(b′) OLS slope {' ± '.join(format_measurement(fit['slope'], fit['standard_error']))} SE {CM_INV}/V"
                              + ("" if fit["r2"] is None else f" · R² {fit['r2']:.3f}"))
            else:
                slope_text = f"(b′) OLS slope unavailable ({fit['reason']})"
            note = (f"n={fit['spot_count']} SPOTs · common potentials · repeats averaged within SPOT"
                    "\nError bars: between-SPOT sample SD (not SE)")
            if fit["spot_count"] < 2:
                note += " · SD unavailable (n < 2)"
            if withheld:
                note += "\nCentres withheld: descriptive only, not a conclusion"
            mean_axis.set_title(f"{item['label']} · SPOT mean ± SD\n{slope_text}", fontsize=visual.subtitle_size)
            # Keep the note in the corner the fitted line leaves empty.
            falling = fit["slope"] is not None and fit["slope"] < 0
            mean_axis.text(0.99 if falling else 0.01, 0.97, note, transform=mean_axis.transAxes, va="top",
                           ha="right" if falling else "left", fontsize=7.2,
                           color=visual.error if withheld else visual.text,
                           bbox={"boxstyle": "round,pad=0.3", "facecolor": visual.panel_background,
                                 "edgecolor": visual.error if withheld else visual.edge, "alpha": 0.9})
            mean_axis.set_xlabel("Potential (V)")
            mean_axis.set_ylabel(f"Mean peak centre ({CM_INV})")
            mean_axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            mean_axis.margins(y=0.35)
            mean_axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
        handles: dict[str, Any] = {}
        for axis in axes[:, 0]:
            for handle, label in zip(*axis.get_legend_handles_labels()):
                handles.setdefault(label, handle)
        if handles:
            figure.legend(handles.values(), handles.keys(), loc="outside lower center",
                          ncol=min(4, len(handles)), fontsize=8, frameon=False, labelcolor=visual.text)
        title = (f"Peak centre vs potential · {summary['region_id']} · {summary['model']}"
                 "\nslope: (a) mean per-SPOT OLS · (b) SPOT-mean joint refit · (c) registered")
        if withheld:
            title += "\nCentres withheld for this model · slopes are descriptive, not conclusions"
        figure.suptitle(title, fontsize=visual.title_size, weight="bold",
                        color=visual.error if withheld else visual.text)
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def peak_vs_potential_outlier_summary(region_result: RegionAnalysisResult) -> dict[str, Any]:
    """Per component: drop the SPOT farthest from the others, OLS the mean of the rest.

    Display only. Criterion: over the potentials shared by every SPOT, the RMS distance
    between a SPOT's centres and the equal-weight mean of the other SPOTs; the largest
    is excluded (needs at least 3 SPOTs). Replicates are averaged within SPOT first.
    """
    base = peak_vs_potential_summary(region_result)
    components: list[dict[str, Any]] = []
    for item in base["components"]:
        per_spot: dict[str, dict[float, float]] = {}
        for spot in item["spots"]:
            grouped: dict[float, list[float]] = {}
            for voltage, center in zip(spot["voltages"], spot["centers"]):
                if np.isfinite(voltage) and np.isfinite(center):
                    grouped.setdefault(float(voltage), []).append(float(center))
            if grouped:
                per_spot[spot["spot_id"]] = {v: float(np.mean(c)) for v, c in grouped.items()}
        common = sorted(set.intersection(*(set(v) for v in per_spot.values()))) if per_spot else []
        ids = sorted(per_spot)
        matrix = np.asarray([[per_spot[spot][v] for v in common] for spot in ids], dtype=float)
        voltages = np.asarray(common, dtype=float)
        entry: dict[str, Any] = {
            "candidate_id": item["candidate_id"], "component_id": item["component_id"],
            "label": item["label"], "spots": item["spots"], "voltages": voltages,
            "criterion": "max RMS distance (cm-1) to the mean of the other SPOTs over common potentials",
            "excluded_spot": None, "distances": {}, "spot_slope_differences": {},
            "reason": None, "all": _ols_centre_slope(voltages, matrix.mean(axis=0)) if len(ids) else None,
        }
        if len(ids) < 3 or len(common) < 3:
            entry["reason"] = "needs at least 3 SPOTs and 3 common potentials"
            components.append(entry)
            continue
        slopes = {spot: _ols_centre_slope(voltages, matrix[index])["slope"] for index, spot in enumerate(ids)}
        for index, spot in enumerate(ids):
            others = np.delete(matrix, index, axis=0).mean(axis=0)
            entry["distances"][spot] = float(np.sqrt(np.mean((matrix[index] - others) ** 2)))
            other_slope = _ols_centre_slope(voltages, others)["slope"]
            entry["spot_slope_differences"][spot] = (None if slopes[spot] is None or other_slope is None
                                                     else float(slopes[spot] - other_slope))
        excluded = max(ids, key=lambda spot: (entry["distances"][spot], spot))
        kept = np.delete(matrix, ids.index(excluded), axis=0)
        entry.update(excluded_spot=excluded, kept_spots=[spot for spot in ids if spot != excluded],
                     mean=kept.mean(axis=0), minimum=kept.min(axis=0), maximum=kept.max(axis=0),
                     excluded_centers=matrix[ids.index(excluded)],
                     kept=_ols_centre_slope(voltages, kept.mean(axis=0)))
        components.append(entry)
    return {"region_id": base["region_id"], "model": base["model"],
            "center_quantification": base["center_quantification"],
            "withheld_reasons": base["withheld_reasons"], "components": components, "display_only": True,
            "error_bars": "min-max of the remaining SPOTs at each potential"}


@_serialized_matplotlib
def build_peak_vs_potential_exclude_outlier_figure(
    region_result: RegionAnalysisResult, *, style: VisualStyle | None = None,
) -> Figure:
    """Mean centre of the SPOTs left after dropping the farthest SPOT, min-max bars, OLS line."""
    visual = _scientific_style(style)
    summary = peak_vs_potential_outlier_summary(region_result)
    components = summary["components"]
    withheld = summary["center_quantification"] != "allowed"
    rows = max(1, len(components))
    figure, axes = _subplots(rows, 1, figsize=(8.4, 4.4 * rows + 1.4), squeeze=False,
                             constrained_layout=True)
    try:
        if not components:
            axes[0, 0].set_axis_off()
            axes[0, 0].text(0.5, 0.5, "No centre-vs-potential results available", ha="center",
                            va="center", transform=axes[0, 0].transAxes)
        unit = f"{CM_INV}/V"
        excluded_names = []
        for axis, item in zip(axes[:, 0], components):
            excluded = item["excluded_spot"]
            voltages = item["voltages"]
            for spot in item["spots"]:
                if spot["spot_id"] == excluded or not spot["voltages"].size:
                    continue
                axis.plot(spot["voltages"], spot["centers"], marker="o", linestyle="None", markersize=3.5,
                          color=visual.muted_text, alpha=0.45, label="remaining SPOT centres")
            lines: list[str] = []
            if excluded is None:
                lines.append(f"no SPOT excluded: {item['reason']}")
            else:
                excluded_names.append(f"{excluded}")
                axis.plot(voltages, item["excluded_centers"], marker="x", linestyle="--", color="#9e9e9e",
                          lw=1.2, markersize=6, label=f"excluded SPOT (grey)")
                axis.errorbar(voltages, item["mean"], yerr=(item["mean"] - item["minimum"],
                                                            item["maximum"] - item["mean"]),
                              fmt="s", color=visual.accent, ecolor=visual.accent, elinewidth=1.3, capsize=4,
                              markersize=6.5, markeredgecolor=visual.text, zorder=5,
                              label="mean of remaining SPOTs (bars: min-max)")
                kept, every = item["kept"], item["all"]
                grid = np.linspace(float(voltages.min()), float(voltages.max()), 50)
                if kept["slope"] is not None:
                    axis.plot(grid, kept["intercept"] + kept["slope"] * grid, color=visual.accent, lw=2.2,
                              zorder=4, label="OLS, outlier SPOT excluded")
                if every is not None and every["slope"] is not None:
                    axis.plot(grid, every["intercept"] + every["slope"] * grid, color=visual.text, lw=1.4,
                              linestyle=":", zorder=4, label="OLS, all SPOTs")
                diff = item["spot_slope_differences"][excluded]
                lines = [
                    f"excluded: SPOT {excluded} · RMS distance {item['distances'][excluded]:.2f} {CM_INV}"
                    + ("" if diff is None else f" · slope − others {diff:+.2f} {unit}"),
                    "without it (n={}): {}".format(len(item["kept_spots"]), "unavailable" if kept["slope"] is None
                                                    else f"{' ± '.join(format_measurement(kept['slope'], kept['standard_error']))} SE {unit}"
                                                    + ("" if kept["r2"] is None else f", R² {kept['r2']:.3f}")),
                    "all SPOTs (n={}): {}".format(len(item["kept_spots"]) + 1, "unavailable"
                                                  if every is None or every["slope"] is None
                                                  else f"{' ± '.join(format_measurement(every['slope'], every['standard_error']))} SE {unit}"
                                                  + ("" if every["r2"] is None else f", R² {every['r2']:.3f}")),
                    "error bars: min–max of remaining SPOTs",
                ]
            axis.text(0.01, 0.98, "\n".join(lines), transform=axis.transAxes, va="top", fontsize=8.2,
                      weight="bold", color=visual.error if withheld else visual.text,
                      bbox={"boxstyle": "round,pad=0.35", "facecolor": visual.panel_background,
                            "edgecolor": visual.error if withheld else visual.edge, "alpha": 0.95})
            axis.set_title(item["label"] + (f" · SPOT {excluded} excluded" if excluded else ""),
                           fontsize=visual.subtitle_size)
            axis.set_xlabel("Potential (V)")
            axis.set_ylabel(f"Peak centre ({CM_INV})")
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.margins(y=0.6)
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
        handles: dict[str, Any] = {}
        for axis in axes[:, 0]:
            for handle, label in zip(*axis.get_legend_handles_labels()):
                handles.setdefault(label, handle)
        if excluded_names and "excluded SPOT (grey)" in handles:
            handles[f"excluded SPOT {'/'.join(dict.fromkeys(excluded_names))} (grey)"] = \
                handles.pop("excluded SPOT (grey)")
        if handles:
            figure.legend(handles.values(), handles.keys(), loc="outside lower center",
                          ncol=min(3, len(handles)), fontsize=8, frameon=False)
        title = (f"Peak centre vs potential · {summary['region_id']} · {summary['model']}"
                 "\nfarthest SPOT excluded (max RMS distance to the other SPOTs)")
        if excluded_names:
            title += f"\nexcluded: SPOT {', '.join(dict.fromkeys(excluded_names))}"
        if withheld:
            title += "\nCentres withheld for this model · slopes are descriptive, not conclusions"
        figure.suptitle(title, fontsize=visual.title_size, weight="bold",
                        color=visual.error if withheld else visual.text)
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def flag_low_r2_spots(
    r2_by_spot: Mapping[str, float | None],
    *,
    mad_multiplier: float = 3.0,
    minimum_spots: int = 4,
) -> dict[str, Any]:
    """Flag spots whose center-trend R² lies below median - k * scaled MAD of the other spots."""
    finite = {spot: float(value) for spot, value in r2_by_spot.items() if value is not None and np.isfinite(value)}
    summary: dict[str, Any] = {
        "rule": f"R² < median - {mad_multiplier:g} x 1.4826 MAD",
        "evaluated_spots": len(finite),
        "median": None,
        "scaled_mad": None,
        "threshold": None,
        "excluded": (),
    }
    if len(finite) < minimum_spots:
        return summary | {"status": "too_few_spots"}
    values = np.asarray(list(finite.values()), dtype=float)
    median = float(np.median(values))
    scaled_mad = 1.4826 * float(np.median(np.abs(values - median)))
    summary |= {"median": median, "scaled_mad": scaled_mad}
    if scaled_mad <= 0.0:
        return summary | {"status": "zero_spread"}
    threshold = median - mad_multiplier * scaled_mad
    excluded = tuple(sorted(spot for spot, value in finite.items() if value < threshold))
    return summary | {"status": "applied", "threshold": threshold, "excluded": excluded}


def _component_position(region_result: RegionAnalysisResult, candidate_id: str, component_id: str) -> int | None:
    for fit in region_result.fits:
        if not fit.success:
            continue
        for index, component in enumerate(fit.components):
            if component.candidate_id == candidate_id and component.component_id == component_id:
                return index + 1
    return None


@_serialized_matplotlib
def build_spot_mean_slope_figure(
    region_result: RegionAnalysisResult,
    *,
    style: VisualStyle | None = None,
    highlight_low_r2_spots: bool = False,
    r2_mad_multiplier: float = 3.0,
) -> Figure:
    visual = _scientific_style(style)
    diagnostics = _region_center_trends(region_result)
    by_component: dict[str, list[SpotSlopeResult]] = {}
    for slope in region_result.spot_slopes:
        position = _component_position(region_result, slope.candidate_id, slope.component_id)
        by_component.setdefault(f"{position:03d}" if position is not None else f"id:{slope.component_id}",
                                []).append(slope)
    groups: dict[tuple[str, ...], list[SpotSlopeResult]] = {}
    for component_key, members in by_component.items():
        spot_ids = [item.spot_id for item in members]
        if len(spot_ids) == len(set(spot_ids)):
            groups[(component_key,)] = members
        else:
            for item in members:
                groups.setdefault((component_key, item.candidate_id), []).append(item)
    keys = sorted(groups)
    figure, axes = _subplots(
        max(1, len(keys)),
        3,
        figsize=(16.0, 4.6 * max(1, len(keys))),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.8, 1.0, 1.0]},
        constrained_layout=True,
    )
    try:
        if not keys:
            for axis in axes[0]:
                axis.set_axis_off()
            axes[0, 0].text(0.5, 0.5, "No spot-slope results available", ha="center", va="center",
                            transform=axes[0, 0].transAxes)
        for (slope_axis, r2_axis, error_axis), key in zip(axes, keys):
            spots = sorted((item for item in groups[key] if item.slope is not None), key=lambda item: item.spot_id)
            r2: dict[str, float | None] = {}
            error_ratios: dict[str, float | None] = {}
            for item in spots:
                r2[item.spot_id] = None
                error_ratios[item.spot_id] = None
                trend = diagnostics.get(item.identity)
                if trend is None:
                    continue
                if np.ptp(trend["centers"]) == 0.0:
                    continue
                centers = trend["centers"] - np.mean(trend["centers"])
                voltages = trend["voltages"] - np.mean(trend["voltages"])
                sst = float(centers @ centers)
                sxx = float(voltages @ voltages)
                if sst > 0.0:
                    residuals = trend["residuals"]
                    error_ratios[item.spot_id] = float(residuals @ residuals) / sst
                    if np.ptp(trend["voltages"]) > 0.0 and sxx > 0.0:
                        # Free-intercept simple OLS R-squared equals squared Pearson correlation.
                        r2[item.spot_id] = float(centers @ voltages) ** 2 / (sst * sxx)
            flags = flag_low_r2_spots(r2, mad_multiplier=r2_mad_multiplier)
            flagged = set(flags["excluded"]) if highlight_low_r2_spots else set()
            markers = ("o", "s", "^", "D", "v", "P", "X")
            candidate_ids = sorted({item.candidate_id for item in spots})
            y_positions = np.arange(len(spots), 0, -1, dtype=float)
            for y_value, item in zip(y_positions, spots):
                low = item.spot_id in flagged
                color = visual.error if low else visual.accent
                marker = markers[candidate_ids.index(item.candidate_id) % len(markers)]
                slope_axis.errorbar(
                    [item.slope], [y_value], xerr=item.standard_error, fmt=marker, color=color, ecolor=color,
                    markeredgecolor=visual.text, capsize=3,
                    label=(f"candidate {candidate_ids.index(item.candidate_id) + 1}"
                           if len(candidate_ids) > 1 else "spot slope (±1 SE)"),
                )
                if low:
                    slope_axis.annotate("low R² · review", (item.slope, y_value), xytext=(6, 6),
                                        textcoords="offset points", fontsize=7, color=visual.error)
            values = np.asarray([item.slope for item in spots], dtype=float)
            text_lines = [f"spots: {len(spots)} (all used in the mean)"]
            if values.size:
                mean_all = float(values.mean())
                slope_axis.plot([mean_all], [0.0], marker="D", linestyle="None", markersize=8, color=visual.success,
                                markeredgecolor=visual.text, label="arithmetic mean of SPOT slopes")
                slope_axis.axvline(mean_all, color=visual.muted_text, linestyle=":", lw=1.2)
                text_lines.append(f"mean: {mean_all:.4g} {CM_INV}/V · median: {float(np.median(values)):.4g}")
                if values.size > 1:
                    text_lines.append(f"SPOT-to-SPOT SD: {float(values.std(ddof=1)):.3g} {CM_INV}/V (spread, not an SE)")
            if highlight_low_r2_spots:
                text_lines.append(f"R² highlight rule: {flags['rule']} · {flags['status']}")
            if flagged:
                text_lines.append("highlighted low-R² SPOTs: " + ", ".join(sorted(flagged)) + " (mean unchanged)")
            if len(candidate_ids) > 1:
                text_lines.append("marker = original candidate ID (assignment kept)")
            text_lines.append("descriptive; not the registered GLS aggregate")
            slope_axis.set_yticks(list(y_positions) + [0.0], [f"spot {item.spot_id}" for item in spots] + ["mean"])
            slope_axis.axvline(0.0, color=visual.text, linestyle="--", lw=0.9)
            slope_axis.set_xlabel(f"Center slope ({CM_INV} / V)")
            pairs = sorted({(item.candidate_id, item.component_id) for item in groups[key]})
            labels = [_slope_peak_label(region_result, candidate, component) for candidate, component in pairs]
            title = labels[0]
            if len(labels) > 1:
                suffix = labels[0].split(" · ", 1)[1] if " · " in labels[0] else ""
                title = (" / ".join(label.split(" · ")[0] for label in labels)
                         + (f" · {suffix}" if suffix else "") + f" · {len(labels)} candidates, assignments kept")
            slope_axis.set_title(title, fontsize=visual.subtitle_size)
            slope_axis.text(0.0, -0.16, "\n".join(text_lines), transform=slope_axis.transAxes, va="top", fontsize=7.4,
                            color=visual.text, bbox={"boxstyle": "round,pad=0.35", "facecolor": visual.panel_background,
                                                     "edgecolor": visual.edge, "alpha": 0.92})
            slope_axis.grid(axis="x", color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
            _legend_unique(slope_axis, fontsize=visual.legend_fontsize)
            legend = slope_axis.get_legend()
            if legend is not None:
                legend.set_loc("upper right")
                legend.set_bbox_to_anchor((1.0, -0.16))

            names = [item.spot_id for item in spots]
            r2_values = [r2[name] for name in names]
            heights = [np.nan if value is None else float(value) for value in r2_values]
            colors = [visual.error if name in flagged else visual.accent for name in names]
            r2_axis.barh(y_positions, np.nan_to_num(heights, nan=0.0), color=colors, edgecolor=visual.text, height=0.6)
            for y_value, height in zip(y_positions, heights):
                r2_axis.text(0.01 if not np.isfinite(height) else min(height, 1.0), y_value,
                             " undefined" if not np.isfinite(height) else f" {height:.3f}", va="center", fontsize=7.4,
                             color=visual.text)
            if highlight_low_r2_spots and flags["threshold"] is not None:
                r2_axis.axvline(flags["threshold"], color=visual.error, linestyle="--", lw=1.0,
                                label=f"threshold {flags['threshold']:.3f}")
            if flags["median"] is not None:
                r2_axis.axvline(flags["median"], color=visual.muted_text, linestyle=":", lw=1.0,
                                label=f"median {flags['median']:.3f}")
            r2_axis.set_yticks(y_positions, [f"spot {name}" for name in names])
            lower = min([0.0] + [value for value in heights if np.isfinite(value)]
                        + ([flags["threshold"]] if highlight_low_r2_spots and flags["threshold"] is not None
                           else []))
            r2_axis.set_xlim(lower - 0.05 if lower < 0.0 else 0.0, 1.05)
            r2_axis.set_xlabel("OLS R² · free intercept")
            r2_axis.set_title("Center-trend R² by spot", fontsize=visual.subtitle_size)
            r2_axis.grid(axis="x", color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
            _legend_unique(r2_axis, fontsize=visual.legend_fontsize)
            r2_legend = r2_axis.get_legend()
            if r2_legend is not None:
                r2_legend.set_loc("upper center")
                r2_legend.set_bbox_to_anchor((0.5, -0.16))

            ratios = [error_ratios[name] for name in names]
            error_axis.barh(
                y_positions, [0.0 if value is None else value for value in ratios],
                color=colors, edgecolor=visual.text, height=0.6,
            )
            for y_value, ratio in zip(y_positions, ratios):
                error_axis.text(
                    0.0 if ratio is None else ratio, y_value,
                    " undefined" if ratio is None else f" {ratio:.3f}",
                    va="center", fontsize=7.4, color=visual.text,
                )
            error_axis.axvline(1.0, color=visual.muted_text, linestyle=":", lw=1.0,
                               label="mean-only prediction error")
            error_axis.set_xlim(0.0, 1.18 * max([1.0] + [value for value in ratios if value is not None]))
            error_axis.set_yticks(y_positions, [f"spot {name}" for name in names])
            error_axis.set_xlabel("SSE / SST · GLS (OLS fallback)")
            error_axis.set_title("Existing-trend error by spot", fontsize=visual.subtitle_size)
            error_axis.grid(axis="x", color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
            error_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                              fontsize=visual.legend_fontsize)
        figure.suptitle(
            "All SPOT slopes · candidate assignment kept" + (" · low-R² highlighted" if highlight_low_r2_spots else ""),
            fontsize=visual.title_size, color=visual.text, weight="bold",
        )
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def _region_result(result: AnalysisResult, region_id: str) -> RegionAnalysisResult | None:
    return next((item for item in result.region_results if item.region.region_id == region_id), None)


def _model_label(region_result: RegionAnalysisResult | None) -> str:
    if region_result is None or region_result.final_decision is None:
        return "model unavailable"
    choice = region_result.final_decision.choice
    return f"{choice.family.replace('_', ' ')} · K={choice.component_count}"


def within_spot_scales(
    curves: Mapping[tuple[float, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    spots: list[str], voltages: list[float],
) -> dict[str, float]:
    """Each SPOT's mean over potentials of its fitted peak maximum (replicates first).

    SPOTs may be acquired at different laser powers, so intensities are
    compared only within a SPOT: each SPOT is divided by this one number.
    SPOTs without a positive finite scale are left out of the mapping.
    """
    scales: dict[str, float] = {}
    for spot in spots:
        peaks = [float(np.mean([np.max(fitted) for _x, _y, fitted in curves[(voltage, spot)]]))
                 for voltage in voltages]
        value = float(np.mean(peaks)) if peaks else float("nan")
        if np.isfinite(value) and value > 0:
            scales[spot] = value
    return scales


def spot_mean_voltage_view(
    result: AnalysisResult, region_id: str, spot_ids: Collection[str] | None = None,
) -> dict[str, Any]:
    """Equal-weight SPOT means of observed spectra and per-record fitted curves at each potential.

    ``spot_ids`` narrows the mean to those eligible SPOTs (display only). Each SPOT
    keeps its own within-SPOT scale, so a subset mean uses the same per-SPOT curves.
    """
    fits = [fit for (key_region, _label), group in group_voltage_fits(result, global_only=True).items()
            if key_region == region_id for fit in group]
    curves: dict[tuple[float, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for fit in fits:
        values = _fit_curve_xy(fit)
        if values is not None:
            curves.setdefault((float(fit.voltage), _fit_spot_identity(fit)), []).append(values)
    observed_spots = sorted({_fit_spot_identity(fit) for fit in fits})
    voltages = sorted({voltage for voltage, _spot in curves})
    fitted_spots = sorted({spot for _voltage, spot in curves})
    common = [spot for spot in fitted_spots if all((voltage, spot) in curves for voltage in voltages)]
    excluded = {spot: "no fitted curve at every potential" for spot in observed_spots if spot not in common}
    scales = within_spot_scales(curves, common, voltages)
    excluded |= {spot: "no positive fitted peak to scale within SPOT" for spot in common if spot not in scales}
    common = [spot for spot in common if spot in scales]
    eligible = list(common)
    if spot_ids is not None:
        chosen = set(spot_ids)
        common = [spot for spot in common if spot in chosen]
    rows: list[dict[str, Any]] = []
    for voltage in voltages:
        spot_means: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        reason = None
        for spot in common:
            replicates = curves[(voltage, spot)]
            x0 = replicates[0][0]
            if any(not np.array_equal(x, x0) for x, _y, _f in replicates):
                reason = f"replicate grids differ for SPOT {spot}"
                break
            spot_means.append((x0, np.mean([y for _x, y, _f in replicates], axis=0) / scales[spot],
                               np.mean([f for _x, _y, f in replicates], axis=0) / scales[spot]))
        if reason is None and spot_means and any(not np.array_equal(x, spot_means[0][0]) for x, _y, _f in spot_means):
            reason = "native grids differ between SPOTs (no interpolation)"
        if reason is not None or not spot_means:
            rows.append({"voltage": voltage, "reason": reason or "no SPOT means"})
            continue
        observed = np.asarray([y for _x, y, _f in spot_means], dtype=np.float64)
        fitted = np.asarray([f for _x, _y, f in spot_means], dtype=np.float64)
        mean_observed, mean_fitted = observed.mean(axis=0), fitted.mean(axis=0)
        rows.append({
            "voltage": voltage, "reason": None, "x": spot_means[0][0],
            "mean_observed": mean_observed, "mean_fitted": mean_fitted,
            "mean_residual": mean_observed - mean_fitted,
            "spot_sd": observed.std(axis=0, ddof=1, dtype=np.float64) if len(spot_means) > 1 else None,
            "spot_count": len(spot_means),
            "record_count": sum(len(curves[(voltage, spot)]) for spot in common),
        })
    return {"display_only": True, "region_id": region_id, "rows": rows, "common_spots": common,
            "eligible_spots": eligible,
            "observed_spots": observed_spots, "excluded_spots": excluded,
            "records_total": len(fits), "averaging_unit": "replicates within SPOT, then SPOTs equally",
            "spot_scales": scales,
            "within_spot_scale": "each SPOT divided by its mean fitted peak maximum over potentials",
            "spread_definition": "SPOT-to-SPOT sample SD (ddof=1)", "grid_policy": "native grid, no interpolation",
            "registered_aggregation_unchanged": True}


@_serialized_matplotlib
def build_spot_mean_voltage_fit_figure(
    result: AnalysisResult, region_id: str, *, style: VisualStyle | None = None,
    voltage_domain: tuple[float, float] | None = None,
) -> Figure:
    from .voltage_mean_plotting import component_mean_groups

    visual = _scientific_style(style)
    view = spot_mean_voltage_view(result, region_id)
    rows = [row for row in view["rows"] if row["reason"] is None]
    figure, (stack_axis, residual_axis, height_axis) = _subplots(
        3, 1, figsize=(8.6, 12.0), gridspec_kw={"height_ratios": [3.0, 1.6, 1.8]},
        constrained_layout=True,
    )
    residual_axis.sharex(stack_axis)
    stack_axis.tick_params(labelbottom=False)
    try:
        if not rows:
            stack_axis.set_axis_off()
            residual_axis.set_axis_off()
            height_axis.set_axis_off()
            reason = "\n".join(f"{voltage_label(row['voltage'], voltage_domain)}: {row['reason']}"
                               for row in view["rows"])
            stack_axis.text(0.5, 0.5, "Applied-potential SPOT mean unavailable\n" + (
                reason or "No eligible applied-potential voltage sets; reference fits are shown separately."),
                ha="center", va="center", transform=stack_axis.transAxes)
            return figure
        # Use one color per measured potential, stopping before viridis' pale yellow.
        voltages = np.asarray([row["voltage"] for row in rows])
        colors = ListedColormap(mpl.colormaps["viridis"](np.linspace(0.0, 0.85, len(voltages))))
        if len(voltages) > 1:
            boundaries = np.r_[voltages[0] - (voltages[1] - voltages[0]) / 2,
                               (voltages[:-1] + voltages[1:]) / 2,
                               voltages[-1] + (voltages[-1] - voltages[-2]) / 2]
        else:
            boundaries = np.array([voltages[0] - 0.5, voltages[0] + 0.5])
        norm = BoundaryNorm(boundaries, colors.N)
        span = max(float(np.ptp(row["mean_observed"])) for row in rows) or 1.0
        residual_span = max(float(np.ptp(row["mean_residual"])) for row in rows) or 1.0
        for index, row in enumerate(rows):
            color = (colors(norm(row["voltage"])) if voltage_domain is None
                     else voltage_colour(row["voltage"], voltage_domain))
            offset = index * span * 0.35
            x = row["x"]
            stack_axis.plot(x, row["mean_observed"] + offset, color=color, lw=1.1)
            stack_axis.plot(x, row["mean_fitted"] + offset, color=visual.text, lw=1.0, ls="--")
            residual_offset = index * residual_span * 1.2
            residual_axis.axhline(residual_offset, color=visual.muted_text, lw=0.6, ls=":")
            residual_axis.plot(x, row["mean_residual"] + residual_offset, color=color, lw=1.0)
        stack_axis.legend(handles=(
            Line2D([], [], color="#334155", lw=1.1, label="mean observed"),
            Line2D([], [], color=visual.text, lw=1.0, ls="--", label="mean of per-record fits (no refit)"),
        ), fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 1.12), borderaxespad=0.0)
        if voltage_domain is None:
            figure.colorbar(ScalarMappable(norm=norm, cmap=colors), ax=stack_axis, fraction=0.04, pad=0.02,
                            boundaries=boundaries, values=voltages, ticks=voltages,
                            spacing="uniform", drawedges=True,
                            label="Potential (V)")
        else:
            shared_voltage_colorbar(figure, stack_axis, voltages, voltage_domain,
                                    label="Potential (mV)", fraction=0.04, pad=0.02)
        stack_axis.set_ylabel("Relative intensity (÷ SPOT mean fitted peak) + offset")
        stack_axis.set_title(f"Offset {span * 0.35:.3g} per potential · common intensity scale",
                             fontsize=visual.subtitle_size)
        residual_axis.set_ylabel("Mean residual + offset")
        residual_axis.set_xlabel(f"Raman shift ({CM_INV})")
        residual_axis.set_title("Mean observed − mean fit (same SPOTs; can hide cancelling residuals)",
                                fontsize=visual.subtitle_size)
        fits = [fit for (key_region, _label), group in group_voltage_fits(result, global_only=True).items()
                if key_region == region_id for fit in group
                if _fit_spot_identity(fit) in view["common_spots"] and _fit_curve_xy(fit) is not None]
        identities = {(fit.metal_group, fit.compound, fit.model_family) for fit in fits}
        region_result = _region_result(result, region_id)
        groups = (component_mean_groups(
            fits, view["common_spots"], voltages,
            single_component=bool(region_result and region_result.final_decision.choice.component_count == 1),
        ) if len(identities) == 1 else [])
        for index, group in enumerate(groups):
            scales = np.asarray([view["spot_scales"][spot] for spot in group["spots"]])
            values = group["heights"] / scales[:, None]
            mean = values.mean(axis=0)
            color = component_style(index)["color"]
            name = region_result.final_decision.peak_name(group["component_id"]) if region_result else ""
            height_axis.plot(voltages, mean, marker=SPOT_MARKERS[index % len(SPOT_MARKERS)],
                             ls="none", color=color, ms=5, label=name or f"Peak {index + 1}",
                             gid="mean-component-height")
            if len(values) > 1:
                height_axis.errorbar(voltages, mean, yerr=values.std(axis=0, ddof=1),
                                     fmt="none", color=color, capsize=3, lw=1.0)
        height_axis.set_xlabel("Potential (V)" if voltage_domain is None else "Potential (mV)")
        height_axis.set_ylabel("Relative component height")
        height_axis.set_title("Peak height · mean ± SPOT SD", fontsize=visual.subtitle_size)
        height_axis.set_xticks(voltages)
        if voltage_domain is not None:
            wavenumber_axis_labels(residual_axis)
            millivolt_axis_labels(height_axis)
            height_axis.set_xlim(voltage_axis_limits(voltage_domain))
        if groups:
            height_axis.legend(fontsize=visual.legend_fontsize)
            single_spots = [f"Peak {index + 1}" for index, group in enumerate(groups) if len(group["spots"]) == 1]
            if single_spots:
                height_axis.text(0.01, 0.02, "SD unavailable (one SPOT): " + ", ".join(single_spots),
                                 transform=height_axis.transAxes, fontsize=7, color=visual.muted_text)
        else:
            height_axis.text(0.5, 0.5, "No compatible component identities for peak-height averaging",
                             ha="center", va="center", transform=height_axis.transAxes, fontsize=8)
        for axis in (stack_axis, residual_axis, height_axis):
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
        used = sum(row["record_count"] for row in rows)
        notes = [
            f"SPOT equal-weight mean · common SPOTs {len(view['common_spots'])}/{len(view['observed_spots'])}"
            f" · records {used}/{view['records_total']} · native grid, no interpolation",
            "each SPOT ÷ its own mean fitted peak over potentials (display normalization;"
            " relative changes within a SPOT, not absolute intensity)",
            f"model: {_model_label(_region_result(result, region_id))} · display only; registered aggregates unchanged",
            "height: repeats averaged within SPOT, then equal SPOT weights; bars: sample SD, not SE or fit uncertainty",
        ]
        if groups:
            notes.append("height SPOTs: " + "; ".join(
                f"Peak {index + 1}: {len(group['spots'])} used, {len(group['excluded_spots'])} excluded"
                for index, group in enumerate(groups)))
        if view["excluded_spots"]:
            notes.append("excluded: " + "; ".join(f"{spot} ({why})" for spot, why in view["excluded_spots"].items()))
        refused = [row for row in view["rows"] if row["reason"] is not None]
        if refused:
            notes.append("not averaged: " + "; ".join(
                f"{voltage_label(row['voltage'], voltage_domain)} ({row['reason']})" for row in refused))
        engine = figure.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(rect=(0.0, 0.025 * (len(notes) + 1), 1.0, 1.0 - 0.025 * (len(notes) + 1)))
        figure.text(0.01, 0.005, "\n".join(notes), ha="left", va="bottom", fontsize=7.4, color=visual.muted_text)
        figure.suptitle("Fits by potential · mean over SPOTs", fontsize=visual.title_size, color=visual.text,
                        weight="bold")
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


@_serialized_matplotlib
def build_spot_mean_selection_figure(
    result: AnalysisResult, region_id: str, spot_ids: Collection[str] | None,
    *, style: VisualStyle | None = None,
    voltage_domain: tuple[float, float] | None = None,
) -> Figure:
    """Mean over the checked SPOTs against the mean over every eligible SPOT (display only)."""
    visual = _scientific_style(style)
    every = spot_mean_voltage_view(result, region_id)
    chosen = spot_mean_voltage_view(result, region_id, every["eligible_spots"] if spot_ids is None else spot_ids)
    all_rows = {row["voltage"]: row for row in every["rows"] if row["reason"] is None}
    pairs = [(row, all_rows[row["voltage"]]) for row in chosen["rows"]
             if row["reason"] is None and row["voltage"] in all_rows
             and np.array_equal(row["x"], all_rows[row["voltage"]]["x"])]
    figure, (stack_axis, diff_axis) = _subplots(
        2, 1, figsize=(8.6, 9.0), sharex=True, gridspec_kw={"height_ratios": [3.0, 1.6]},
        constrained_layout=True,
    )
    try:
        if not pairs:
            stack_axis.set_axis_off()
            diff_axis.set_axis_off()
            why = ("no SPOT checked" if not chosen["common_spots"]
                   else "no potential with both means on one native grid")
            stack_axis.text(0.5, 0.5, f"Selected-SPOT mean unavailable: {why}",
                            ha="center", va="center", transform=stack_axis.transAxes)
            return figure
        colors = ListedColormap(mpl.colormaps["viridis"](np.linspace(0.0, 0.85, 256)))
        voltages = [row["voltage"] for row, _all in pairs]
        norm = Normalize(min(voltages), max(voltages))
        span = max(float(np.ptp(base["mean_observed"])) for _row, base in pairs) or 1.0
        diffs = [row["mean_observed"] - base["mean_observed"] for row, base in pairs]
        diff_span = max(float(np.ptp(diff)) for diff in diffs) or 1.0
        for index, ((row, base), diff) in enumerate(zip(pairs, diffs)):
            color = (colors(norm(row["voltage"])) if voltage_domain is None
                     else voltage_colour(row["voltage"], voltage_domain))
            offset = index * span * 0.35
            x = row["x"]
            if row["spot_sd"] is not None:
                stack_axis.fill_between(x, row["mean_observed"] - row["spot_sd"] + offset,
                                        row["mean_observed"] + row["spot_sd"] + offset,
                                        color=color, alpha=0.16, lw=0)
            stack_axis.plot(x, base["mean_observed"] + offset, color=visual.text, lw=1.0, ls="--")
            stack_axis.plot(x, row["mean_observed"] + offset, color=color, lw=1.3)
            stack_axis.text(x[-1], row["mean_observed"][-1] + offset,
                            (f" {row['voltage']:+.2f} V" if voltage_domain is None
                             else f" {format_millivolt(row['voltage'])}")
                            + f" · n={row['spot_count']}/{base['spot_count']}",
                            fontsize=7, va="center", color=color)
            diff_offset = index * diff_span * 1.2
            diff_axis.axhline(diff_offset, color=visual.muted_text, lw=0.6, ls=":")
            diff_axis.plot(x, diff + diff_offset, color=color, lw=1.0)
        stack_axis.legend(handles=(
            Line2D([], [], color="#334155", lw=1.3, label="mean of checked SPOTs"),
            Line2D([], [], color=visual.text, lw=1.0, ls="--", label="mean of all eligible SPOTs"),
            Patch(color="#334155", alpha=0.16, label="checked SPOTs ±1 SD (between SPOTs)"),
        ), fontsize=7.5, loc="upper left")
        if voltage_domain is None:
            figure.colorbar(ScalarMappable(norm=norm, cmap=colors), ax=stack_axis, fraction=0.04, pad=0.02,
                            label="Potential (V)")
        else:
            shared_voltage_colorbar(figure, stack_axis, voltages, voltage_domain,
                                    label="Potential (mV)", fraction=0.04, pad=0.02)
        stack_axis.set_ylabel("Relative intensity (÷ SPOT mean fitted peak) + offset")
        stack_axis.set_title(f"Observed SPOT means · offset {span * 0.35:.3g} per potential",
                             fontsize=visual.subtitle_size)
        diff_axis.set_ylabel("Checked − all + offset")
        diff_axis.set_xlabel(f"Raman shift ({CM_INV})")
        diff_axis.set_title("Checked-SPOT mean − all-SPOT mean (0 = identical)", fontsize=visual.subtitle_size)
        if voltage_domain is not None:
            wavenumber_axis_labels(diff_axis)
        for axis in (stack_axis, diff_axis):
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
        notes = [
            f"checked {len(chosen['common_spots'])}/{len(every['eligible_spots'])} eligible SPOTs: "
            + ", ".join(chosen["common_spots"]),
            "replicates averaged within SPOT, then SPOTs equally · each SPOT ÷ its own mean fitted peak"
            " · native grid, no interpolation",
            "display only: fits, registered aggregates and exports are unchanged",
        ]
        if every["excluded_spots"]:
            notes.append("not eligible: " + "; ".join(f"{spot} ({why})" for spot, why in every["excluded_spots"].items()))
        engine = figure.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(rect=(0.0, 0.025 * (len(notes) + 1), 1.0, 1.0 - 0.025 * (len(notes) + 1)))
        figure.text(0.01, 0.005, "\n".join(notes), ha="left", va="bottom", fontsize=7.4, color=visual.muted_text)
        figure.suptitle("Checked SPOTs vs all SPOTs · mean by potential", fontsize=visual.title_size,
                        color=visual.text, weight="bold")
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


@_serialized_matplotlib
def build_residual_atlas_figure(
    result: AnalysisResult, region_id: str, *, style: VisualStyle | None = None,
) -> Figure:
    visual = _scientific_style(style)
    region_result = _region_result(result, region_id)
    from .reference_records import reference_label

    fits = sorted(region_result.fits if region_result is not None else (),
                  key=lambda fit: (_fit_spot_identity(fit), not fit.is_voltage_applied,
                                   float(fit.voltage) if fit.is_voltage_applied else 0.0,
                                   fit.filepath))
    filenames = [Path(fit.filepath).name for fit in fits]
    shared_prefix = os.path.commonprefix(filenames)
    # Move repeated acquisition metadata into an exact source key. Keep the
    # variable filename portion on its row rather than dropping or eliding it.
    shared_prefix = shared_prefix[:shared_prefix.rfind(" ") + 1]
    if len(shared_prefix) < 20:
        shared_prefix = ""
    labels = []
    for fit, filename in zip(fits, filenames):
        condition = f"{fit.voltage:+.2f} V" if fit.is_voltage_applied else reference_label(fit)
        label = f"{_fit_spot_identity(fit)} · {condition} · {filename[len(shared_prefix):]}"
        labels.append(fill(label, width=46, break_on_hyphens=False,
                           replace_whitespace=False, drop_whitespace=False))
    row_lines = max((label.count("\n") + 1 for label in labels), default=1)
    figure, axis = _subplots(
        figsize=(10.0, max(4.0, max(0.16, 0.12 * row_lines) * len(fits) + 2.0)),
        constrained_layout=True,
    )
    try:
        if not fits:
            axis.set_axis_off()
            axis.text(0.5, 0.5, "No retained fits for this region",
                      ha="center", va="center", transform=axis.transAxes)
            return figure
        cmap = mpl.colormaps["RdBu_r"].copy()
        norm = Normalize(-3.0, 3.0)
        extreme, over, unavailable = 0.0, 0, []
        mesh = None
        for row, fit in enumerate(fits):
            values = _fit_curve_xy(fit) if fit.success else None
            sigma = None if fit.sigma is None else np.asarray(fit.sigma, dtype=float)
            if values is None or sigma is None or sigma.shape != values[2].shape or not np.all(sigma > 0):
                unavailable.append(labels[row])
                axis.text(0.5, row, "unavailable", transform=axis.get_yaxis_transform(), ha="center",
                          va="center", fontsize=6.5, color=visual.error)
                continue
            x, y, fitted = values
            z = (y - fitted) / sigma
            extreme = max(extreme, float(np.nanmax(np.abs(z))))
            over += int(np.count_nonzero(np.abs(z) > 3.0))
            edges = np.concatenate(([x[0] - (x[1] - x[0]) / 2], (x[1:] + x[:-1]) / 2,
                                    [x[-1] + (x[-1] - x[-2]) / 2]))
            mesh = axis.pcolormesh(edges, [row - 0.5, row + 0.5], z[None, :], cmap=cmap, norm=norm,
                                   shading="flat")
        spots = [_fit_spot_identity(fit) for fit in fits]
        for row in range(1, len(fits)):
            if spots[row] != spots[row - 1]:
                axis.axhline(row - 0.5, color=visual.text, lw=0.8)
        axis.set_yticks(range(len(fits)), labels, fontsize=6.5)
        axis.set_ylim(len(fits) - 0.5, -0.5)
        axis.set_xlabel(f"Raman shift ({CM_INV})")
        if mesh is not None:
            figure.colorbar(mesh, ax=axis, fraction=0.03, pad=0.01,
                            label="z = (observed − fit) / noise σ")
        axis.set_title(
            f"max |z| {extreme:.2f} · cells |z|>3: {over} · unavailable rows: {len(unavailable)}"
            "\nDisplay saturated at ±3; not a test or exclusion rule", fontsize=visual.subtitle_size)
        figure.suptitle("Residual map · every record", fontsize=visual.title_size, color=visual.text,
                        weight="bold")
        if shared_prefix:
            source_key = 'Filename = shared prefix + row filename suffix. Shared prefix: '
            figure.supxlabel(fill(source_key + repr(shared_prefix), width=112,
                                  break_on_hyphens=False, replace_whitespace=False,
                                  drop_whitespace=False),
                             fontsize=7, color=visual.text)
        _style_scientific_figure(figure, visual)
        # The common style applies larger tick fonts; atlas rows deliberately
        # use a compact font whose line height determines the canvas height.
        axis.tick_params(axis="y", labelsize=6.5)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def final_status_rows(result: AnalysisResult) -> list[dict[str, Any]]:
    """Applied fit counts, cohort baseline QC and reference counts; display only."""
    from .center_permissions import region_center_permissions
    from .fit_status import descriptive_final_fit_status
    from .fitters import _baseline_provenance_is_nonconverged
    from .reference_records import is_reference_fit

    rows = []
    for region in result.region_results:
        fits = [fit for fit in region.fits if fit.is_voltage_applied
                and (fit.fit_strategy == "global_voltage_set" or not region.voltage_matrices)]
        references = [fit for fit in region.fits if is_reference_fit(fit)]
        keys = [(_fit_spot_identity(fit), float(fit.voltage)) for fit in fits]
        duplicates = sum(count - 1 for count in (keys.count(key) for key in set(keys)) if count > 1)
        provenance = next((fit.baseline_provenance for fit in fits if fit.baseline_provenance), None)
        records_value = json.loads(canonical_json_bytes(provenance)).get("records") if provenance else None
        records = list(records_value) if isinstance(records_value, (list, tuple)) else []
        baseline_unmet = sum(_baseline_provenance_is_nonconverged({"records": [entry]})
                             for entry in records)
        decision = region.final_decision
        recommendation = region.recommendation
        selected = decision.choice if decision is not None else None
        assessment = next((item for item in recommendation.assessments if item.choice == selected), None)
        selected_fits = tuple(
            fit for fit in fits
            if selected is not None and fit.model_family == selected.family
            and (not fit.success or len(fit.components) == selected.component_count)
        )
        status = (descriptive_final_fit_status(selected_fits, assessment, recommendation.recommendation)
                  if assessment is not None or selected_fits else None)
        permissions = region_center_permissions(region)
        failed = sum(1 for fit in fits if not fit.success)
        rows.append({
            "region_id": region.region.region_id,
            "observed": len({fit.filepath for fit in fits}),
            "fitted": sum(1 for fit in fits if fit.success),
            "failed": failed,
            "qc_applicable": bool(fits),
            "reference_observed": len({fit.filepath for fit in references}),
            "reference_fitted": sum(1 for fit in references if fit.success),
            "reference_failed": sum(1 for fit in references if not fit.success),
            "duplicates": duplicates,
            "baseline_criterion_unmet": baseline_unmet,
            "baseline_records": len(records),
            "selected_model": _model_label(region),
            "lowest_aicc_model": (f"{recommendation.recommendation.family.replace('_', ' ')} · "
                                  f"K={recommendation.recommendation.component_count}"
                                  if recommendation.recommendation is not None else "none"),
            "model_comparison": status.model_comparison if status else "unavailable",
            "center_quantification": status.center_quantification if status else "unavailable",
            "quantification_reasons": status.reasons if status else (),
            "trend_permissions": permissions,
            "qc_fully_normal": bool(fits) and failed == 0 and duplicates == 0 and baseline_unmet == 0
                               and (status is not None and status.center_quantification == "allowed")
                               and not any(fit.warnings for fit in selected_fits)
                               and not (assessment is not None and assessment.warning_codes)
                               and bool(permissions)
                               and all(item.trend_quantification == "allowed" for item in permissions),
        })
    return rows


def _protocol_rows(
    result: AnalysisResult, region: RegionAnalysisResult, *, references: bool = False,
) -> list[dict[str, Any]]:
    from .band_observables import evaluate_record
    from .preprocess import first_difference_mad_sigma

    records = {record.filepath: record for record in result.records}
    rows = []
    for fit in region.fits:
        eligible = (
            fit.success and fit.fit_strategy == "individual" and not fit.is_voltage_applied
            if references else fit.fit_strategy == "global_voltage_set" and fit.is_voltage_applied
        )
        if not eligible or fit.x_corrected is None or fit.y_corrected is None \
                or fit.fit_mask is None or fit.filepath not in records:
            continue
        x = np.asarray(fit.x_corrected, dtype=float)
        y = np.asarray(fit.y_corrected, dtype=float)
        mask = np.asarray(fit.fit_mask, dtype=bool)
        if x.shape != y.shape or mask.shape != x.shape or not np.any(mask):
            continue
        full = np.sort(np.asarray(records[fit.filepath].wavenumbers, dtype=float))
        sigma = np.full(y.shape, first_difference_mad_sigma(y[mask]), dtype=np.float64)
        evaluated = evaluate_record(x, y, sigma, mask, protocol_version="v2.1",
                                    native_indices=np.searchsorted(full, x), acquisition_grid=full)
        row = next((item for item in evaluated if (item["window"], item["background"]) == ("W_full", "B_none")), None)
        if row is None:
            continue
        centers = [component.center_cm1 for component in fit.components if np.isfinite(component.center_cm1)]
        rows.append({"spot": _fit_spot_identity(fit), "voltage": None if references else float(fit.voltage),
                     "label": "OCV" if fit.voltage_label == "OCV" else "no potential recorded",
                     "C": row.get("C"), "C_se": row.get("C_se"), "A": row.get("A"), "A_se": row.get("A_se"),
                     "C_reason": row.get("C_reason"), "A_reason": row.get("A_reason"),
                     "model_center": centers[0] if len(centers) == 1 else None})
    return rows


@_serialized_matplotlib
def build_protocol_observables_figure(
    result: AnalysisResult, region_id: str, *, style: VisualStyle | None = None,
) -> Figure:
    visual = _scientific_style(style)
    region = _region_result(result, region_id)
    rows = _protocol_rows(result, region) if region is not None else []
    references = _protocol_rows(result, region, references=True) if region is not None else []
    figure, axes = _subplots(1, 3, figsize=(14.0, 4.6), squeeze=False, constrained_layout=True)
    try:
        c_axis, a_axis, m_axis = axes[0]
        if not rows and not references:
            for axis in axes[0]:
                axis.set_axis_off()
            c_axis.text(0.5, 0.5, "Protocol observables not computed for this result", ha="center",
                        va="center", transform=c_axis.transAxes)
            return figure
        reference_axes = []
        labels = list(dict.fromkeys(row["label"] for row in references))
        if references:
            for axis in axes[0]:
                spec = axis.get_subplotspec().subgridspec(1, 2, width_ratios=(4, 1))
                axis.set_subplotspec(spec[0, 0])
                ref_axis = figure.add_subplot(spec[0, 1], sharey=axis)
                ref_axis.set_gid("reference")
                ref_axis.set_xticks(range(len(labels)), [
                    "OCV" if label == "OCV" else "no potential\nrecorded" for label in labels
                ], fontsize=6)
                ref_axis.set_xlim(-0.6, len(labels) - 0.4)
                ref_axis.set_xlabel("Reference\nnot a potential", fontsize=7)
                ref_axis.tick_params(axis="y", labelleft=False)
                reference_axes.append(ref_axis)
        spots = sorted({row["spot"] for row in (*rows, *references)})
        for index, spot in enumerate(spots):
            color, spot_marker = spot_style(spot)
            series = sorted((row for row in rows if row["spot"] == spot), key=lambda row: row["voltage"])
            v = np.array([row["voltage"] for row in series])
            scale = float("nan")
            for axis, key in ((c_axis, "C"), (a_axis, "A")):
                values = np.array([np.nan if row[key] is None else row[key] for row in series], dtype=float)
                errors = np.array([np.nan if row[f"{key}_se"] is None else row[f"{key}_se"] for row in series],
                                  dtype=float)
                if key == "A":
                    # Laser power can differ between SPOTs: A is shown relative
                    # to the SPOT's own mean over potentials.
                    scale = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
                    values, errors = values / scale, errors / scale
                if references:
                    ref_axis = reference_axes[0 if key == "C" else 1]
                    for row in references:
                        value = row[key]
                        if row["spot"] != spot or value is None:
                            continue
                        if key == "A":
                            value = value / scale if np.isfinite(scale) and scale > 0 else None
                        if value is not None:
                            ref_axis.plot(labels.index(row["label"]), value, marker="D", mfc="none",
                                          ls="None", color=color)
                axis.errorbar(v, values, yerr=np.where(np.isfinite(errors), errors, 0.0), marker=spot_marker, lw=1.0,
                              color=color, capsize=2, label=f"SPOT {spot}")
            centers = np.array([np.nan if row["model_center"] is None else row["model_center"] for row in series],
                               dtype=float)
            if np.isfinite(centers).any():
                m_axis.plot(v, centers, marker="s", ls="--", lw=1.0, color=color, label=f"SPOT {spot}")
            if references:
                for row in references:
                    if row["spot"] == spot and row["model_center"] is not None:
                        reference_axes[2].plot(labels.index(row["label"]), row["model_center"],
                                               marker="D", mfc="none", ls="None", color=color)
        c_axis.set_title("C: fixed-window band centroid (protocol v2.1)", fontsize=visual.subtitle_size)
        c_axis.set_ylabel(f"C ({CM_INV})")
        a_axis.set_title("A ÷ SPOT mean over potentials (within-SPOT change)", fontsize=visual.subtitle_size)
        a_axis.set_ylabel("A ÷ SPOT mean (dimensionless)")
        m_axis.set_title("Model center (fit) · different quantity", fontsize=visual.subtitle_size)
        m_axis.set_ylabel(f"Model center ({CM_INV})")
        for axis in axes[0]:
            axis.set_gid("potential")
            axis.set_xlabel("Potential (V)")
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
        for index, (axis, key) in enumerate(((c_axis, "C"), (a_axis, "A"), (m_axis, "model_center"))):
            if any(np.isfinite(np.asarray(line.get_ydata(), dtype=float)).any() for line in axis.lines):
                continue
            reasons = sorted({
                row.get(f"{key}_reason") or "unavailable_observable"
                for row in (rows if rows else references) if row[key] is None
            })
            explanation = "\n".join(
                "Incomplete fixed-window coverage" if reason == "incomplete_window_support"
                else reason.replace("_", " ")
                for reason in reasons
            )
            if rows:
                message = f"Unavailable\n{explanation or 'No finite values'}"
                potentials = [row["voltage"] for row in rows]
                if min(potentials) < max(potentials):
                    axis.set_xlim(min(potentials), max(potentials))
                status = "unavailable"
            else:
                message = "No applied records"
                if explanation:
                    message += f"\nUnavailable: {explanation}"
                elif key == "A":
                    message += "\nRelative A unavailable: no applied series"
                else:
                    message += "\nReference spectra shown separately"
                axis.set_xticks([])
                axis.set_xlabel("No applied series")
                status = "no_applied_series"
            annotation = axis.text(0.5, 0.5, message, ha="center", va="center",
                                   transform=axis.transAxes, fontsize=8, color=visual.muted_text,
                                   wrap=True)
            annotation.set_gid(f"{status}:{','.join(reasons)}")
            if not references or not any(
                np.isfinite(np.asarray(line.get_ydata(), dtype=float)).any()
                for line in reference_axes[index].lines
            ):
                axis.set_yticks([])
                if references:
                    reference_axes[index].text(
                        0.5, 0.5, "Unavailable", ha="center", va="center", rotation=90,
                        transform=reference_axes[index].transAxes, fontsize=7, color=visual.muted_text,
                    )
        c_axis.legend(fontsize=7, ncol=2)
        figure.suptitle("C(V) and A(V) beside model centers · computed on demand from the final corrected spectra; "
                        "conditional SE bars; display only, not in the registered report",
                        fontsize=visual.title_size - 2, color=visual.text, weight="bold")
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def _half_height_width(x: np.ndarray, y: np.ndarray) -> float | None:
    if y.size < 3 or not np.isfinite(y).all():
        return None
    peak = int(np.argmax(y))
    half = y[peak] / 2.0
    if half <= 0:
        return None
    left = np.flatnonzero(y[:peak] < half)
    right = np.flatnonzero(y[peak:] < half)
    if not left.size or not right.size:
        return None
    i, j = left[-1], peak + right[0]
    x_left = np.interp(half, [y[i], y[i + 1]], [x[i], x[i + 1]])
    x_right = np.interp(half, [y[j], y[j - 1]], [x[j], x[j - 1]])
    return float(x_right - x_left)


@_serialized_matplotlib
def build_shape_summary_figure(
    result: AnalysisResult, region_id: str, *, style: VisualStyle | None = None,
) -> Figure:
    visual = _scientific_style(style)
    region = _region_result(result, region_id)
    fits = [fit for fit in (region.fits if region is not None else ())
            if fit.success and fit.fit_strategy == "global_voltage_set" and fit.components]
    figure, (width_axis, area_axis) = _subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)
    try:
        if not fits or region is None:
            width_axis.set_axis_off()
            area_axis.set_axis_off()
            width_axis.text(0.5, 0.5, "No fitted shapes", ha="center", va="center", transform=width_axis.transAxes)
            return figure
        low, high = region.region.bounds_cm1
        grid = np.linspace(low, high, 2001)
        choice = region.final_decision.choice if region.final_decision is not None else None
        count = len(fits[0].components)
        spots = sorted({_fit_spot_identity(fit) for fit in fits})
        for component_index in range(count):
            style_c = component_style(component_index)
            widths, labels = [], []
            for index, spot in enumerate(spots):
                series = sorted((fit for fit in fits if _fit_spot_identity(fit) == spot), key=lambda fit: fit.voltage)
                curves = [component_curve(fit, fit.components[component_index], grid) for fit in series]
                spot_widths = [w for w in (_half_height_width(grid, c) for c in curves) if w is not None]
                widths.append(float(np.median(spot_widths)) if spot_widths else np.nan)
                labels.append(spot)
                areas = np.array([float(np.trapezoid(c, grid)) for c in curves])
                areas = areas / float(np.mean(areas)) if areas.size and np.mean(areas) > 0 else areas
                area_axis.plot([fit.voltage for fit in series], areas, marker=spot_style(spot)[1], lw=1.0,
                               color=spot_style(spot)[0], ls=style_c["ls"],
                               label=f"SPOT {spot}" + (f" · P{component_index + 1}" if count > 1 else ""))
            width_axis.plot(widths, range(len(labels)), marker="o", ls="None", color=style_c["color"],
                            label=f"P{component_index + 1}")
            width_axis.set_yticks(range(len(labels)), [f"SPOT {spot}" for spot in labels])
        width_axis.set_xlabel(f"FWHM, half-height crossings ({CM_INV})")
        width_axis.set_title("Shared FWHM per SPOT (shape shared across potential)", fontsize=visual.subtitle_size)
        area_axis.set_xlabel("Potential (V)")
        area_axis.set_ylabel("Model area ÷ SPOT mean over potentials")
        area_axis.set_title("Component model area over the region", fontsize=visual.subtitle_size)
        for axis in (width_axis, area_axis):
            axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
        area_axis.legend(fontsize=7, ncol=2)
        notes = []
        if choice is not None and not choice.family.startswith("asymmetric"):
            notes.append("asymmetry fixed at 0 (symmetric model)")
        if count == 1:
            notes.append("single component: area fraction is 1 by construction")
        notes.append("FWHM shared within each SPOT across potential: shown once per SPOT")
        figure.suptitle("Shape summary · model-fixed panels replaced by constraint notes", fontsize=visual.title_size,
                        color=visual.text, weight="bold")
        engine = figure.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(rect=(0.0, 0.06, 1.0, 0.94))
        figure.text(0.01, 0.01, " · ".join(notes), ha="left", va="bottom", fontsize=7.4, color=visual.muted_text)
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


@_serialized_matplotlib
def build_aggregate_slope_forest_figure(
    region_result: RegionAnalysisResult,
    *,
    style: VisualStyle | None = None,
) -> Figure:
    visual = _scientific_style(style)
    aggregates = tuple(
        sorted(
            region_result.aggregate_slopes,
            key=lambda item: (item.candidate_id, item.component_id),
        )
    )
    columns = min(2, max(1, len(aggregates)))
    rows = max(1, int(np.ceil(len(aggregates) / columns)))
    figure, axes = _subplots(
        rows,
        columns,
        figsize=(6.3 * columns, 5.2 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    try:
        if not aggregates:
            axis = axes[0, 0]
            axis.set_axis_off()
            axis.text(0.5, 0.55, "Aggregate slope unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.text(0.5, 0.43, "no_valid_spot_slopes", ha="center", va="center", color=visual.muted_text, transform=axis.transAxes)
        for axis, aggregate in zip(axes.flat, aggregates):
            spots = tuple(
                item
                for item in sorted(region_result.spot_slopes, key=lambda value: value.spot_id)
                if item.candidate_id == aggregate.candidate_id
                and item.component_id == aggregate.component_id
            )
            y_positions = np.arange(len(spots), 0, -1, dtype=float)
            for y_value, spot in zip(y_positions, spots):
                if spot.slope is None:
                    axis.text(0.01, y_value, spot.uncertainty_unavailable_reason or "estimate unavailable", va="center", transform=axis.get_yaxis_transform(), fontsize=7, color=visual.error)
                    continue
                if spot.standard_error is not None:
                    axis.errorbar(
                        [spot.slope],
                        [y_value],
                        xerr=spot.standard_error,
                        fmt="o",
                        color=visual.accent,
                        ecolor=visual.accent,
                        markeredgecolor=visual.text,
                        capsize=3,
                        lw=1.2,
                    )
                else:
                    axis.plot(
                        [spot.slope],
                        [y_value],
                        marker="X",
                        linestyle="None",
                        color=visual.warning,
                        markeredgecolor=visual.text,
                    )
                    axis.annotate(
                        spot.uncertainty_unavailable_reason or "uncertainty unavailable",
                        (spot.slope, y_value),
                        xytext=(7, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=7,
                        color=visual.muted_text,
                    )
            aggregate_y = 0.0
            if aggregate.mean_slope is not None:
                if aggregate.standard_error is not None:
                    lower = aggregate.mean_slope - aggregate.standard_error
                    upper = aggregate.mean_slope + aggregate.standard_error
                    axis.axvspan(lower, upper, color=visual.success, alpha=visual.fill_alpha, zorder=0)
                    axis.hlines(aggregate_y, lower, upper, color=visual.success, lw=2.0)
                    aggregate_label = "covariance-weighted mean ±1 SE"
                else:
                    aggregate_label = "descriptive aggregate · uncertainty unavailable"
                axis.plot(
                    [aggregate.mean_slope],
                    [aggregate_y],
                    marker="D",
                    linestyle="None",
                    markersize=8,
                    color=visual.success if aggregate.standard_error is not None else visual.warning,
                    markeredgecolor=visual.text,
                    label=aggregate_label,
                )
            y_labels = [f"spot {spot.spot_id}" for spot in spots] + ["aggregate"]
            axis.set_yticks(list(y_positions) + [aggregate_y], y_labels)
            axis.axvline(0.0, color=visual.text, linestyle="--", lw=0.9, label="zero slope reference")
            axis.set_xlabel(f"Slope ({CM_INV} / V)")
            axis.set_title(
                _slope_peak_label(region_result, aggregate.candidate_id, aggregate.component_id),
                fontsize=visual.subtitle_size,
            )
            sd_text = "unavailable" if aggregate.between_spot_sd is None else f"{aggregate.between_spot_sd:.4g} {CM_INV}/V"
            axis.text(
                0.02,
                0.98,
                f"valid/total: {aggregate.valid_spot_count}/{aggregate.total_spot_count}\n"
                f"method: {aggregate.method}\nbetween-spot SD (observed): {sd_text}\n"
                f"status: {aggregate.status}"
                + (
                    "\nbars: ±1 SE, local-linear correlated covariance\nmean SE excludes between-spot variability"
                    if aggregate.standard_error is not None
                    else ""
                )
                + (f"\n{aggregate.uncertainty_unavailable_reason}" if aggregate.uncertainty_unavailable_reason else ""),
                transform=axis.transAxes,
                va="top",
                fontsize=7.5,
                color=visual.text,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": visual.panel_background, "edgecolor": visual.edge, "alpha": 0.92},
            )
            axis.grid(axis="x", color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
            _legend_unique(axis, fontsize=visual.legend_fontsize)
            legend = axis.get_legend()
            if legend is not None:
                legend.set_loc("upper center")
                legend.set_bbox_to_anchor((0.5, -0.13))
        for axis in axes.flat[len(aggregates) :]:
            axis.set_axis_off()
        figure.suptitle(
            "Spot slopes and covariance-weighted mean (±1 SE)",
            fontsize=visual.title_size,
            color=visual.text,
            weight="bold",
        )
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


@_serialized_matplotlib
def build_representative_fit_residual_figure(
    region_result: RegionAnalysisResult,
    fit: FitResult | None,
    *,
    style: VisualStyle | None = None,
    intensity_units: str | None = None,
) -> Figure:
    visual = _scientific_style(style)
    figure, (fit_axis, residual_axis) = _subplots(
        2,
        1,
        figsize=(8.4, 6.1),
        gridspec_kw={"height_ratios": (3.0, 1.15)},
        sharex=True,
        constrained_layout=True,
    )
    try:
        curve = None if fit is None else _fit_curve_xy(fit)
        if fit is None or not fit.success or curve is None:
            fit_axis.set_axis_off()
            residual_axis.set_axis_off()
            fit_axis.text(0.5, 0.5, "No eligible representative fit", ha="center", va="center", transform=fit_axis.transAxes)
        else:
            x_values, observed, fitted = curve
            residual = observed - fitted
            fit_axis.plot(x_values, observed, color=visual.text, lw=1.0, marker=".", markevery=max(1, len(x_values) // 30), label="observed")
            fit_axis.plot(x_values, fitted, color=visual.accent, lw=visual.line_width, label="total fit")
            for component_index, component in enumerate(fit.components):
                fit_axis.plot(x_values, component_curve(fit, component, x_values),
                              lw=1.15, **component_style(component_index))
            rmse = float(np.sqrt(np.mean(residual ** 2)))
            errors = [_center_standard_error(component) for component in fit.components]
            from .fit_status import final_fit_status
            uncertainty = ("center SE available" if all(value is not None for value in errors)
                           else "center SE unavailable for one or more peaks")
            status = final_fit_status((fit,))
            if status.center_quantification == "withheld":
                fit_status_label = "Center quantification withheld"
                uncertainty = "conditional local " + uncertainty
            elif status.optimization == "repeat_convergence_not_confirmed":
                fit_status_label = "Repeat convergence not confirmed"
            else:
                fit_status_label = "Converged"
            from .reference_records import reference_label

            condition = f"{fit.voltage:g} V" if fit.is_voltage_applied else reference_label(fit)
            fit_axis.set_title(
                f"Spot {_fit_spot_identity(fit)} · {condition} · RMSE {rmse:.3g}\n"
                f"{fit_status_label} · {uncertainty}", fontsize=9, loc="left",
            )
            residual_axis.plot(x_values, residual, color=visual.accent_alt, lw=1.1, marker=".", markevery=max(1, len(x_values) // 30), label="residual")
            residual_axis.axhline(0.0, color=visual.text, linestyle="--", lw=0.9, label="zero residual")
            units = ("units unknown" if intensity_units in (None, "단위 미상")
                     else intensity_units)
            fit_axis.set_ylabel(f"Intensity ({units})")
            residual_axis.set_ylabel(f"Residual ({units})")
            residual_axis.set_xlabel(f"Raman shift ({CM_INV})")
            for axis in (fit_axis, residual_axis):
                axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
                _legend_unique(axis, fontsize=visual.legend_fontsize)
            details = []
            for index, (component, error) in enumerate(zip(fit.components, errors)):
                uncertainty_text = "SE unavailable" if error is None else f"±{error:.3g} (1 SE)"
                details.append(f"P{index + 1}: {component.center_cm1:.2f} {uncertainty_text}; "
                               f"FWHM {component.fwhm_cm1:.2f} {CM_INV}")
            detail_lines = ["   |   ".join(details[index:index + 2])
                            for index in range(0, len(details), 2)]
            if status.center_quantification == "withheld":
                detail_lines.extend(fill(
                    "Center quantification withheld: " + "; ".join(status.reasons),
                    width=110, break_long_words=False, break_on_hyphens=False,
                ).splitlines())
                detail_lines.append(
                    "Fitted centers and local SE remain diagnostic; available SE does not resolve peak identity."
                )
            if fit.fit_strategy == "global_voltage_set":
                detail_lines.append("Shared shape across voltage; centers fitted independently; trends use GLS when eligible.")
            elif not fit.is_voltage_applied:
                detail_lines.append("Individual reference fit; no applied-potential coordinate or voltage trend.")
            detail_lines.append("Peak height is not area. SE is a local-linear approximation; unavailable SE is not zero.")
            if fit.model_family == "asymmetric_pseudo_voigt":
                detail_lines.append("Asymmetric pseudo-Voigt is an empirical shape model.")
            footer_height = min(0.30, 0.027 * len(detail_lines) + 0.025)
            figure.get_layout_engine().set(rect=(0, footer_height, 1, 1 - footer_height))
            figure.text(0.09, 0.018, "\n".join(detail_lines), fontsize=7.2, color=visual.muted_text)
        figure.suptitle(f"{_compact_display_label(region_result.region.region_id, 48)} · fit quality", fontsize=visual.title_size, color=visual.text, weight="bold")
        _style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def _gallery_region_results(result: AnalysisResult) -> tuple[RegionAnalysisResult, ...]:
    by_id = {region.region.region_id: region for region in result.region_results}
    if result.plan is None:
        return tuple(sorted(by_id.values(), key=lambda item: item.region.region_id))
    ordered = tuple(
        by_id.pop(selected.region_id)
        for selected in result.plan.selected_regions
        if selected.region_id in by_id
    )
    return ordered + tuple(sorted(by_id.values(), key=lambda item: item.region.region_id))


def _gallery_choice_id(region_result: RegionAnalysisResult) -> str:
    choice = region_result.final_decision.choice
    return f"{choice.family}_{choice.component_count}"


def _gallery_representative_rows(
    region_result: RegionAnalysisResult,
) -> tuple[tuple[str, int, float, str, str, FitResult], ...]:
    expected_choice_id = _gallery_choice_id(region_result)
    recommendation = region_result.recommendation
    assessment_hash = recommendation.assessment_input_sha256
    final_provenances = region_result.final_fit_provenance
    if final_provenances:
        final_hashes = {item.assessment_input_sha256 for item in final_provenances}
        if len(final_hashes) != 1:
            return ()
        assessment_hash = next(iter(final_hashes))
    assessment = next(
        (
            item
            for item in recommendation.assessments
            if item.choice == region_result.final_decision.choice
            and item.eligible
            and item.fit_status == "fit_success"
        ),
        None,
    )
    if assessment is None or assessment_hash is None:
        return ()

    matrices = {
        matrix.matrix_id: matrix
        for matrix in region_result.voltage_matrices
        if matrix.status == "global_eligible"
    }
    rows: list[tuple[str, int, float, str, str, FitResult]] = []
    fits_by_record: dict[tuple[str, str], list[FitResult]] = defaultdict(list)
    for fit in region_result.fits:
        fits_by_record[(fit.global_fit_id, fit.filepath)].append(fit)
    for provenance in final_provenances or assessment.matrix_fit_provenance:
        if (
            provenance.choice_id != expected_choice_id
            or provenance.fit_status != "fit_success"
            or not provenance.used_all_active_native_points
            or provenance.assessment_input_sha256 != assessment_hash
        ):
            continue
        matrix = matrices.get(provenance.matrix_id)
        if matrix is None:
            continue
        if final_provenances and provenance.matrix_input_sha256 != matrix.matrix_input_sha256:
            continue
        matrix_rows = {
            row.record_id: (index, row)
            for index, row in enumerate(matrix.rows)
        }
        for _matrix_id, _spot_id, voltage_hex, record_id in provenance.objective_row_ids:
            row_data = matrix_rows.get(record_id)
            if row_data is None:
                continue
            row_index, matrix_row = row_data
            active_count = int(np.count_nonzero(matrix.active_mask[row_index]))
            if active_count < 1:
                continue
            matching = tuple(
                fit
                for fit in fits_by_record[(provenance.matrix_id, record_id)]
                if fit.success
                and fit.fit_strategy == "global_voltage_set"
                and fit.global_fit_id == provenance.matrix_id
                and fit.filepath == record_id
                and fit.is_voltage_applied
                and np.isfinite(fit.voltage)
                and float(np.float64(fit.voltage)).hex() == voltage_hex
                and _fit_curve_xy(fit) is not None
            )
            if len(matching) != 1:
                continue
            rows.append(
                (
                    provenance.matrix_id,
                    active_count,
                    float.fromhex(voltage_hex),
                    matrix_row.canonical_filepath,
                    matrix_row.record_id,
                    matching[0],
                )
            )
    if not rows:
        return ()

    return tuple(rows)


def _select_representative_rows(rows, *, spot_id=None, voltage=None, mode="default") -> FitResult | None:
    if mode not in ("default", "worst_residual"):
        raise ValueError("Representative mode must be default or worst_residual.")
    rows = [row for row in rows if (spot_id is None or _fit_spot_identity(row[-1]) == spot_id)
            and (voltage is None or row[2] == voltage)]
    if not rows:
        return None
    if mode == "worst_residual":
        return max(rows, key=lambda row: (
            float(np.sqrt(np.mean((_fit_curve_xy(row[-1])[1] - _fit_curve_xy(row[-1])[2]) ** 2))),
            row[3], row[4],
        ))[-1]
    active_by_matrix: dict[str, int] = defaultdict(int)
    for matrix_id, active_count, _voltage, _path, _record_id, _fit in rows:
        active_by_matrix[matrix_id] += active_count
    selected_matrix_id = min(
        active_by_matrix,
        key=lambda matrix_id: (-active_by_matrix[matrix_id], matrix_id),
    )
    candidates = [row for row in rows if row[0] == selected_matrix_id]
    distinct_voltages = sorted({row[2] for row in candidates})
    median_voltage = float(np.median(np.asarray(distinct_voltages, dtype=float)))
    selected = min(
        candidates,
        key=lambda row: (abs(row[2] - median_voltage), row[2], row[3], row[4]),
    )
    return selected[-1]



def _gallery_representative_fit(region_result: RegionAnalysisResult) -> tuple[FitResult | None, str | None]:
    fit = _select_representative_rows(_gallery_representative_rows(region_result))
    return fit, None if fit is not None else "no_fitted_representative_fit"



def _display_representative_rows(region: RegionAnalysisResult):
    rows = _gallery_representative_rows(region)
    if rows or region.voltage_matrices or region.final_fit_provenance:
        return rows
    fits = [fit for fit in region.fits
            if fit.success and fit.is_voltage_applied and _fit_curve_xy(fit) is not None]
    if not fits or any(fit.fit_strategy != "individual" for fit in fits):
        return ()
    return tuple((region.region.region_id, len(_fit_curve_xy(fit)[0]), float(fit.voltage),
                  fit.filepath, fit.filepath, fit) for fit in fits if np.isfinite(fit.voltage))

def representative_fit(result: AnalysisResult, *, region_id: str | None = None,
                       spot_id: str | None = None, voltage: float | None = None,
                       mode: str = "default") -> FitResult | None:
    """Share authenticated final fits and explicit legacy individual-fit selection across UIs."""
    for region in _gallery_region_results(result):
        if region_id is not None and region.region.region_id != region_id:
            continue
        selected = _select_representative_rows(_display_representative_rows(region),
                                              spot_id=spot_id, voltage=voltage, mode=mode)
        if selected is not None:
            return selected
    return None


def _joint_component_indices(result: AnalysisResult) -> Mapping[tuple[str, str], int]:
    """Keep colors stable across filtering, fit order and regional ID collisions."""
    identities = sorted({(region.region.region_id, component.component_id)
                         for region in result.region_results for fit in region.fits
                         for component in fit.components})
    return {identity: index for index, identity in enumerate(identities)}


def _joint_eligible_fits(result: AnalysisResult) -> Mapping[str, tuple[FitResult, ...]]:
    """Use existing provenance gates, including the explicit legacy fallback."""
    return {
        region.region.region_id: tuple(row[-1] for row in _display_representative_rows(region))
        if region.recommendation.status not in {"no_eligible_model", "fit_failed"} else ()
        for region in _gallery_region_results(result)
    }


def _available_joint_figure_names(result: AnalysisResult) -> tuple[str, ...]:
    eligible = _joint_eligible_fits(result)
    if len(eligible) < 2:
        return ()
    names = []
    common = set.intersection(*({fit.filepath for fit in fits} for fits in eligible.values()))
    if any(all(sum(fit.filepath == path for fit in fits) == 1
               for fits in eligible.values()) for path in common):
        names.append("joint-component-overlay")
    if sum(any(fit.is_voltage_applied and np.isfinite(fit.voltage)
               and any(np.isfinite(component.center_cm1) for component in fit.components)
               for fit in fits) for fits in eligible.values()) >= 2:
        names.append("joint-center-voltage")
    return tuple(names)


@_serialized_matplotlib
def build_joint_component_overlay_figure(
    result: AnalysisResult, *, spot_id: str | None = None,
    voltage: float | None = None, style: VisualStyle | None = None,
) -> Figure:
    """Compose stored regional alternatives for one common record, never sum them."""
    eligible = {
        region_id: tuple(fit for fit in fits
                         if (spot_id is None or _fit_spot_identity(fit) == spot_id)
                         and (voltage is None or fit.voltage == voltage))
        for region_id, fits in _joint_eligible_fits(result).items()
    }
    common = set.intersection(*({fit.filepath for fit in fits} for fits in eligible.values())) if eligible else set()
    # Ambiguous duplicate fits are not a license to choose different regional records.
    common = {path for path in common
              if all(sum(fit.filepath == path for fit in fits) == 1 for fits in eligible.values())}
    figure, axis = _subplots(figsize=(9.0, 5.0))
    visual = _scientific_style(style)
    if not common:
        figure.set_gid("unavailable:no_common_eligible_record")
        axis.set_axis_off()
        axis.text(0.5, 0.5, "Joint overlay unavailable: no common eligible record\n"
                  "after spot and voltage filtering.", ha="center", va="center",
                  transform=axis.transAxes, color=visual.text)
        _style_scientific_figure(figure, visual)
        return figure
    rows = tuple(row for region in _gallery_region_results(result)
                 for row in _display_representative_rows(region) if row[-1].filepath in common)
    selected = _select_representative_rows(rows, spot_id=spot_id, voltage=voltage)
    assert selected is not None  # The common set contains eligible rows after these filters.
    figure.set_gid(selected.filepath)
    indices = _joint_component_indices(result)
    for region_id, fits in eligible.items():
        fit = next(fit for fit in fits if fit.filepath == selected.filepath)
        aligned = _fit_curve_xy(fit)
        assert aligned is not None  # Eligibility requires native aligned arrays.
        x, observed, total = aligned
        # Each regional artist terminates at NaN, including overlapping alternatives.
        segmented_x = np.append(x, np.nan)
        axis.plot(segmented_x, np.append(observed, np.nan), color=visual.text,
                  linewidth=1, label=f"{region_id}/observed", gid=f"{region_id}/observed")
        axis.plot(segmented_x, np.append(total, np.nan), color=visual.error,
                  linewidth=visual.line_width, label=f"{region_id}/total", gid=f"{region_id}/total")
        for component in fit.components:
            index = indices[(region_id, component.component_id)]
            identity = f"{region_id}/{component.component_id}"
            axis.plot(x, component_curve(fit, component, x), label=identity, gid=identity,
                      color=COMPONENT_COLORS[index % len(COMPONENT_COLORS)],
                      linestyle=COMPONENT_LINESTYLES[index % len(COMPONENT_LINESTYLES)])
    axis.set(xlabel=f"Raman shift ({CM_INV})", ylabel=intensity_axis_label(result),
             title=f"{Path(selected.filepath).name} · fitted regions only\n"
             "Regional predictions are alternatives, not additive")
    _legend_unique(axis, fontsize=visual.legend_fontsize)
    _style_scientific_figure(figure, visual)
    figure.tight_layout()
    return figure


@_serialized_matplotlib
def build_joint_center_voltage_figure(
    result: AnalysisResult, *, spot_id: str | None = None, style: VisualStyle | None = None,
) -> Figure:
    """Compare native centers on regional scales; replicate points stay unjoined."""
    indices = _joint_component_indices(result)
    series: dict[tuple[str, str], list[tuple[float, float, float | None]]] = defaultdict(list)
    for region_id, fits in _joint_eligible_fits(result).items():
        for fit in fits:
            if not fit.is_voltage_applied or not np.isfinite(fit.voltage):
                continue
            if spot_id is not None and _fit_spot_identity(fit) != spot_id:
                continue
            for component in fit.components:
                if np.isfinite(component.center_cm1):
                    series[(region_id, component.component_id)].append(
                        (fit.voltage, component.center_cm1, _center_standard_error(component)))
    regions = [
        (index, region) for index, region in enumerate(_gallery_region_results(result), 1)
        if any(key[0] == region.region.region_id for key in series)
    ]
    rows = max(1, len(regions))
    figure, axes = _subplots(rows, 1, figsize=(9.0, max(4.0, 3.2 * rows)),
                             squeeze=False, sharex=True)
    visual = _scientific_style(style)
    for axis, (index, region) in zip(axes[:, 0], regions):
        region_id = region.region.region_id
        components = {
            component.component_id: component
            for fit in region.fits for component in fit.components
        }
        for key, observations in sorted(series.items()):
            if key[0] != region_id:
                continue
            voltages, centers, errors = zip(*observations)
            color = COMPONENT_COLORS[indices[key] % len(COMPONENT_COLORS)]
            component = components[key[1]]
            label = _slope_peak_label(region, component.candidate_id, key[1])
            axis.plot(voltages, centers, marker="o", linestyle="None", color=color,
                      label=label, gid="/".join(key))
            _errorbar_available(axis, np.asarray(voltages), np.asarray(centers), errors, color=color)
        lower, upper = region.region.bounds_cm1
        axis.set(ylabel=f"Peak center ({CM_INV})",
                 title=f"Region {index} · {lower:g}–{upper:g} {CM_INV}")
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.legend(fontsize=visual.legend_fontsize, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    axes[-1, 0].set_xlabel("Voltage (V)")
    if not series:
        axis = axes[0, 0]
        axis.set_ylabel(f"Peak center ({CM_INV})")
        figure.set_gid("unavailable:no_eligible_centers")
        axis.text(0.5, 0.5, "No eligible applied-voltage centers", ha="center",
                  transform=axis.transAxes, color=visual.text)
    elif len(regions) > 1:
        figure.suptitle("Regional peak centers · independent y-axis scales", color=visual.text)
    _style_scientific_figure(figure, visual)
    figure.tight_layout()
    return figure


def _close_gallery_figures(*collections: dict[object, Figure]) -> None:
    closed: set[int] = set()
    for collection in collections:
        for figure in collection.values():
            if id(figure) not in closed:
                _close_figure(figure)
                closed.add(id(figure))


def _build_fit_status_figure(status: str) -> Figure:
    figure, axis = _subplots(figsize=(7.2, 3.6))
    try:
        figure.set_gid(f"unavailable:{status}")
        axis.set_axis_off()
        axis.set_title("피팅 실패" if status == "fit_failed" else "보관된 모델 판정")
        axis.text(0.5, 0.5, "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.",
                  transform=axis.transAxes, ha="center", va="center", color="#334155")
        figure.subplots_adjust(left=0.06, right=0.94, top=0.82, bottom=0.16)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


def _draw_no_eligible_status_panel(axis: Axes) -> None:
    """Historical manual-QA fixture only; new-run figures use fit_failed."""
    axis.set_axis_off()
    axis.set_title("No eligible model")
    axis.text(0.5, 0.5, "STATUS PANEL\nRevise peak boundaries and assess again.",
              transform=axis.transAxes, ha="center", va="center", color="#334155")


def _build_no_eligible_status_figure() -> Figure:
    """Archived v1 gallery status; never emitted for a new v2 fit."""
    return _build_fit_status_figure("no_eligible_model")


def _build_empty_gallery_status_figure(figure_name: str) -> Figure:
    figure, axis = _subplots(figsize=(7.2, 3.6))
    try:
        axis.set_axis_off()
        axis.set_title(figure_name.replace("-", " ").title())
        axis.text(
            0.5,
            0.5,
            "No selected regions are available.\nSelect compatible peak candidates before global fitting.",
            transform=axis.transAxes,
            ha="center",
            va="center",
            color="#334155",
        )
        figure.subplots_adjust(left=0.06, right=0.94, top=0.82, bottom=0.16)
        return figure
    except BaseException:
        _close_figure(figure)
        raise


@_serialized_matplotlib
def build_analysis_gallery_result(
    result: AnalysisResult,
    *,
    max_fit_figures: int | None = None,
    cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None,
) -> GalleryBuildResult:
    if max_fit_figures is not None:
        max_fit_figures = int(max_fit_figures)
        if max_fit_figures < 0:
            raise ValueError("max_fit_figures must be non-negative or None.")
    if max_figures is not None:
        max_figures = int(max_figures)
    figures: dict[tuple[str, str], Figure] = {}
    manifest: list[GalleryManifestEntry] = []
    omissions: list[GalleryOmission] = []
    try:
        regions = _gallery_region_results(result)
        joint_names = _available_joint_figure_names(result)
        if not regions:
            region_id = "gallery"
            for figure_name in MANDATORY_GALLERY_FIGURE_NAMES:
                _cancel(cancel_check)
                figures[(region_id, figure_name)] = _build_empty_gallery_status_figure(figure_name)
                manifest.append(GalleryManifestEntry(region_id, figure_name, True, True))
                _cancel(cancel_check)
            for figure_name in OPTIONAL_GALLERY_FIGURE_NAMES:
                if figure_name in JOINT_GALLERY_FIGURE_NAMES:
                    continue
                owner = region_id
                manifest.append(GalleryManifestEntry(owner, figure_name, False, False))
                omissions.append(GalleryOmission(owner, figure_name, "no_selected_regions", False))
            return GalleryBuildResult(
                status="empty",
                figures=figures,
                ordered_manifest=tuple(manifest),
                omissions=tuple(omissions),
            )
        required = len(MANDATORY_GALLERY_FIGURE_NAMES) * len(regions)
        if max_figures is not None and max_figures < required:
            for region in regions:
                for figure_name in MANDATORY_GALLERY_FIGURE_NAMES + OPTIONAL_GALLERY_FIGURE_NAMES:
                    if figure_name in JOINT_GALLERY_FIGURE_NAMES:
                        continue
                    mandatory = figure_name in MANDATORY_GALLERY_FIGURE_NAMES
                    manifest.append(GalleryManifestEntry(region.region.region_id, figure_name, mandatory, False))
                    omissions.append(GalleryOmission(region.region.region_id, figure_name, "gallery_budget_insufficient", mandatory))
            for name in joint_names:
                manifest.append(GalleryManifestEntry("all-regions", name, False, False))
                omissions.append(GalleryOmission("all-regions", name, "gallery_budget_insufficient", False))
            return GalleryBuildResult("gallery_budget_insufficient", {}, tuple(manifest), tuple(omissions))

        mandatory: dict[tuple[str, str], Figure] = {}
        for region in regions:
            for figure_name, builder in (
                ("voltage-matrix-qc", build_voltage_matrix_qc_figure),
                ("global-model-evidence", build_global_model_evidence_figure),
                ("spot-slope-small-multiples", build_spot_slope_small_multiples_figure),
                ("aggregate-slope-forest", build_aggregate_slope_forest_figure),
            ):
                _cancel(cancel_check)
                mandatory[(region.region.region_id, figure_name)] = (
                    _build_fit_status_figure(region.recommendation.status)
                    if region.recommendation.status in {"fit_failed", "no_eligible_model"}
                    else builder(region)
                )
                _cancel(cancel_check)

        remaining = None if max_figures is None else max_figures - required
        representatives: dict[str, Figure] = {}
        overviews: dict[str, Figure] = {}
        representative_omissions: dict[str, str] = {}
        voltage_groups = group_voltage_fits(result, global_only=True, cancel_check=cancel_check)
        for region in regions:
            if region.recommendation.status in {"fit_failed", "no_eligible_model"}:
                representative_omissions[region.region.region_id] = region.recommendation.status
                continue
            fit, reason = _gallery_representative_fit(region)
            if fit is None:
                representative_omissions[region.region.region_id] = reason or "no_fitted_representative_fit"
                continue
            if remaining is not None and remaining <= 0:
                representative_omissions[region.region.region_id] = "gallery_figure_budget_exhausted"
                continue
            if max_fit_figures is not None and len(representatives) >= max_fit_figures:
                representative_omissions[region.region.region_id] = "max_fit_figures_reached"
                continue
            _cancel(cancel_check)
            representatives[region.region.region_id] = build_representative_fit_residual_figure(
                region, fit, intensity_units=_result_intensity_units(result),
            )
            _cancel(cancel_check)
            if remaining is not None:
                remaining -= 1

        for region in regions:
            if region.recommendation.status in {"fit_failed", "no_eligible_model"}:
                continue
            if remaining is not None and remaining <= 0:
                break
            region_id = region.region.region_id
            _cancel(cancel_check)
            overview_candidates = build_staged_global_fit_voltage_figures(
                result,
                cancel_check=cancel_check,
                max_figures=1,
                region_ids=(region_id,),
                _grouped_fits=voltage_groups,
            )
            matching_keys = sorted(
                key for key in overview_candidates if key[0] == region_id and key[1].startswith("global-fit-voltage-set")
            )
            if not matching_keys:
                _close_gallery_figures(overview_candidates)
                continue
            key = matching_keys[0]
            overviews[region_id] = overview_candidates.pop(key)
            _close_gallery_figures(overview_candidates)
            _cancel(cancel_check)
            if remaining is not None:
                remaining -= 1

        overview_omissions: dict[str, str] = {}
        for region in regions:
            region_id = region.region.region_id
            if region_id not in overviews:
                overview_omissions[region_id] = (
                    region.recommendation.status
                    if region.recommendation.status in {"fit_failed", "no_eligible_model"}
                    else "gallery_figure_budget_exhausted"
                    if remaining is not None and remaining <= 0
                    else "no_fitted_global_fit_voltage_set"
                )

        for region in regions:
            region_id = region.region.region_id
            for figure_name in MANDATORY_GALLERY_FIGURE_NAMES:
                key = (region_id, figure_name)
                figures[key] = mandatory.pop(key)
                manifest.append(GalleryManifestEntry(region_id, figure_name, True, True))
            representative = representatives.get(region_id)
            if representative is None:
                manifest.append(GalleryManifestEntry(region_id, "representative-fit-residual", False, False))
                omissions.append(GalleryOmission(region_id, "representative-fit-residual", representative_omissions[region_id], False))
            else:
                figures[(region_id, "representative-fit-residual")] = representative
                manifest.append(GalleryManifestEntry(region_id, "representative-fit-residual", False, True))
            overview = overviews.pop(region_id, None)
            if overview is not None:
                figures[(region_id, "global-fit-voltage-set")] = overview
                manifest.append(GalleryManifestEntry(region_id, "global-fit-voltage-set", False, True))
            else:
                manifest.append(GalleryManifestEntry(region_id, "global-fit-voltage-set", False, False))
                omissions.append(GalleryOmission(region_id, "global-fit-voltage-set", overview_omissions[region_id], False))
        for name, builder in (
            ("joint-component-overlay", build_joint_component_overlay_figure),
            ("joint-center-voltage", build_joint_center_voltage_figure),
        ):
            if name not in joint_names:
                continue
            available = remaining is None or remaining > 0
            fit_budget = name != "joint-component-overlay" or max_fit_figures is None or len(representatives) < max_fit_figures
            rendered = available and fit_budget
            manifest.append(GalleryManifestEntry("all-regions", name, False, rendered))
            if rendered:
                _cancel(cancel_check)
                figures[("all-regions", name)] = builder(result)
                _cancel(cancel_check)
                if remaining is not None:
                    remaining -= 1
            else:
                reason = "gallery_figure_budget_exhausted" if not available else "max_fit_figures_reached"
                omissions.append(GalleryOmission("all-regions", name, reason, False))
        _close_gallery_figures(mandatory, overviews)
        return GalleryBuildResult("complete", figures, tuple(manifest), tuple(omissions))
    except BaseException as exc:
        _close_gallery_figures(
            figures,
            locals().get("mandatory", {}),
            locals().get("representatives", {}),
            locals().get("overviews", {}),
        )
        status = (
            "cancelled"
            if isinstance(exc, CancelledError)
            or isinstance(exc, RuntimeError) and "cancelled" in str(exc).lower()
            else "failed"
        )
        return GalleryBuildResult(status, {}, (), ())


@_serialized_matplotlib_iterator
def iter_analysis_gallery_figures(
    result: AnalysisResult,
    *,
    existing_figures: Mapping[tuple[str, str], Figure] | None = None,
    cancel_check: Callable[[], object] | None = None,
):
    _require_resolved_result(result)
    existing = {} if existing_figures is None else existing_figures
    produced = set()
    regions = _gallery_region_results(result)
    voltage_groups = group_voltage_fits(result, global_only=True, cancel_check=cancel_check)

    def selected_figure(key, builder):
        _cancel(cancel_check)
        produced.add(key)
        if key in existing:
            return existing[key]
        with MATPLOTLIB_LOCK, headless_figures():
            return builder()

    if not regions:
        for name in MANDATORY_GALLERY_FIGURE_NAMES:
            key = ("gallery", name)
            yield key, selected_figure(key, lambda: _build_empty_gallery_status_figure(name))
    for region in regions:
        region_id = region.region.region_id
        fit_failed = region.recommendation.status in {"fit_failed", "no_eligible_model"}
        for name, builder in (
            ("voltage-matrix-qc", build_voltage_matrix_qc_figure),
            ("global-model-evidence", build_global_model_evidence_figure),
            ("spot-slope-small-multiples", build_spot_slope_small_multiples_figure),
            ("aggregate-slope-forest", build_aggregate_slope_forest_figure),
        ):
            key = (region_id, name)
            yield key, selected_figure(key, lambda: (
                _build_fit_status_figure(region.recommendation.status) if fit_failed else builder(region)))
        representative, _reason = _gallery_representative_fit(region)
        representative_key = (region_id, "representative-fit-residual")
        if representative_key in existing or representative is not None and not fit_failed:
            yield representative_key, selected_figure(representative_key, lambda: (
                build_representative_fit_residual_figure(
                    region, representative, intensity_units=_result_intensity_units(result))))
        overview_key = (region_id, "global-fit-voltage-set")
        if overview_key in existing:
            yield overview_key, selected_figure(overview_key, lambda: None)
        elif representative is not None and not fit_failed:
            _cancel(cancel_check)
            with MATPLOTLIB_LOCK, headless_figures():
                overview = build_staged_global_fit_voltage_figures(
                    result, cancel_check=cancel_check, max_figures=1,
                    region_ids=(region_id,), _grouped_fits=voltage_groups,
                )
            if overview:
                produced.add(overview_key)
                figure = next(iter(overview.values()))
                overview.clear()
                yield overview_key, figure
                del figure
    joint_names = _available_joint_figure_names(result)
    if joint_names:
        for name, builder in (
            ("joint-component-overlay", build_joint_component_overlay_figure),
            ("joint-center-voltage", build_joint_center_voltage_figure),
        ):
            if name not in joint_names:
                continue
            key = ("all-regions", name)
            yield key, selected_figure(key, lambda: builder(result))
    for key in sorted(set(existing) - produced):
        if key[0] == "all-regions" and key[1] in JOINT_GALLERY_FIGURE_NAMES and key[1] not in joint_names:
            continue
        _cancel(cancel_check)
        yield key, existing[key]


@_serialized_matplotlib
def build_region_scientific_figures(
    region_result: RegionAnalysisResult,
    *,
    style: VisualStyle | None = None,
    cancel_check: Callable[[], object] | None = None,
) -> dict[tuple[str, str], Figure]:
    region_id = region_result.region.region_id
    figures: dict[tuple[str, str], Figure] = {}
    builders = (
        ("voltage-matrix-qc", build_voltage_matrix_qc_figure),
        ("global-model-evidence", build_global_model_evidence_figure),
        ("spot-slope-small-multiples", build_spot_slope_small_multiples_figure),
        ("aggregate-slope-forest", build_aggregate_slope_forest_figure),
    )
    try:
        for figure_name, builder in builders:
            _cancel(cancel_check)
            figure = (
                _build_fit_status_figure(region_result.recommendation.status)
                if region_result.recommendation.status in {"fit_failed", "no_eligible_model"}
                else builder(region_result, style=style)
            )
            figures[(region_id, figure_name)] = figure
            _cancel(cancel_check)
        return figures
    except BaseException:
        for figure in figures.values():
            _close_figure(figure)
        raise


@_serialized_matplotlib
def plot_raw_spectra_summary(
    records: list[SpectralRecord],
    *,
    title: str = "Raw spectra",
) -> Figure:
    figure, axis = _subplots(figsize=(8.0, 4.5))
    for record in records:
        axis.plot(record.wavenumbers, record.intensities, alpha=0.5, lw=0.8)
    axis.set_title(title)
    axis.set_xlabel(f"Raman shift ({CM_INV})")
    axis.set_ylabel("Intensity")
    figure.tight_layout()
    return figure


@_serialized_matplotlib
def build_analysis_gallery_figures(
    result: AnalysisResult,
    *,
    max_fit_figures: int | None = None,
    cancel_check: Callable[[], object] | None = None,
    max_figures: int | None = None,
) -> dict[object, Figure]:
    return dict(
        build_analysis_gallery_result(
            result,
            max_fit_figures=max_fit_figures,
            cancel_check=cancel_check,
            max_figures=max_figures,
        ).figures
    )


def plot_analysis_dashboard(result: AnalysisResult, **_: object) -> dict[object, Figure]:
    return build_analysis_gallery_figures(result)
