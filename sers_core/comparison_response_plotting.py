"""Descriptive comparison plots from stored centres and native spectrum means.

No peak fitting, observation resampling, reference inference, or stored-result changes.
Full-range views remove each record's background for display using saved settings.
Mean curves average repeats within SPOT/potential, then weight SPOTs equally.
Response SD uses individual measurements across all SPOTs.
"""

from __future__ import annotations

import json
import math
import textwrap
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

from .center_permissions import _spot_sweep
from .comparison_plotting import (
    PANEL_FONTS, PeakKey, PeakSelection, _draw_shape, _figure_context, _overview_context, _peak_label,
    _peak_style, _reason, _selected_fits, _selected_fit_warnings, _selected_peak_series,
    _selected_region_series, _status, _voltage_colour, _voltage_key,
    build_dataset_comparison_panel, comparison_peak_aliases,
)
from .display_formatting import format_measurement, format_millivolt, format_wavenumber, voltage_axis_limits
from .multicohort_store import StoredComparison
from .plotting import CM_INV, _fit_spot_identity
from .preprocess import estimate_baseline
from .spot_combination import _condition
from .spot_summary import _arrays
from .types import AnalysisResult, canonical_json_bytes


RESPONSE_PANELS = {
    "shape_full": "Background removed · per-potential means",
    "shape_full_mean": "Background removed · overall mean",
    "shape_fitted": "Shape · fitted only",
    "shape_map": "Shape map",
    "shape_stacking": "Shape stacking · compact offsets",
    "response_precision": "Wavenumber response and slope variability",
    "response_precision_common_range": "Wavenumber response and slope variability · common potential range",
    "relative_force_constant": "Relative force constant · own 0 V",
    "relative_force_constant_rate": "Relative force constant rate · Au / Ag and molecules",
    "response_absolute_full_overlay": "Au / Ag absolute wavenumber overlay · all potentials",
    "response_absolute_common_overlay": "Au / Ag absolute wavenumber overlay · common potentials",
    "response_full_overlay": "Au / Ag relative wavenumber overlay · all potentials",
    "response_common_overlay": "Au / Ag relative wavenumber overlay · common potentials",
    "slope_spot_sd": "Au / Ag OLS slope ± sample SD",
    "slope_position_sd": "Slope SD vs. Mean Position SD",
    "first_difference_native": "Adjacent wavenumber differences · measured intervals",
    "first_difference_common": "Adjacent wavenumber differences · common endpoints",
    "difference_spread_native": "SPOT difference spread · measured intervals",
    "difference_spread_common": "SPOT difference spread · common endpoints",
}

# (common measured potentials only, subtract each dataset/peak's own 0 V mean)
RESPONSE_OVERLAYS = {
    "response_absolute_full_overlay": (False, False),
    "response_absolute_common_overlay": (True, False),
    "response_full_overlay": (False, True),
    "response_common_overlay": (True, True),
}


def _summary(values: list[float]) -> dict[str, Any]:
    return dict(mean=float(np.mean(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                spread=float(np.ptp(values)) if len(values) > 1 else None,
                count=len(values))


def _ols(x: list[float], y: list[float], *, minimum_potentials: int = 3) -> dict[str, float | None] | None:
    """Descriptive free-intercept OLS on distinct measured potentials."""
    if len(x) < minimum_potentials or len(set(x)) < minimum_potentials:
        return None
    xx, yy = np.asarray(x), np.asarray(y)
    dx, dy = xx - xx.mean(), yy - yy.mean()
    slope = float(np.dot(dx, dy) / np.dot(dx, dx))
    intercept = float(yy.mean() - slope * xx.mean())
    total = float(np.dot(dy, dy))
    r2 = float(1 - np.sum((yy - (slope * xx + intercept)) ** 2) / total) if total > 0 else None
    return dict(slope_cm1_per_v=slope, intercept_cm1=intercept, r_squared=r2)


def _differences(groups: dict, intervals: list[tuple[float, float]]) -> list[dict]:
    rows = []
    for low, high in intervals:
        paired = {spot: values[high] - values[low] for spot, values in groups.items()
                  if low in values and high in values}
        rows.append(dict(low_v=low, high_v=high, delta_v=high-low, paired=paired,
                         **(_summary(list(paired.values())) if paired else
                            dict(mean=None, sd=None, spread=None, count=0))))
    return rows


def _series_identity(series: tuple[str, PeakKey | None]) -> dict[str, Any]:
    return dict(cohort=series[0], selected_peak=series[1])


def _centres(ctx, *, minimum_fit_potentials: int = 3, repeat_sweeps: bool = False,
             repeat_sd: bool = False,
             potential_range: tuple[float, float] | None = None) -> dict[tuple[str, PeakKey | None], dict]:
    data = {}
    for entry, selected in _selected_peak_series(ctx):
        key = entry.cohort_id
        status = _status(ctx.comparison, key)
        region, fits, reason = _selected_fits(ctx.folder_results.get(key), selected)
        if status is not None and status.state != "resolved":
            reason = _reason(ctx.comparison, entry)
        item = dict(reason=reason, warnings=_selected_fit_warnings(region, fits) if not reason else (),
                    groups={}, repeats={}, excluded=[], potentials=[],
                    response=[], slopes=[], native=[], common=[])
        data[key, selected] = item
        if repeat_sweeps or repeat_sd:
            item["repeat_records"] = []
        if reason:
            continue
        component_keys = comparison_peak_aliases(region, selected)
        if len(component_keys) > 1:
            item["component_match"] = "single_component_model"
            item["stored_components"] = [dict(record=str(fit.filepath),
                candidate_id=fit.components[0].candidate_id, component_id=fit.components[0].component_id)
                for fit in fits]
        grouped = defaultdict(list)
        for fit in fits:
            if potential_range is not None and not potential_range[0] <= float(fit.voltage) <= potential_range[1]:
                continue
            components = [c for c in fit.components if (c.candidate_id, c.component_id) in component_keys]
            if len(components) != 1 or not np.isfinite(components[0].center_cm1):
                item["excluded"].append(dict(record=str(fit.filepath), reason="selected_component_missing_or_invalid"))
                continue
            spot = _fit_spot_identity(fit)
            if not spot:
                item["excluded"].append(dict(record=str(fit.filepath), reason="missing_SPOT_identity"))
                continue
            grouped[spot, float(fit.voltage)].append(float(components[0].center_cm1))
            if repeat_sweeps or repeat_sd:
                item["repeat_records"].append(dict(
                    record=str(fit.filepath), spot=spot, potential_v=float(fit.voltage),
                    position_cm1=float(components[0].center_cm1),
                    repeat_id=(_spot_sweep(str(fit.filepath), fit.spot_folder, fit.spot_letter)[1]
                               if fit.spot_folder and fit.spot_folder.strip() else None)))
        for (spot, voltage), values in grouped.items():
            item["groups"].setdefault(spot, {})[voltage] = float(np.mean(values))
            item["repeats"].setdefault(spot, {})[voltage] = len(values)
        groups = item["groups"]
        potentials = sorted({v for values in groups.values() for v in values})
        item["potentials"] = potentials
        if not potentials:
            item["reason"] = "no_eligible_stored_centres"
            continue
        item["response"] = [dict(potential_v=v, **_summary([values[v] for values in groups.values() if v in values]))
                            for v in potentials]
        if repeat_sd:
            _position_repeat_sd(item)
        item["native"] = _differences(groups, list(zip(potentials[:-1], potentials[1:])))
        for spot, values in sorted(groups.items()):
            volts = sorted(values)
            fit = _ols(volts, [values[v] for v in volts], minimum_potentials=minimum_fit_potentials)
            item["slopes"].append(dict(spot=spot, potentials_v=volts, fit=fit))
        item["mean_fit"] = _ols(potentials, [row["mean"] for row in item["response"]],
                                minimum_potentials=minimum_fit_potentials)
    # Every visible member must contribute endpoints; never silently drop an unavailable one.
    common = sorted(set.intersection(*(set(item["potentials"]) for item in data.values()))) if len(data) >= 2 else []
    for item in data.values():
        item["common"] = _differences(item["groups"], list(zip(common[:-1], common[1:])))
    return data


def _common_response_range(data):
    """Intersect visible selected series' measured extents, retaining native steps."""
    if not data or any(item["reason"] or not item["potentials"] for item in data.values()):
        return None, "Every displayed dataset needs an available selected peak"
    low = max(min(item["potentials"]) for item in data.values())
    high = min(max(item["potentials"]) for item in data.values())
    if low > high:
        return None, "No overlapping measured potential range"
    return (low, high), None


def _position_repeat_sd(item):
    """Keep equal-SPOT means; pool distinct measurements across every SPOT for SD."""
    sources = defaultdict(list)
    for record in item.get("repeat_records", ()):
        sources[record["record"]].append(record)
    for row in item["response"]:
        values, excluded = [], []
        for record, duplicates in sources.items():
            if not any(r["potential_v"] == row["potential_v"] for r in duplicates):
                continue
            if any(r != duplicates[0] for r in duplicates[1:]):
                excluded.append(record)
            else:
                values.append(duplicates[0]["position_cm1"])
        stats = _summary(values) if values else dict(mean=None, sd=None, spread=None)
        row.update(sd=None if excluded else stats["sd"],
                   spread=None if excluded else stats["spread"],
                   sd_mean_cm1=None if excluded else stats["mean"],
                   sd_basis="repeat_measurement", sd_count=len(values), sd_excluded=excluded)


def _slope_statistics(item, *, minimum_potentials):
    """Pool source-identified repeat slopes without collapsing A1/A2 into A.

    With one acquisition per physical SPOT, retain the existing SPOT-range OLS.
    Repeated acquisitions must cover the full selected dataset/peak range.
    """
    basis, samples, excluded = _repeat_samples(item)
    fits = item["slopes"]
    if (len(item["groups"]) > 1 and not excluded
            and len(samples) == len(item["groups"])
            and {sample["spot"] for sample in samples} == set(item["groups"])):
        basis = "spatial_spot"
    if basis == "repeat_sweep":
        fits = []
        for sample in samples:
            volts = sorted(sample["values"])
            complete = volts == item["potentials"]
            fit = (_ols(volts, [sample["values"][v] for v in volts],
                        minimum_potentials=minimum_potentials) if complete else None)
            fits.append(dict(sample_id=sample["sample_id"], spot=sample["spot"],
                             potentials_v=volts, fit=fit,
                             reason="incomplete_repeat_sweep" if not complete else
                             "insufficient_measured_potentials" if fit is None else None))
    values = [row["fit"]["slope_cm1_per_v"] for row in fits if row["fit"] is not None]
    stats = _summary(values) if values else dict(mean=None, sd=None, spread=None, count=0)
    # The mean curve remains estimable even when repeat identity/coverage cannot support SD.
    if basis == "repeat_sweep" and not values and item.get("mean_fit") is not None:
        stats["mean"] = item["mean_fit"]["slope_cm1_per_v"]
    if excluded:
        stats.update(sd=None, spread=None)
    return dict(slope_summary=stats, sd_basis=basis, sample_fits=fits, sd_excluded=excluded)


def _limits(values: list[float], *, nonnegative: bool = False,
            include_zero: bool = True) -> tuple[float, float]:
    finite = [float(v) for v in values if np.isfinite(v)]
    if include_zero or not finite:
        finite.append(0.0)
    low, high = min(finite), max(finite)
    pad = max((high-low) * 0.10, 0.1)
    return (0.0 if nonnegative else low-pad), high+pad


def _edges(values: np.ndarray) -> np.ndarray:
    if len(values) == 1:
        return np.array([values[0]-0.0005, values[0]+0.0005])
    middle = (values[:-1]+values[1:])/2
    return np.r_[values[0]-(middle[0]-values[0]), middle, values[-1]+(values[-1]-middle[-1])]


def _shape_tick_step(ctx) -> float:
    """Keep 50 mV measurement steps visible across the full comparison."""
    gaps = np.diff(ctx.voltage_levels)
    return 0.05 if np.any(np.isclose(gaps, 0.05, rtol=0, atol=1e-9)) else 0.1


# Display grouping only: never alter fitting Regions, grids or normalisation.
_STACK_REGION_GAP_CM1 = 10.0


def _stack_region_groups(ctx):
    """Group adjacent native Shape ranges within each dataset, including chains."""
    records = {}
    by_cohort = defaultdict(list)
    for entry, selected in _selected_region_series(ctx):
        status = _status(ctx.comparison, entry.cohort_id)
        if status is not None and status.state != "resolved":
            rows = [dict(cohort=entry.cohort_id, panel="shape_stacking", kind="unavailable",
                         reason=_reason(ctx.comparison, entry))]
        else:
            scratch = Figure().add_subplot()
            start = len(ctx.rows)
            _draw_shape(scratch, ctx, entry, ctx.folder_results.get(entry.cohort_id), selected)
            rows = ctx.rows[start:]
            scratch.figure.clear()
        records[entry.cohort_id, selected] = rows
        limits = [bound for row in rows if row["kind"] in ("observed", "fitted")
                  for bound in (min(row["x"]), max(row["x"]))]
        by_cohort[entry.cohort_id].append((entry, selected,
                                         (min(limits), max(limits)) if limits else None))
    groups = []
    for regions in by_cohort.values():
        # Unavailable Regions remain explicit separate facets; they cannot bridge gaps.
        local = [(index, [selected]) for index, (_, selected, bounds) in enumerate(regions)
                 if bounds is None]
        bounded = sorted((bounds[0], bounds[1], index, selected)
                         for index, (_, selected, bounds) in enumerate(regions) if bounds is not None)
        high, current = -math.inf, []
        for low, end, index, selected in bounded:
            if not current or low > high + _STACK_REGION_GAP_CM1:
                current = [selected]
                local.append((index, current))
                high = end
            else:
                current.append(selected)
                local[-1] = (min(local[-1][0], index), current)
                high = max(high, end)
        # Keep the primary selection's group first, then the user's selection order.
        groups.extend((regions[0][0], tuple(keys)) for _, keys in sorted(local))
    return groups, records


def _shape_stacks(fig, axes, ctx, ledger, groups, shape_records):
    """Compact linear potential offsets shared across every dataset."""
    # One 100 mV interval occupies 0.30 arbitrary display units, independent of
    # intervening measured voltages. Keep the origin even when datasets hide.
    height, spacing, spacing_v = 1.0, 0.30, 0.1
    origin_v = min(ctx.voltage_levels, default=0.0)
    offsets = {voltage: (voltage - origin_v) / spacing_v * spacing
               for voltage in ctx.voltage_levels}
    max_baseline = max(offsets.values(), default=0.0)
    xlimits = []
    display_min = 0.0
    for ax, (entry, selections) in zip(axes, groups, strict=True):
        ax.set_xlabel(f"Wavenumber ({CM_INV})")
        ax.yaxis.set_visible(False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if fig.get_figwidth() < 5 else 5,
                                             steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_wavenumber(v)))
        records = [row for selected in selections for row in shape_records[entry.cohort_id, selected]]
        # Align each observed curve's actual floor, not the dataset-wide zero.
        # Translate its fit and SD by the same amount to preserve residuals and
        # peak-to-floor amplitudes. A fitted-only curve supplies its own floor.
        floors = {}
        for kind in ("fitted", "observed"):
            for row in records:
                if row["kind"] == kind:
                    floors[row["region"], row["potential_v"]] = (min(row["y"]), kind)
        for row in records:
            evidence = {**row, "panel": "shape_stacking"}
            if row["kind"] in ("observed", "fitted", "spread_not_se"):
                x, y = np.asarray(row["x"]), np.asarray(row["y"])
                voltage = row["potential_v"]
                baseline = offsets[voltage]
                floor, floor_source = floors[row["region"], voltage]
                display_y = baseline + height*(y - floor)
                display_min = min(display_min, float(display_y.min()))
                evidence.update(stack_baseline=baseline, stack_height=height,
                                stack_spacing=spacing, stack_spacing_v=spacing_v,
                                stack_origin_v=origin_v, stack_units="arbitrary",
                                stack_floor=floor, stack_floor_source=floor_source,
                                display_y=display_y.tolist())
                colour = _voltage_colour(voltage, ctx.voltage_domain)
                if row["kind"] == "spread_not_se":
                    lower = baseline + height*(np.clip(row["lower"], 0, 1) - floor)
                    upper = baseline + height*(np.clip(row["upper"], 0, 1) - floor)
                    evidence.update(display_lower=lower.tolist(), display_upper=upper.tolist())
                else:
                    ax.plot(x, display_y, color=colour, ls=row["linestyle"], lw=1.3)
                xlimits.extend([float(x.min()), float(x.max())])
            ledger.append(evidence)
        if not any(row["kind"] in ("observed", "fitted") for row in records):
            _unavailable(ax, next((row["reason"] for row in records if row["kind"] == "unavailable"),
                                  "No native voltage curves"))
    for ax in axes:
        ax.set_ylim(display_min - 0.08*height, max_baseline + 1.08*height)
        if xlimits:
            ax.set_xlim(min(xlimits), max(xlimits))


def _shape_maps(fig, axes, ctx, ledger):
    """Shared native wavenumber range with contiguous measured-potential cells."""
    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    xlimits = []
    for ax, (entry, selected) in zip(axes, _selected_region_series(ctx), strict=True):
        ax.set_xlabel(f"Wavenumber ({CM_INV})")
        ax.set_ylabel("Applied potential (mV)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if fig.get_figwidth() < 5 else 5,
                                             steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_wavenumber(v)))
        ax.yaxis.set_major_locator(MultipleLocator(_shape_tick_step(ctx)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
        if ctx.voltage_domain is not None:
            ax.set_ylim(voltage_axis_limits(ctx.voltage_domain))
        # Reuse the original shape admission and normalisation, retaining its exact ledger.
        start = len(ctx.rows)
        status = _status(ctx.comparison, entry.cohort_id)
        if status is not None and status.state != "resolved":
            _unavailable(ax, _reason(ctx.comparison, entry))
            ledger.append(dict(cohort=entry.cohort_id, kind="unavailable", reason=_reason(ctx.comparison, entry)))
            continue
        scratch = Figure().add_subplot()
        _draw_shape(scratch, ctx, entry, ctx.folder_results.get(entry.cohort_id), selected)
        records = ctx.rows[start:]
        observed = []
        for row in records:
            if row["kind"] != "observed":
                if row["kind"] == "unavailable":
                    ledger.append({**row, "panel": "shape_map"})
                continue
            x = np.asarray(row["x"])
            if len(x) < 2 or not np.all(np.diff(x) > 0):
                ledger.append(dict(cohort=entry.cohort_id, kind="unavailable", reason="nonincreasing_native_grid"))
                continue
            observed.append(row)
        observed.sort(key=lambda row: row["potential_v"])
        scratch.figure.clear()
        if not observed:
            _unavailable(ax, next((r["reason"] for r in records if r["kind"] == "unavailable"), "No native voltage curves"))
            continue
        # A row occupies its own measured potential's midpoint cell. Neither
        # intensity interpolation nor another dataset's voltage grid is used.
        yedges = _edges(np.asarray([row["potential_v"] for row in observed]))
        for index, row in enumerate(observed):
            x, y = np.asarray(row["x"]), np.asarray(row["y"])
            ax.pcolormesh(_edges(x), yedges[index:index+2], y[None, :],
                          cmap=cmap, norm=norm, shading="flat", rasterized=True)
            xlimits.extend([float(x[0]), float(x[-1])])
            ledger.append({**row, "panel": "shape_map", "intensity_scale": "continuous",
                           "display_potential_bounds_v": yedges[index:index+2].tolist()})
    # Keep native samples intact while giving every facet the same x scale.
    if xlimits:
        for ax in axes:
            ax.set_xlim(min(xlimits), max(xlimits))
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                       ticks=np.linspace(0, 1, 6), pad=0.02)
    bar.set_label("Scaled intensity (1)")
    bar.ax.set_label("intensity_colorbar")


def _unavailable(ax, reason):
    ax.text(0.5, 0.5, textwrap.fill(str(reason), 45), ha="center", va="center",
            transform=ax.transAxes, color="#64748B", fontsize=9)


def _full_spectrum_view(result: AnalysisResult | None) -> dict[str, Any]:
    """Remove full-range backgrounds for display, then average observations.

    Repeats -> equal SPOTs at each potential -> equal measured potentials.
    All contributors must share the exact native grid; no partial mean is used
    when an applied record is invalid. OCV is a separate condition, not 0 V.
    """
    view = dict(reason=None, rows=[], excluded=[], sources=[], potentials_v=[],
                baseline_spec=None, convergence_warnings=0)
    if result is None or not result.records:
        view["reason"] = "Stored full-range spectra unavailable"
        return view
    plan = result.plan or result.draft
    if plan is None:
        view["reason"] = "Stored background settings unavailable"
        return view
    spec = plan.acquisition_profile.discovery.baseline
    view["baseline_spec"] = {**asdict(spec), "parameters": dict(spec.parameters)}
    if spec.method == "asls":
        view["reason"] = "Legacy AsLS background settings require review"
        return view
    groups = defaultdict(list)
    native_x = None
    for record in result.records:
        try:
            kind, applied, potential = _condition(record)
            if not applied:
                view["excluded"].append(dict(record=record.filepath, reason=kind))
                continue
            # Match the comparison's physical SPOT identity: A1/A2 are repeat
            # folders of A when that identity is explicitly stored.
            spot = str(record.spot_letter or record.spot_folder or "").strip()
            if not spot:
                raise ValueError("Missing SPOT identity")
            x, y, _ = _arrays(record)
            if native_x is not None and not np.array_equal(native_x, x):
                raise ValueError("Full-range native grids differ; no interpolation")
            correction = estimate_baseline(x, y, spec)
            corrected = np.asarray(correction.corrected, dtype=float)
            if (not np.array_equal(correction.x, x) or corrected.shape != y.shape
                    or not np.isfinite(corrected).all()):
                raise ValueError("Invalid full-range background correction")
            native_x = x
            groups[potential, spot].append(corrected)
            view["convergence_warnings"] += int(correction.converged is False)
            view["sources"].append(dict(
                record=record.filepath, spot=spot, potential_v=potential,
                background=dict(converged=correction.converged, termination=correction.termination,
                                iterations=correction.iterations,
                                diagnostics=json.loads(canonical_json_bytes(correction.diagnostics)),
                                baseline_sha256=sha256(correction.baseline.tobytes()).hexdigest(),
                                corrected_sha256=sha256(corrected.tobytes()).hexdigest()),
            ))
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            view["reason"] = str(error)
            return view
    potentials = sorted({potential for potential, _ in groups})
    view["potentials_v"] = potentials
    if not potentials:
        view["reason"] = "No stored applied-potential spectra (OCV excluded)"
        return view
    for potential in potentials:
        repeats = {spot: values for (voltage, spot), values in groups.items() if voltage == potential}
        means = [np.mean(values, axis=0) for values in repeats.values()]
        view["rows"].append(dict(
            potential_v=potential, mean=np.mean(means, axis=0),
            spot_count=len(means), record_count=sum(map(len, repeats.values())),
            repeat_counts={spot: len(values) for spot, values in repeats.items()},
        ))
    observed = np.asarray([row["mean"] for row in view["rows"]])
    low, high = float(observed.min()), float(observed.max())
    if not np.isfinite(observed).all() or not np.isfinite(high - low) or high <= low:
        view["reason"] = "Full-range intensity scale unavailable (constant or non-finite spectrum)"
        return view
    view.update(x=native_x, minimum=low, maximum=high, mean=np.mean(observed, axis=0))
    return view


def _full_spectrum_panel(ctx, panel: str, width_in: float) -> tuple[Figure, list[dict[str, Any]]]:
    """One full measured-range panel per visible dataset, independent of peaks."""
    overall = panel == "shape_full_mean"
    count = max(1, len(ctx.entries))
    cols = min(2 if width_in >= 7 else 1, count)
    rows = math.ceil(count / cols)
    with _figure_context():
        fig = Figure(figsize=(width_in, rows * 3.8 + 1.3), layout="constrained")
        grid = fig.add_gridspec(rows, cols)
        axes = [fig.add_subplot(grid[i // cols, i % cols], label=panel) for i in range(count)]
        fig.suptitle(textwrap.fill(RESPONSE_PANELS[panel], max(22, int(width_in * 6))),
                     fontsize=14, fontweight="bold")
        ledger, limits, warnings = [], [], []
        if not ctx.entries:
            _unavailable(axes[0], "No datasets selected")
        for ax, entry in zip(axes, ctx.entries):
            cohort = entry.cohort_id
            identity = dict(cohort=cohort, panel=panel, molecule=entry.molecule, metal=entry.metal_folder_label)
            title = f'{ctx.prefixes[cohort]} · {entry.molecule} · {entry.metal_folder_label or "unknown"}'
            ax.set_title(textwrap.fill(title, max(24, int(width_in / cols * 7))), loc="left", fontsize=11)
            ax.set_xlabel(f"Raman shift ({CM_INV})")
            ax.yaxis.set_visible(False)
            ax.tick_params(labelsize=9)
            ax.spines[["top", "right", "left"]].set_visible(False)
            view = _full_spectrum_view(ctx.folder_results.get(cohort))
            ledger.append(dict(**identity, kind="full_spectrum_source", source="stored_processed_records",
                               sources=view["sources"], excluded=view["excluded"],
                               potentials_v=view["potentials_v"],
                               background=dict(spec=view["baseline_spec"], domain="full_native_range",
                                               display_only=True, order="before_repeat_mean",
                                               convergence_warnings=view["convergence_warnings"]),
                               weighting="repeat_mean_then_equal_SPOT_then_equal_potential"))
            if view["reason"]:
                _unavailable(ax, view["reason"])
                ledger.append(dict(**identity, kind="unavailable", reason=view["reason"]))
                continue
            x, low, high = view["x"], view["minimum"], view["maximum"]
            scale = high - low
            limits.extend((float(x[0]), float(x[-1])))
            coverage = [dict(potential_v=row["potential_v"], spot_count=row["spot_count"],
                             record_count=row["record_count"], repeat_counts=row["repeat_counts"])
                        for row in view["rows"]]
            if overall:
                curves = [dict(mean=view["mean"], potential_v=None)]
            else:
                curves = view["rows"]
            for index, row in enumerate(curves):
                voltage = row["potential_v"]
                y = (row["mean"] - low) / scale
                colour = ctx.styles[cohort]["color"] if overall else _voltage_colour(voltage, None)
                label = "Overall mean" if overall else format_millivolt(voltage)
                ax.plot(x, y, color=colour, lw=1.8 if overall else 1.2, label=label)
                ledger.append(dict(**identity, kind="full_spectrum_mean" if overall else "full_spectrum_potential",
                                   potential_v=voltage, x=x.tolist(), y=y.tolist(),
                                   mean_intensity=row["mean"].tolist(), minimum=low, maximum=high,
                                   coverage=coverage if overall else [coverage[index]],
                                   colour=colour))
            if view["convergence_warnings"]:
                warnings.append(f'{ctx.prefixes[cohort]}: {view["convergence_warnings"]} corrections not converged')
            ax.set_ylim(-0.04, 1.12)
        if limits:
            for ax in axes:
                ax.set_xlim(min(limits), max(limits))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5 if width_in >= 7 else 4))
        note = ("Full-range background removed per record using its saved settings (display only). Repeats averaged within "
                "SPOT/potential, then equal SPOT means at each potential. "
                + ("Overall mean weights all measured potentials equally. " if overall else "")
                + "One 0–1 scale across potential means per dataset. OCV excluded. "
                "Native observations retained; baseline-only interpolation if needed. No peak refitting.")
        if warnings:
            note += " WARN: " + "; ".join(warnings) + "."
        fig.supxlabel(textwrap.fill(note, max(40, int(width_in * 14))), fontsize=8, color="#64748B")
        return fig, ledger


def _response(ax, item, ctx, colour, ledger, cohort):
    baseline = ctx.baselines[cohort]
    if baseline["reason"] is not None or baseline["value_cm1"] is None:
        _unavailable(ax, baseline["reason"] or "Dataset/peak needs a measured 0 mV baseline")
        ledger.append(dict(**_series_identity(cohort), kind="unavailable", reason=baseline["reason"]))
        return []
    zero = baseline["value_cm1"]
    limits = []
    for row in item["response"]:
        v, sd = row["potential_v"], row["sd"]
        mean = 0.0 if v == 0.0 else row["mean"]-zero
        ax.errorbar(v, mean, yerr=sd, fmt="o", color=colour, capsize=3, ms=5)
        limits.extend([mean-(sd or 0), mean+(sd or 0)])
        ledger.append(dict(**_series_identity(cohort), kind="mean", **row, shift_cm1=mean, baseline_cm1=zero))
    for spot, values in item["groups"].items():
        volts = sorted(values)
        shifts = [values[v]-zero for v in volts]
        limits.extend(shifts)
        if ctx.show_spots:
            ax.scatter(volts, shifts, s=12, facecolors="none", edgecolors=colour, alpha=0.4)
    mean_fit = item["mean_fit"]
    if mean_fit is not None:
        volts = np.array([min(item["potentials"]), max(item["potentials"])])
        yy = mean_fit["slope_cm1_per_v"]*volts + mean_fit["intercept_cm1"]-zero
        ax.plot(volts, yy, color=colour, lw=1.7)
        limits.extend(yy)
    statistics = _slope_statistics(item, minimum_potentials=3)
    stats = statistics["slope_summary"]
    repeats = statistics["sd_basis"] == "repeat_sweep"
    slope = mean_fit["slope_cm1_per_v"] if repeats and mean_fit else stats["mean"]
    value = (f'{format_wavenumber(slope)} ± {format_wavenumber(stats["sd"])}'
             if stats and stats["sd"] is not None else
             f'{format_wavenumber(slope)}; SD unavailable' if slope is not None else "unavailable")
    r2 = mean_fit["r_squared"] if mean_fit else None
    count = (f'n={stats["count"]} repeats; {len(item["groups"])} SPOT'
             + ('s' if len(item["groups"]) > 1 else '') if repeats else f'n={stats["count"]}')
    note = (f'{"Slope (repeat SD)" if repeats else "SPOT slope"}: {value} {CM_INV} V⁻¹\n'
            f'({count}) · Mean-curve R²: {r2:.3f}' if r2 is not None else
            f'{"Slope (repeat SD)" if repeats else "SPOT slope"}: {value} {CM_INV} V⁻¹\n'
            f'({count}) · Mean-curve R²: unavailable')
    ax.text(0, -0.28, note, transform=ax.transAxes, fontsize=9, va="top")
    ledger.append(dict(**_series_identity(cohort), kind="response_fit", mean_fit=mean_fit,
                       spot_fits=item["slopes"], **statistics, baseline=baseline))
    return limits


def _response_overlay(ax, ctx, ledger, width_in, *, common_only, relative):
    """Unconnected means and descriptive OLS over the displayed measured grid."""
    ax.set_xlabel("Applied potential (mV)")
    ax.set_ylabel(f'{"Wavenumber shift, Δν" if relative else "Wavenumber, ν"} ({CM_INV})')
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    if relative:
        ax.axhline(0, color="#94A3B8", lw=0.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_wavenumber(v)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], min_n_ticks=3))
    data = _centres(ctx, repeat_sd=True)
    for cohort, item in data.items():
        ledger.append(dict(**_series_identity(cohort), kind="source_summary", **item))
    metals = {entry.metal_group for entry in ctx.entries}
    reason = None
    if metals != {"Au", "Ag"}:
        reason = "Select Au and Ag datasets only for this overlay"
    elif any(item["reason"] for item in data.values()):
        reason = "Every displayed dataset needs an available selected peak"
        for cohort, item in data.items():
            if item["reason"]:
                ledger.append(dict(**_series_identity(cohort), kind="unavailable", reason=item["reason"]))
    common = sorted(set.intersection(*(set(item["potentials"]) for item in data.values())))
    ledger.append(dict(kind="common_potentials", potentials_v=common, cohorts=list(dict.fromkeys(key[0] for key in data)),
                       selected_series=[_series_identity(key) for key in data]))
    if reason is None and common_only and not common:
        reason = "No common measured potentials"
    if reason is None and relative:
        for cohort in data:
            baseline = ctx.baselines[cohort]
            if baseline["reason"] is not None or baseline["value_cm1"] is None:
                reason = baseline["reason"] or "Dataset/peak needs a measured 0 mV baseline"
                ledger.append(dict(**_series_identity(cohort), kind="unavailable", reason=reason,
                                   baseline=baseline))
    if reason:
        _unavailable(ax, reason)
        ledger.append(dict(kind="unavailable", reason=reason))
        ax.set_xticks([])
        return
    limits = []
    for entry, selected in _selected_peak_series(ctx):
        cohort = entry.cohort_id, selected
        zero = ctx.baselines[cohort]["value_cm1"] if relative else 0.0
        item, style = data[cohort], _peak_style(ctx, entry.cohort_id, selected)
        rows = [row for row in item["response"]
                if not common_only or row["potential_v"] in common]
        potentials = [row["potential_v"] for row in rows]
        means = [0.0 if relative and row["potential_v"] == 0.0 else row["mean"]-zero
                 for row in rows]
        label = (f'{ctx.prefixes[entry.cohort_id]} · {entry.molecule} · {entry.metal_folder_label}\n'
                 + _peak_label(ctx, entry.cohort_id, selected))
        label = "\n".join(textwrap.fill(line, max(24, int(width_in*6))) for line in label.split("\n"))
        ax.plot(potentials, means, color=style["color"], marker=style["marker"],
                linestyle="None", ms=5, label=label)
        for row, mean in zip(rows, means):
            sd, voltage = row["sd"], row["potential_v"]
            if sd is not None:
                ax.errorbar(voltage, mean, yerr=sd, fmt="none", color=style["color"], capsize=3)
            limits.extend([mean-(sd or 0), mean+(sd or 0)])
            displayed = dict(shift_cm1=mean, baseline_cm1=zero) if relative else dict(position_cm1=mean)
            ledger.append(dict(**_series_identity(cohort), kind="mean", **row, **displayed))
        mean_fit = _ols(potentials, [row["mean"] for row in rows])
        ledger.append(dict(**_series_identity(cohort), kind="response_fit", mean_fit=mean_fit,
                           potentials_v=potentials,
                           baseline_cm1=zero if relative else None,
                           value_mode="relative" if relative else "absolute",
                           scope="common" if common_only else "full",
                           omitted_potentials_v=sorted(set(item["potentials"])-set(potentials))))
        if mean_fit is not None:
            endpoints = np.asarray([min(potentials), max(potentials)])
            predicted = (mean_fit["slope_cm1_per_v"]*endpoints
                         + mean_fit["intercept_cm1"]-zero)
            r2 = mean_fit["r_squared"]
            fit_label = (f'OLS · {format_wavenumber(mean_fit["slope_cm1_per_v"])} {CM_INV} V⁻¹'
                         + (f' · R²={r2:.3f}' if r2 is not None else ' · R² unavailable'))
            ax.plot(endpoints, predicted, color=style["color"], linestyle=style["linestyle"],
                    lw=1.5, label=textwrap.fill(fit_label, max(24, int(width_in*6))))
            limits.extend(predicted)
        else:
            ledger.append(dict(**_series_identity(cohort), kind="unavailable",
                               reason="OLS requires at least three distinct measured potentials"))
        for values in item["groups"].values():
            volts = [v for v in potentials if v in values]
            shifts = [values[v]-zero for v in volts]
            limits.extend(shifts)
            if ctx.show_spots:
                ax.scatter(volts, shifts, s=12, marker=style["marker"], facecolors="none",
                           edgecolors=style["color"], alpha=0.4)
    ax.set_xlim(voltage_axis_limits(ctx.voltage_domain))
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    low, high = ax.get_xlim()
    ticks = [v for v in ax.get_xticks() if low <= v <= high]
    if len(ticks) > (5 if width_in < 7 else 10):
        ax.tick_params(axis="x", labelrotation=90)
    ylim = _limits(limits, include_zero=relative)
    ax.set_ylim(*ylim)
    if ylim[1]-ylim[0] < 0.6:
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
              ncol=2 if width_in >= 7 else 1, fontsize=9, borderaxespad=0)


def _force_constant_samples(item):
    """Keep spatial SD; with one physical SPOT use stored repeat trajectories.

    Duplicate source rows cannot create independent repeats. The SD basis stays
    fixed over the selected dataset/peak, even where a potential has only one SPOT.
    """
    if len(item["groups"]) != 1:
        return "spatial_spot", [dict(sample_id=spot, spot=spot, values=values)
                                for spot, values in sorted(item["groups"].items())], []
    return _repeat_samples(item)


def _repeat_samples(item):
    """Collect stored acquisition paths across SPOTs, deduplicating source records."""
    sources, grouped, excluded = defaultdict(list), defaultdict(list), []
    for row in item.get("repeat_records", ()):
        sources[row["record"]].append(row)
    for record, duplicates in sources.items():
        row = duplicates[0]
        reason = ("ambiguous_duplicate_source_record" if any(r != row for r in duplicates[1:]) else
                  "missing_stored_repeat_identity" if row["repeat_id"] is None else None)
        if reason:
            excluded.append(dict(record=record, potential_v=row["potential_v"], reason=reason))
            continue
        grouped[row["spot"], row["repeat_id"], row["potential_v"]].append(row["position_cm1"])
    samples = {}
    for (spot, repeat, voltage), values in sorted(grouped.items()):
        samples.setdefault((spot, repeat), dict(sample_id=repeat, spot=spot, values={}))[
            "values"][voltage] = float(np.mean(values))
    return "repeat_sweep", list(samples.values()), excluded


def _force_constant_reason(item, baseline):
    zero = baseline["value_cm1"]
    reason = item["reason"] or baseline["reason"]
    if not reason and (zero is None or not np.isfinite(zero) or zero <= 0):
        reason = "baseline_requires_positive_finite_wavenumber"
    if not reason and any(value <= 0 for values in item["groups"].values() for value in values.values()):
        reason = "relative_force_constant_requires_positive_wavenumbers"
    return reason


def _relative_force_constant(ax, ctx, ledger, width_in):
    """Square the ratio of equal-SPOT mean centres to the own exact-zero mean.

    Average before the nonlinear transform, so kappa(0) = 1. Error bars are
    sample spread conditional on that fixed baseline, not propagated uncertainty.
    """
    ax.set_xlabel("Applied potential (mV)")
    ax.set_ylabel("Relative force constant, κ (1)")
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax.axhline(1, color="#94A3B8", lw=0.8, linestyle="--")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
    # Wavenumber rounding would erase changes of order 1e-3 around unity.
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.9f}".rstrip("0").rstrip(".")))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    data = _centres(ctx, repeat_sweeps=True)
    limits = [1.0]
    for entry, selected in _selected_peak_series(ctx):
        series = entry.cohort_id, selected
        item, baseline = data[series], ctx.baselines[series]
        ledger.append(dict(**_series_identity(series), kind="source_summary", **item))
        zero = baseline["value_cm1"]
        reason = _force_constant_reason(item, baseline)
        if reason:
            ledger.append(dict(**_series_identity(series), kind="unavailable", reason=reason, baseline=baseline))
            continue
        rows = item["response"]
        potentials = [row["potential_v"] for row in rows]
        with np.errstate(over="ignore", invalid="ignore"):
            kappas = np.square(np.asarray([row["mean"] for row in rows]) / zero)
            spot_values = {spot: {v: float(np.square(np.float64(value) / zero)) for v, value in values.items()}
                           for spot, values in item["groups"].items()}
        if not np.all(np.isfinite(kappas)) or any(
            not np.isfinite(value) for values in spot_values.values() for value in values.values()
        ):
            ledger.append(dict(**_series_identity(series), kind="unavailable",
                               reason="nonfinite_relative_force_constant", baseline=baseline))
            continue
        style = _peak_style(ctx, entry.cohort_id, selected)
        label = (f'{ctx.prefixes[entry.cohort_id]} · {entry.molecule} · {entry.metal_folder_label or "unknown"}\n'
                 + _peak_label(ctx, entry.cohort_id, selected))
        label = "\n".join(textwrap.fill(line, max(24, int(width_in*6))) for line in label.split("\n"))
        ax.plot(potentials, kappas, color=style["color"], marker=style["marker"],
                linestyle="None", ms=5, label=label)
        limits.extend(kappas)
        basis, samples, excluded = _force_constant_samples(item)
        for row, kappa in zip(rows, kappas):
            voltage = row["potential_v"]
            values = [float(np.square(sample["values"][voltage] / zero)) for sample in samples
                      if voltage in sample["values"] and sample["values"][voltage] > 0]
            sd = float(np.std(values, ddof=1)) if len(values) > 1 and np.all(np.isfinite(values)) else None
            sd_reason = None if sd is not None else "fewer_than_two_eligible_samples"
            if any(r["potential_v"] == voltage for r in excluded):
                sd, sd_reason = None, "unresolved_repeat_source_identity"
            if sd is not None:
                ax.errorbar(voltage, kappa, yerr=sd, fmt="none", color=style["color"], capsize=3)
                limits.extend([kappa-sd, kappa+sd])
            ledger.append(dict(**_series_identity(series), kind="relative_force_constant",
                               potential_v=voltage, position_cm1=row["mean"],
                               position_sd_cm1=row["sd"], spot_count=row["count"],
                               baseline_cm1=zero, baseline=baseline, kappa=float(kappa),
                               kappa_sd=sd, sd_basis=basis, sample_count=len(values),
                               sd_unavailable=sd_reason, sd_excluded=excluded,
                               sd_reference="fixed_dataset_peak_0V",
                               kappa_uncertainty=None, aggregation="square_of_equal_spot_mean_ratio"))
        for spot, values in spot_values.items():
            volts = sorted(values)
            ratios = [values[v] for v in volts]
            limits.extend(ratios)
            ledger.append(dict(**_series_identity(series), kind="force_constant_spot", spot=spot,
                               potentials_v=volts, kappa=ratios, baseline_cm1=zero))
            if ctx.show_spots:
                ax.scatter(volts, ratios, s=12, marker=style["marker"], facecolors="none",
                           edgecolors=style["color"], alpha=0.4)
    ax.set_xlim(voltage_axis_limits(ctx.voltage_domain))
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    low, high = ax.get_xlim()
    if sum(low <= v <= high for v in ax.get_xticks()) > (5 if width_in < 7 else 10):
        ax.tick_params(axis="x", labelrotation=90)
    low, high = min(limits), max(limits)
    pad = max((high-low)*0.1, 1e-6)
    ax.set_ylim(low-pad, high+pad)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
                  ncol=2 if width_in >= 7 else 1, fontsize=9, borderaxespad=0)
    else:
        _unavailable(ax, "No eligible peak with a measured 0 V baseline")


def _relative_force_constant_rate(ax, ctx, ledger, width_in):
    """Compare 2m/ν₀ without pooling molecules, metals or selected modes."""
    ax.set_xlabel("dκ/dV at 0 V (V⁻¹)" if width_in >= 7 else "dκ/dV at 0 V\n(V⁻¹)")
    ax.axvline(0, color="#94A3B8", lw=0.8)
    ax.grid(axis="x", color="#E2E8F0", lw=0.7)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.3g}"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5 if width_in >= 7 else 2, min_n_ticks=2))
    data = _centres(ctx, minimum_fit_potentials=2, repeat_sweeps=True)
    limits, labels = [0.0], []
    for entry, selected in _selected_peak_series(ctx):
        series = entry.cohort_id, selected
        item, baseline = data[series], ctx.baselines[series]
        ledger.append(dict(**_series_identity(series), kind="source_summary", **item))
        reason = _force_constant_reason(item, baseline)
        if not reason and item.get("mean_fit") is None:
            reason = "slope_requires_at_least_two_measured_potentials"
        if reason:
            ledger.append(dict(**_series_identity(series), kind="unavailable", reason=reason, baseline=baseline))
            continue
        zero, fit = baseline["value_cm1"], item["mean_fit"]
        rate = 2 * fit["slope_cm1_per_v"] / zero
        if not np.isfinite(rate):
            ledger.append(dict(**_series_identity(series), kind="unavailable", reason="nonfinite_force_constant_rate"))
            continue
        basis, samples, excluded = _force_constant_samples(item)
        sample_rates = []
        for sample in samples:
            values = sample["values"]
            volts = sorted(values)
            sample_zero = values.get(0.0)
            sample_fit = _ols(volts, [values[v] for v in volts], minimum_potentials=2)
            sample_reason = ("missing_positive_own_measured_exact_0V" if sample_zero is None or sample_zero <= 0 else
                             "slope_requires_at_least_two_measured_potentials" if sample_fit is None else
                             "nonpositive_wavenumber" if any(v <= 0 for v in values.values()) else None)
            sample_rate = 2 * sample_fit["slope_cm1_per_v"] / sample_zero if sample_reason is None else None
            if sample_rate is not None and not np.isfinite(sample_rate):
                sample_rate, sample_reason = None, "nonfinite_force_constant_rate"
            sample_rates.append(dict(sample_id=sample["sample_id"], spot=sample["spot"],
                                     potentials_v=volts, baseline_cm1=sample_zero, fit=sample_fit,
                                     rate_per_v=sample_rate, reason=sample_reason))
        values = [r["rate_per_v"] for r in sample_rates if r["rate_per_v"] is not None]
        sd = float(np.std(values, ddof=1)) if len(values) > 1 and not excluded else None
        sd_reason = ("unresolved_repeat_source_identity" if excluded else
                     "fewer_than_two_eligible_sample_rates" if sd is None else None)
        index, style = len(labels), _peak_style(ctx, entry.cohort_id, selected)
        potentials = item["potentials"]
        basis_label = "repeat" if basis == "repeat_sweep" else "SPOT"
        label = (f'{ctx.prefixes[entry.cohort_id]} · {entry.molecule} · {entry.metal_folder_label or "unknown"}\n'
                 f'{_peak_label(ctx, entry.cohort_id, selected)}\n'
                 f'{format_millivolt(potentials[0], unit=False)} to {format_millivolt(potentials[-1], unit=False)} mV'
                 f' · n={len(values)} {basis_label}s')
        labels.append("\n".join(textwrap.fill(line, 32 if width_in < 7 else 48) for line in label.split("\n")))
        ax.errorbar(rate, index, xerr=sd, fmt=style["marker"], color=style["color"], capsize=4, ms=7)
        if ctx.show_spots and values:
            ax.scatter(values, [index]*len(values), s=18, marker=style["marker"],
                       facecolors="none", edgecolors=style["color"], alpha=0.5)
        value = " ± ".join(format_measurement(rate, sd)) if sd is not None else f"{rate:.4g} (SD unavailable)"
        ax.annotate(value, (1.0, index), xycoords=("axes fraction", "data"),
                    xytext=(0, 13), textcoords="offset points",
                    ha="right", va="bottom", fontsize=9, color=style["color"])
        limits.extend([rate-(sd or 0), rate+(sd or 0), *values])
        ledger.append(dict(**_series_identity(series), kind="relative_force_constant_rate",
                           rate_per_v=rate, rate_sd_per_v=sd, rate_percent_per_v=100*rate,
                           baseline_cm1=zero, baseline=baseline, mean_fit=fit,
                           potentials_v=potentials, mean_centres_cm1=[r["mean"] for r in item["response"]],
                           spot_count=len(item["groups"]), sd_basis=basis, sample_count=len(values),
                           sample_rates=sample_rates, sd_unavailable=sd_reason, sd_excluded=excluded,
                           scope="full", aggregation="twice_mean_OLS_slope_over_own_zero_mean"))
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-0.5, -0.65)
    low, high = min(limits), max(limits)
    pad = max((high-low)*0.2, 1e-6)
    ax.set_xlim(low-pad, high+pad)
    if not labels:
        _unavailable(ax, "No selected peak with measured 0 V and at least two potentials")


def _slope_spot_sd(ax, ctx, ledger, width_in):
    """Compare OLS over each dataset's full range and each SPOT's measured range."""
    ax.set_ylabel(f"{CM_INV} V⁻¹")
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax.axhline(0, color="#94A3B8", lw=0.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_wavenumber(v)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], min_n_ticks=3))
    data = _centres(ctx, minimum_fit_potentials=2, repeat_sd=True)
    for cohort, item in data.items():
        ledger.append(dict(**_series_identity(cohort), kind="source_summary", **item))
    reason = None
    if {entry.metal_group for entry in ctx.entries} != {"Au", "Ag"}:
        reason = "Select Au and Ag datasets only for this comparison"
    elif any(item["reason"] for item in data.values()):
        reason = "Every displayed dataset needs an available selected peak"
        for cohort, item in data.items():
            if item["reason"]:
                ledger.append(dict(**_series_identity(cohort), kind="unavailable", reason=item["reason"]))
    if reason is None and any(item["mean_fit"] is None for item in data.values()):
        reason = "At least two measured potentials are required in each displayed dataset"
    if reason:
        _unavailable(ax, reason)
        ledger.append(dict(kind="unavailable", reason=reason))
        ax.set_xticks([])
        return
    limits, labels = [], []
    for index, (entry, selected) in enumerate(_selected_peak_series(ctx)):
        cohort = entry.cohort_id, selected
        item, style = data[cohort], _peak_style(ctx, entry.cohort_id, selected)
        potentials, spot_fits = item["potentials"], item["slopes"]
        means = [row["mean"] for row in item["response"]]
        mean_fit = item["mean_fit"]
        statistics = _slope_statistics(item, minimum_potentials=2)
        slopes = [row["fit"]["slope_cm1_per_v"] for row in statistics["sample_fits"] if row["fit"] is not None]
        stats = statistics["slope_summary"]
        for row in spot_fits:
            if row["fit"] is None:
                ledger.append(dict(**_series_identity(cohort), kind="unavailable", spot=row["spot"],
                                   reason=f'SPOT {row["spot"]}: slope requires at least two measured potentials'))
        slope, sd = mean_fit["slope_cm1_per_v"], stats["sd"]
        label = (f'{ctx.prefixes[entry.cohort_id]} · {entry.molecule} · {entry.metal_folder_label}\n'
                 + _peak_label(ctx, entry.cohort_id, selected))
        label = "\n".join(textwrap.fill(line, max(24, int(width_in*6))) for line in label.split("\n"))
        ax.errorbar(index, slope, yerr=sd, fmt=style["marker"], color=style["color"],
                    capsize=5, ms=7, lw=1.7, label=label)
        value = (f'{format_wavenumber(slope)} ± {format_wavenumber(sd)}' if sd is not None else
                 f'{format_wavenumber(slope)}\nSD unavailable')
        top = max([slope+(sd or 0), *slopes])
        ax.annotate(value, (index, top), xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, color=style["color"])
        labels.append(f'{ctx.prefixes[entry.cohort_id]} · {entry.metal_group}\n'
                      + (_peak_label(ctx, entry.cohort_id, selected) + '\n'
                         if len(ctx.peak_selections.get(entry.cohort_id, ())) > 1 else '')
                      + (f'n={len(slopes)} repeats; {len(item["groups"])} SPOT'
                         + ('s' if len(item["groups"]) > 1 else '') + '\n'
                         if statistics["sd_basis"] == "repeat_sweep" else
                         f'n={len(slopes)} SPOTs\n')
                      + f'{format_millivolt(potentials[0], unit=False)} to '
                      f'{format_millivolt(potentials[-1], unit=False)} mV')
        limits.extend([slope-(sd or 0), slope+(sd or 0), *slopes])
        ledger.append(dict(**_series_identity(cohort), kind="slope_comparison",
                           potentials_v=potentials, mean_centres_cm1=means, mean_fit=mean_fit,
                           mean_spot_counts=[row["count"] for row in item["response"]],
                           spot_fits=spot_fits, **statistics,
                           scope="full", omitted_potentials_v=[]))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels)-0.4)
    low, high = _limits(limits)
    ax.set_ylim(low, high+(high-low)*0.2)
    if ax.get_ylim()[1]-low < 0.6:
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
              ncol=2 if width_in >= 7 else 1, fontsize=9, borderaxespad=0)


def _reproducibility_summary(item):
    """Keep both statistics separate and use this series' full measured range."""
    potentials = item["potentials"]
    spot_fits, positions = item["slopes"], []
    statistics = _slope_statistics(item, minimum_potentials=2)
    for response in item["response"]:
        voltage = response["potential_v"]
        centres = {spot: values[voltage] for spot, values in sorted(item["groups"].items())
                   if voltage in values}
        positions.append(dict(**response, centres_cm1=centres))
    valid = [row for row in positions if row["sd"] is not None]
    # A missing SD cannot become zero or silently reduce the series' full K.
    position_sd = (float(np.mean([row["sd"] for row in positions]))
                   if positions and len(valid) == len(positions) else None)
    return dict(potentials_v=potentials, scope="full", spot_fits=spot_fits,
                **statistics, position_rows=positions,
                position_sd_mean_cm1=position_sd, position_valid_potential_count=len(valid),
                potential_count=len(potentials), total_spot_count=len(spot_fits),
                omitted_potentials_v=[])


def _slope_position_sd(ax, ctx, ledger, width_in):
    """One point per dataset/peak, using each series' full measured range."""
    ax.set_xlabel(f"Slope SD ({CM_INV} V⁻¹)")
    ax.set_ylabel(f"Mean Position SD ({CM_INV})")
    ax.grid(color="#E2E8F0", lw=0.7)
    ax.set_axisbelow(True)
    data = _centres(ctx, minimum_fit_potentials=2, repeat_sd=True)
    for cohort, item in data.items():
        ledger.append(dict(**_series_identity(cohort), kind="source_summary", **item))
    reason = None
    if any(item["reason"] for item in data.values()):
        reason = "Every displayed dataset needs an available selected peak"
        for cohort, item in data.items():
            if item["reason"]:
                ledger.append(dict(**_series_identity(cohort), kind="unavailable", reason=item["reason"]))
    if reason:
        _unavailable(ax, reason)
        ledger.append(dict(kind="unavailable", reason=reason))
        return
    xvalues, yvalues, handles, point_labels = [], [], [], []
    for entry, selected in _selected_peak_series(ctx):
        cohort = entry.cohort_id, selected
        row = _reproducibility_summary(data[cohort])
        ledger.append(dict(**_series_identity(cohort), kind="reproducibility",
                           **row))
        stats, position_sd = row["slope_summary"], row["position_sd_mean_cm1"]
        slope_sd = stats["sd"]
        for spot in row["spot_fits"]:
            if spot["fit"] is None:
                ledger.append(dict(**_series_identity(cohort), kind="unavailable", spot=spot["spot"],
                                   reason=f'SPOT {spot["spot"]}: slope requires at least two measured potentials'))
        if slope_sd is None:
            ledger.append(dict(**_series_identity(cohort), kind="unavailable", metric="slope_sd",
                               reason="Slope SD requires at least two estimable SPOT slopes or complete repeat sweeps"))
        if position_sd is None:
            ledger.append(dict(**_series_identity(cohort), kind="unavailable", metric="position_sd",
                               reason="Mean Position SD requires at least two distinct measurements at every measured potential"))
        style = _peak_style(ctx, entry.cohort_id, selected)
        label = (f'{ctx.prefixes[entry.cohort_id]} · {entry.molecule} · {entry.metal_folder_label}\n'
                 + _peak_label(ctx, entry.cohort_id, selected))
        potentials = row["potentials_v"]
        label += (f'\n{format_millivolt(potentials[0], unit=False)} to '
                  f'{format_millivolt(potentials[-1], unit=False)} mV · K={row["potential_count"]}')
        counts = [position["sd_count"] for position in row["position_rows"]]
        count_text = str(min(counts)) if min(counts) == max(counts) else f'{min(counts)}–{max(counts)}'
        label += (f'\nSlope n={stats["count"]}; position n={count_text}'
                  f'\n{row["total_spot_count"]} SPOT' + ('s' if row["total_spot_count"] > 1 else '')
                  + ('; SD uses repeats' if row["sd_basis"] == "repeat_sweep" else ''))
        if slope_sd is None or position_sd is None:
            label += " · point unavailable"
        label = "\n".join(textwrap.fill(line, max(24, int(width_in*6))) for line in label.split("\n"))
        handles.append(Line2D([], [], color=style["color"], marker=style["marker"],
                              linestyle="None", label=label))
        if slope_sd is not None and position_sd is not None:
            ax.plot(slope_sd, position_sd, marker=style["marker"], color=style["color"],
                    linestyle="None", ms=8, clip_on=False)
            xvalues.append(slope_sd)
            yvalues.append(position_sd)
            point_labels.append((slope_sd, position_sd, style["color"]))
    ax.set_xlim(*_limits(xvalues, nonnegative=True))
    ax.set_ylim(*_limits(yvalues, nonnegative=True))
    for x, y, color in point_labels:
        right = x > sum(ax.get_xlim()) / 2
        top = y > sum(ax.get_ylim()) / 2
        x_text, y_text = format_wavenumber(x), format_wavenumber(y)
        ax.annotate(f"({x_text}, {y_text})", (x, y),
                    xytext=(-8 if right else 8, -8 if top else 8),
                    textcoords="offset points", ha="right" if right else "left",
                    va="top" if top else "bottom", fontsize=9, color=color,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5),
                    in_layout=False)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], min_n_ticks=3))
        axis.set_major_formatter(FuncFormatter(lambda v, _p: format_wavenumber(v)))
    if not xvalues:
        _unavailable(ax, "No dataset has both SD metrics available; see metric values and coverage")
    scope = "Full measured range per dataset / peak"
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
              title=textwrap.fill(scope, max(24, int(width_in*8))), title_fontsize=10,
              ncol=2 if width_in >= 7 else 1, fontsize=9, borderaxespad=0)


def _layout_sd_point_labels(ax):
    """Keep nearby coordinate labels apart without moving the plotted points."""
    labels = [text for text in ax.texts if isinstance(text, Annotation)]
    if not labels:
        return
    ax.figure.draw_without_rendering()
    placed = []
    for label in labels:
        initial_x, initial_y = label.get_position()
        best, best_overlap = None, float("inf")
        for step in range(len(labels) + 1):
            for dx in (initial_x, -initial_x):
                for direction in (np.sign(initial_y), -np.sign(initial_y)):
                    dy = direction * (abs(initial_y) + step * (label.get_fontsize() + 4))
                    label.set_position((dx, dy))
                    label.set_ha("right" if dx < 0 else "left")
                    label.set_va("top" if dy < 0 else "bottom")
                    box = label.get_window_extent().padded(2)
                    if not (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)):
                        continue
                    overlap = sum(shared.width * shared.height for other in placed
                                  if (shared := box.intersection(box, other)) is not None)
                    if overlap < best_overlap:
                        best, best_overlap = (dx, dy), overlap
            if best_overlap == 0:
                break
        dx, dy = best or (initial_x, initial_y)
        label.set_position((dx, dy))
        label.set_ha("right" if dx < 0 else "left")
        label.set_va("top" if dy < 0 else "bottom")
        placed.append(label.get_window_extent().padded(2))


def build_comparison_response_panel(
    comparison: StoredComparison, folder_results: Mapping[str, AnalysisResult], panel: str, *,
    selected_peaks: Mapping[str, PeakSelection | None] | None = None,
    visible_cohort_ids: tuple[str, ...] | None = None,
    baseline_cohort_id: str | None = None, baseline_peak: PeakKey | None = None,
    voltage_domain: tuple[float, float] | None = None, show_spots: bool = False,
    width_in: float = 11.0,
    reverse_datasets: bool = False,
    cohort_order: tuple[str, ...] | None = None,
) -> tuple[Figure, list[dict[str, Any]]]:
    """Optional comparison figures with a full-precision evidence ledger."""
    if panel not in RESPONSE_PANELS:
        raise ValueError(f"Unknown comparison response panel: {panel}")
    if panel in ("shape_full", "shape_full_mean"):
        ctx = _overview_context(comparison, folder_results, visible_cohort_ids, None,
                                (), False, reverse_datasets=reverse_datasets, cohort_order=cohort_order)
        return _full_spectrum_panel(ctx, panel, width_in)
    if panel == "shape_fitted":
        fig, ledger = build_dataset_comparison_panel(
            comparison, folder_results, "spectrum", width_in=width_in, height_in=4.5,
            selected_peaks=selected_peaks, visible_cohort_ids=visible_cohort_ids,
            voltage_domain=voltage_domain, fitted_only=True, caption="brief",
            reverse_datasets=reverse_datasets,
            cohort_order=cohort_order,
        )
        for ax in fig.axes:
            if ax.get_label() == "spectrum":
                ax.set_label(panel)
        return fig, [{**row, "panel": panel} for row in ledger]
    ctx = _overview_context(comparison, folder_results, visible_cohort_ids, selected_peaks,
                            (), show_spots, baseline_cohort_id, baseline_peak, voltage_domain,
                            reverse_datasets, cohort_order)
    with _figure_context():
        overlay = panel in RESPONSE_OVERLAYS
        single_axis = overlay or panel in ("slope_spot_sd", "slope_position_sd", "relative_force_constant", "relative_force_constant_rate")
        series = (_selected_region_series(ctx)
                  if panel in ("shape_map", "shape_stacking") else _selected_peak_series(ctx))
        if panel == "shape_stacking":
            stack_groups, shape_records = _stack_region_groups(ctx)
            series = [(entry, keys[0]) for entry, keys in stack_groups]
        count = 1 if single_axis else max(1, len(series))
        cols = min(2 if width_in >= 7 else 1, count)
        compact_stacking = panel == "shape_stacking" and cols > 1
        # Retain room for titles and legends even with only a few potentials.
        row_height = 3.2 if panel == "shape_stacking" else 4.8
        if panel == "shape_stacking":
            # Give side-by-side peaks room without changing vertical offsets.
            width_in = min(width_in, 4.0 if compact_stacking else 3.5)
        elif panel == "relative_force_constant":
            # Narrow the desktop canvas while retaining the existing height.
            width_in = min(width_in, 8.25)
        rows = math.ceil(count/cols)
        if panel in ("shape_map", "shape_stacking") and ctx.voltage_domain is not None:
            span = ctx.voltage_domain[1] - ctx.voltage_domain[0]
            # Stacks no longer use potential as their vertical coordinate. The
            # independent colour key only needs enough space for readable labels.
            if panel == "shape_stacking":
                key_count = max(len(ctx.voltage_levels), int(round(span/_shape_tick_step(ctx))) + 1)
                row_height = max(row_height, key_count * (0.14 if compact_stacking else 0.19) + 1.4)
            else:
                row_height = max(row_height, (span/_shape_tick_step(ctx) + 1)*0.24 + 1.4)
        # Use a 4:3 canvas for desktop overlays; keep room for wrapped mobile text.
        height_in = width_in*3/4 if (overlay or panel == "slope_position_sd") and width_in >= 7 else rows*row_height+1.1
        if single_axis:
            extra_count = len(series) - len(ctx.entries)
            height_in += max(0, extra_count) * (0.6 if width_in >= 7 else 1.2)
        if panel == "relative_force_constant_rate":
            height_in = max(height_in, len(series)*(1.0 if width_in >= 7 else 1.25)+3.0)
        fig = Figure(figsize=(width_in, height_in), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.10)
        stacking = panel == "shape_stacking" and bool(ctx.entries)
        has_voltage_key = stacking and ctx.voltage_domain is not None and bool(ctx.voltage_levels)
        # Dedicated header and right column keep both keys outside the curves.
        # Each voltage key occupies one data row, matching its plot height.
        grid = fig.add_gridspec(
            rows + int(stacking), cols + int(has_voltage_key),
            height_ratios=([0.3] if stacking else []) + [row_height]*rows,
            width_ratios=[1]*cols + ([0.03*cols] if has_voltage_key else []),
        )
        axes = [fig.add_subplot(grid[i//cols + int(stacking), i%cols]) for i in range(count)]
        fig.suptitle(textwrap.fill(RESPONSE_PANELS[panel], max(20, int(width_in*(8 if compact_stacking else 6)))),
                     fontsize=11 if compact_stacking else 15, fontweight="bold")
        ledger = []
        if not ctx.entries:
            _unavailable(axes[0], "No datasets selected")
            return fig, ledger
        for index, (ax, (entry, selected)) in enumerate(zip(axes, series)):
            ax.set_label(panel)
            ax.tick_params(labelsize=7 if compact_stacking else 10)
            if single_axis:
                continue
            title = f'{entry.molecule} · {entry.metal_folder_label or "unknown"}'
            if panel != "shape_stacking":
                title = f'{ctx.prefixes[entry.cohort_id]} · {title}'
            title_width = min(48, max(20, int(width_in / cols * 8)))
            keys = stack_groups[index][1] if panel == "shape_stacking" else (selected,)
            labels = [_peak_label(ctx, entry.cohort_id, key) if key else "Select a Region / peak"
                      for key in keys]
            if len(keys) > 1:
                labels = [label.replace("Region ", "R").replace(" · Peak ", " P") for label in labels]
            title += "\n" + "\n".join(textwrap.fill(label, title_width) for label in labels)
            ax.set_title(textwrap.fill(title.split("\n")[0], title_width)+"\n"+title.split("\n", 1)[1],
                         fontsize=8 if compact_stacking else 11, loc="left")
        if panel == "shape_map":
            _shape_maps(fig, axes, ctx, ledger)
            note = ("One 0–1 min-max scale across all observed/fitted potentials per dataset/Region. "
                    "Native observed means; continuous colour scale. "
                    "Shared wavenumber range across the selected Regions; unmeasured ranges stay empty. "
                    "Shared full-range potential axis; cells meet halfway between each dataset's measured potentials. "
                    "No intensity interpolation.")
        elif panel == "shape_stacking":
            _shape_stacks(fig, axes, ctx, ledger, stack_groups, shape_records)
            voltage_axes = []
            if has_voltage_key:
                for row in range(rows):
                    voltage_ax = fig.add_subplot(grid[row + 1, -1])
                    _voltage_key(fig, axes[row*cols:(row+1)*cols], ctx, PANEL_FONTS,
                                 location="right", cax=voltage_ax)
                    voltage_axes.append(voltage_ax)
            if compact_stacking:
                for ax in axes:
                    ax.set_xlabel(f"Wavenumber\n({CM_INV})", fontsize=7)
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_wavenumber(v).removesuffix(".0")))
                for voltage_ax in voltage_axes:
                    voltage_ax.tick_params(labelsize=7)
                    voltage_ax.yaxis.label.set_fontsize(8)
            if any(row["kind"] in ("observed", "fitted") for row in ledger):
                legend_ax = fig.add_subplot(grid[0, :cols], label="shape_line_key")
                legend_ax.set_axis_off()
                legend_ax.legend(
                    handles=[Line2D([], [], color="#475569", ls=style, label=label)
                             for style, label in (("-", "Observed"), ("--", "Fitted"))],
                    loc="center", ncol=2, fontsize=8 if compact_stacking else 10, frameon=False,
                )
            note = ("One 0–1 min-max scale across all observed/fitted potentials per dataset/Region. "
                    "Regions within 10 cm⁻¹ share a facet within each dataset; gaps stay empty. "
                    "Curve floors align at each voltage; peak-to-floor amplitudes and fit residuals are preserved. "
                    "Compact offsets are proportional to voltage differences. "
                    "Right-hand potential scale is a colour key only.\n"
                    "Observed SPOT SD retained in evidence without shading. "
                    "No interpolation or refitting.")
        elif overlay:
            common_only, relative = RESPONSE_OVERLAYS[panel]
            _response_overlay(axes[0], ctx, ledger, width_in, common_only=common_only, relative=relative)
            scope = ("Only exact measured potentials shared by every displayed Au/Ag dataset. "
                     if common_only else "All measured potentials of each displayed Au/Ag dataset. ")
            note = ("Points: equal-SPOT means; bars: sample SD of all individual measurements across SPOTs (n≥2).\n"
                    + scope + "No interpolation. Repeat means within SPOT/potential. "
                    "Lines: free-intercept OLS of displayed means (≥3 potentials), not point connections. "
                    + ("Each dataset/peak's own 0 mV mean is zero; fixed-baseline uncertainty is not propagated."
                       if relative else "Absolute fitted wavenumbers; no baseline subtraction."))
        elif panel == "relative_force_constant":
            _relative_force_constant(axes[0], ctx, ledger, width_in)
            note = ("κ(V) = [ν(V)/ν(0)]²; own exact applied 0 V per dataset/peak. "
                    "Repeat means within SPOT/potential, then equal-SPOT mean before squaring.\n"
                    "Constant effective mode mass assumed; normal-mode effective stiffness, not a local CN bond constant. "
                    "κ > 1: stiffening; κ < 1: softening. Bars: sample SD of squared ratios across SPOTs "
                    "(repeat sweeps for one SPOT), using the same fixed ν₀; n≥2. Baseline uncertainty is not propagated. "
                    "Open markers, when shown: SPOT means using the same dataset/peak baseline.")
            for row in ledger:
                if row["kind"] == "unavailable":
                    note += f'\nUnavailable · {ctx.prefixes[row["cohort"]]}: {row["reason"]}'
        elif panel == "relative_force_constant_rate":
            _relative_force_constant_rate(axes[0], ctx, ledger, width_in)
            note = ("dκ/dV at 0 V = 2m/ν₀ under a linear wavenumber-response model. "
                    "m: free-intercept OLS of equal-SPOT means over each dataset/peak's full measured range (≥2 potentials); "
                    "ν₀: own exact measured applied 0 V. OCV is excluded.\n"
                    "Bars: sample SD of 2mᵢ/ν₀ᵢ across SPOTs; with one physical SPOT use A1/A2/A3 repeat sweeps. "
                    "Each sample needs its own 0 V and ≥2 potentials; ranges may differ. n<2: SD unavailable. "
                    "Spread, not SE/CI; effective mode mass assumed constant, not a local CN force constant.")
        elif panel == "slope_position_sd":
            _slope_position_sd(axes[0], ctx, ledger, width_in)
            note = ("SD uses all repeat slopes/measurements across SPOTs (n≥2). "
                    "Mean Position SD averages per-potential SDs equally.\n"
                    "Full measured range per dataset/peak; no combined score. "
                    "Repeat sweeps must be complete; one acquisition per SPOT uses its measured range (≥2 potentials).")
        elif panel == "slope_spot_sd":
            _slope_spot_sd(axes[0], ctx, ledger, width_in)
            note = ("Points: OLS slope of the equal-SPOT mean; bars: sample SD of individual acquisition slopes across all SPOTs. "
                    "Free intercept; repeated acquisitions need complete sweeps over the full measured range. "
                    "SD requires ≥2 samples.\n"
                    "Descriptive spread, not SE or CI; SPOTs are not independent electrodes. "
                    "One acquisition per SPOT uses its measured range; coverage may differ. "
                    "Slopes require ≥2 potentials; n counts SPOT slopes or complete repeat sweeps. No interpolation.")
        else:
            response = panel in ("response_precision", "response_precision_common_range")
            common_range = panel == "response_precision_common_range"
            data = _centres(ctx, repeat_sd=response)
            response_domain = ctx.voltage_domain
            if common_range:
                response_domain, range_reason = _common_response_range(data)
                ledger.append(dict(kind="common_voltage_range", range_v=response_domain, reason=range_reason,
                                   series=[dict(**_series_identity(key), potentials_v=item["potentials"])
                                           for key, item in data.items()]))
                if range_reason:
                    for item in data.values():
                        item["reason"] = item["reason"] or range_reason
                else:
                    # Rebuild summaries and repeat slopes from in-range observations only.
                    # Baselines in ctx remain each dataset/peak's original exact 0 V mean.
                    data = _centres(ctx, repeat_sd=True, potential_range=response_domain)
            limits = []
            spread = panel.startswith("difference_spread")
            mode = "common" if panel.endswith("common") else "native"
            for ax, (entry, selected) in zip(axes, series):
                cohort = entry.cohort_id, selected
                item = data[cohort]
                colour = ctx.styles[entry.cohort_id]["color"]
                ledger.append(dict(**_series_identity(cohort), kind="source_summary", **item))
                ax.grid(axis="y", color="#E2E8F0", lw=0.7)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_wavenumber(v)))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], min_n_ticks=3))
                ax.axhline(0, color="#94A3B8", lw=0.8)
                ax.set_ylabel(f'{"Wavenumber shift, Δν" if response else "Difference spread" if spread else "Wavenumber difference, δν"} ({CM_INV})')
                if response:
                    ax.set_xlabel("Applied potential (mV)")
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
                    if response_domain is not None:
                        ax.set_xlim(voltage_axis_limits(response_domain))
                else:
                    ax.set_xlabel("Potential interval midpoint (mV)")
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
                    ax.xaxis.set_major_locator(MultipleLocator(0.05))
                    if ctx.voltage_domain is not None:
                        ax.set_xlim(voltage_axis_limits(ctx.voltage_domain))
                        low, high = ax.get_xlim()
                        if sum(low <= v <= high for v in ax.get_xticks()) > 5:
                            ax.tick_params(axis="x", labelrotation=90)
                if item["reason"]:
                    _unavailable(ax, item["reason"])
                    ledger.append(dict(**_series_identity(cohort), kind="unavailable", reason=item["reason"]))
                    continue
                if response:
                    limits.extend(_response(ax, item, ctx, colour, ledger, cohort))
                    continue
                intervals = item[mode]
                if not intervals:
                    reason = "No common measured intervals" if mode == "common" else "Fewer than two measured potentials"
                    _unavailable(ax, reason)
                    ledger.append(dict(**_series_identity(cohort), kind="unavailable", reason=reason))
                for index, row in enumerate(intervals):
                    # A display coordinate only: differences still use the exact
                    # measured endpoints, never an interpolated midpoint value.
                    midpoint = (row["low_v"] + row["high_v"]) / 2
                    ledger.append(dict(**_series_identity(cohort), kind="interval", mode=mode, **row))
                    if not row["count"]:
                        ax.text(midpoint, 0.5, "No paired SPOT", rotation=90, va="center", ha="center",
                                transform=ax.get_xaxis_transform(), fontsize=8)
                        continue
                    if spread:
                        if row["sd"] is None:
                            ax.text(midpoint, 0.5, "SD/range unavailable (n=1)", rotation=90,
                                    transform=ax.get_xaxis_transform(), va="center", ha="center", fontsize=8)
                            continue
                        step = row["high_v"] - row["low_v"]
                        ax.bar(midpoint-0.18*step, row["sd"], width=0.32*step, color=colour, label="SPOT SD" if index==0 else None)
                        ax.bar(midpoint+0.18*step, row["spread"], width=0.32*step, facecolor="none", edgecolor=colour,
                               lw=1.5, label="Max − min" if index==0 else None)
                    else:
                        ax.errorbar(midpoint, row["mean"], yerr=row["sd"], fmt="o", color=colour, capsize=3, ms=5)
                        if ctx.show_spots:
                            ax.scatter([midpoint]*row["count"], list(row["paired"].values()), s=12,
                                       facecolors="none", edgecolors=colour, alpha=0.45)
                if spread and ax.containers:
                    ax.legend(fontsize=9, frameon=False)
                # Native and common views share their limit pool, including every paired SPOT.
                for row in item["native"]+item["common"]:
                    if row["count"]:
                        limits.extend([row["sd"], row["spread"]] if spread and row["sd"] is not None else
                                      [] if spread else [row["mean"]-(row["sd"] or 0), row["mean"]+(row["sd"] or 0), *row["paired"].values()])
            ylim = _limits(limits, nonnegative=spread)
            for ax in axes:
                ax.set_ylim(*ylim)
                if ylim[1]-ylim[0] < 0.6:
                    ax.yaxis.set_major_locator(MultipleLocator(0.1))
            note = (("Filled bars: sample SD; outlined bars: max − min across paired SPOT differences.\n"
                     if spread else "Dots: equal-SPOT means; bars: sample SD of all individual measurements across SPOTs (n≥2).\n"
                     if response else "Dots: means; error bars: between-SPOT sample SD.\n")
                    + "Repeat means within SPOT/potential; independent datasets. "
                    + ("Free-intercept descriptive OLS (≥3 potentials); slopes in cm⁻¹ V⁻¹. "
                       "Slope SD: all complete repeat sweeps (n≥2); with one acquisition per SPOT, use each SPOT's measured range. "
                       "Each dataset/peak's own 0 mV mean is zero; fixed-baseline uncertainty is not propagated."
                       if response else "δν = ν(next) − ν(current), paired within SPOT; exact measured endpoints, no interpolation. "
                       "Intervals are positioned at their midpoints on a shared potential scale. SD/range require ≥2 SPOTs."))
            if common_range:
                scope = (f"Common potential range: {format_millivolt(response_domain[0], unit=False)} to "
                         f"{format_millivolt(response_domain[1])}. " if response_domain is not None else
                         f"Common potential range unavailable: {range_reason}. ")
                note = (scope + "Intersection of all displayed dataset/peak measured ranges; "
                        "retain each series' measured points inside it, without interpolation. "
                        "OLS and slope SD use only this range.\n" + note)
        if panel in ("response_precision", "response_precision_common_range", "relative_force_constant") or (overlay and RESPONSE_OVERLAYS[panel][1]):
            for (cohort_id, peak), baseline in ctx.baselines.items():
                if baseline["value_cm1"] is not None:
                    source = ctx.prefixes.get(cohort_id, cohort_id)
                    note += (f'\nOwn 0 mV: {source} · {_peak_label(ctx, cohort_id, peak)}, '
                             f'ν₀ = {format_wavenumber(baseline["value_cm1"])} {CM_INV}.')
        warnings = [dict(cohort=row["cohort"], selected_peak=row["selected_peak"],
                         kind="warning", warning_codes=row["warnings"], reason="; ".join(row["warnings"]))
                    for row in ledger if row["kind"] == "source_summary" and row["warnings"]]
        ledger.extend(warnings)
        if warnings:
            warning_notes = list(dict.fromkeys(
                f"WARN · {ctx.prefixes[row['cohort']]}: {row['reason'].replace('_', ' ')}"
                for row in warnings))
            note += "\nWARN: stored values shown with fit warnings; component correspondence is not confirmed."
            note += "\n" + "\n".join(warning_notes)
            extra_lines = sum(len(textwrap.wrap(line, max(45, int(width_in*14))))
                              for line in warning_notes) + 2
            fig.set_size_inches(width_in, height_in + extra_lines * 0.16)
        # A separate footer row stays inside the exported canvas.
        fig.supxlabel("\n".join("\n".join(textwrap.wrap(line, max(45, int(width_in*14))))
                               for line in note.split("\n")),
                      fontsize=7 if compact_stacking else 9, color="#64748B")
        if panel == "slope_position_sd":
            _layout_sd_point_labels(axes[0])
        return fig, ledger
