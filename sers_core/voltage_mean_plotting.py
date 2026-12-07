"""Display-only voltage summaries with equal weight for each eligible SPOT."""
from __future__ import annotations

from collections.abc import Sequence
from textwrap import wrap
from typing import Any

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import plotting
from .center_permissions import _spot_sweep
from .display_formatting import VOLTAGE_PALETTE_MV, voltage_axis_limits
from .fit_status import descriptive_final_fit_status
from .types import AnalysisResult, FitResult


_MARKER_NAMES = {"o": "circle", "s": "square", "^": "triangle", "D": "diamond",
                 "v": "down triangle", "P": "plus", "X": "cross"}


def component_mean_groups(
    fits: Sequence[FitResult], spots: Sequence[str], voltages: Sequence[float],
    *, single_component: bool = False,
) -> list[dict[str, Any]]:
    """Match stored identities, keeping one fixed SPOT set for each component.

    With an explicit single-component decision, slot 0 is one descriptive series
    even when different SPOTs associate it with different discovery candidates.
    Source identities must still be stable within each SPOT and are retained.
    Otherwise different candidate IDs are never aliased by proximity or ordinal.
    Every repeat at every displayed potential must contain the identity exactly
    once. Missing/ambiguous membership excludes that SPOT from this group only.
    The fits and their scientific identities remain unchanged.
    """
    if not spots or not len(voltages):
        return []
    records: dict[tuple[str, float], list[FitResult]] = {}
    for fit in fits:
        records.setdefault((plotting._fit_spot_identity(fit), float(fit.voltage)), []).append(fit)
    identities = {
        (component.component_id, component.candidate_id)
        for fit in fits for component in fit.components
        if component.component_id and component.candidate_id
    }
    if single_component:
        # Display slot only; never used for covariance or scientific inference.
        identities = {("component-0-", "")}
    output = []
    for identity in sorted(identities):
        members, centers, heights, repeat_sds, repeat_counts = [], [], [], [], []
        repeat_height_sds = []
        repeat_centers = {}
        excluded = {}
        source_identities = {}
        for spot in spots:
            spot_centers, spot_heights, spot_sds, spot_counts = [], [], [], []
            spot_height_sds = []
            spot_repeat_centers = {}
            reason = None
            spot_identity = None
            for voltage in voltages:
                repeats = records.get((spot, float(voltage)), ())
                matches = [
                    [component for component in fit.components
                     if ((len(fit.components) == 1 and component.candidate_id
                          and component.component_id.startswith("component-0-"))
                         if single_component else
                         (component.component_id, component.candidate_id) == identity)]
                    for fit in repeats
                ]
                if not matches or any(len(items) != 1 for items in matches):
                    reason = "identity missing or duplicated at a potential/repeat"
                    break
                observed_identities = {
                    (items[0].component_id, items[0].candidate_id) for items in matches
                }
                if spot_identity is None:
                    spot_identity = next(iter(observed_identities))
                if observed_identities != {spot_identity}:
                    reason = "identity changes across potentials/repeats"
                    break
                values = np.asarray([(items[0].center_cm1, items[0].height) for items in matches])
                if not np.all(np.isfinite(values)):
                    reason = "non-finite center or height"
                    break
                spot_centers.append(float(values[:, 0].mean()))
                spot_heights.append(float(values[:, 1].mean()))
                spot_sds.append(float(values[:, 0].std(ddof=1)) if len(values) > 1 else np.nan)
                spot_height_sds.append(float(values[:, 1].std(ddof=1)) if len(values) > 1 else np.nan)
                spot_counts.append(len(values))
                for fit, value in zip(repeats, values, strict=True):
                    sweep = _spot_sweep(fit.filepath, fit.spot_folder, fit.spot_letter)
                    spot_repeat_centers.setdefault(sweep, {}).setdefault(
                        float(voltage), [],
                    ).append(float(value[0]))
            if reason is not None:
                excluded[spot] = reason
                continue
            members.append(spot)
            source_identities[spot] = spot_identity
            centers.append(spot_centers)
            heights.append(spot_heights)
            repeat_sds.append(spot_sds)
            repeat_height_sds.append(spot_height_sds)
            repeat_counts.append(spot_counts)
            repeat_centers[spot] = spot_repeat_centers
        if members:
            center_values = np.asarray(centers)
            height_values = np.asarray(heights)
            slope_centers = center_values
            incomplete_repeats = 0
            if len(members) == 1:
                # A1/A2/A3 are distinct measured sweeps, even though they share
                # SPOT A. Pair by source folder, never by record list position.
                sweeps = repeat_centers[members[0]]
                complete = [
                    [float(np.mean(by_voltage[float(v)])) for v in voltages]
                    for _, by_voltage in sorted(sweeps.items())
                    if all(float(v) in by_voltage for v in voltages)
                ]
                slope_centers = np.asarray(complete).reshape(-1, len(voltages))
                incomplete_repeats = len(sweeps) - len(complete)
            output.append({
                "component_id": identity[0], "candidate_id": identity[1],
                "source_identities": source_identities,
                "spots": tuple(members), "centers": center_values,
                "heights": height_values, "excluded_spots": excluded,
                "center_sd": (center_values.std(axis=0, ddof=1) if len(members) > 1
                              else np.asarray(repeat_sds[0])),
                "height_sd": (height_values.std(axis=0, ddof=1) if len(members) > 1
                              else np.asarray(repeat_height_sds[0])),
                "sd_unit": "SPOT" if len(members) > 1 else "repeat",
                "sd_counts": ([len(members)] * len(voltages) if len(members) > 1
                              else repeat_counts[0]),
                "slope_centers": slope_centers,
                "slope_incomplete_repeat_count": incomplete_repeats,
            })
    return sorted(output, key=lambda group: (
        float(np.median(group["centers"])), group["candidate_id"], group["component_id"],
    ))


def component_center_series(
    component_groups: Sequence[dict[str, Any]], voltages: np.ndarray,
) -> list[dict[str, Any]]:
    """Keep absolute centers and zero each peak at its own 0 V within each SPOT.

    Each identity group retains its own SPOT membership. Missing 0 V observations
    are never zero-filled or replaced by a nearby potential.
    """
    zero = np.flatnonzero(voltages == 0.0)
    series = []
    for index, group in enumerate(component_groups):
        centers = group["centers"]
        has_reference = zero.size == 1
        series.append({
            "label": group.get("label", f"Peak {index + 1}"), "spots": group["spots"], "centers": centers,
            "relative_spots": group["spots"] if has_reference else (),
            "relative_centers": (centers - centers[:, zero[0], None] if has_reference
                                 else np.empty((0, len(voltages)))),
        })
    return series


def chi_square_mean_rows(
    fits: Sequence[FitResult], spots: Sequence[str], voltages: Sequence[float],
) -> list[dict[str, Any]]:
    """Summarize per-record native chi-square, averaging repeats before SPOTs.

    Only available values contribute; counts expose changing membership. For a
    multi-SPOT view, one available SPOT cannot supply a between-SPOT SD, even if
    it has repeats. Within-SPOT repeat SD is used only for a single-SPOT view.
    """
    records: dict[tuple[str, float], list[float | None]] = {}
    for fit in fits:
        spot = plotting._fit_spot_identity(fit)
        if spot in spots:
            records.setdefault((spot, float(fit.voltage)), []).append(plotting._fit_chi_square(fit))
    rows = []
    for voltage in voltages:
        spot_means, available, unavailable = [], [], 0
        for spot in spots:
            values = records.get((spot, float(voltage)), ())
            valid = [value for value in values if value is not None]
            unavailable += len(values) - len(valid)
            if valid:
                spot_means.append(float(np.mean(valid)))
                available.extend(valid)
        sd_values = spot_means if len(spots) > 1 else available
        rows.append({
            "voltage": float(voltage),
            "mean": float(np.mean(spot_means)) if spot_means else np.nan,
            "sd": float(np.std(sd_values, ddof=1)) if len(sd_values) > 1 else np.nan,
            "spot_count": len(spot_means), "fit_count": len(available),
            "unavailable_count": unavailable,
            "sd_unit": "SPOT" if len(spots) > 1 else "repeat",
        })
    return rows


def _draw_center_mean(axis, voltages, group, *, index, relative=False, color=None):
    style = plotting.component_style(index)
    color = color or style["color"]
    marker = plotting.SPOT_MARKERS[index % len(plotting.SPOT_MARKERS)]
    values = group["centers"]
    mean = values.mean(axis=0)
    zero = np.flatnonzero(voltages == 0.0)
    has_reference = relative and zero.size == 1
    if has_reference:
        mean = (values - values[:, zero[0], None]).mean(axis=0)
    axis.plot(voltages, mean, marker=marker, ls="none", color=color, ms=5,
              markevery=[i for i in range(len(voltages)) if not has_reference or i != zero[0]],
              label=group.get("label", f"Peak {index + 1}"),
              gid="mean-relative-shift" if relative else "mean-absolute-center", zorder=3)
    if has_reference:
        axis.plot([0.0], [0.0], marker=marker, ls="none", color=color, ms=5,
                  gid="reference-relative-shift", zorder=4)
    valid_sd = np.isfinite(group["center_sd"])
    if np.any(valid_sd):
        axis.errorbar(voltages[valid_sd], mean[valid_sd], yerr=group["center_sd"][valid_sd],
                      fmt="none", color=color, capsize=2, lw=0.8)
    centered_voltage = voltages - voltages.mean()
    voltage_sum_squares = float(np.dot(centered_voltage, centered_voltage))
    if voltage_sum_squares > 0:
        # Repeats are averaged within SPOT/potential, with a common voltage grid.
        # Fit the mean curve with a free intercept. With these equal weights its
        # slope equals the mean of per-SPOT OLS slopes. For one SPOT, use the
        # complete measured repeat sweeps for slope SD, never center SD or SE.
        centered_mean = mean - mean.mean()
        slope = float(np.dot(centered_voltage, centered_mean) / voltage_sum_squares)
        slope_values = group.get("slope_centers", values)
        slope_sd = None
        if len(slope_values) > 1:
            slopes = ((slope_values - slope_values.mean(axis=1, keepdims=True))
                      @ centered_voltage / voltage_sum_squares)
            slope_sd = float(slopes.std(ddof=1))
        trend = slope * centered_voltage
        # Round display text only; the line retains full numerical precision.
        estimate_label = f"{slope:z.1f}"
        estimate_label += f" ± {slope_sd:.1f}" if slope_sd is not None else " ± N/A"
        axis.plot(voltages, mean.mean() + trend, color=color, lw=1.2,
                  label=estimate_label,
                  gid="mean-center-ols")


@plotting._serialized_matplotlib
def build_voltage_mean_summary(
    result: AnalysisResult, region_id: str,
    *, voltage_domain: tuple[float, float] | None = None,
) -> Figure:
    """Average stored curves and per-SPOT changes; never refit an averaged spectrum.

    Colours use fixed 50 mV slots from -1000 to 1000 mV. An explicit
    ``voltage_domain`` (volts) shares axis limits and labels potentials in mV.
    With a shared domain, the colour key spans that complete range in fixed
    50 mV steps, even when this folder has fewer measured potentials.
    Plotted coordinates and machine values stay in V at full precision.
    """
    voltage_axis_label = "Voltage (V)" if voltage_domain is None else "Voltage (mV)"
    zero_label = plotting.voltage_label(0.0, voltage_domain)
    view = plotting.spot_mean_voltage_view(result, region_id)
    rows = [row for row in view["rows"] if row["reason"] is None]
    spots = view["common_spots"]
    fits = [
        fit for (region, _), group in plotting.group_voltage_fits(result, global_only=True).items()
        if region == region_id for fit in group
        if plotting._fit_spot_identity(fit) in spots
    ]
    identities = {(fit.metal_group, fit.compound, fit.model_family) for fit in fits}
    voltages = np.asarray([row["voltage"] for row in rows])
    region = next(item for item in result.region_results if item.region.region_id == region_id)
    component_groups = (component_mean_groups(
        fits, spots, voltages,
        single_component=region.final_decision.choice.component_count == 1,
    ) if rows and len(identities) == 1 else [])
    for index, group in enumerate(component_groups):
        group["label"] = region.final_decision.peak_name(group["component_id"]) or f"Peak {index + 1}"
    panel_count = 5 + max(1, len(component_groups))
    nrows = (panel_count + 1) // 2
    figure, axes = plotting._subplots(
        nrows, 2, figsize=(11.8, 3.4 * nrows + 2.2), constrained_layout=True,
    )
    active_axes = list(axes.flat)[:panel_count]
    stack, absolute, *relative_axes, deviation, height_axis, chi_square_axis = active_axes
    try:
        for axis in list(axes.flat)[panel_count:]:
            axis.set_axis_off()
        for axis in relative_axes[1:]:
            axis.sharey(relative_axes[0])
        if not rows or len(identities) != 1:
            for axis in axes.flat:
                axis.set_axis_off()
            reason = ("incompatible cohort or model identities" if rows else
                      "; ".join(f"{plotting.voltage_label(row['voltage'], voltage_domain)}: {row['reason']}"
                                for row in view["rows"])
                      or "no eligible voltage sets")
            stack.text(0.5, 0.5, "Overall mean unavailable\n" + reason,
                       ha="center", va="center", transform=stack.transAxes, wrap=True)
            return figure

        metal, compound, _model = next(iter(identities))
        metal_color = {"au": "#D55E00", "ag": "#0072B2"}.get(str(metal).strip().casefold())
        series = component_center_series(component_groups, voltages)
        stack.set_gid("mean-spectra")
        absolute.set_gid("mean-absolute-centers")
        deviation.set_gid("mean-center-sd")
        height_axis.set_gid("mean-heights")
        chi_square_axis.set_gid("mean-chi-square")
        for axis in relative_axes:
            axis.set_gid("mean-relative-centers")
        key_voltages = voltages
        if voltage_domain is not None:
            low, high = voltage_domain
            # Palette levels are shared across folders, not extra observations.
            key_voltages = np.asarray(sorted({low, high} | {
                mv / 1000 for mv in VOLTAGE_PALETTE_MV if low <= mv / 1000 <= high
            }))
        colors = ListedColormap(
            [plotting.voltage_colour(voltage, voltage_domain) for voltage in key_voltages]
        )
        if len(key_voltages) > 1:
            boundaries = np.r_[key_voltages[0] - (key_voltages[1] - key_voltages[0]) / 2,
                               (key_voltages[:-1] + key_voltages[1:]) / 2,
                               key_voltages[-1] + (key_voltages[-1] - key_voltages[-2]) / 2]
        else:
            half_step = 0.025 if voltage_domain is not None else 0.5
            boundaries = np.array([key_voltages[0] - half_step, key_voltages[0] + half_step])
        norm = BoundaryNorm(boundaries, colors.N)
        offset_step = max(float(np.ptp(row["mean_observed"])) for row in rows) * 0.35
        for index, row in enumerate(rows):
            offset = index * offset_step
            color = plotting.voltage_colour(row["voltage"], voltage_domain)
            x = row["x"]
            stack.plot(x, row["mean_observed"] + offset, color=color, lw=0.8,
                       gid="mean-observed")
            stack.plot(x, row["mean_fitted"] + offset, color=color, lw=1.3, ls="--",
                       gid="mean-fitted")
        stack.set(title="(a) Mean spectra and fitted spectra",
                  xlabel=f"Raman shift ({plotting.CM_INV})")
        stack.yaxis.set_visible(False)
        for side in ("left", "right", "top"):
            stack.spines[side].set_visible(False)
        stack.margins(y=0.3)
        stack.legend(handles=(
            Line2D([], [], color="#334155", lw=0.8, label="mean observed"),
            Line2D([], [], color="#334155", lw=1.3, ls="--", label="mean of individual fitted spectra"),
        ), fontsize=7, loc="upper left")
        colorbar = figure.colorbar(
            ScalarMappable(norm=norm, cmap=colors), ax=stack,
            boundaries=boundaries, values=key_voltages, ticks=key_voltages,
            spacing="uniform", drawedges=True,
            fraction=0.046, pad=0.04, label=voltage_axis_label,
        )
        if voltage_domain is not None:
            plotting.millivolt_axis_labels(colorbar.ax, "y")

        for component_index, (component_group, item) in enumerate(zip(component_groups, series)):
            _draw_center_mean(absolute, voltages, component_group, index=component_index,
                              color=metal_color)
            height_mean = component_group["heights"].mean(axis=0)
            height_sd = component_group["height_sd"]
            color = metal_color or plotting.component_style(component_index)["color"]
            marker = plotting.SPOT_MARKERS[component_index % len(plotting.SPOT_MARKERS)]
            valid_height_sd = np.isfinite(height_sd)
            height_label = item["label"]
            if not np.any(valid_height_sd):
                height_label += " · SD unavailable"
            height_axis.plot(voltages, height_mean, marker=marker, ls="none", color=color, ms=5,
                             label=height_label, gid="mean-peak-height", zorder=3)
            if np.any(valid_height_sd):
                height_axis.errorbar(
                    voltages[valid_height_sd], height_mean[valid_height_sd],
                    yerr=height_sd[valid_height_sd], fmt="none", color=color,
                    capsize=2, lw=0.8,
                )
            if np.any(np.isfinite(component_group["center_sd"])):
                deviation.plot(
                    voltages, component_group["center_sd"], marker=marker, ls="none",
                    color=color,
                    label=f"{item['label']} · {component_group['sd_unit']} SD",
                    gid="absolute-center-sd",
                )
            if item["relative_spots"]:
                _draw_center_mean(relative_axes[component_index], voltages, component_group,
                                  index=component_index, relative=True, color=metal_color)
        absolute.set(title="(b) Absolute peak centers", xlabel=voltage_axis_label,
                     ylabel=f"Peak center ({plotting.CM_INV})")
        deviation.set(title=f"({chr(ord('c') + len(relative_axes))}) Peak center SD by voltage",
                      xlabel=voltage_axis_label, ylabel=f"Sample SD ({plotting.CM_INV})",
                      ylim=(0, None))
        height_axis.set(title=f"({chr(ord('d') + len(relative_axes))}) Peak height by voltage",
                        xlabel=voltage_axis_label,
                        ylabel=plotting.intensity_axis_label(result, "Peak height"))
        chi_square_rows = chi_square_mean_rows(fits, spots, voltages)
        chi_square_mean = np.asarray([row["mean"] for row in chi_square_rows])
        chi_square_sd = np.asarray([row["sd"] for row in chi_square_rows])
        chi_square_axis.set(
            title=f"({chr(ord('e') + len(relative_axes))}) Fit χ² by voltage (mean ± SD)",
            xlabel=voltage_axis_label, ylabel="χ²",
        )
        if np.any(np.isfinite(chi_square_mean)):
            color = metal_color or plotting.component_style(0)["color"]
            chi_square_axis.plot(voltages, chi_square_mean, marker="o", ls="none", color=color,
                                 ms=5, gid="mean-fit-chi-square", zorder=3)
            valid_sd = np.isfinite(chi_square_sd)
            if np.any(valid_sd):
                chi_square_axis.errorbar(
                    voltages[valid_sd], chi_square_mean[valid_sd], yerr=chi_square_sd[valid_sd],
                    fmt="none", color=color, capsize=2, lw=0.8,
                )
            unavailable = sum(row["unavailable_count"] for row in chi_square_rows)
            messages = [f"χ² unavailable: {unavailable} fits"] if unavailable else []
            if not np.all(valid_sd):
                messages.append(f"SD unavailable at {np.count_nonzero(~valid_sd)} voltages")
            if messages:
                chi_square_axis.text(0.03, 0.97, "\n".join(messages), fontsize=7,
                                     ha="left", va="top", transform=chi_square_axis.transAxes)
        else:
            chi_square_axis.text(0.5, 0.5, "χ² unavailable: valid stored noise required",
                                 ha="center", va="center", transform=chi_square_axis.transAxes,
                                 wrap=True)
        if not deviation.has_data():
            deviation.text(0.5, 0.5, "SD unavailable: fewer than two SPOTs or within-SPOT repeats",
                           ha="center", va="center", transform=deviation.transAxes, wrap=True)
        for index, axis in enumerate(relative_axes):
            label = series[index]["label"] if series else f"Peak {index + 1}"
            axis.set(title=f"({chr(ord('c') + index)}) {label} relative to its own {zero_label}",
                     xlabel=voltage_axis_label, ylabel=f"Relative peak ({plotting.CM_INV})")
        absolute.ticklabel_format(axis="y", style="plain", useOffset=False)
        if voltage_domain is not None:
            # SD axes are uncertainty, not wavenumber positions, and keep their own ticks.
            plotting.wavenumber_axis_labels(stack)
            for axis in (absolute, *relative_axes):
                plotting.wavenumber_axis_labels(axis, "y")
            for axis in (absolute, *relative_axes, deviation, height_axis, chi_square_axis):
                plotting.millivolt_axis_labels(axis)
                axis.set_xlim(voltage_axis_limits(voltage_domain))
        if not component_groups:
            for axis in (absolute, *relative_axes, height_axis):
                axis.text(0.5, 0.5, "No stable component identity across potentials",
                          ha="center", va="center", transform=axis.transAxes, wrap=True)
        elif not np.any(voltages == 0.0):
            for axis in relative_axes:
                axis.text(0.5, 0.5, f"Relative centers unavailable:\nno observation at {zero_label}",
                          ha="center", va="center", transform=axis.transAxes, wrap=True)

        for axis in axes.flat:
            axis.grid(False, which="both")
        # Keep only estimates in the center legends. Use the peak's marker on
        # each legend handle, retaining duplicate estimates for distinct peaks.
        for axis in (absolute, *relative_axes):
            points = [line for line in axis.lines if line.get_gid() in
                      {"mean-absolute-center", "mean-relative-shift"}]
            trends = [line for line in axis.lines if line.get_gid() == "mean-center-ols"]
            handles = [Line2D([], [], color=line.get_color(), lw=1.2,
                              marker=point.get_marker(), ms=5, label=line.get_label())
                       for point, line in zip(points, trends)]
            if handles:
                axis.legend(handles=handles, fontsize=7, loc="lower left",
                            bbox_to_anchor=(0, 1.01), borderaxespad=0)
                axis.set_title(axis.get_title(), pad=12 + 10 * len(handles))
        notes = [
            "Equal-weight SPOT mean · repeats averaged within SPOT"
            " · measurement spots are not independent electrodes",
            f"Relative panels: each peak minus its own {zero_label} center within each SPOT, then average; shared y scale aligns zero levels",
            f"Center bars: original peak-center sample SD at each voltage, including {zero_label}; not SD of relative differences",
            "Height: stored fitted peak heights, repeats averaged within SPOT, then equal-weight mean; bars are sample SD",
            "χ²: sum of squared native residuals / stored noise variance per fit; not reduced χ²; descriptive only",
            "χ²: available fits only, repeats averaged within SPOT, then equal-weight mean; bars use the sample SD rule below",
            "SD: between SPOT means when multiple SPOTs; within-SPOT repeats when one SPOT; fewer than two values: unavailable",
            "Repeat SD describes repeatability, SPOT SD describes spatial spread; neither is SE, CI or fit uncertainty",
            "(a): fixed scale per SPOT = mean of sampled total-fit maxima over potentials, repeats first; native grids, no interpolation/refit",
            "Trend lines are diagnostic only, not registered GLS or a significance test · reference electrode not specified here",
            f"Slope legend ({plotting.CM_INV}/V): mean-curve OLS (free intercept) ± sample SD of OLS slopes (ddof=1): SPOT means for multiple SPOTs, repeat sweeps for one SPOT; fewer than two: N/A",
            "Default peaks numbered by median stored center; user names follow stored component IDs, not chemical assignments",
        ]
        notes.append("Peak markers: " + "; ".join(
            f"{_MARKER_NAMES[plotting.SPOT_MARKERS[index % len(plotting.SPOT_MARKERS)]]} = {group['label']}"
            f" (n={len(group['spots'])} SPOTs)" for index, group in enumerate(component_groups)))
        notes.append("χ² counts by voltage (SPOTs / valid fits / unavailable fits): " + "; ".join(
            f"{plotting.voltage_label(row['voltage'], voltage_domain)}: "
            f"{row['spot_count']}/{row['fit_count']}/{row['unavailable_count']}"
            for row in chi_square_rows))
        if region.final_decision.choice.component_count == 1:
            notes.append("Single selected peak: SPOTs share fitted slot 0; discovery candidate IDs may differ between SPOTs.")
        for index, group in enumerate(component_groups):
            if group["sd_unit"] == "repeat":
                notes.append(f"{group['label']} repeat counts by voltage: " + ", ".join(
                    f"{plotting.voltage_label(v, voltage_domain)}: {n}"
                    for v, n in zip(voltages, group["sd_counts"])))
                notes.append(
                    f"{group['label']} slope SD: {len(group['slope_centers'])} complete repeat sweeps"
                    f" over all displayed potentials; {group['slope_incomplete_repeat_count']} incomplete omitted"
                )
        for item in series:
            omitted = set(item["spots"]) - set(item["relative_spots"])
            if omitted:
                notes.append(f"{item['label']} relative omitted: {', '.join(sorted(omitted))} (no own-peak reference at {zero_label})")
        if view["excluded_spots"]:
            notes.append("Excluded: " + "; ".join(
                f"{spot} ({reason})" for spot, reason in view["excluded_spots"].items()))
        refused = [row for row in view["rows"] if row["reason"] is not None]
        if refused:
            notes.append("Not averaged: " + "; ".join(
                f"{plotting.voltage_label(row['voltage'], voltage_domain)} ({row['reason']})"
                for row in refused))
        choice = region.final_decision.choice if region.final_decision is not None else None
        assessment = next((item for item in region.recommendation.assessments
                           if item.choice == choice), None)
        status = descriptive_final_fit_status(fits, assessment, region.recommendation.recommendation)
        status_label = ("Center quantification WITHHELD: " + ", ".join(status.reasons)
                        if status.center_quantification == "withheld" else
                        "Descriptive display only · no inference from SPOT SD")
        if status.optimization == "repeat_convergence_not_confirmed":
            status_label += " · repeat convergence not confirmed"
        status_lines = wrap(status_label, width=130, break_long_words=False, break_on_hyphens=False)
        figure_height = figure.get_figheight()
        figure.text(0.5, 1 - 0.44 / figure_height, "\n".join(status_lines), ha="center", va="top", fontsize=8,
                    color="#9a3412" if status.center_quantification == "withheld" else "#475569",
                    gid="center-quantification-status")
        cohort = " · ".join(str(value) for value in (metal, compound) if value)
        figure.suptitle(f"{cohort + ' · ' if cohort else ''}{region_id} · Overall SPOT mean")
        footer_lines = [line for note in notes for line in wrap(
            note, width=int(12.5 * figure.get_figwidth()), break_long_words=False, break_on_hyphens=False)]
        footer = "\n".join(footer_lines)
        figure.text(0.06, 0.015, footer, fontsize=7, color="#475569", va="bottom")
        bottom = (0.135 * len(footer_lines) + 0.2) / figure_height
        top = 1 - (0.58 + 0.145 * len(status_lines)) / figure_height
        figure.get_layout_engine().set(rect=(0.01, bottom, 0.98, top - bottom),
                                       h_pad=0.08, w_pad=0.08)
        return figure
    except BaseException:
        plotting.plt.close(figure)
        raise
