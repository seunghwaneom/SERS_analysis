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
from .fit_status import descriptive_final_fit_status
from .types import AnalysisResult, FitResult


def component_mean_groups(
    fits: Sequence[FitResult], spots: Sequence[str], voltages: Sequence[float],
) -> list[dict[str, Any]]:
    """Match stored identities, keeping one fixed SPOT set for each component.

    Different candidate IDs are never aliased by proximity or component ordinal.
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
    output = []
    for identity in sorted(identities):
        members, centers, heights, repeat_sds, repeat_counts = [], [], [], [], []
        excluded = {}
        for spot in spots:
            spot_centers, spot_heights, spot_sds, spot_counts = [], [], [], []
            reason = None
            for voltage in voltages:
                repeats = records.get((spot, float(voltage)), ())
                matches = [
                    [component for component in fit.components
                     if (component.component_id, component.candidate_id) == identity]
                    for fit in repeats
                ]
                if not matches or any(len(items) != 1 for items in matches):
                    reason = "identity missing or duplicated at a potential/repeat"
                    break
                values = np.asarray([(items[0].center_cm1, items[0].height) for items in matches])
                if not np.all(np.isfinite(values)):
                    reason = "non-finite center or height"
                    break
                spot_centers.append(float(values[:, 0].mean()))
                spot_heights.append(float(values[:, 1].mean()))
                spot_sds.append(float(values[:, 0].std(ddof=1)) if len(values) > 1 else np.nan)
                spot_counts.append(len(values))
            if reason is not None:
                excluded[spot] = reason
                continue
            members.append(spot)
            centers.append(spot_centers)
            heights.append(spot_heights)
            repeat_sds.append(spot_sds)
            repeat_counts.append(spot_counts)
        if members:
            center_values = np.asarray(centers)
            output.append({
                "component_id": identity[0], "candidate_id": identity[1],
                "spots": tuple(members), "centers": center_values,
                "heights": np.asarray(heights), "excluded_spots": excluded,
                "center_sd": (center_values.std(axis=0, ddof=1) if len(members) > 1
                              else np.asarray(repeat_sds[0])),
                "sd_unit": "SPOT" if len(members) > 1 else "repeat",
                "sd_counts": ([len(members)] * len(voltages) if len(members) > 1
                              else repeat_counts[0]),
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
            "label": f"Peak {index + 1}", "spots": group["spots"], "centers": centers,
            "relative_spots": group["spots"] if has_reference else (),
            "relative_centers": (centers - centers[:, zero[0], None] if has_reference
                                 else np.empty((0, len(voltages)))),
        })
    return series


def _draw_center_mean(axis, voltages, group, *, index, relative=False):
    style = plotting.component_style(index)
    values = group["centers"]
    mean = values.mean(axis=0)
    zero = np.flatnonzero(voltages == 0.0)
    has_reference = relative and zero.size == 1
    if has_reference:
        mean = (values - values[:, zero[0], None]).mean(axis=0)
    axis.plot(voltages, mean, "o", color=style["color"], ms=5,
              markevery=[i for i in range(len(voltages)) if not has_reference or i != zero[0]],
              label=f"Peak {index + 1} · n={len(values)}",
              gid="mean-relative-shift" if relative else "mean-absolute-center", zorder=3)
    if has_reference:
        axis.plot([0.0], [0.0], "o", color=style["color"], ms=5,
                  gid="reference-relative-shift", zorder=4)
    valid_sd = np.isfinite(group["center_sd"])
    if np.any(valid_sd):
        axis.errorbar(voltages[valid_sd], mean[valid_sd], yerr=group["center_sd"][valid_sd],
                      fmt="none", color=style["color"], capsize=2, lw=0.8)
    if zero.size == 1 and np.any(voltages != 0.0):
        reference = mean[zero[0]]
        slope = float(np.dot(voltages, mean - reference) / np.dot(voltages, voltages))
        axis.plot(voltages, reference + slope * voltages, color=style["color"], lw=1.2,
                  label=f"OLS Peak {index + 1} (0 V fixed): {slope:.3g} {plotting.CM_INV}/V",
                  gid="zero-anchored-ols")


@plotting._serialized_matplotlib
def build_voltage_mean_summary(result: AnalysisResult, region_id: str) -> Figure:
    """Average stored curves and per-SPOT changes; never refit an averaged spectrum."""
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
    component_groups = (component_mean_groups(fits, spots, voltages)
                        if rows and len(identities) == 1 else [])
    panel_count = 3 + max(1, len(component_groups))
    nrows = (panel_count + 1) // 2
    figure, axes = plotting._subplots(
        nrows, 2, figsize=(11.8, 3.4 * nrows + 2.2), constrained_layout=True,
    )
    active_axes = list(axes.flat)[:panel_count]
    stack, absolute, *relative_axes, deviation = active_axes
    try:
        for axis in list(axes.flat)[panel_count:]:
            axis.set_axis_off()
        for axis in relative_axes[1:]:
            axis.sharey(relative_axes[0])
        if not rows or len(identities) != 1:
            for axis in axes.flat:
                axis.set_axis_off()
            reason = ("incompatible cohort or model identities" if rows else
                      "; ".join(f"{row['voltage']:g} V: {row['reason']}" for row in view["rows"])
                      or "no eligible voltage sets")
            stack.text(0.5, 0.5, "Overall mean unavailable\n" + reason,
                       ha="center", va="center", transform=stack.transAxes, wrap=True)
            return figure

        series = component_center_series(component_groups, voltages)
        colors = ListedColormap(plotting.plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(voltages))))
        if len(voltages) > 1:
            boundaries = np.r_[voltages[0] - (voltages[1] - voltages[0]) / 2,
                               (voltages[:-1] + voltages[1:]) / 2,
                               voltages[-1] + (voltages[-1] - voltages[-2]) / 2]
        else:
            boundaries = np.array([voltages[0] - 0.5, voltages[0] + 0.5])
        norm = BoundaryNorm(boundaries, colors.N)
        offset_step = max(float(np.ptp(row["mean_observed"])) for row in rows) * 0.35
        for index, row in enumerate(rows):
            offset = index * offset_step
            color = colors(norm(row["voltage"]))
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
        figure.colorbar(ScalarMappable(norm=norm, cmap=colors), ax=stack,
                        boundaries=boundaries, values=voltages, ticks=voltages,
                        spacing="uniform", drawedges=True,
                        fraction=0.046, pad=0.04, label="Voltage (V)")

        for component_index, (component_group, item) in enumerate(zip(component_groups, series)):
            _draw_center_mean(absolute, voltages, component_group, index=component_index)
            if np.any(np.isfinite(component_group["center_sd"])):
                deviation.plot(
                    voltages, component_group["center_sd"], "o",
                    color=plotting.component_style(component_index)["color"],
                    label=f"Peak {component_index + 1} · {component_group['sd_unit']} SD",
                    gid="absolute-center-sd",
                )
            if item["relative_spots"]:
                _draw_center_mean(relative_axes[component_index], voltages, component_group,
                                  index=component_index, relative=True)
        absolute.set(title="(b) Absolute peak centers", xlabel="Voltage (V)",
                     ylabel=f"Peak center ({plotting.CM_INV})")
        deviation.set(title=f"({chr(ord('c') + len(relative_axes))}) Peak center SD by voltage",
                      xlabel="Voltage (V)", ylabel=f"Sample SD ({plotting.CM_INV})",
                      ylim=(0, None))
        if not deviation.has_data():
            deviation.text(0.5, 0.5, "SD unavailable: fewer than two SPOTs or within-SPOT repeats",
                           ha="center", va="center", transform=deviation.transAxes, wrap=True)
        for index, axis in enumerate(relative_axes):
            label = f"Peak {index + 1}"
            axis.set(title=f"({chr(ord('c') + index)}) {label} relative to its own 0 V",
                     xlabel="Voltage (V)", ylabel=f"Relative peak ({plotting.CM_INV})")
        absolute.ticklabel_format(axis="y", style="plain", useOffset=False)
        if not component_groups:
            for axis in (absolute, *relative_axes):
                axis.text(0.5, 0.5, "No stable component identity across potentials",
                          ha="center", va="center", transform=axis.transAxes, wrap=True)
        elif not np.any(voltages == 0.0):
            for axis in relative_axes:
                axis.text(0.5, 0.5, "Relative centers unavailable:\nno observation at 0 V",
                          ha="center", va="center", transform=axis.transAxes, wrap=True)

        for axis in axes.flat:
            axis.grid(False, which="both")
            plotting._legend_unique(axis, fontsize=7)
        notes = [
            f"Equal-weight SPOT mean: n={len(spots)} · repeats averaged within SPOT"
            " · n counts measurement spots, not independent electrodes",
            "Relative panels: each peak minus its own 0 V center within each SPOT, then average; shared y scale aligns zero levels",
            "All bars: original peak-center sample SD at each voltage, including 0 V; not SD of relative differences",
            "SD: between SPOT means when multiple SPOTs; within-SPOT repeats when one SPOT; fewer than two values: unavailable",
            "Repeat SD describes repeatability, SPOT SD describes spatial spread; neither is SE, CI or fit uncertainty",
            "(a): fixed scale per SPOT = mean of sampled total-fit maxima over potentials, repeats first; native grids, no interpolation/refit",
            "OLS: intercept fixed to each peak's observed 0 V mean (relative: zero); unavailable without exact 0 V",
            "OLS is diagnostic only, not registered GLS or a significance test · reference electrode not specified here",
            "Peaks numbered by median stored center; candidate + component IDs matched, fixed membership per peak",
        ]
        for index, group in enumerate(component_groups):
            if group["sd_unit"] == "repeat":
                notes.append(f"Peak {index + 1} repeat counts by voltage: " + ", ".join(
                    f"{v:g} V: {n}" for v, n in zip(voltages, group["sd_counts"])))
        for item in series:
            omitted = set(item["spots"]) - set(item["relative_spots"])
            if omitted:
                notes.append(f"{item['label']} relative omitted: {', '.join(sorted(omitted))} (no own-peak reference at 0 V)")
        if view["excluded_spots"]:
            notes.append("Excluded: " + "; ".join(
                f"{spot} ({reason})" for spot, reason in view["excluded_spots"].items()))
        refused = [row for row in view["rows"] if row["reason"] is not None]
        if refused:
            notes.append("Not averaged: " + "; ".join(
                f"{row['voltage']:g} V ({row['reason']})" for row in refused))
        region = next(item for item in result.region_results if item.region.region_id == region_id)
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
        metal, compound, _model = next(iter(identities))
        cohort = " · ".join(str(value) for value in (metal, compound) if value)
        figure.suptitle(f"{cohort + ' · ' if cohort else ''}{region_id} · Overall SPOT mean · n={len(spots)}")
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
