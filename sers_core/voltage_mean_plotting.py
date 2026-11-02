"""Display-only voltage summaries with equal weight for each eligible SPOT."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import plotting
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
        members, centers, heights = [], [], []
        excluded = {}
        for spot in spots:
            spot_centers, spot_heights = [], []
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
            if reason is not None:
                excluded[spot] = reason
                continue
            members.append(spot)
            centers.append(spot_centers)
            heights.append(spot_heights)
        if members:
            output.append({
                "component_id": identity[0], "candidate_id": identity[1],
                "spots": tuple(members), "centers": np.asarray(centers),
                "heights": np.asarray(heights), "excluded_spots": excluded,
            })
    return sorted(output, key=lambda group: (
        float(np.median(group["centers"])), group["candidate_id"], group["component_id"],
    ))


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
    figure, axes = plotting._subplots(2, 2, figsize=(9.4, 8.0), constrained_layout=True)
    stack, shift, height, quality = axes.flat
    try:
        identities = {(fit.metal_group, fit.compound, fit.model_family) for fit in fits}
        if not rows or len(identities) != 1:
            for axis in axes.flat:
                axis.set_axis_off()
            reason = ("incompatible cohort or model identities" if rows else
                      "; ".join(f"{row['voltage']:g} V: {row['reason']}" for row in view["rows"])
                      or "no eligible voltage sets")
            stack.text(0.5, 0.5, "Overall mean unavailable\n" + reason,
                       ha="center", va="center", transform=stack.transAxes, wrap=True)
            return figure

        voltages = np.asarray([row["voltage"] for row in rows])
        component_groups = component_mean_groups(fits, spots, voltages)
        groups = [[
            [fit for fit in fits if plotting._fit_spot_identity(fit) == spot
             and float(fit.voltage) == voltage]
            for voltage in voltages
        ] for spot in spots]
        colors = ListedColormap(plotting.plt.get_cmap("viridis")(np.linspace(0.0, 0.85, 256)))
        norm = Normalize(float(voltages.min()), float(voltages.max()))
        offset_step = max(float(np.ptp(row["mean_observed"])) for row in rows) * 0.35
        for index, row in enumerate(rows):
            offset = index * offset_step
            color = colors(norm(row["voltage"]))
            x = row["x"]
            if row["spot_sd"] is not None:
                stack.fill_between(
                    x, row["mean_observed"] - row["spot_sd"] + offset,
                    row["mean_observed"] + row["spot_sd"] + offset,
                    color=color, alpha=0.16, lw=0,
                )
            stack.plot(x, row["mean_observed"] + offset, color=color, lw=0.8,
                       gid="mean-observed")
            stack.plot(x, row["mean_fitted"] + offset, color=color, lw=1.3, ls="--",
                       gid="mean-fitted")
        stack.set(title="SPOT mean overlay + mean fit",
                  xlabel=f"Raman shift ({plotting.CM_INV})",
                  ylabel="Relative intensity + offset")
        stack.legend(handles=(
            Line2D([], [], color="#334155", lw=0.8, label="mean observed"),
            Line2D([], [], color="#334155", lw=1.3, ls="--", label="mean fit (no refit)"),
        ), fontsize=7)
        figure.colorbar(ScalarMappable(norm=norm, cmap=colors), ax=stack,
                        fraction=0.046, pad=0.04, label="Voltage (V)")

        reference = int(np.argmin(np.abs(voltages)))
        for component_index, component_group in enumerate(component_groups):
            centers = component_group["centers"]
            component_spots = component_group["spots"]
            shifts = centers - centers[:, reference, None]
            mean_shifts = shifts.mean(axis=0)
            style = plotting.component_style(component_index)
            label = (f"G{component_index + 1} · {np.median(centers):.1f} {plotting.CM_INV}"
                     f" · n={len(component_spots)}")
            shift.plot(voltages, mean_shifts, "o", color=style["color"],
                       label=label, gid="mean-relative-shift")
            if len(component_spots) > 1:
                shift.errorbar(voltages, mean_shifts, yerr=shifts.std(axis=0, ddof=1),
                               fmt="none", color=style["color"], capsize=2, lw=0.8)
            plotting._plot_shift_trend(
                shift, voltages, mean_shifts, color=style["color"], label=f"G{component_index + 1}",
            )
            heights = component_group["heights"] / np.asarray([
                view["spot_scales"][spot] for spot in component_spots
            ])[:, None]
            height.plot(voltages, heights.mean(axis=0), marker="o", color=style["color"],
                        ls=style["ls"], label=label, gid="mean-relative-height")
        shift.axhline(0.0, color="gray", lw=0.8, ls=":")
        shift.set(title="Mean relative peak shift (±1 SD)", xlabel="Voltage (V)",
                  ylabel=f"Δ center ({plotting.CM_INV})")
        height.set(title="Mean relative peak height", xlabel="Voltage (V)",
                   ylabel="Height / SPOT mean fitted peak")
        if not component_groups:
            for axis in (shift, height):
                axis.text(0.5, 0.5, "No stable component identity across potentials",
                          ha="center", va="center", transform=axis.transAxes, wrap=True)

        per_spot_chi = np.asarray([
            [np.mean(np.asarray([plotting._fit_chi_square(fit) for fit in group], dtype=float))
             for group in spot_groups] for spot_groups in groups
        ])
        mean_chi = per_spot_chi.mean(axis=0)
        quality.plot(voltages, mean_chi, "o-", color=plotting.COMPONENT_COLORS[0],
                     label="Equal-weight SPOT mean", gid="mean-chi-square")
        quality.set(title="Fit quality · mean χ²", xlabel="Voltage (V)", ylabel="Mean χ²")
        unavailable = int(np.count_nonzero(~np.isfinite(mean_chi)))
        if unavailable:
            quality.text(0.04, 0.95, f"χ² unavailable: {unavailable}",
                         transform=quality.transAxes, va="top", fontsize=7)
        for axis in axes.flat:
            axis.grid(color="#d9e2ec", lw=0.65, alpha=0.75)
            plotting._legend_unique(axis, fontsize=7)
        if component_groups:
            for axis in (shift, height):
                legend = axis.get_legend()
                columns = 2 if axis is shift else 1
                legend_rows = (len(legend.get_texts()) + columns - 1) // columns
                axis.legend(
                    legend.legend_handles, [text.get_text() for text in legend.get_texts()],
                    fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.02),
                    ncol=columns, borderaxespad=0.0, columnspacing=0.8, handlelength=1.3,
                )
                axis.set_title(axis.get_title(), pad=14 + 11 * legend_rows)
        notes = [
            f"Equal-weight SPOT mean: n={len(spots)} · repeats averaged within SPOT"
            f" · reference {voltages[reference]:g} V per SPOT",
            "Spectra and heights ÷ each SPOT's mean fitted peak; native grids, no interpolation or refit",
            "Shading/bars: between-SPOT sample SD, not SE"
            + "; SD unavailable for groups with one SPOT"
            + " · lines: descriptive OLS, free intercept, no clipping",
            "Mean of per-record χ² = Σ[(observed − fit)/σ]² using stored fit σ; not reduced or χ² of the mean spectrum",
        ]
        notes.append("Groups match stored candidate + component IDs at every potential/repeat; fixed SPOT membership")
        for index, group in enumerate(component_groups):
            notes.append(
                f"G{index + 1} · n={len(group['spots'])} · SPOTs {', '.join(group['spots'])}"
            )
        if view["excluded_spots"]:
            notes.append("Excluded: " + "; ".join(
                f"{spot} ({reason})" for spot, reason in view["excluded_spots"].items()))
        refused = [row for row in view["rows"] if row["reason"] is not None]
        if refused:
            notes.append("Not averaged: " + "; ".join(
                f"{row['voltage']:g} V ({row['reason']})" for row in refused))
        figure.suptitle(f"{region_id} · Overall SPOT mean · n={len(spots)}")
        footer = "\n".join(notes)
        figure.text(0.06, 0.015, footer, fontsize=7, color="#475569", va="bottom")
        bottom = 0.025 * len(notes) + 0.025
        figure.get_layout_engine().set(rect=(0.01, bottom, 0.98, 0.95 - bottom),
                                       h_pad=0.08, w_pad=0.08)
        return figure
    except BaseException:
        plotting.plt.close(figure)
        raise
