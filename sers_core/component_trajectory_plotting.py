"""Compact descriptive trajectories of stored, identity-matched components."""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from . import plotting
from .types import AnalysisResult
from .voltage_mean_plotting import component_mean_groups


@plotting._serialized_matplotlib
def build_component_trajectories(result: AnalysisResult, region_id: str) -> Figure:
    """Show equal-SPOT trajectories without fitting or inferring molecular modes."""
    fits = [
        fit for (region, _), group in plotting.group_voltage_fits(result, global_only=True).items()
        if region == region_id for fit in group
    ]
    cohorts = {(fit.metal_group, fit.compound, fit.model_family) for fit in fits}
    spots = sorted({plotting._fit_spot_identity(fit) for fit in fits})
    voltages = np.asarray(sorted({float(fit.voltage) for fit in fits}))
    region = next(item for item in result.region_results if item.region.region_id == region_id)
    groups = component_mean_groups(
        fits, spots, voltages,
        single_component=region.final_decision.choice.component_count == 1,
    ) if len(cohorts) == 1 else []
    figure, axes = plotting._subplots(
        max(1, len(groups)), 2, squeeze=False,
        figsize=(10.6, 3.1 * max(1, len(groups)) + 1.3),
    )
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.17, top=0.80,
                           hspace=0.65, wspace=0.30)
    figure.suptitle("Component trajectories", fontsize=13, fontweight="bold")
    if not groups:
        for axis in axes.flat:
            axis.set_axis_off()
        message = ("Separate cohorts and model families before comparing trajectories."
                   if len(cohorts) > 1 else
                   "No identity-matched component spans the applied potentials.")
        axes[0, 0].text(0.0, 0.5, message, transform=axes[0, 0].transAxes, wrap=True)
        return figure

    zero = np.flatnonzero(voltages == 0.0)
    for axis in axes[1:, 1]:
        axis.sharey(axes[0, 1])
    excluded = []
    for index, group in enumerate(groups):
        centers = group["centers"]
        count = len(group["spots"])
        color = plotting.component_style(index)["color"]
        excluded.append(len(spots) - count)
        for column, axis in enumerate(axes[index]):
            relative = column == 1
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlabel("Potential (V)")
            axis.set_ylabel(
                f"Shift from 0 V ({plotting.CM_INV})" if relative
                else f"Center ({plotting.CM_INV})"
            )
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.set_title(
                f"P{index + 1} · {'Change from 0 V' if relative else 'Absolute center'}"
                f" · {count} SPOT{'s' if count != 1 else ''}",
                fontsize=10, loc="left",
            )
            if relative and zero.size != 1:
                axis.text(0.5, 0.5, "0 V reference unavailable", ha="center",
                          transform=axis.transAxes)
                continue
            values = centers - centers[:, zero[0], None] if relative else centers
            for spot, values_row in zip(group["spots"], values):
                axis.plot(voltages, values_row, "o", color="#94a3b8",
                          ms=2.5, alpha=0.75,
                          gid=f"trajectory-{spot}")
            mean = values.mean(axis=0)
            mask = voltages != 0.0 if relative else np.ones(len(voltages), dtype=bool)
            axis.plot(voltages[mask], mean[mask], "o", color=color, ms=5,
                      gid="trajectory-mean", zorder=3)
            if count > 1:
                # Spread of paired SPOT changes, not the SD of absolute centers.
                sd = values.std(axis=0, ddof=1)
                axis.errorbar(voltages[mask], mean[mask], yerr=sd[mask], fmt="none",
                              color=color, lw=1.0, capsize=2.5, zorder=3)
            else:
                axis.text(0.02, 0.04, "Between-SPOT SD unavailable",
                          transform=axis.transAxes, fontsize=8)
            if relative:
                axis.axhline(0.0, color="#cbd5e1", lw=0.6, zorder=0)
                axis.plot([0.0], [0.0], "o", mfc=color, mec=color, ms=5,
                          gid="trajectory-reference", zorder=4)
            axis.margins(x=0.08, y=0.2)
    note = (
        "Gray dots: individual SPOT means; color: equal-SPOT mean ± sample SD (not CI).\n"
        "Changes use each SPOT's own 0 V and a shared shift scale; the 0 V shift is reference-defined zero. "
        "No regression.\n"
        "Stored fitted components, not assigned modes. Descriptive only; "
        "potential/time effects are not separated."
    )
    if any(excluded):
        note += "\nIncomplete/ambiguous SPOTs excluded per component: " + ", ".join(
            f"P{i + 1}: {number}" for i, number in enumerate(excluded)
        )
    figure.text(0.09, 0.025, note, fontsize=8, va="bottom", linespacing=1.5)
    return figure
