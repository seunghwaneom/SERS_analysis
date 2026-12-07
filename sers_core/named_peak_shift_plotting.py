"""Relative wavenumber change of every named peak of a region, on one set of axes.

Display only. It reads the stored per-SPOT fitted centres that the centre-vs-potential
summary already exposes (applied-potential fits only, so an open-circuit/OCV record can
never be mistaken for the 0 V reference) and refits nothing. Each SPOT is referenced to
its own centre at an *applied* 0 V record; a SPOT without one is left out and reported,
never re-referenced to the nearest potential.
"""
from __future__ import annotations

from typing import Any
from collections.abc import Mapping

import numpy as np
from matplotlib.figure import Figure

from . import plotting
from .types import AnalysisResult, RegionAnalysisResult

CM_INV = plotting.CM_INV


@plotting._serialized_matplotlib
def build_named_peak_comparison_figure(
    results: Mapping[str, AnalysisResult], labels: Mapping[str, str],
) -> Figure:
    """Overlay explicitly named components across regions, keeping cohorts separate."""
    from .comparison_plotting import _figure_context

    with _figure_context():
        figure, axis = plotting._subplots(figsize=(10.5, 6.4), constrained_layout=True)
        unavailable = []
        count = 0
        for cohort_id, result in results.items():
            for region in result.region_results:
                summary = named_peak_shift_summary(region, result)
                for peak in summary["peaks"]:
                    name = region.final_decision.peak_name(peak["component_id"])
                    if not name:
                        continue
                    label = f"{labels.get(cohort_id, cohort_id)} / {region.region.region_id} / {name}"
                    if not peak["voltages"].size:
                        unavailable.append(f"{label}: applied 0 V unavailable")
                        continue
                    color = plotting.component_style(count)["color"]
                    line = axis.errorbar(
                        peak["voltages"], peak["mean_shift"],
                        yerr=peak["shift_sd"] if np.any(np.isfinite(peak["shift_sd"])) else None,
                        fmt="o", color=color, capsize=3, label=label,
                    )
                    line.lines[0].set_gid("named-peak-comparison")
                    count += 1
                    if peak["spots_without_zero_v"]:
                        unavailable.append(
                            f"{label}: no applied 0 V for {', '.join(peak['spots_without_zero_v'])}"
                        )
        axis.set_xlabel("Applied potential (V)")
        axis.set_ylabel(f"Shift from each SPOT's applied 0 V ({CM_INV})")
        axis.axhline(0, color="#cbd5e1", linewidth=0.7)
        if count:
            axis.legend(fontsize=8, frameon=False, loc="best")
        else:
            axis.text(0.5, 0.5, "No named peaks with an applied 0 V reference",
                      ha="center", transform=axis.transAxes)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title("Named peaks across regions and folders")
        note = (
            "Equal-SPOT mean of paired changes; error bars: between-SPOT sample SD, not CI.\n"
            "Each folder and stored component remains separate. OCV is not applied 0 V."
        )
        if unavailable:
            note += "\n" + "\n".join(unavailable)
        figure.text(0.02, 0.01, note, fontsize=8, va="bottom")
        figure.get_layout_engine().set(rect=(0, min(0.4, 0.1 + 0.025 * len(unavailable)), 1, 0.88))
        return figure


def named_peak_shift_summary(
    region_result: RegionAnalysisResult, result: AnalysisResult | None = None,
) -> dict[str, Any]:
    """Per named peak: per-SPOT and SPOT-mean centre change relative to applied 0 V."""
    from .fit_status import descriptive_final_fit_status

    decision = region_result.final_decision
    choice = decision.choice
    fits = tuple(
        fit for fit in region_result.fits
        if fit.success and fit.is_voltage_applied and np.isfinite(fit.voltage)
        and fit.model_family == choice.family
        and (fit.fit_strategy == "global_voltage_set" or not region_result.voltage_matrices)
    )
    assessment = next((item for item in region_result.recommendation.assessments
                       if item.choice == choice), None)
    status = descriptive_final_fit_status(
        fits, assessment, region_result.recommendation.recommendation,
    )
    identities = sorted({
        (component.candidate_id, component.component_id)
        for fit in fits for component in fit.components
    })
    peaks: list[dict[str, Any]] = []
    for index, (candidate_id, component_id) in enumerate(identities):
        spots: list[dict[str, Any]] = []
        without_zero: list[str] = []
        for spot_id in sorted({plotting._fit_spot_identity(fit) for fit in fits}):
            grouped: dict[float, list[float]] = {}
            ambiguous = False
            for fit in fits:
                if plotting._fit_spot_identity(fit) != spot_id:
                    continue
                components = [component for component in fit.components
                              if (component.candidate_id, component.component_id)
                              == (candidate_id, component_id)]
                if len(components) != 1 or not np.isfinite(components[0].center_cm1):
                    ambiguous = True
                    break
                grouped.setdefault(float(fit.voltage), []).append(float(components[0].center_cm1))
            if ambiguous:
                continue
            means = {voltage: float(np.mean(values)) for voltage, values in grouped.items()}
            if 0.0 not in means:
                if means:
                    without_zero.append(spot_id)
                continue
            voltages = np.asarray(sorted(means), dtype=float)
            shifts = np.asarray([means[v] - means[0.0] for v in voltages], dtype=float)
            spots.append({"spot_id": spot_id, "voltages": voltages, "shifts": shifts})
        common = sorted(set.intersection(*(set(map(float, s["voltages"])) for s in spots))) if spots else []
        mean = np.asarray([np.mean([s["shifts"][list(s["voltages"]).index(v)] for s in spots])
                           for v in common], dtype=float)
        sd = np.asarray([np.std([s["shifts"][list(s["voltages"]).index(v)] for s in spots], ddof=1)
                         if len(spots) > 1 else np.nan for v in common], dtype=float)
        peaks.append({
            "candidate_id": candidate_id, "component_id": component_id,
            "label": decision.peak_name(component_id) or f"Peak {index + 1}",
            "spots": spots, "spots_without_zero_v": without_zero,
            "voltages": np.asarray(common, dtype=float), "mean_shift": mean, "shift_sd": sd,
        })
    return {"region_id": region_result.region.region_id, "model": plotting._model_label(region_result),
            "center_quantification": status.center_quantification,
            "reference": "applied 0 V", "peaks": peaks, "display_only": True}


@plotting._serialized_matplotlib
def build_named_peak_relative_shift_figure(
    region_result: RegionAnalysisResult, *, result: AnalysisResult | None = None,
    style: Any = None,
) -> Figure:
    """All named peaks of the region: Δ centre (cm⁻¹) versus applied potential, one axis."""
    visual = plotting._scientific_style(style)
    summary = named_peak_shift_summary(region_result, result)
    withheld = summary["center_quantification"] != "allowed"
    figure, axis = plotting._subplots(figsize=(8.4, 5.6), constrained_layout=True)
    try:
        plotted = 0
        skipped: list[str] = []
        for index, peak in enumerate(summary["peaks"]):
            style_index = plotting.component_style(index)
            color = style_index["color"]
            if not peak["voltages"].size:
                skipped.append(peak["label"])
                continue
            for spot in peak["spots"]:
                axis.plot(spot["voltages"], spot["shifts"], marker=".", linestyle="None",
                          color=color, alpha=0.35, markersize=5, label="_nolegend_")
            has_sd = bool(np.any(np.isfinite(peak["shift_sd"])))
            container = axis.errorbar(
                peak["voltages"], peak["mean_shift"], yerr=peak["shift_sd"] if has_sd else None,
                fmt="o-", color=color, markeredgecolor=visual.text, lw=1.4, markersize=6,
                capsize=3, label=f"{style_index['label']} · {peak['label']}",
            )
            container.lines[0].set_gid("named-peak-shift")
            plotted += 1
        if plotted:
            axis.axhline(0.0, color="gray", lw=0.9, ls=":")
            axis.axvline(0.0, color="gray", lw=0.9, ls=":")
            axis.legend(fontsize=8, frameon=False, loc="best")
        else:
            axis.set_axis_off()
            axis.text(0.5, 0.5, "No named peak has an applied 0 V reference in this region",
                      ha="center", va="center", transform=axis.transAxes)
        axis.set_xlabel("Applied potential (V)")
        axis.set_ylabel(f"Δ centre vs applied 0 V ({CM_INV})")
        axis.grid(True, color=visual.grid, alpha=visual.grid_alpha, linestyle=":")
        notes = ["Reference: each SPOT's centre at its own applied 0 V record (OCV is not 0 V)",
                 "Points: SPOT-mean Δ ± between-SPOT SD (common potentials); faint dots: single SPOTs"]
        missing = sorted({s for peak in summary["peaks"] for s in peak["spots_without_zero_v"]})
        if missing:
            notes.append("No applied 0 V, left out: " + ", ".join(missing))
        if skipped:
            notes.append("No Δ available: " + "; ".join(skipped))
        if withheld:
            notes.append("Centres withheld for this model: descriptive only, not a conclusion")
        figure.text(0.01, 0.005, "\n".join(notes), fontsize=7.2, va="bottom",
                    color=visual.error if withheld else visual.muted_text)
        figure.get_layout_engine().set(rect=(0.01, 0.06 + 0.02 * len(notes), 0.98, 0.92 - 0.02 * len(notes)))
        figure.suptitle(f"Relative peak shift vs applied 0 V · {summary['region_id']} · {summary['model']}",
                        fontsize=visual.title_size, weight="bold",
                        color=visual.error if withheld else visual.text)
        plotting._style_scientific_figure(figure, visual)
        return figure
    except BaseException:
        figure.clear()
        raise
