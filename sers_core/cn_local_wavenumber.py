"""Read-only CN local wavenumber estimates from assigned stored fit centres.

Coefficients are the user's fixed 2026-11-10 protocol, not fitted parameters.
These estimates are neither observed peaks nor calibrated surface local modes.
"""
from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .center_permissions import _spot_sweep
from .comparison_plotting import (
    PALETTE, PeakKey, _figure_context, _region_peak_keys, _selected_fits,
    _selected_fit_warnings, comparison_peak_aliases,
)
from .comparison_response_plotting import _ols
from .display_formatting import voltage_axis_limits, voltage_domain
from .types import AnalysisResult
from .plotting import _fit_spot_identity


PROTOCOL = "CN-local-inphase-repeat-SD-zero-reference-user-2026-11-10"
METHODS = {
    "PhCN": {"ratio": 0.95831, "formula": "0.95831 * CN"},
    "PhCCCN": {"ratio": 2227.8192620 / 2399.6078217,
               "local_calc_cm1": 2227.8192620, "in_phase_calc_cm1": 2399.6078217,
               "formula": "(2227.8192620 / 2399.6078217) * in-phase",
               "interpretation": "In-phase peak-based DFT-corrected CN local wavenumber estimate"},
    "CCPhCN": {"ratio": 0.95824, "formula": "0.95824 * CN"},
}


@dataclass(frozen=True)
class CNLocalSelection:
    molecule: str
    primary_peak: PeakKey | None  # CN, or highest-wavenumber in-phase for PhCCCN


def cn_peak_options(result: AnalysisResult | None) -> tuple[tuple[PeakKey, str], ...]:
    """All stored Regions are available; chemical roles are never inferred."""
    return tuple(
        ((region.region.region_id, candidate, component),
         f"Region {ri} · Peak {pi}"
         + (f" · {name}" if (name := region.final_decision.peak_name(component)) else ""))
        for ri, region in enumerate(getattr(result, "region_results", ()), start=1)
        for pi, (candidate, component) in enumerate(_region_peak_keys(region), start=1)
    )


def _role_centres(result, peak, role, excluded, warnings):
    region, fits, reason = _selected_fits(result, peak)
    warnings.extend(_selected_fit_warnings(region, fits))
    if reason:
        excluded.append(dict(role=role, reason=reason))
        return {}
    aliases = comparison_peak_aliases(region, peak)
    eligible = {id(fit) for fit in fits}
    for fit in region.fits:
        if id(fit) not in eligible:
            excluded.append(dict(role=role, record=str(fit.filepath),
                                 reason="not_eligible_applied_final_fit"))
    groups = defaultdict(list)
    for fit in fits:
        components = [c for c in fit.components if (c.candidate_id, c.component_id) in aliases]
        # A1/A2/A3 are repeat sweeps of spatial SPOT A, as in other summaries.
        spot = _fit_spot_identity(fit) if fit.spot_letter or fit.spot_folder else ""
        if len(components) != 1 or not np.isfinite(components[0].center_cm1) or not spot:
            excluded.append(dict(role=role, record=str(fit.filepath),
                                 reason="missing_SPOT_or_selected_component"))
            continue
        component = components[0]
        groups[spot, float(fit.voltage)].append(dict(
            record=str(fit.filepath), center_cm1=float(component.center_cm1),
            repeat_folder=fit.spot_folder,
            repeat_id=(_spot_sweep(str(fit.filepath), fit.spot_folder, fit.spot_letter)[1]
                       if fit.spot_folder and fit.spot_folder.strip() else None),
            candidate_id=component.candidate_id, component_id=component.component_id,
        ))
    return dict(groups)


def _summary(values, *, basis, spot_count, repeat_count):
    return dict(mean_cm1=float(np.mean(values)) if values else None,
                sd_cm1=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                sd_basis=basis, sample_count=len(values),
                spot_count=spot_count, repeat_count=repeat_count)


def _linear_fits(summary):
    """Descriptive, free-intercept OLS of equally weighted potential means."""
    fits = {}
    for kind in ("absolute", "relative"):
        rows = [r for r in summary if r["kind"] == kind and r["mean_cm1"] is not None
                and np.isfinite(r["potential_v"]) and np.isfinite(r["mean_cm1"])]
        x = [r["potential_v"] for r in rows]
        fit = _ols(x, [r["mean_cm1"] for r in rows])
        fits[kind] = dict(
            potential_count=len(set(x)),
            potential_range_v=list(voltage_domain(x)) if x else None,
            **(fit if fit is not None else {"unavailable": "fewer_than_three_distinct_potentials"}),
        )
    return fits


def _series_linear_fits(item):
    """Keep the mean-response OLS; describe scatter of SPOT/repeat slopes."""
    fits = _linear_fits(item["summary"])
    basis = item.get("sd_basis")
    groups = defaultdict(list)
    for row in item.get("repeats" if basis == "repeat_sweep" else "spots", []):
        if basis == "repeat_sweep" and row["repeat_id"] is None:
            continue  # An unknown sweep cannot be an independent SD sample.
        identity = (row["spot"], row["repeat_id"] if basis == "repeat_sweep" else None)
        groups[identity].append(row)
    samples = {kind: [] for kind in fits}
    for (spot, repeat_id), rows in groups.items():
        summary = [dict(kind=kind, potential_v=row["potential_v"], mean_cm1=row[field])
                   for kind, field in (("absolute", "estimated_cm1"), ("relative", "shift_cm1"))
                   for row in rows]
        for kind, fit in _linear_fits(summary).items():
            samples[kind].append(dict(spot=spot, repeat_id=repeat_id, **fit))
    for kind, fit in fits.items():
        slopes = [sample["slope_cm1_per_v"] for sample in samples[kind]
                  if "slope_cm1_per_v" in sample]
        fit.update(slope_sd_cm1_per_v=float(np.std(slopes, ddof=1)) if len(slopes) > 1 else None,
                   slope_sd_basis=basis, slope_sd_count=len(slopes), sample_fits=samples[kind])
        if len(slopes) < 2:
            fit["slope_sd_unavailable"] = "fewer_than_two_estimable_SPOT_or_repeat_slopes"
    return fits


def compute_cn_local_correction(
    results: Mapping[str, AnalysisResult], selections: Mapping[str, CNLocalSelection], *,
    labels: Mapping[str, str] | None = None, unavailable: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Transform one assigned mode; preserve SPOT/repeat own-zero covariance.

    Use spatial SD for datasets with multiple eligible physical SPOTs. With one
    SPOT, use sample SD across stored repeat sweeps, paired with their own 0 V.
    The basis is fixed per dataset, not switched at individual potentials.
    """
    series = []
    for dataset, selection in selections.items():
        if selection.molecule not in METHODS:
            raise ValueError(f"Unknown CN correction method: {selection.molecule}")
        item = dict(dataset=dataset, label=(labels or {}).get(dataset, dataset),
                    molecule=selection.molecule, method=dict(METHODS[selection.molecule]),
                    primary_peak=selection.primary_peak,
                    input_role="highest-wavenumber in-phase" if selection.molecule == "PhCCCN" else "CN",
                    spots=[], repeats=[], summary=[], excluded=[], warnings=[])
        series.append(item)
        if dataset in (unavailable or {}):
            item["excluded"].append(dict(reason=unavailable[dataset]))
            continue
        primary = _role_centres(results.get(dataset), selection.primary_peak,
                                item["input_role"], item["excluded"], item["warnings"])
        ratio = METHODS[selection.molecule]["ratio"]
        for (spot, voltage), records in sorted(primary.items()):
            by_repeat = defaultdict(list)
            # One source cannot become two independent observations on replay.
            by_record = defaultdict(list)
            for record in records:
                by_record[record["record"]].append(record)
            unique_records = []
            for source, duplicates in by_record.items():
                if any(r != duplicates[0] for r in duplicates[1:]):
                    item["excluded"].append(dict(spot=spot, potential_v=voltage, record=source,
                                                reason="ambiguous_duplicate_source_record"))
                else:
                    unique_records.append(duplicates[0])
            if not unique_records:
                continue
            for record in unique_records:
                by_repeat[record["repeat_id"]].append(record)
            repeats = []
            for repeat_id, sources in by_repeat.items():
                raw = float(np.mean([r["center_cm1"] for r in sources]))
                repeats.append(dict(spot=spot, repeat_id=repeat_id,
                    repeat_folder=sources[0]["repeat_folder"], potential_v=voltage,
                    primary_cm1=raw, estimated_cm1=ratio * raw, records=sources,
                    zero_cm1=None, shift_cm1=None, relative_unavailable=None))
            item["repeats"].extend(repeats)
            raw = float(np.mean([r["primary_cm1"] for r in repeats]))
            item["spots"].append(dict(spot=spot, potential_v=voltage,
                primary_cm1=raw, estimated_cm1=ratio * raw,
                primary_sources=dict(mean_cm1=raw, record_count=len(unique_records),
                    repeat_count=sum(r["repeat_id"] is not None for r in repeats), records=unique_records),
                zero_cm1=None, relative_estimated_cm1=None, shift_cm1=None,
                relative_repeat_count=0, relative_unavailable=None))
        basis = "repeat_sweep" if len({row["spot"] for row in item["spots"]}) == 1 else "spatial_spot"
        item["sd_basis"] = basis
        if basis == "spatial_spot":
            # Preserve the existing within-SPOT source mean when repeat folders
            # contain unequal numbers of records; SPOTs still get equal weight.
            for row in item["spots"]:
                source = row["primary_sources"]
                raw = float(np.mean([r["center_cm1"] for r in source["records"]]))
                source["mean_cm1"] = row["primary_cm1"] = raw
                row["estimated_cm1"] = ratio * raw
        repeat_zeros = {(r["spot"], r["repeat_id"]): r["estimated_cm1"]
                        for r in item["repeats"] if r["potential_v"] == 0 and r["repeat_id"] is not None}
        for row in item["repeats"]:
            zero = repeat_zeros.get((row["spot"], row["repeat_id"]))
            row["zero_cm1"] = zero
            if row["repeat_id"] is None:
                row["relative_unavailable"] = "missing_stored_repeat_identity"
            elif zero is None:
                row["relative_unavailable"] = "missing_own_repeat_measured_exact_0V"
            else:
                row["shift_cm1"] = row["estimated_cm1"] - zero
        zeros = {row["spot"]: row["estimated_cm1"] for row in item["spots"] if row["potential_v"] == 0.0}
        for row in item["spots"]:
            paired_repeats = [r for r in item["repeats"] if r["spot"] == row["spot"]
                              and r["potential_v"] == row["potential_v"] and r["shift_cm1"] is not None]
            row["relative_repeat_count"] = len(paired_repeats)
            if basis == "repeat_sweep":
                if paired_repeats:
                    row["zero_cm1"] = float(np.mean([r["zero_cm1"] for r in paired_repeats]))
                    row["relative_estimated_cm1"] = float(np.mean([r["estimated_cm1"] for r in paired_repeats]))
                    row["shift_cm1"] = float(np.mean([r["shift_cm1"] for r in paired_repeats]))
                else:
                    row["relative_unavailable"] = "no_repeat_with_own_measured_exact_0V"
                continue
            zero = zeros.get(row["spot"])
            row["zero_cm1"] = zero
            if zero is None:
                row["relative_unavailable"] = "missing_own_SPOT_measured_exact_0V"
            else:
                row["relative_estimated_cm1"] = row["estimated_cm1"]
                row["shift_cm1"] = row["estimated_cm1"] - zero
        for voltage in sorted({row["potential_v"] for row in item["spots"]}):
            rows = [row for row in item["spots"] if row["potential_v"] == voltage]
            for kind, field in (("absolute", "estimated_cm1"), ("relative", "shift_cm1")):
                available = [r for r in rows if r[field] is not None]
                repeats = [r for r in item["repeats"] if r["potential_v"] == voltage and r[field] is not None]
                units = repeats if basis == "repeat_sweep" else available
                values = [r[field] for r in units]
                summary = _summary(values, basis=basis, spot_count=len(available),
                                   repeat_count=sum(r["repeat_id"] is not None for r in repeats))
                # Unknown sweep identities cannot establish independent repeats.
                if basis == "repeat_sweep" and any(r["repeat_id"] is None for r in repeats):
                    summary.update(sd_cm1=None, sd_unavailable="missing_stored_repeat_identity")
                summary.update(display_sd_cm1=summary["sd_cm1"],
                               display_sd_kind="absolute_sd" if kind == "absolute" else "paired_shift_sd")
                if kind == "relative" and voltage == 0.0:
                    # Self-subtraction has zero paired-shift SD. Show the measured
                    # reference scatter separately, using the same eligible units.
                    reference = [r["estimated_cm1"] for r in units]
                    summary.update(display_sd_cm1=float(np.std(reference, ddof=1))
                                   if len(reference) > 1 else None,
                                   display_sd_kind="zero_reference_sd")
                item["summary"].append(dict(kind=kind, potential_v=voltage,
                    **summary))
        item["warnings"] = list(dict.fromkeys(item["warnings"]))
    for item in series:
        item["linear_fits"] = _series_linear_fits(item)
    return dict(schema_version=2, protocol=PROTOCOL, methods=METHODS,
        interpretation="DFT-derived empirical CN local wavenumber estimate; not an observed peak",
        calibration="User-supplied fixed coefficients; PhCCCN H-substituted free molecule PBE0-D4/def2-TZVPP",
        uncertainty="Sample SD (ddof=1) across equally weighted spatial SPOTs; for datasets with one physical SPOT, across repeat sweeps (A1/A2/A3). Not SE; coefficient/model/fit uncertainty excluded; n<2 SD unavailable",
        relative_zero_display="At exact measured 0 V, the relative plot shows the corrected reference measurement SD about zero (display_sd_kind=zero_reference_sd). Paired self-subtraction SD remains zero in sd_cm1; this bar is reference scatter, not uncertainty of the zero shift. Other error bars use sd_cm1 unchanged",
        aggregation="Use only the assigned CN or PhCCCN highest-wavenumber in-phase peak. Multiple-SPOT datasets: average eligible source records within SPOT/potential, transform by fixed ratio, subtract own SPOT exact measured 0 V, then equal-SPOT mean/SD. Single-SPOT datasets: average records within each stored repeat sweep/potential, transform by fixed ratio, then mean/SD across repeats; relative shifts pair each repeat with its own exact measured 0 V; repeats without zero are omitted only from relative results. SD basis is fixed per dataset",
        assumptions="Coefficients fixed across potential and metal; surface validity not established here",
        regression="Descriptive ordinary least squares of potential means, separately for each dataset and absolute/relative series. Equal weight per potential; free intercept; at least three distinct finite potentials; each series uses its full measured range. SD bars are not regression weights or slope uncertainty; not calibrated Stark-slope evidence",
        slope_uncertainty="Slope labels show the mean-response OLS slope ± sample SD (ddof=1) of spatial-SPOT slopes, or identified repeat-sweep slopes for a single-SPOT dataset. Each unit uses its own full measured range, free intercept and at least three distinct finite potentials. At least two estimable unit slopes are required for SD. This is between-unit slope scatter, not the standard error of the displayed regression; coefficient/model/fit uncertainty excluded. Labels are rounded to one decimal; evidence retains full precision",
        series=series)


def build_cn_local_figure(evidence: Mapping[str, Any], *, styles=None) -> Figure:
    """Shared voltage scale, mean ± SD, and descriptive OLS within measured ranges."""
    series = evidence["series"]
    molecules = [m for m in METHODS if any(item["molecule"] == m for item in series)]
    if not molecules:
        raise ValueError("Select at least one molecule and its stored peak roles.")
    with _figure_context():
        fig = Figure(figsize=(max(6.5, 4.2 * len(molecules)), 7.4), layout="constrained")
        axes = fig.subplots(2, len(molecules), sharex=True, sharey="row", squeeze=False)
        fig.suptitle("DFT-derived CN local wavenumber estimates", fontsize=14)
        annotations = []
        potentials = []
        linear_fits = {id(item): _series_linear_fits(item) for item in series}
        for col, molecule in enumerate(molecules):
            axes[0, col].set_title(molecule + (" · in-phase × 0.92841" if molecule == "PhCCCN" else ""))
            for row_index, kind in enumerate(("absolute", "relative")):
                ax = axes[row_index, col]
                populated = False
                slope_texts = []
                coordinates = []
                for index, item in enumerate(series):
                    if item["molecule"] != molecule:
                        continue
                    rows = [r for r in item["summary"] if r["kind"] == kind and r["mean_cm1"] is not None
                            and np.isfinite(r["potential_v"]) and np.isfinite(r["mean_cm1"])]
                    style = (styles or {}).get(item["dataset"], {})
                    color = style.get("color", PALETTE[index % len(PALETTE)])
                    marker = style.get("marker", "o")
                    # Missing SD is omitted, never drawn as zero uncertainty.
                    ax.plot([r["potential_v"] for r in rows], [r["mean_cm1"] for r in rows],
                            linestyle="none", marker=marker, color=color, markersize=5)
                    with_sd = [r for r in rows if r.get("display_sd_cm1", r["sd_cm1"]) is not None]
                    if with_sd:
                        ax.errorbar([r["potential_v"] for r in with_sd], [r["mean_cm1"] for r in with_sd],
                                    yerr=[r.get("display_sd_cm1", r["sd_cm1"]) for r in with_sd], fmt="none", color=color,
                                    capsize=3, elinewidth=1)
                    fit = linear_fits[id(item)][kind]
                    if "slope_cm1_per_v" in fit:
                        x = np.array(fit["potential_range_v"])
                        ax.plot(x, fit["slope_cm1_per_v"] * x + fit["intercept_cm1"],
                                color=color, linewidth=1.2, zorder=1, gid="cn-local-ols")
                        slope = f"{fit['slope_cm1_per_v']:z.1f}"
                        sd = fit["slope_sd_cm1_per_v"]
                        label = (f"{slope} ± {sd:.1f} cm⁻¹ V⁻¹" if sd is not None
                                 else f"{slope} cm⁻¹ V⁻¹ (SD n/a)")
                        slope_texts.append((label, color))
                    potentials.extend(r["potential_v"] for r in rows)
                    coordinates.extend((r["potential_v"], r["mean_cm1"]) for r in rows)
                    populated |= bool(rows)
                annotations.append((ax, coordinates, slope_texts))
                if not populated:
                    ax.text(0.5, 0.5, "Unavailable — see evidence", ha="center", va="center", transform=ax.transAxes)
                if kind == "relative":
                    ax.axhline(0, color="#888888", linewidth=0.7, linestyle=":")
                    ax.set_xlabel("Applied potential (V)")
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
                ax.ticklabel_format(axis="y", useOffset=False, style="plain")
                ax.grid(alpha=0.18)
        if potentials:
            axes[0, 0].set_xlim(voltage_axis_limits(voltage_domain(potentials)))
        axes[0, 0].xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        for ax, coordinates, slope_texts in annotations:
            # Compare the data near the left-hand text, not the whole diagonal.
            low, high = ax.get_xlim()
            left_means = [y for x, y in coordinates if x <= low + 0.4 * (high - low)]
            at_top = not left_means or np.mean(left_means) <= np.mean(ax.get_ylim())
            for index, (label, color) in enumerate(slope_texts):
                y = 0.96 - index * 0.085 if at_top else 0.04 + (len(slope_texts) - 1 - index) * 0.085
                ax.text(0.04, y, label, color=color, fontsize=9, transform=ax.transAxes,
                        va="top" if at_top else "bottom",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
        axes[0, 0].set_ylabel("Estimated CN local wavenumber (cm⁻¹)")
        axes[1, 0].set_ylabel("Shift from own 0 V (cm⁻¹)")
        has_warn = any(item["warnings"] for item in series)
        fig.supxlabel("Mean ± sample SD: spatial SPOTs; single-SPOT datasets: repeat sweeps\n"
                      "Lines: OLS of potential means · labels: slope ± SPOT / repeat slope SD\n"
                      "Relative 0 V bar: measured reference SD (paired shift SD = 0)\n"
                      "Own 0 V: SPOT / repeat, respectively · fixed DFT ratios · no model uncertainty"
                      + ("\nWARN: stored fit warnings retained; see evidence" if has_warn else ""), fontsize=9)
        return fig


def cn_local_csv(evidence: Mapping[str, Any], *, summary: bool = False, repeats: bool = False) -> bytes:
    rows = []
    for item in evidence["series"]:
        for row in item["summary" if summary else "repeats" if repeats else "spots"]:
            rows.append({"dataset": item["dataset"], "label": item["label"], "molecule": item["molecule"],
                         "formula": item["method"]["formula"], "ratio": item["method"]["ratio"],
                         "sd_basis": item.get("sd_basis"), **row})
    stream = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["dataset", "molecule"]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                     if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()}
                    for row in rows)
    return stream.getvalue().encode("utf-8-sig")
