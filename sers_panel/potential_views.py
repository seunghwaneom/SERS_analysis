"""Display-only views of a published joint-fit payload for step 5.

Nothing here fits, refits, reloads spectra or resamples. Every number is read
from the serialized result on its own native grid; the report, its manifest
and the registered results are untouched.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sers_core.plotting import spot_style, within_spot_scales
from sers_core.potential_response_plotting import (
    MODEL_ORDER,
    _diagnostic_points,
    _group_ratio_observations,
    _label,
    _preferred_width_role,
    _values,
)

# Identity fields that name the SPOT itself. Every other identity field
# (metal, compound, cohort, electrode, batch, sweep) is a stratum: SPOTs from
# different strata are never averaged together here.
_SPOT_FIELDS = frozenset({
    "physical_spot_id", "physical_spot_id_provenance", "source_spot_id", "spot_label",
})


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: object) -> Sequence[Any]:
    return value if isinstance(value, (list, tuple)) else ()


def _array(value: object) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if array.ndim == 1 and array.size and np.isfinite(array).all() else None


def _groups(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [group for group in _sequence(payload.get("groups")) if isinstance(group, Mapping)]


def _model_records(group: Mapping[str, Any], model_id: str) -> list[Mapping[str, Any]]:
    records = _mapping(_mapping(group.get("models")).get(model_id)).get("records")
    if isinstance(records, Mapping):
        records = list(records.values())
    return [record for record in _sequence(records) if isinstance(record, Mapping)]


def _spot(group: Mapping[str, Any]) -> tuple[str, str]:
    """Stable SPOT key and its short display name."""
    identity = _mapping(group.get("identity"))
    physical = identity.get("physical_spot_id")
    key = str(physical if physical not in (None, "unknown")
              else identity.get("source_spot_id") or group.get("group_id") or "group")
    name = str(identity.get("spot_label") or physical or key)
    return key, name


def _stratum(group: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    identity = _mapping(group.get("identity"))
    return tuple(sorted((str(key), str(value)) for key, value in identity.items()
                        if key not in _SPOT_FIELDS))


def display_model(payload: Mapping[str, Any]) -> str | None:
    """The first model, in the report's own order, with records in every group."""
    groups = _groups(payload)
    for model_id in MODEL_ORDER:
        if groups and all(_model_records(group, model_id) for group in groups):
            return model_id
    return None


def _has_baseline(record: Mapping[str, Any]) -> bool:
    baseline, x = _array(record.get("baseline")), _array(record.get("x"))
    return baseline is not None and x is not None and baseline.shape == x.shape


def _voltage(record: Mapping[str, Any]) -> float | None:
    value = record.get("voltage")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) else None


def spot_mean_view(payload: Mapping[str, Any], model_id: str) -> dict[str, Any]:
    """Equal-weight SPOT means of observed spectra and of per-record fitted curves.

    Replicates at one potential are averaged within their SPOT first, then
    SPOTs count equally. Only SPOTs with a fitted curve at every potential are
    averaged, so membership never changes from one potential to the next. The
    spread is the SPOT-to-SPOT sample SD (ddof=1), unavailable for one SPOT.
    """
    groups = _groups(payload)
    records = [record for group in groups for record in _model_records(group, model_id)]
    # The joint fit's own recorded background is subtracted from observed and
    # fitted alike (the mean residual is unchanged), so the SPOT-to-SPOT band
    # shows the bands rather than each SPOT's background level. All or none.
    subtract = bool(records) and all(_has_baseline(record) for record in records)
    view: dict[str, Any] = {
        "display_only": True, "model_id": model_id, "rows": [], "common_spots": [],
        "background_subtracted": subtract,
        "spot_names": {}, "observed_spots": [], "excluded_spots": {}, "records_total": 0,
        "records_without_potential": 0, "unavailable": None,
        "averaging_unit": "replicates within SPOT, then SPOTs equally",
        "spread_definition": "SPOT-to-SPOT sample SD (ddof=1)",
        "grid_policy": "native grid, no interpolation",
    }
    if len({_stratum(group) for group in groups}) > 1:
        view["unavailable"] = "groups differ in metal, cohort, electrode, batch or sweep; not pooled"
        return view
    spots = [_spot(group) for group in groups]
    if len({key for key, _name in spots}) != len(spots):
        view["unavailable"] = "a SPOT has several fitted groups (sweeps); not merged"
        return view
    curves: dict[tuple[float, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for group, (key, name) in zip(groups, spots):
        view["spot_names"][key] = name
        view["observed_spots"].append(key)
        for record in _model_records(group, model_id):
            view["records_total"] += 1
            voltage = _voltage(record)
            x, y, fitted = (_array(record.get(field)) for field in ("x", "y", "fitted"))
            if voltage is None:
                view["records_without_potential"] += 1
                continue
            if x is None or y is None or fitted is None or not x.shape == y.shape == fitted.shape:
                continue
            if subtract:
                baseline = np.asarray(record["baseline"], dtype=np.float64)
                y, fitted = y - baseline, fitted - baseline
            curves.setdefault((voltage, key), []).append((x, y, fitted))
    voltages = sorted({voltage for voltage, _key in curves})
    common = [key for key in view["observed_spots"]
              if voltages and all((voltage, key) in curves for voltage in voltages)]
    view["common_spots"] = common
    view["excluded_spots"] = {key: "no fitted curve at every potential"
                              for key in view["observed_spots"] if key not in common}
    # Laser power can differ between SPOTs: each SPOT is divided by its own
    # mean fitted peak over potentials, so only within-SPOT change is compared.
    scales = within_spot_scales(curves, common, voltages)
    view["excluded_spots"] |= {key: "no positive fitted peak to scale within SPOT"
                               for key in common if key not in scales}
    common = [key for key in common if key in scales]
    view["common_spots"] = common
    view["spot_scales"] = scales
    for voltage in voltages:
        means: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        reason = None
        for key in common:
            replicates = curves[(voltage, key)]
            x0 = replicates[0][0]
            if any(not np.array_equal(x, x0) for x, _y, _f in replicates):
                reason = f"replicate grids differ for SPOT {view['spot_names'][key]}"
                break
            means.append((x0, np.mean([y for _x, y, _f in replicates], axis=0) / scales[key],
                          np.mean([f for _x, _y, f in replicates], axis=0) / scales[key]))
        if reason is None and means and any(not np.array_equal(x, means[0][0]) for x, _y, _f in means):
            reason = "native grids differ between SPOTs (no interpolation)"
        if reason is not None or not means:
            view["rows"].append({"voltage": voltage, "reason": reason or "no common SPOT"})
            continue
        observed = np.asarray([y for _x, y, _f in means], dtype=np.float64)
        fitted = np.asarray([f for _x, _y, f in means], dtype=np.float64)
        mean_observed, mean_fitted = observed.mean(axis=0), fitted.mean(axis=0)
        view["rows"].append({
            "voltage": voltage, "reason": None, "x": means[0][0],
            "mean_observed": mean_observed, "mean_fitted": mean_fitted,
            "mean_residual": mean_observed - mean_fitted,
            "spot_sd": observed.std(axis=0, ddof=1, dtype=np.float64) if len(means) > 1 else None,
            "spot_count": len(means),
            "record_count": sum(len(curves[(voltage, key)]) for key in common),
        })
    return view


def spot_mean_notes(view: Mapping[str, Any]) -> list[str]:
    """The definitions that must stay visible with the figure."""
    rows = [row for row in view["rows"] if row["reason"] is None]
    used = sum(row["record_count"] for row in rows)
    notes = [
        f"SPOT equal-weight mean · common SPOTs {len(view['common_spots'])}/{len(view['observed_spots'])}"
        f" · records {used}/{view['records_total']} · model {view['model_id']}"
        " · native grid, no interpolation",
        "each SPOT ÷ its own mean fitted peak over potentials (laser power differs between SPOTs;"
        " compare changes within a SPOT, not absolute intensity)",
        "fit = mean of per-record fitted curves (no refit) · band = SPOT-to-SPOT ±1 SD (ddof=1),"
        " not SE, CI or fit uncertainty · display only",
        "each record's recorded fitted background is subtracted from observed and fit alike"
        if view["background_subtracted"] else "background not subtracted (not recorded for every record)",
    ]
    if view["records_without_potential"]:
        notes.append(f"records without an applied potential (e.g. OCV): {view['records_without_potential']}")
    if view["excluded_spots"]:
        names = view["spot_names"]
        notes.append("excluded: " + "; ".join(
            f"{names.get(key, key)} ({why})" for key, why in view["excluded_spots"].items()))
    refused = [row for row in view["rows"] if row["reason"] is not None]
    if refused:
        notes.append("not averaged: " + "; ".join(
            f"{row['voltage']:+g} V ({row['reason']})" for row in refused))
    return notes


def spot_mean_figure(view: Mapping[str, Any]) -> Figure:
    """Stacked mean observed / mean fit by potential, and the mean residual below."""
    rows = [row for row in view["rows"] if row["reason"] is None]
    figure = Figure(figsize=(8.6, 8.6), layout="constrained")
    stack_axis, residual_axis = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [3.0, 1.6]})
    if not rows:
        for axis in (stack_axis, residual_axis):
            axis.set_axis_off()
        stack_axis.text(0.5, 0.5, "SPOT mean unavailable\n" + (view["unavailable"] or "\n".join(
            f"{row['voltage']:+g} V: {row['reason']}" for row in view["rows"]) or "no fitted potentials"),
            ha="center", va="center", transform=stack_axis.transAxes)
        return figure
    cmap = colormaps["viridis"]
    norm = Normalize(min(row["voltage"] for row in rows), max(row["voltage"] for row in rows))
    # One step clears most of a neighbour's mean ± SD envelope; percentiles keep
    # a one-point spike from setting the spacing for the whole stack.
    def envelope(row: Mapping[str, Any]) -> float:
        sd = 0.0 if row["spot_sd"] is None else row["spot_sd"]
        return float(np.percentile(row["mean_observed"] + sd, 99.5)
                     - np.percentile(row["mean_observed"] - sd, 0.5))

    step = 0.75 * max(envelope(row) for row in rows) or 1.0
    residual_span = max(float(np.percentile(row["mean_residual"], 99.5)
                              - np.percentile(row["mean_residual"], 0.5)) for row in rows) or 1.0
    for index, row in enumerate(rows):
        color = cmap(norm(row["voltage"]))
        offset = index * step
        x = row["x"]
        if row["spot_sd"] is not None:
            stack_axis.fill_between(x, row["mean_observed"] - row["spot_sd"] + offset,
                                    row["mean_observed"] + row["spot_sd"] + offset,
                                    color=color, alpha=0.18, lw=0)
        stack_axis.plot(x, row["mean_observed"] + offset, color=color, lw=1.1)
        stack_axis.plot(x, row["mean_fitted"] + offset, color="#1f2937", lw=0.9, ls="--")
        stack_axis.text(x[-1], row["mean_observed"][-1] + offset,
                        f" {row['voltage']:+.2f} V · n={row['spot_count']}", fontsize=7,
                        va="center", color=color)
        residual_offset = index * residual_span * 1.2
        residual_axis.axhline(residual_offset, color="#94a3b8", lw=0.6, ls=":")
        residual_axis.plot(x, row["mean_residual"] + residual_offset, color=color, lw=1.0)
    stack_axis.legend(handles=(
        Line2D([], [], color="#334155", lw=1.1, label="mean observed"),
        Line2D([], [], color="#1f2937", lw=0.9, ls="--", label="mean of per-record fits (no refit)"),
        Patch(color="#334155", alpha=0.18, label="SPOT-to-SPOT ±1 SD (not SE, CI or fit uncertainty)"),
    ), fontsize=7.5, loc="upper left")
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=stack_axis, fraction=0.04, pad=0.02,
                    label="Potential (V)")
    stack_axis.set_ylabel("Relative (observed − fitted background) + offset"
                          if view["background_subtracted"] else "Relative observed + offset")
    stack_axis.set_title(f"Offset {step:.3g} per potential · common intensity scale", fontsize=9)
    residual_axis.set_ylabel("Mean residual + offset")
    residual_axis.set_xlabel("Raman shift (cm⁻¹)")
    residual_axis.set_title("Mean observed − mean fit (same SPOTs; can hide cancelling residuals)",
                            fontsize=9)
    for axis in (stack_axis, residual_axis):
        axis.grid(True, alpha=0.24, linestyle=":")
    figure.suptitle(f"Joint fit by potential · mean over SPOTs · model {view['model_id']}",
                    fontsize=11, weight="bold")
    return figure


def residual_map_figure(payload: Mapping[str, Any], model_id: str) -> Figure:
    """(observed − fit) / noise σ of every record, one row each, SPOT blocks separated."""
    rows = []
    for group in _groups(payload):
        _key, name = _spot(group)
        for record in _model_records(group, model_id):
            voltage = _voltage(record)
            rows.append((name, voltage, str(record.get("record_id", "")), record))
    rows.sort(key=lambda row: (row[0], np.inf if row[1] is None else row[1], row[2]))
    figure = Figure(figsize=(10.0, max(4.0, 0.16 * len(rows) + 1.8)), layout="constrained")
    axis = figure.subplots()
    if not rows:
        axis.set_axis_off()
        axis.text(0.5, 0.5, "No fitted records", ha="center", va="center", transform=axis.transAxes)
        return figure
    cmap = colormaps["RdBu_r"]
    norm = Normalize(-3.0, 3.0)
    labels, extreme, over, unavailable, mesh = [], 0.0, 0, 0, None
    for index, (name, voltage, _record_id, record) in enumerate(rows):
        labels.append(f"{name} · " + ("no applied potential" if voltage is None else f"{voltage:+.2f} V"))
        x, residual, sigma = (_array(record.get(field)) for field in ("x", "residual", "noise_sigma"))
        if (x is None or residual is None or sigma is None or x.size < 2
                or not x.shape == residual.shape == sigma.shape or not np.all(sigma > 0)):
            unavailable += 1
            axis.text(0.5, index, "unavailable", transform=axis.get_yaxis_transform(),
                      ha="center", va="center", fontsize=6.5, color="#b91c1c")
            continue
        z = residual / sigma
        extreme = max(extreme, float(np.max(np.abs(z))))
        over += int(np.count_nonzero(np.abs(z) > 3.0))
        edges = np.concatenate(([x[0] - (x[1] - x[0]) / 2], (x[1:] + x[:-1]) / 2,
                                [x[-1] + (x[-1] - x[-2]) / 2]))
        mesh = axis.pcolormesh(edges, [index - 0.5, index + 0.5], z[None, :], cmap=cmap,
                               norm=norm, shading="flat")
    for index in range(1, len(rows)):
        if rows[index][0] != rows[index - 1][0]:
            axis.axhline(index - 0.5, color="#1f2937", lw=0.8)
    axis.set_yticks(range(len(rows)), labels, fontsize=6.5)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlabel("Raman shift (cm⁻¹)")
    if mesh is not None:
        figure.colorbar(mesh, ax=axis, fraction=0.03, pad=0.01,
                        label="(observed − fit) / noise σ  (display scale ±3, saturated)")
    axis.set_title(f"max |z| {extreme:.2f} · cells |z|>3: {over} · unavailable rows: {unavailable}"
                   " · display scale, not a test or exclusion rule", fontsize=9)
    figure.suptitle(f"Joint fit residual map · every record · model {model_id}",
                    fontsize=11, weight="bold")
    return figure


def _cc_named(text: str) -> bool:
    return re.search(r"(?<![A-Za-z])cc(?![A-Za-z])", text, flags=re.IGNORECASE) is not None


def _cc_entry(value: object) -> bool:
    if isinstance(value, str):
        return _cc_named(value)
    return isinstance(value, Mapping) and any(
        isinstance(value.get(field), str) and _cc_named(value[field])
        for field in ("role", "role_id", "quantity", "reason"))


def without_cc(value: Any) -> Any:
    """A copy for on-screen JSON without CC-named entries; the report keeps them all."""
    if isinstance(value, Mapping):
        return {key: without_cc(item) for key, item in value.items()
                if not _cc_named(str(key)) and not _cc_entry(item)}
    if isinstance(value, (list, tuple)):
        return [without_cc(item) for item in value if not _cc_entry(item)]
    return value


def figure_has_data(figure: Figure) -> bool:
    """Whether any panel draws recorded values, not only an "Unavailable" note."""
    return any(axis.lines or axis.collections or axis.images or axis.patches or axis.containers
               for axis in figure.axes)


# The solver gives a role's width a potential term only for these modes, or
# for a CC role under R_W/RS_W; every other width is one fitted value per
# group, held across potential.
_FIXED_WIDTH_MODES = frozenset({"constant", "split_constant"})
_CC_WIDTH_RESPONSE_MODELS = frozenset({"R_W", "RS_W"})


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) else None


def fixed_width_view(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """One width per SPOT when the model holds the plotted role's width over potential.

    Decided from the declared width mode in the settings and in every fitted
    group's parameter map, never from how flat the fitted widths look. ``None``
    means a width may follow potential somewhere, so the report's figure stays.
    The role is the one the report's width panel plots.
    """
    role = _preferred_width_role(payload)
    band = next((band for band in map(_mapping, _sequence(_mapping(payload.get("settings")).get("bands")))
                 if role is not None and band.get("role") == role), None)
    if band is None or band.get("width_mode") not in _FIXED_WIDTH_MODES:
        return None
    candidate = str(band.get("candidate_id"))
    groups = _groups(payload)
    names = [_spot(group)[1] for group in groups]
    rows: list[dict[str, Any]] = []
    for model_id in MODEL_ORDER:
        for group, name in zip(groups, names):
            if not _model_records(group, model_id):
                continue
            model = _mapping(_mapping(group.get("models")).get(model_id))
            width = _mapping(_mapping(_mapping(model.get("parameter_map")).get("widths")).get(candidate))
            if (width.get("width_mode") not in _FIXED_WIDTH_MODES
                    or (_cc_named(str(role)) and model_id in _CC_WIDTH_RESPONSE_MODELS)):
                return None
            group_id = str(group.get("group_id", "group"))
            rows.append({
                "model_id": model_id, "group_id": group_id, "width_mode": width["width_mode"],
                # Two fitted groups of one SPOT (sweeps) stay apart, never merged.
                "spot": name if names.count(name) == 1 else f"{name} · {group_id[:8]}",
                "fwhm_cm1": _finite(width.get("fwhm_ref_cm1")),
            })
    if not rows:
        return None
    # The band_2176/CC_total ratio is never drawn here: the Panel has no CC inputs.
    ratios = [(model_id, group_id, x, y) for model_id in MODEL_ORDER
              for group_id, x, y in _group_ratio_observations(payload, model_id, "band_2176/CN")]
    return {"display_only": True, "role": role, "rows": rows, "ratios": ratios,
            "width_modes": sorted({row["width_mode"] for row in rows}),
            "source": "parameter_map.widths[*].fwhm_ref_cm1"}


def fixed_width_notes(view: Mapping[str, Any]) -> list[str]:
    notes = [
        f"width mode {', '.join(view['width_modes'])} for {view['role']} in every fitted group:"
        " the model fits one FWHM per SPOT and holds it at every potential, so no trend over"
        " potential is drawn",
        "value = the fitted fwhm_ref_cm1 in each group's parameter map · model-conditional,"
        " not instrument calibration · display only",
    ]
    if not view["ratios"]:
        notes.append("area ratios: none recorded for these roles (the saved report keeps the family)")
    return notes


def fixed_width_figure(view: Mapping[str, Any]) -> Figure:
    """Recorded area ratios, if any, and one dot per SPOT for the model-fixed width."""
    rows, ratios = view["rows"], view["ratios"]
    spots = sorted({row["spot"] for row in rows})
    models = list(dict.fromkeys(row["model_id"] for row in rows))
    figure = Figure(figsize=(10.0 if ratios else 6.4, max(3.0, 0.34 * len(spots) + 1.9)),
                    layout="constrained")
    axes = figure.subplots(1, 2 if ratios else 1, squeeze=False)[0]
    colors = colormaps["tab10"]
    if ratios:
        ratio_axis = axes[0]
        for model_id, group_id, x, y in ratios:
            ratio_axis.plot(x, y, marker=".", color=colors(MODEL_ORDER.index(model_id) % 10),
                            label=f"{model_id} band_2176/CN {group_id[:8]}")
        ratio_axis.set_title("Area ratios", fontsize=10)
        ratio_axis.set_xlabel("Applied voltage (V)")
        ratio_axis.set_ylabel("Area ratio (dimensionless)")
        ratio_axis.grid(True, alpha=0.24)
        ratio_axis.legend(fontsize=7, ncol=2)
    width_axis = axes[-1]
    step = 0.6 / len(models)
    for model_index, model_id in enumerate(models):
        shift = (model_index - (len(models) - 1) / 2) * step
        for row in (row for row in rows if row["model_id"] == model_id):
            y = spots.index(row["spot"]) + shift
            if row["fwhm_cm1"] is None:
                width_axis.text(0.5, y, "not recorded", transform=width_axis.get_yaxis_transform(),
                                ha="center", va="center", fontsize=7, color="#b91c1c")
                continue
            color, marker = spot_style(row["spot"])
            width_axis.plot(row["fwhm_cm1"], y, marker=marker, linestyle="none",
                            color=color, label=f"model {model_id}")
            width_axis.annotate(f"{row['fwhm_cm1']:.2f}", (row["fwhm_cm1"], y), xytext=(6, 0),
                                textcoords="offset points", va="center", fontsize=7)
    width_axis.set_yticks(range(len(spots)), spots, fontsize=8)
    width_axis.set_ylim(len(spots) - 0.5, -0.5)
    width_axis.margins(x=0.18)
    width_axis.set_xlabel("FWHM (cm⁻¹) · one fitted value, the same at every potential")
    width_axis.set_title("Width fixed by the model · one value per SPOT", fontsize=10)
    width_axis.grid(True, axis="x", alpha=0.24, linestyle=":")
    if len(models) > 1:
        handles, labels = width_axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        width_axis.legend(unique.values(), unique.keys(), fontsize=7)
    figure.suptitle(f"Model-fixed width · {view['role']}", fontsize=11, weight="bold")
    return figure


def center_trajectory_figure(payload: Mapping[str, Any]) -> Figure | None:
    """The report's center-trajectory panel alone, one axis per role, no registration axis.

    The same recorded series and labels as the report: a center is "free"
    only when the parameter map declares it free, otherwise "constrained
    fitted center"; imposed linear and quadratic predictions keep their own
    labels and line styles. Colour follows the fitted group. ``None`` when no
    center trajectory or imposed prediction is recorded.
    """
    candidates = {
        str(band.get("role")): str(band.get("candidate_id"))
        for band in map(_mapping, _sequence(_mapping(payload.get("settings")).get("bands")))
        if band.get("role") is not None and band.get("candidate_id") is not None
    }
    series: dict[str, list[tuple[int, str, list[tuple[float, float]], str, str | None]]] = {}
    for group_index, group in enumerate(_groups(payload)):
        for model_id, model in _mapping(group.get("models")).items():
            if not isinstance(model, Mapping):
                continue
            trajectories = _mapping(_mapping(model.get("observables")).get("trajectories"))
            if trajectories.get("status") != "available":
                continue
            voltages = _values(trajectories.get("voltage"))
            free, linear, quadratic = (
                _mapping(_mapping(trajectories.get(field)).get("centers_cm1"))
                for field in ("free_trajectories", "imposed_linear_predictions",
                              "imposed_quadratic_predictions"))
            parameter_centers = _mapping(_mapping(model.get("parameter_map")).get("centers"))
            name = _label(group, str(model_id))
            for role in dict.fromkeys([*free, *linear, *quadratic]):
                points = _diagnostic_points(free.get(role), voltages)
                if points:
                    center = _mapping(parameter_centers.get(candidates.get(str(role), "")))
                    is_free = (center.get("free_centers_by_voltage") is not None
                               or center.get("free_center_cm1") is not None)
                    kind = "free center" if is_free else "constrained fitted center"
                    series.setdefault(str(role), []).append(
                        (group_index, f"{name} · {kind} {role}", points, "-", "o"))
                for prediction, kind, linestyle in ((linear, "linear", "--"),
                                                    (quadratic, "quadratic", ":")):
                    points = _diagnostic_points(prediction.get(role), voltages)
                    if points:
                        series.setdefault(str(role), []).append(
                            (group_index, f"{name} · imposed {kind} {role}", points, linestyle, None))
    if not series:
        return None
    figure = Figure(figsize=(6.0 * len(series) + 3.6, 5.2), layout="constrained")
    axes = figure.subplots(1, len(series), squeeze=False)[0]
    for axis, (role, lines) in zip(axes, series.items()):
        for group_index, label, points, linestyle, marker in lines:
            axis.plot([voltage for voltage, _value in points], [value for _voltage, value in points],
                      linestyle=linestyle, marker=marker, color=spot_style(label)[0],
                      alpha=0.78 if marker else 0.7, label=label)
        axis.set_title(role, fontsize=9)
        axis.set_xlabel("Applied voltage (V)")
        axis.set_ylabel("Center (cm⁻¹)")
        axis.grid(True, alpha=0.24)
        axis.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    figure.suptitle("Center trajectories by potential · recorded series, no refit",
                    fontsize=11, weight="bold")
    return figure


def center_trajectory_notes() -> list[str]:
    return [
        "a center is labelled free only when the parameter map declares it free;"
        " constrained centers stay labelled constrained",
        "imposed linear (dashed) and quadratic (dotted) predictions are labelled separately"
        " and are not evidence of linearity",
    ]
