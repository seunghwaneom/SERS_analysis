"""Object-oriented plots for potential-response comparison reports.

The plotting surface deliberately consumes the serialized payload rather than a
fit object.  This keeps report rendering a pure presentation step: no fitting,
optimization, or source reloading happens here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
from textwrap import fill
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from .plotting import MATPLOTLIB_LOCK

MODEL_ORDER = ("R", "S", "RS", "R_W", "RS_W", "E3")
_FAMILY_ORDER = (
    "component_slopes",
    "envelope_shift",
    "voltage_trajectories",
    "native_fit_residual",
    "area_widths",
    "counterfactual_shapley",
    "injection_recovery",
)
_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
_CAPTION_RECT = (0.0, 0.14, 1.0, 0.83)


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: object) -> Sequence[Any]:
    return (
        value
        if isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        else ()
    )


def _number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _values(value: object) -> list[float | None]:
    return [_number(item) for item in _sequence(value)]


def _array(value: object) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.isfinite(array).all():
        return None
    return array


def _figure(figsize: tuple[float, float]) -> Figure:
    figure = Figure(figsize=figsize, layout="constrained")
    engine = figure.get_layout_engine()
    if engine is not None:
        engine.set(rect=_CAPTION_RECT)
    return figure


def _groups(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        item for item in _sequence(payload.get("groups")) if isinstance(item, Mapping)
    ]


def _models(group: Mapping[str, Any]) -> Mapping[str, Any]:
    models = group.get("models")
    return models if isinstance(models, Mapping) else {}


def _records(model: object) -> list[Mapping[str, Any]]:
    model_map = _mapping(model)
    records = model_map.get("records")
    if isinstance(records, Mapping):
        records = list(records.values())
    return [item for item in _sequence(records) if isinstance(item, Mapping)]


def _label(
    group: Mapping[str, Any], model_id: str, record: Mapping[str, Any] | None = None
) -> str:
    identity = _mapping(group.get("identity"))
    group_id = str(
        identity.get("spot_label")
        or identity.get("spot_id")
        or identity.get("source_spot_id")
        or group.get("group_id")
        or "group"
    )
    if len(group_id) > 24:
        group_id = group_id[:21] + "..."
    if record is not None:
        rid = record.get("record_id")
        if rid:
            rid = str(rid)
            if len(rid) > 20:
                rid = rid[:17] + "..."
            return f"{group_id} · {model_id} · {rid}"
    return f"{group_id} · {model_id}"


def _record_voltage(record: Mapping[str, Any]) -> float | None:
    # The solver's canonical record key is ``voltage``.  Do not silently
    # reinterpret an unrecognized metadata alias as applied potential.
    return _number(record.get("voltage"))


def _record_components(
    record: Mapping[str, Any], field: str = "centers_cm1"
) -> list[float | None]:
    value = record.get(field)
    if isinstance(value, Mapping):
        # Preserve declaration order for mapping-backed component payloads.
        return [_number(item) for item in value.values()]
    values = _values(value)
    if values:
        return values
    array = _array(value)
    return [] if array is None or array.ndim != 1 else [_number(item) for item in array]


def _axes(figure: Figure, title: str, *, warning: str | None = None):
    axis = figure.subplots()
    axis.set_title(title)
    axis.grid(True, alpha=0.24)
    if warning:
        figure.text(0.01, 0.01, warning, fontsize=8, color="#8A2E2E", wrap=True)
    return axis


def _unavailable(axis: Any, message: str = "Unavailable: no recorded values") -> None:
    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        color="#6B7775",
    )
    axis.set_xticks([])
    axis.set_yticks([])


def _caption(figure: Figure, text: str) -> None:
    wrapped = "\n".join(
        fill(line, width=132, break_long_words=False, break_on_hyphens=False)
        for line in str(text).splitlines()
    )
    figure.text(
        0.01,
        0.015,
        wrapped,
        fontsize=8,
        color="#526965",
        wrap=True,
        va="bottom",
    )


def _group_observations(
    payload: Mapping[str, Any], model_id: str, field: str
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return one finite series per group, using only recorded model values."""
    result: list[tuple[str, np.ndarray, np.ndarray]] = []
    for group in _groups(payload):
        model = _models(group).get(model_id)
        points: list[tuple[float, float]] = []
        for record in _records(model):
            voltage = _record_voltage(record)
            values = _record_components(record, field)
            if voltage is None:
                continue
            for value in values[:1]:
                if value is not None:
                    points.append((voltage, value))
        if points:
            points.sort(key=lambda item: item[0])
            result.append(
                (
                    str(group.get("group_id", "group")),
                    np.asarray([p[0] for p in points]),
                    np.asarray([p[1] for p in points]),
                )
            )
    return result


def _group_role_observations(
    payload: Mapping[str, Any], model_id: str, role: str, quantity: str
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Read role-labelled diagnostics when available, with native-fit fallback."""
    result: list[tuple[str, np.ndarray, np.ndarray]] = []
    for group in _groups(payload):
        model = _mapping(group.get("models")).get(model_id)
        model_map = _mapping(model)
        diagnostics = _mapping(model_map.get("observables"))
        diagnostic_rows = {
            str(row.get("record_id")): row
            for row in _sequence(diagnostics.get("records"))
            if isinstance(row, Mapping) and row.get("record_id") is not None
        }
        points: list[tuple[float, float]] = []
        for record in _records(model):
            voltage = _record_voltage(record)
            if voltage is None:
                continue
            row = diagnostic_rows.get(str(record.get("record_id")))
            diagnostics_blocked = row is not None and row.get("status") != "available"
            value = None
            if row is not None and not diagnostics_blocked:
                component = _mapping(_mapping(row.get("components")).get(role))
                for key in (
                    ("location_cm1", "center_cm1")
                    if quantity == "center"
                    else (quantity,)
                ):
                    value = _number(component.get(key))
                    if value is not None:
                        break
            if value is None and not diagnostics_blocked:
                settings_bands = _sequence(
                    _mapping(payload.get("settings")).get("bands")
                )
                role_index = next(
                    (
                        index
                        for index, band in enumerate(settings_bands)
                        if _mapping(band).get("role") == role
                        or _mapping(band).get("role_id") == role
                    ),
                    None,
                )
                raw_field = {
                    "center": "centers_cm1",
                    "observed_fwhm_cm1": "fwhm_cm1",
                    "full_axis_area": "areas",
                    "area": "areas",
                }.get(quantity, quantity)
                values = _record_components(record, raw_field)
                if role_index is not None and role_index < len(values):
                    value = values[role_index]
            if value is not None:
                points.append((voltage, value))
        if points:
            points.sort(key=lambda item: item[0])
            result.append(
                (
                    str(group.get("group_id", "group")),
                    np.asarray([p[0] for p in points]),
                    np.asarray([p[1] for p in points]),
                )
            )
    return result


def _group_ratio_observations(
    payload: Mapping[str, Any], model_id: str, ratio_id: str = "band_2176/CN"
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    result: list[tuple[str, np.ndarray, np.ndarray]] = []
    for group in _groups(payload):
        model = _mapping(group.get("models")).get(model_id)
        diagnostics = _mapping(_mapping(model).get("observables"))
        ratios = _mapping(diagnostics.get("ratios"))
        chosen = ratios.get(ratio_id)
        ratio_series = (
            _sequence(_mapping(chosen).get("series")) if chosen is not None else ()
        )
        points = []
        for row in ratio_series:
            if not isinstance(row, Mapping):
                continue
            voltage, value = _number(row.get("voltage")), _number(row.get("value"))
            if row.get("status") != "available":
                continue
            if voltage is not None and value is not None and value > 0.0:
                points.append((voltage, value))
        if points:
            points.sort(key=lambda item: item[0])
            result.append(
                (
                    str(group.get("group_id", "group")),
                    np.asarray([p[0] for p in points]),
                    np.asarray([p[1] for p in points]),
                )
            )
    return result


def _spot_summary_entries(
    payload: Mapping[str, Any], quantity: str, role: str
) -> list[Mapping[str, Any]]:
    diagnostics = _mapping(payload.get("diagnostics"))
    summaries = diagnostics.get("spot_summaries")
    if not isinstance(summaries, Mapping):
        summaries = payload.get("spot_summaries")
    values = (
        summaries.values()
        if isinstance(summaries, Mapping)
        else _sequence(summaries)
    )
    entries = [
        item
        for item in values
        if isinstance(item, Mapping)
        and item.get("quantity") == quantity
        and item.get("role") == role
    ]
    order = {model_id: index for index, model_id in enumerate(MODEL_ORDER)}
    return sorted(
        entries,
        key=lambda item: (
            order.get(str(item.get("model_id")), len(order)),
            str(item.get("model_id", "")),
            tuple(
                str(_mapping(item.get("identity")).get(field, ""))
                for field in ("metal", "compound", "cohort", "electrode_id", "batch_id")
            ),
            _number(item.get("reference_voltage")) is None,
            _number(item.get("reference_voltage")) or 0.0,
            _number(item.get("voltage")) is None,
            _number(item.get("voltage")) or 0.0,
        ),
    )


def _summary_scope_label(summary: Mapping[str, Any]) -> str:
    identity = _mapping(summary.get("identity"))
    fields = ("metal", "compound", "cohort", "electrode_id")
    parts = [
        str(identity.get(field))
        for field in fields
        if identity.get(field) not in {None, "", "unknown"}
    ]
    label = " · ".join(parts) or "scope unknown"
    return label if len(label) <= 42 else label[:39] + "..."


def _summary_spot_values(summary: Mapping[str, Any]) -> list[float]:
    within = summary.get("within_source_spot_sweep")
    if isinstance(within, Mapping):
        values = [
            _number(_mapping(item).get("mean"))
            for item in within.values()
            if isinstance(item, Mapping)
        ]
        return [value for value in values if value is not None]
    return []


def _plot_slope_panel(
    axis: Any,
    entries: Sequence[Mapping[str, Any]],
    *,
    title: str,
    color_offset: int = 0,
) -> bool:
    if not entries:
        axis.set_title(title)
        _unavailable(axis, "Unavailable: no recorded slope summaries")
        return False
    labels: list[str] = []
    scopes = {_summary_scope_label(summary) for summary in entries}
    plotted = False
    spot_legend_added = False
    mean_legend_added = False
    for index, summary in enumerate(entries):
        model_id = str(summary.get("model_id", "model"))
        scope = _summary_scope_label(summary)
        spot_values = _summary_spot_values(summary)
        for spot_index, value in enumerate(spot_values):
            offset = (
                (spot_index - (len(spot_values) - 1) / 2.0) * 0.08
                if len(spot_values) > 1
                else 0.0
            )
            axis.scatter(
                index + offset,
                value,
                color=_COLORS[(index + color_offset) % len(_COLORS)],
                alpha=0.58,
                s=28,
                marker="o",
                label="SPOT" if not spot_legend_added else None,
            )
            spot_legend_added = True
            plotted = True
        mean = _number(summary.get("arithmetic_mean", summary.get("mean")))
        sd = _number(summary.get("sd_ddof1"))
        if mean is not None:
            axis.errorbar(
                index,
                mean,
                yerr=sd,
                color=_COLORS[(index + color_offset) % len(_COLORS)],
                marker="D",
                markersize=5,
                linestyle="none",
                capsize=3,
                label="equal-SPOT mean ± SD" if not mean_legend_added else None,
            )
            mean_legend_added = True
            plotted = True
        else:
            axis.text(
                index,
                0.52,
                "Unavailable",
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="center",
                rotation=90,
                color="#6B7775",
                fontsize=7,
            )
        expected = summary.get("n_expected")
        expected_label = (
            str(int(expected))
            if _number(expected) is not None
            else "?"
        )
        used = _number(summary.get("n_used"))
        used_label = str(int(used)) if used is not None else "0"
        label = f"{model_id}\nn={used_label}/{expected_label}"
        if len(scopes) > 1:
            label += "\n" + fill(scope, width=18)
        if mean is not None and sd is None:
            label += "\nSD unavailable"
        labels.append(label)
    axis.set_title(title)
    axis.set_ylabel("Slope (cm⁻¹/V)")
    axis.set_xlabel(
        f"Model · {next(iter(scopes))} (equal-SPOT summary)"
        if len(scopes) == 1
        else "Model · metal · cohort (equal-SPOT summary)"
    )
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, fontsize=7)
    axis.grid(True, alpha=0.24)
    if spot_legend_added or mean_legend_added:
        axis.legend(fontsize=7, loc="best")
    return plotted


def _plot_component_slopes(payload: Mapping[str, Any]) -> Figure:
    figure = _figure((12, 9))
    axes = figure.subplots(3, 1, squeeze=False)[:, 0]
    panels = (
        (
            "center_slope_cm1_per_v",
            "CN",
            "Integrated CN component slope",
        ),
        (
            "center_slope_cm1_per_v",
            "band_2176",
            "Integrated band_2176 component slope",
        ),
        (
            "cc_envelope_rigid_shift_slope_cm1_per_v",
            "CC_envelope",
            "CC envelope rigid-shift slope",
        ),
    )
    for axis, (quantity, role, title) in zip(axes, panels):
        _plot_slope_panel(
            axis,
            _spot_summary_entries(payload, quantity, role),
            title=title,
        )
    _caption(
        figure,
        "Integrated CN, band_2176, and CC-envelope rigid-shift slopes are "
        "recorded SPOT summaries in cm⁻¹/V. Dots are physical SPOT estimates; "
        "diamonds are equal-SPOT means with sample SD when at least two SPOTs "
        "are available. Model, metal, and cohort strata remain separate. "
        "n_used/n_expected is shown; SD unavailable and failed or missing "
        "slopes remain explicitly Unavailable. CC slopes are descriptive OLS "
        "point estimates from normalized fitted CC-envelope counterfactual "
        "registration, with covariance not propagated.",
    )
    return figure


def _plot_envelope_shift(payload: Mapping[str, Any]) -> Figure:
    figure = _figure((8.5, 5.5))
    axis = _axes(figure, "CC envelope rigid-shift comparison")
    plotted = False
    seen = set()
    summaries = _spot_summary_entries(
        payload, "registration_shift_cm1", "CC_envelope"
    )
    references = sorted(
        {
            reference
            for summary in summaries
            if (reference := _number(summary.get("reference_voltage"))) is not None
        }
    )
    markers = ("D", "s", "^", "v", "P", "X")
    for summary in summaries:
        voltage = _number(summary.get("voltage"))
        mean = _number(summary.get("arithmetic_mean"))
        reference_voltage = _number(summary.get("reference_voltage"))
        if voltage is None or mean is None or reference_voltage is None:
            continue
        model_id = str(summary.get("model_id"))
        index = MODEL_ORDER.index(model_id) if model_id in MODEL_ORDER else 0
        marker = markers[references.index(reference_voltage) % len(markers)]
        sd = _number(summary.get("sd_ddof1"))
        label = (
            f"{model_id} {_summary_scope_label(summary)} "
            f"Uref={reference_voltage:g} V "
            f"n={summary.get('n_used')}/{summary.get('n_expected')} "
            + ("mean ± SPOT SD" if sd is not None else "SD unavailable")
        )
        for value in _summary_spot_values(summary):
            axis.scatter(
                voltage,
                value,
                color=_COLORS[index],
                marker=marker,
                alpha=0.5,
                s=15,
            )
        axis.errorbar(
            voltage,
            mean,
            yerr=sd,
            fmt=marker,
            color=_COLORS[index],
            capsize=3,
            label=label if label not in seen else None,
        )
        seen.add(label)
        plotted = True
    if not plotted:
        _unavailable(axis, "Unavailable: no recorded CC rigid-registration shifts")
    else:
        axis.set_xlabel("Applied voltage (V)")
        axis.set_ylabel("CC envelope rigid shift (cm⁻¹)")
        axis.legend(fontsize=8)
    _caption(
        figure,
        "Normalized fitted CC-envelope registration: sweeps are summarized within each physical SPOT and measured Uref stratum before equal-SPOT means and sample SD; different references are never pooled or joined. "
        "Missing Uref remains unavailable. Reference covariance is not propagated; points are descriptive. Reference-state zero SD does not imply zero measurement error.",
    )
    return figure


def _diagnostic_points(
    values: object, voltages: list[float | None]
) -> list[tuple[float, float]]:
    points = []
    for voltage, value in zip(voltages, _values(values)):
        if voltage is not None and value is not None:
            points.append((voltage, value))
    points.sort(key=lambda item: item[0])
    return points


def _plot_voltage_trajectories(payload: Mapping[str, Any]) -> Figure:
    figure = _figure((10, 5.5))
    axes = figure.subplots(1, 2, squeeze=False)[0]
    center_axis, registration_axis = axes
    center_axis.set_title("Voltage center trajectories")
    registration_axis.set_title("Voltage registration trajectories")
    center_plotted = registration_plotted = False
    for group in _groups(payload):
        for model_id, model in _models(group).items():
            if not isinstance(model, Mapping):
                continue
            observables = _mapping(model.get("observables"))
            trajectories = _mapping(observables.get("trajectories"))
            trajectory_available = trajectories.get("status") == "available"
            voltages = (
                _values(trajectories.get("voltage")) if trajectory_available else []
            )
            free = (
                _mapping(
                    _mapping(trajectories.get("free_trajectories")).get("centers_cm1")
                )
                if trajectory_available
                else {}
            )
            imposed_linear = (
                _mapping(
                    _mapping(trajectories.get("imposed_linear_predictions")).get(
                        "centers_cm1"
                    )
                )
                if trajectory_available
                else {}
            )
            imposed_quadratic = (
                _mapping(
                    _mapping(trajectories.get("imposed_quadratic_predictions")).get(
                        "centers_cm1"
                    )
                )
                if trajectory_available
                else {}
            )
            role_names = list(
                dict.fromkeys(
                    [
                        *free.keys(),
                        *imposed_linear.keys(),
                        *imposed_quadratic.keys(),
                    ]
                )
            )
            candidates = {
                str(_mapping(band).get("role")): str(_mapping(band).get("candidate_id"))
                for band in _sequence(_mapping(payload.get("settings")).get("bands"))
                if _mapping(band).get("role") is not None
                and _mapping(band).get("candidate_id") is not None
            }
            parameter_centers = _mapping(
                _mapping(model.get("parameter_map")).get("centers")
            )
            for role_index, role in enumerate(role_names):
                points = _diagnostic_points(free.get(role), voltages)
                if points:
                    center_parameter = _mapping(
                        parameter_centers.get(candidates.get(role, ""))
                    )
                    is_free = (
                        center_parameter.get("free_centers_by_voltage") is not None
                        or center_parameter.get("free_center_cm1") is not None
                    )
                    label_kind = (
                        "free center" if is_free else "constrained fitted center"
                    )
                    center_axis.plot(
                        [item[0] for item in points],
                        [item[1] for item in points],
                        marker="o",
                        color=_COLORS[role_index % len(_COLORS)],
                        alpha=0.78,
                        label=f"{_label(group, str(model_id))} · {label_kind} {role}",
                    )
                    center_plotted = True
                for prediction, prediction_kind, linestyle in (
                    (imposed_linear, "linear", "--"),
                    (imposed_quadratic, "quadratic", ":"),
                ):
                    points = _diagnostic_points(prediction.get(role), voltages)
                    if points:
                        center_axis.plot(
                            [item[0] for item in points],
                            [item[1] for item in points],
                            linestyle=linestyle,
                            color=_COLORS[role_index % len(_COLORS)],
                            alpha=0.62,
                            label=(
                                f"{_label(group, str(model_id))} · imposed "
                                f"{prediction_kind} {role}"
                            ),
                        )
                        center_plotted = True
            registration = _mapping(observables.get("registration"))
            if registration.get("status") != "available":
                registration = {}
            registration_reference = _number(registration.get("reference_voltage"))
            registration_reference_label = (
                f"Uref={registration_reference:g} V"
                if registration_reference is not None
                else "Uref unavailable"
            )
            for row in _sequence(registration.get("series")):
                if not isinstance(row, Mapping):
                    continue
                voltage, shift = _number(row.get("voltage")), _number(
                    row.get("shift_cm1")
                )
                if voltage is not None and shift is not None:
                    registration_axis.scatter(
                        voltage,
                        shift,
                        color=_COLORS[0],
                        marker="o",
                        label=(
                            f"{_label(group, str(model_id))} · registration "
                            f"({registration_reference_label})"
                        ),
                    )
                    registration_plotted = True
    if not center_plotted:
        _unavailable(
            center_axis, "Unavailable: no recorded center trajectory or imposed prediction"
        )
    else:
        center_axis.set_xlabel("Applied voltage (V)")
        center_axis.set_ylabel("Center (cm⁻¹)")
        center_axis.legend(fontsize=6, ncol=2)
    if not registration_plotted:
        _unavailable(
            registration_axis, "Unavailable: no recorded registration trajectory"
        )
    else:
        registration_axis.set_xlabel("Applied voltage (V)")
        registration_axis.set_ylabel("Registration shift (cm⁻¹)")
        registration_axis.legend(fontsize=6, ncol=2)
    for axis in axes:
        axis.grid(True, alpha=0.24)
    _caption(
        figure,
        "Recorded center/registration trajectories mark free centers only when the parameter map declares them free; constrained centers remain labeled constrained. Imposed linear and quadratic predictions are labeled separately and are not evidence of linearity.",
    )
    return figure


def _acf(
    values: np.ndarray, max_lag: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    if values.size < 2:
        return np.asarray([0.0]), np.asarray([1.0])
    centered = values - values.mean()
    denominator = float(np.dot(centered, centered))
    if denominator <= 0:
        return np.arange(1), np.asarray([1.0])
    max_lag = min(values.size - 1, max_lag or min(50, values.size - 1))
    return np.arange(max_lag + 1), np.asarray(
        [
            np.dot(centered[: values.size - lag], centered[lag:]) / denominator
            for lag in range(max_lag + 1)
        ]
    )


def _plot_native_fit_residual(payload: Mapping[str, Any]) -> Figure:
    figure = _figure((10, 8))
    axes = figure.subplots(2, 1, squeeze=False)[:, 0]
    selected: tuple[Mapping[str, Any], Mapping[str, Any], str] | None = None
    for group in _groups(payload):
        for model_id in MODEL_ORDER:
            model = _models(group).get(model_id)
            records = _records(model)
            if records:
                selected = (group, records[0], model_id)
                break
        if selected:
            break
    if selected is None:
        _unavailable(axes[0], "Unavailable: no native fit record")
        _unavailable(axes[1], "Unavailable: no residual record")
    else:
        group, record, model_id = selected
        x = _array(record.get("x"))
        y = _array(record.get("y"))
        fitted = _array(record.get("fitted"))
        baseline = _array(record.get("baseline"))
        residual = _array(record.get("residual"))
        whitened = _array(record.get("whitened_residual"))
        if (
            x is None
            or y is None
            or fitted is None
            or x.ndim != 1
            or y.shape != x.shape
            or fitted.shape != x.shape
        ):
            _unavailable(axes[0], "Unavailable: malformed native fit arrays")
        else:
            axes[0].plot(x, y, color="#6B7775", lw=0.9, label="observed native")
            axes[0].plot(x, fitted, color="#163A37", lw=1.6, label="fitted")
            if baseline is not None and baseline.shape == x.shape:
                axes[0].plot(x, baseline, color="#AA8370", lw=1.1, label="background")
            components = record.get("components")
            if isinstance(components, Sequence) and not isinstance(
                components, (str, bytes)
            ):
                for index, component in enumerate(components):
                    curve = _array(component)
                    if curve is not None and curve.shape == x.shape:
                        axes[0].plot(
                            x,
                            curve,
                            lw=0.9,
                            ls="--",
                            color=_COLORS[index % len(_COLORS)],
                            label=f"component {index + 1}",
                        )
            axes[0].set_xlabel("Raman shift (cm⁻¹)")
            axes[0].set_ylabel("Counts")
            axes[0].legend(fontsize=8, ncol=3)
            axes[0].set_title(_label(group, model_id, record))
            axes[0].grid(True, alpha=0.24)
        if residual is None or residual.ndim != 1:
            _unavailable(axes[1], "Unavailable: no finite residual")
        else:
            residual_x = (
                x
                if x is not None and x.size == residual.size
                else np.arange(residual.size)
            )
            residual_xlabel = (
                "Raman shift (cm⁻¹)"
                if x is not None and x.size == residual.size
                else "Native point index"
            )
            axes[1].plot(
                residual_x, residual, color=_COLORS[0], lw=0.9, label="residual"
            )
            acf_values = (
                whitened
                if whitened is not None and whitened.shape == residual.shape
                else residual
            )
            lag, acf = _acf(acf_values)
            if whitened is not None and whitened.shape == residual.shape:
                axes[1].plot(
                    residual_x,
                    whitened,
                    color="#AA8370",
                    lw=0.8,
                    alpha=0.75,
                    label="whitened residual",
                )
            axes[1].set_xlabel(residual_xlabel)
            axes[1].set_ylabel("Residual / declared σ")
            axes[1].grid(True, alpha=0.24)
            inset = axes[1].inset_axes((0.68, 0.12, 0.29, 0.76))
            inset.stem(lag, acf, linefmt="#777777", markerfmt="o", basefmt=" ")
            inset.set_title("ACF", fontsize=8)
            inset.set_xlabel("lag", fontsize=7)
            inset.set_ylabel("ρ", fontsize=7)
            inset.tick_params(labelsize=7)
            axes[1].legend(fontsize=8)
    _caption(
        figure,
        "Raw/background/fit/components and residual ACF use measured native points only; observed profile is uncalibrated conditional data.",
    )
    return figure


def _preferred_width_role(payload: Mapping[str, Any]) -> str | None:
    bands = _sequence(_mapping(payload.get("settings")).get("bands"))
    roles = [
        str(_mapping(band).get("role")) for band in bands if _mapping(band).get("role")
    ]
    if "band_2176" in roles:
        return "band_2176"
    return roles[0] if roles else None


def _plot_area_widths(payload: Mapping[str, Any]) -> Figure:
    figure = _figure((10, 5.5))
    axes = figure.subplots(1, 2, squeeze=False)[0]
    plotted = False
    for index, field in enumerate(("areas", "fwhm_cm1")):
        axis = axes[index]
        title = "Area ratios" if field == "areas" else "Fitted widths"
        axis.set_title(title)
        width_role = _preferred_width_role(payload)
        for model_index, model_id in enumerate(("R", "S", "RS", "R_W", "RS_W", "E3")):
            if field == "areas":
                for ratio_id, style in (
                    ("band_2176/CN", "-"),
                    ("band_2176/CC_total", "--"),
                ):
                    for group_id, x, y in _group_ratio_observations(
                        payload, model_id, ratio_id
                    ):
                        axis.plot(
                            x, y, marker=".", linestyle=style,
                            color=_COLORS[model_index % len(_COLORS)],
                            label=f"{model_id} {ratio_id} {group_id[:8]}",
                        )
                        plotted = True
                continue
            elif width_role is not None:
                # The role-index fallback in _group_role_observations maps the
                # canonical raw ``fwhm_cm1`` record field; never use a
                # potentially unrelated first component.
                series = _group_role_observations(
                    payload, model_id, width_role, "observed_fwhm_cm1"
                )
            else:
                series = _group_observations(payload, model_id, field)
            for group_id, x, y in series:
                axis.plot(
                    x, y, marker=".", linestyle="-",
                    color=_COLORS[model_index % len(_COLORS)],
                    label=f"{model_id} {group_id[:8]}",
                )
                plotted = True
        if field == "areas":
            axis.set_ylabel("Area ratio (dimensionless)")
        else:
            axis.set_ylabel("FWHM (cm⁻¹)")
        axis.set_xlabel("Applied voltage (V)")
        axis.grid(True, alpha=0.24)
        if axis.lines:
            axis.legend(fontsize=7, ncol=2)
        else:
            _unavailable(axis)
    if not plotted:
        for axis in axes:
            _unavailable(axis)
    _caption(
        figure,
        "Each line is one fitted group/sweep, identified by its exported group ID prefix; metals and sweeps are not pooled. "
        "Only explicitly detected, separated 2176 ratios are shown. Widths are model-conditional, not instrument calibration.",
    )
    return figure


def _iter_nested(payload: Mapping[str, Any], keys: tuple[str, ...]):
    """Yield values for diagnostic keys at any payload nesting level."""

    def walk(value: object, prefix: str = ""):
        if isinstance(value, Mapping):
            for key, item in value.items():
                key_text = str(key)
                label = f"{prefix}.{key_text}" if prefix else key_text
                if key_text in keys:
                    if isinstance(item, Mapping):
                        for subkey, subvalue in item.items():
                            yield f"{label}.{subkey}", subvalue
                    elif isinstance(item, Sequence) and not isinstance(
                        item, (str, bytes)
                    ):
                        for index, subvalue in enumerate(item):
                            yield f"{label}.{index}", subvalue
                    else:
                        yield label, item
                yield from walk(item, label)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, item in enumerate(value):
                yield from walk(item, f"{prefix}[{index}]")

    yield from walk(payload)


def _numeric_leaves(value: object, prefix: str) -> list[tuple[str, float]]:
    if isinstance(value, Mapping):
        result: list[tuple[str, float]] = []
        for key, item in value.items():
            result.extend(_numeric_leaves(item, f"{prefix}.{key}"))
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result = []
        for index, item in enumerate(value):
            result.extend(_numeric_leaves(item, f"{prefix}.{index}"))
        return result
    number = _number(value)
    return [] if number is None else [(prefix, number)]


def _plot_counterfactual_shapley(payload: Mapping[str, Any]) -> Figure:
    figure = _figure((9, 9))
    quantities = (
        ("apex_cm1", "Analytic summed-profile apex"),
        ("centroid_cm1", "Finite-window centroid"),
        ("registration_shift_cm1", "Rigid registration shift"),
    )
    features = (
        ("center", "C", "-"),
        ("relative_proportion", "P", "--"),
        ("width", "W", ":"),
    )
    axes = figure.subplots(3, 1, squeeze=False)[:, 0]
    groups = list(_groups(payload))
    selected = None
    for group_index, group in enumerate(groups):
        if any(
            _sequence(
                _mapping(_mapping(model).get("observables"))
                .get("counterfactuals", {})
                .get("records")
            )
            for model in _models(group).values()
        ):
            selected = (group_index, group)
            break
    for axis, (quantity, title) in zip(axes, quantities):
        axis.set_title(title)
        plotted = False
        if selected is not None:
            for model_index, (model_id, model) in enumerate(
                _models(selected[1]).items()
            ):
                counterfactuals = _mapping(
                    _mapping(_mapping(model).get("observables")).get("counterfactuals")
                )
                records = _sequence(counterfactuals.get("records"))
                for feature, label, style in features:
                    points = []
                    for raw_record in records:
                        record = _mapping(raw_record)
                        decomposition = _mapping(
                            _mapping(record.get("shapley")).get(quantity)
                        )
                        voltage = _number(record.get("voltage"))
                        effect = _number(
                            _mapping(decomposition.get("values")).get(feature)
                        )
                        if (
                            decomposition.get("status") == "available"
                            and decomposition.get("conservation") is True
                            and voltage is not None
                            and effect is not None
                        ):
                            points.append((voltage, effect))
                    if points:
                        points.sort()
                        axis.plot(
                            [x for x, _ in points],
                            [y for _, y in points],
                            color=_COLORS[model_index % len(_COLORS)],
                            linestyle=style,
                            marker=".",
                            label=f"{model_id}: {label}",
                        )
                        plotted = True
        if plotted:
            axis.axhline(0, color="0.65", linewidth=0.6)
            axis.set_xlabel("Applied potential (V)")
            axis.set_ylabel("Shift contribution (cm⁻¹)")
            axis.legend(fontsize=6, ncol=3)
        else:
            _unavailable(
                axis, "Unavailable: no recorded, conserving Shapley decomposition"
            )
    group_scope = (
        f"group {selected[0] + 1} of {len(groups)}"
        if selected is not None
        else "no group"
    )
    _caption(
        figure,
        f"First group with recorded decompositions: {group_scope}; all its models. "
        "C=center, P=relative proportion, W=width. Each quantity is separate; "
        "contributions sum to target minus reference. All groups remain in JSON/CSV. "
        "Descriptive profile recomposition, not a causal or mechanism assignment.",
    )
    return figure


def _injection_cases(payload: Mapping[str, Any]):
    """Yield case rows from the uncertainty module's recorded protocol."""

    def walk(value: object):
        if isinstance(value, Mapping):
            for key, item in value.items():
                if str(key) == "injection_recovery" and isinstance(item, Mapping):
                    for case in _sequence(item.get("cases")):
                        if isinstance(case, Mapping):
                            yield case
                yield from walk(item)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for item in value:
                yield from walk(item)

    yield from walk(payload)


def _plot_injection_recovery(payload: Mapping[str, Any]) -> Figure:
    figure = _figure((8.5, 5.5))
    axis = _axes(figure, "Injection recovery")
    rows: list[tuple[str, float, float, str]] = []
    for index, item in enumerate(_injection_cases(payload)):
        if item.get("status") not in {None, "ok", "available"}:
            continue
        metric = "area"
        truth = _number(item.get("truth", item.get("true", item.get("area"))))
        estimate = _number(
            item.get("estimate", item.get("fitted", item.get("estimated_area")))
        )
        if truth is None or estimate is None:
            metric = "center"
            truth = _number(item.get("center"))
            estimate = _number(item.get("estimated_center"))
        if truth is None or estimate is None:
            continue
        rows.append(
            (
                str(item.get("record_id", item.get("case_id", index))),
                truth,
                estimate,
                metric,
            )
        )
    if not rows:
        _unavailable(axis, "Unavailable: no injection-recovery run recorded")
    else:
        metric_names = {row[3] for row in rows}
        for index, (label, truth, estimate, metric) in enumerate(rows):
            axis.scatter(
                truth, estimate, color=_COLORS[index % len(_COLORS)], label=label
            )
        lower = min(min(row[1], row[2]) for row in rows)
        upper = max(max(row[1], row[2]) for row in rows)
        if lower == upper:
            lower -= 0.5
            upper += 0.5
        axis.plot(
            [lower, upper], [lower, upper], "--", color="#777777", label="identity"
        )
        axis.set_xlabel("Injected value (declared units)")
        axis.set_ylabel("Recovered value (declared units)")
        if len(metric_names) == 1:
            metric = next(iter(metric_names))
            axis.set_title(f"Injection recovery · {metric}")
        axis.legend(fontsize=7, ncol=2)
    _caption(
        figure,
        "Injection recovery is an optional diagnostic and does not validate an observed molecular assignment.",
    )
    return figure


def build_potential_response_figures(payload: Mapping[str, Any]) -> dict[str, Figure]:
    """Build report figures from a serialized payload without refitting.

    The returned mapping owns ordinary matplotlib ``Figure`` instances.  Callers
    must close or clear them after export.  The function is safe for UI calls:
    all matplotlib object creation is serialized by the repository lock and no
    backend selection or global rc mutation is performed.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("Potential-response plotting requires a mapping payload.")
    with MATPLOTLIB_LOCK:
        figures = {
            "component_slopes": _plot_component_slopes(payload),
            "envelope_shift": _plot_envelope_shift(payload),
            "voltage_trajectories": _plot_voltage_trajectories(payload),
            "native_fit_residual": _plot_native_fit_residual(payload),
            "area_widths": _plot_area_widths(payload),
            "counterfactual_shapley": _plot_counterfactual_shapley(payload),
            "injection_recovery": _plot_injection_recovery(payload),
        }
        return figures


def figure_svg_bytes(figure: Figure) -> bytes:
    """Serialize one figure for standalone HTML embedding."""
    with MATPLOTLIB_LOCK:
        stream = BytesIO()
        figure.savefig(stream, format="svg", metadata={"Date": None})
        return stream.getvalue()


__all__ = ["MODEL_ORDER", "build_potential_response_figures", "figure_svg_bytes"]
