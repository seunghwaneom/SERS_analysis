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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import ScaledTranslation

from .chart_theme import COMPONENT_SERIES_COLORS
from .plotting import MATPLOTLIB_LOCK
from .potential_response_types import canonical_role
from .visuals import PublicationStyle, publication_rc_context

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
_COLORS = COMPONENT_SERIES_COLORS
_CAPTION_RECT = (0.0, 0.14, 1.0, 0.83)
_REVIEWED_PANEL_RECT = (0.0, 0.30, 1.0, 0.68)
_REVIEWED_CAPTION_RECT = (0.0, 0.0, 1.0, 0.28)
_REVIEWED_SHAPLEY_PANEL_RECT = (0.0, 0.30, 1.0, 0.68)
_REVIEWED_SHAPLEY_CAPTION_RECT = (0.0, 0.0, 1.0, 0.28)
_REVIEWED_AREA_WIDTHS_PANEL_RECT = (0.0, 0.36, 1.0, 0.56)
_REVIEWED_AREA_WIDTHS_CAPTION_RECT = (0.0, 0.0, 1.0, 0.34)
_REVIEWED_VOLTAGE_TRAJECTORIES_PANEL_RECT = (0.0, 0.34, 1.0, 0.60)
_REVIEWED_VOLTAGE_TRAJECTORIES_CAPTION_RECT = (0.0, 0.0, 1.0, 0.32)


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
                residual_x, residual, color=_COLORS[0], lw=0.9, label="residual (observed − fit)"
            )
            acf_values = (
                whitened
                if whitened is not None and whitened.shape == residual.shape
                else residual
            )
            lag, acf = _acf(acf_values)
            top_axis = axes[1]
            if whitened is not None and whitened.shape == residual.shape:
                # The whitened residual is dimensionless; the residual keeps
                # intensity units, so each gets its own y axis.
                whitened_axis = axes[1].twinx()
                whitened_axis.plot(
                    residual_x,
                    whitened,
                    color="#AA8370",
                    lw=0.8,
                    alpha=0.75,
                    label="whitened residual",
                )
                whitened_axis.set_ylabel("Whitened residual (AR(1), ÷σ; dimensionless)")
                whitened_axis.legend(fontsize=8, loc="lower left")
                top_axis = whitened_axis
            axes[1].set_xlabel(residual_xlabel)
            axes[1].set_ylabel("Residual (observed − fit, intensity units)")
            axes[1].grid(True, alpha=0.24)
            # On the top axis so the twin's lines never cover the ACF.
            inset = top_axis.inset_axes((0.68, 0.12, 0.29, 0.76))
            inset.stem(lag, acf, linefmt="#777777", markerfmt="o", basefmt=" ")
            inset.set_title(
                "ACF (whitened)" if acf_values is whitened else "ACF (residual)", fontsize=8
            )
            inset.set_xlabel("lag", fontsize=7)
            inset.set_ylabel("ρ", fontsize=7)
            inset.tick_params(labelsize=7)
            axes[1].legend(fontsize=8, loc="upper left")
    _caption(
        figure,
        "Raw/background/fit/components and residual ACF use measured native points only; observed profile is uncalibrated conditional data.",
    )
    return figure


def _selected_native_fit_record(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    record_id: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    """Resolve one native-fit row without iteration-order fallbacks.

    The ordinary report builder intentionally keeps its historical first-row
    diagnostic behavior.  Reviewed preparation uses this separate resolver so
    that every identity is explicit and an ambiguous producer payload fails
    before any artist is constructed.
    """

    if not all(
        isinstance(value, str) and value.strip()
        for value in (group_id, model_id, record_id)
    ):
        raise ValueError("Reviewed native-fit selection requires non-empty IDs.")
    groups = _groups(payload)
    matching_groups = [
        group for group in groups if group.get("group_id") == group_id
    ]
    if len(matching_groups) != 1:
        if not matching_groups:
            raise ValueError(f"Unknown reviewed group_id: {group_id!r}.")
        raise ValueError(f"Duplicate reviewed group_id: {group_id!r}.")
    group = matching_groups[0]
    models = _models(group)
    if model_id not in models:
        raise ValueError(
            f"Unknown reviewed model_id {model_id!r} for group_id {group_id!r}."
        )
    model = models[model_id]
    if not isinstance(model, Mapping):
        raise ValueError(f"Reviewed model {model_id!r} is malformed.")
    declared_model_id = model.get("model_id")
    if declared_model_id != model_id:
        raise ValueError(
            f"Reviewed model ID mismatch: key {model_id!r} declares "
            f"{declared_model_id!r}."
        )
    raw_records = model.get("records")
    if isinstance(raw_records, Mapping):
        for key, value in raw_records.items():
            if not isinstance(value, Mapping) or value.get("record_id") != key:
                raise ValueError(
                    f"Reviewed record ID mismatch for model_id {model_id!r}."
                )
    records = _records(model)
    matching_records = [
        record for record in records if record.get("record_id") == record_id
    ]
    if len(matching_records) != 1:
        if not matching_records:
            raise ValueError(
                f"Unknown reviewed record_id {record_id!r} for "
                f"group_id {group_id!r}, model_id {model_id!r}."
            )
        raise ValueError(
            f"Duplicate reviewed record_id {record_id!r} for "
            f"group_id {group_id!r}, model_id {model_id!r}."
        )
    return group, model, matching_records[0]


def _selected_area_width_records(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    record_id: str,
    component_role: str | None = None,
    component_candidate_id: str | None = None,
    ratio_numerator: str | None = None,
    ratio_denominator: str | None = None,
) -> tuple[
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    str,
]:
    """Resolve one explicitly selected stored component or ratio row.

    The area/width family is intentionally not derived from native arrays or
    raw parameter settings.  Settings are used only to validate the requested
    closed role/candidate or ratio identity; quantities come from the sealed
    observable row joined to the admitted model record by ``record_id``.
    """

    def setting_components() -> dict[str, str]:
        bands = _sequence(_mapping(payload.get("settings")).get("bands"))
        if not bands:
            raise ValueError(
                "Reviewed area_widths selection requires sealed settings bands."
            )
        declared: dict[str, str] = {}
        for index, band in enumerate(bands):
            band_map = _mapping(band)
            raw_role = band_map.get("role")
            candidate = band_map.get("candidate_id")
            if not isinstance(raw_role, str) or not raw_role.strip():
                raise ValueError(
                    f"Reviewed area_widths settings band {index} has no role."
                )
            if not isinstance(candidate, str) or not candidate.strip():
                raise ValueError(
                    f"Reviewed area_widths settings band {index} has no candidate."
                )
            role = canonical_role(raw_role)
            if role in declared:
                raise ValueError(
                    f"Reviewed area_widths settings role {role!r} is duplicated."
                )
            declared[role] = candidate
        return declared

    def validate_component_identity(
        declared: Mapping[str, str],
    ) -> None:
        assert component_role is not None
        assert component_candidate_id is not None
        expected_candidate = declared.get(component_role)
        if expected_candidate is None:
            raise ValueError(
                f"Reviewed area_widths component role {component_role!r} is "
                "not declared in sealed settings."
            )
        if expected_candidate != component_candidate_id:
            raise ValueError(
                f"Reviewed area_widths component candidate {component_candidate_id!r} "
                f"does not match sealed settings for role {component_role!r}."
            )

    def validate_ratio_identity(
        declared: Mapping[str, str],
    ) -> None:
        assert ratio_numerator is not None
        assert ratio_denominator is not None
        allowed = set(declared) | {"CC_total"}
        unknown = {
            value
            for value in (ratio_numerator, ratio_denominator)
            if value not in allowed
        }
        if unknown:
            raise ValueError(
                "Reviewed area_widths ratio component is not declared in sealed "
                f"settings: {sorted(unknown)}."
            )
        if ratio_numerator == ratio_denominator:
            raise ValueError(
                "Reviewed area_widths ratio numerator and denominator must differ."
            )

    if component_role is None and (
        ratio_numerator is None or ratio_denominator is None
    ):
        raise ValueError(
            "Reviewed area_widths selection requires a component role or an "
            "ordered stored ratio identity."
        )
    component_mode = component_role is not None
    if component_mode and (
        ratio_numerator is not None or ratio_denominator is not None
    ):
        raise ValueError(
            "Reviewed area_widths component and ratio selections are mutually exclusive."
        )
    if component_mode and component_candidate_id is None:
        raise ValueError(
            "Reviewed area_widths component selection requires both "
            "component_role and component_candidate_id."
        )
    group, model, selected_record = _selected_native_fit_record(
        payload,
        group_id=group_id,
        model_id=model_id,
        record_id=record_id,
    )
    admitted_records = _strict_model_records(model, model_id=model_id)
    admitted_ids = {str(item["record_id"]) for item in admitted_records}
    if record_id not in admitted_ids:
        raise ValueError(
            f"Unknown reviewed record_id {record_id!r} for model_id {model_id!r}."
        )
    observables = model.get("observables")
    if not isinstance(observables, Mapping):
        raise ValueError(
            f"Reviewed model {model_id!r} has no sealed observables payload."
        )
    if observables.get("model_id") != model_id:
        raise ValueError(
            f"Reviewed observables model ID mismatch for model_id {model_id!r}."
        )
    raw_rows = observables.get("records")
    if not isinstance(raw_rows, list):
        raise ValueError("Reviewed area_widths observable records must be an array.")
    observable_by_id: dict[str, Mapping[str, Any]] = {}
    for index, raw_row in enumerate(raw_rows):
        if not isinstance(raw_row, Mapping):
            raise ValueError(
                f"Reviewed area_widths observable record {index} is malformed."
            )
        row_id = raw_row.get("record_id")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(
                f"Reviewed area_widths observable record {index} has an invalid ID."
            )
        if row_id in observable_by_id:
            raise ValueError(
                f"Duplicate reviewed observable record_id {row_id!r}."
            )
        if row_id not in admitted_ids:
            raise ValueError(
                f"Reviewed observable record_id {row_id!r} is outside model_id "
                f"{model_id!r} record scope."
            )
        observable_by_id[row_id] = raw_row
    observable_row = observable_by_id.get(record_id)
    if observable_row is None:
        raise ValueError(
            f"Reviewed observable record_id {record_id!r} is missing from "
            f"model_id {model_id!r} observables."
        )
    declared_components = setting_components()
    if component_mode:
        validate_component_identity(declared_components)
    else:
        validate_ratio_identity(declared_components)
    observable_status = observable_row.get("status")
    selected_voltage = _number(selected_record.get("voltage"))
    observable_voltage = _number(observable_row.get("voltage"))
    if observable_status == "available":
        if selected_voltage is None or observable_voltage is None:
            raise ValueError(
                f"Reviewed area_widths record_id {record_id!r} has an unavailable "
                "stored voltage."
            )
        if selected_voltage != observable_voltage:
            raise ValueError(
                f"Reviewed area_widths stored voltage mismatch for record_id "
                f"{record_id!r}."
            )
    elif "voltage" in observable_row and observable_row.get("voltage") is not None:
        if selected_voltage is None or observable_voltage != selected_voltage:
            raise ValueError(
                f"Reviewed area_widths stored voltage mismatch for record_id "
                f"{record_id!r}."
            )

    if component_mode:
        assert component_role is not None
        if observable_status != "available":
            unavailable_status = (
                observable_status
                if isinstance(observable_status, str) and observable_status
                else "not_recorded"
            )
            return (
                group,
                model,
                selected_record,
                observable_row,
                {
                    "status": unavailable_status,
                    "reason": observable_row.get("reason"),
                    "candidate_id": component_candidate_id,
                    "full_axis_area": None,
                    "observed_fwhm_cm1": None,
                    "area_status": unavailable_status,
                    "observed_fwhm_status": unavailable_status,
                },
                "component",
            )
        components = observable_row.get("components")
        if not isinstance(components, Mapping):
            raise ValueError(
                f"Reviewed area_widths record_id {record_id!r} has no component map."
            )
        component = components.get(component_role)
        if not isinstance(component, Mapping):
            raise ValueError(
                f"Reviewed area_widths component role {component_role!r} is not "
                f"recorded for record_id {record_id!r}."
            )
        if component.get("role") != component_role:
            raise ValueError(
                f"Reviewed area_widths component role mismatch for "
                f"{component_role!r}."
            )
        selected_candidate = component.get("candidate_id")
        if not isinstance(selected_candidate, str) or not selected_candidate.strip():
            raise ValueError(
                f"Reviewed area_widths component role {component_role!r} has no "
                "recorded candidate identity."
            )
        if component_candidate_id != selected_candidate:
            raise ValueError(
                f"Reviewed area_widths candidate mismatch for component role "
                f"{component_role!r}."
            )
        return (
            group,
            model,
            selected_record,
            observable_row,
            component,
            "component",
        )

    assert ratio_numerator is not None
    assert ratio_denominator is not None
    if observable_status != "available":
        unavailable_status = (
            observable_status
            if isinstance(observable_status, str) and observable_status
            else "not_recorded"
        )
        return (
            group,
            model,
            selected_record,
            observable_row,
            {
                "status": unavailable_status,
                "reason": observable_row.get("reason"),
                "value": None,
                "log_ratio": None,
                "log_status": unavailable_status,
            },
            "ratio",
        )
    ratio_id = f"{ratio_numerator}/{ratio_denominator}"
    ratios = observables.get("ratios")
    if not isinstance(ratios, Mapping):
        raise ValueError(
            f"Reviewed model {model_id!r} has no sealed area ratio mappings."
        )
    ratio = ratios.get(ratio_id)
    if not isinstance(ratio, Mapping):
        raise ValueError(
            f"Reviewed stored area ratio {ratio_id!r} is not recorded."
        )
    if (
        ratio.get("numerator") != ratio_numerator
        or ratio.get("denominator") != ratio_denominator
    ):
        raise ValueError(
            f"Reviewed stored area ratio {ratio_id!r} has inconsistent "
            "numerator/denominator identity."
        )
    series = ratio.get("series")
    if not isinstance(series, list):
        raise ValueError(f"Reviewed stored area ratio {ratio_id!r} series is malformed.")
    ratio_by_id: dict[str, Mapping[str, Any]] = {}
    for index, raw_row in enumerate(series):
        if not isinstance(raw_row, Mapping):
            raise ValueError(
                f"Reviewed stored area ratio {ratio_id!r} row {index} is malformed."
            )
        row_id = raw_row.get("record_id")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(
                f"Reviewed stored area ratio {ratio_id!r} row {index} has an invalid ID."
            )
        if row_id in ratio_by_id:
            raise ValueError(
                f"Duplicate reviewed area ratio record_id {row_id!r}."
            )
        if row_id not in admitted_ids:
            raise ValueError(
                f"Reviewed area ratio record_id {row_id!r} is outside model_id "
                f"{model_id!r} record scope."
            )
        ratio_by_id[row_id] = raw_row
    ratio_row = ratio_by_id.get(record_id)
    if ratio_row is None:
        raise ValueError(
            f"Reviewed stored area ratio {ratio_id!r} has no row for record_id "
            f"{record_id!r}."
        )
    ratio_voltage = _number(ratio_row.get("voltage"))
    if selected_voltage is None or ratio_voltage is None or ratio_voltage != selected_voltage:
        raise ValueError(
            f"Reviewed area ratio stored voltage mismatch for record_id "
            f"{record_id!r}."
        )
    return (
        group,
        model,
        selected_record,
        observable_row,
        ratio_row,
        "ratio",
    )


def _strict_model_records(
    model: Mapping[str, Any], *, model_id: str
) -> list[Mapping[str, Any]]:
    """Return the model's admitted record scope without dropping malformed rows."""

    raw_records = model.get("records")
    if not isinstance(raw_records, list):
        raise ValueError(
            f"Reviewed model {model_id!r} requires an admitted records array."
        )
    records: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, raw_record in enumerate(raw_records):
        if not isinstance(raw_record, Mapping):
            raise ValueError(
                f"Reviewed model {model_id!r} record {index} is malformed."
            )
        record_id = raw_record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(
                f"Reviewed model {model_id!r} record {index} has an invalid ID."
            )
        if record_id in seen:
            raise ValueError(
                f"Duplicate reviewed record_id {record_id!r} for model_id "
                f"{model_id!r}."
            )
        seen.add(record_id)
        records.append(raw_record)
    return records


def _reviewed_voltage_series(
    value: object,
    *,
    location: str,
    length: int,
    required: bool = False,
) -> list[float | None] | None:
    """Validate one stored trajectory series without changing its alignment."""

    if value is None:
        if required:
            raise ValueError(f"{location} is required.")
        return None
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray)
    ):
        raise ValueError(f"{location} must be an array.")
    if len(value) != length:
        raise ValueError(
            f"{location} length {len(value)} does not match the admitted "
            f"model-record length {length}."
        )
    result: list[float | None] = []
    for index, item in enumerate(value):
        if item is None:
            result.append(None)
            continue
        number = _number(item)
        if number is None:
            raise ValueError(f"{location}[{index}] must be finite or null.")
        result.append(number)
    return result


def _selected_voltage_trajectory_records(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    record_ids: tuple[str, ...],
    component_role: str,
    component_candidate_id: str,
) -> dict[str, Any]:
    """Resolve one ordered, settings-bound voltage trajectory selection.

    This resolver deliberately works from the complete producer payload.  It
    validates the model/observable join and every stored trajectory axis before
    returning selected indices; it never joins by voltage, sorts duplicate
    voltages, or reconstructs a missing branch from model parameters.
    """

    if not all(
        isinstance(value, str) and value.strip()
        for value in (
            group_id,
            model_id,
            component_role,
            component_candidate_id,
        )
    ):
        raise ValueError(
            "Reviewed voltage_trajectories selection requires non-empty IDs."
        )
    if not isinstance(record_ids, tuple) or not record_ids:
        raise ValueError(
            "Reviewed voltage_trajectories selection requires a non-empty "
            "record_ids tuple."
        )
    if any(not isinstance(value, str) or not value.strip() for value in record_ids):
        raise ValueError(
            "Reviewed voltage_trajectories record_ids must contain non-empty IDs."
        )
    if len(record_ids) != len(set(record_ids)):
        raise ValueError(
            "Reviewed voltage_trajectories record_ids must be unique."
        )

    raw_groups = payload.get("groups")
    if not isinstance(raw_groups, list):
        raise ValueError("Reviewed voltage_trajectories payload groups must be an array.")
    matching_groups: list[Mapping[str, Any]] = []
    for index, raw_group in enumerate(raw_groups):
        if not isinstance(raw_group, Mapping):
            raise ValueError(
                f"Reviewed voltage_trajectories group {index} is malformed."
            )
        if raw_group.get("group_id") == group_id:
            matching_groups.append(raw_group)
    if len(matching_groups) != 1:
        if not matching_groups:
            raise ValueError(f"Unknown reviewed group_id: {group_id!r}.")
        raise ValueError(f"Duplicate reviewed group_id: {group_id!r}.")
    group = matching_groups[0]

    models = group.get("models")
    if not isinstance(models, Mapping):
        raise ValueError(
            f"Reviewed group_id {group_id!r} models must be an object."
        )
    if model_id not in models:
        raise ValueError(
            f"Unknown reviewed model_id {model_id!r} for group_id {group_id!r}."
        )
    model = models[model_id]
    if not isinstance(model, Mapping):
        raise ValueError(f"Reviewed model {model_id!r} is malformed.")
    if model.get("model_id") != model_id:
        raise ValueError(
            f"Reviewed model ID mismatch: key {model_id!r} declares "
            f"{model.get('model_id')!r}."
        )
    model_records = _strict_model_records(model, model_id=model_id)
    model_record_ids = tuple(str(item["record_id"]) for item in model_records)
    model_record_by_id = {
        model_record_ids[index]: model_records[index]
        for index in range(len(model_records))
    }

    selected_indices: list[int] = []
    previous_index = -1
    for record_id in record_ids:
        index = next(
            (
                index
                for index, candidate_id in enumerate(model_record_ids)
                if candidate_id == record_id
            ),
            None,
        )
        if index is None:
            raise ValueError(
                f"Unknown reviewed record_id {record_id!r} for group_id "
                f"{group_id!r}, model_id {model_id!r}."
            )
        if index <= previous_index:
            raise ValueError(
                "Reviewed voltage_trajectories record_ids must be an in-order "
                "subsequence of the admitted model records."
            )
        selected_indices.append(index)
        previous_index = index

    settings = payload.get("settings")
    bands = _mapping(settings).get("bands")
    if not isinstance(bands, Sequence) or isinstance(
        bands, (str, bytes, bytearray)
    ):
        raise ValueError(
            "Reviewed voltage_trajectories selection requires sealed settings bands."
        )
    declared_components: dict[str, str] = {}
    for index, raw_band in enumerate(bands):
        if not isinstance(raw_band, Mapping):
            raise ValueError(
                f"Reviewed voltage_trajectories settings band {index} is malformed."
            )
        raw_role = raw_band.get("role")
        candidate = raw_band.get("candidate_id")
        if not isinstance(raw_role, str) or not raw_role.strip():
            raise ValueError(
                f"Reviewed voltage_trajectories settings band {index} has no role."
            )
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError(
                f"Reviewed voltage_trajectories settings band {index} has no candidate."
            )
        try:
            role = canonical_role(raw_role)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Reviewed voltage_trajectories settings band {index} has an "
                "invalid role."
            ) from error
        if role in declared_components:
            raise ValueError(
                f"Reviewed voltage_trajectories settings role {role!r} is duplicated."
            )
        declared_components[role] = candidate
    if component_role not in declared_components:
        raise ValueError(
            f"Reviewed voltage_trajectories component role {component_role!r} "
            "is not declared in sealed settings."
        )
    if declared_components[component_role] != component_candidate_id:
        raise ValueError(
            f"Reviewed voltage_trajectories component candidate "
            f"{component_candidate_id!r} does not match sealed settings for role "
            f"{component_role!r}."
        )

    observables = model.get("observables")
    if not isinstance(observables, Mapping):
        raise ValueError(
            f"Reviewed model {model_id!r} has no sealed observables payload."
        )
    if observables.get("model_id") != model_id:
        raise ValueError(
            f"Reviewed observables model ID mismatch for model_id {model_id!r}."
        )
    raw_observable_records = observables.get("records")
    if not isinstance(raw_observable_records, list):
        raise ValueError(
            "Reviewed voltage_trajectories observable records must be an array."
        )
    if len(raw_observable_records) != len(model_records):
        raise ValueError(
            "Reviewed voltage_trajectories observable records must have the exact "
            "admitted model-record length."
        )
    observable_records: list[Mapping[str, Any]] = []
    observable_ids: list[str] = []
    for index, raw_row in enumerate(raw_observable_records):
        if not isinstance(raw_row, Mapping):
            raise ValueError(
                f"Reviewed voltage_trajectories observable record {index} is malformed."
            )
        row_id = raw_row.get("record_id")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(
                f"Reviewed voltage_trajectories observable record {index} has an "
                "invalid ID."
            )
        if row_id in observable_ids:
            raise ValueError(
                f"Duplicate reviewed observable record_id {row_id!r}."
            )
        if row_id != model_record_ids[index]:
            raise ValueError(
                "Reviewed voltage_trajectories observable records must remain in "
                "the exact original model-record order."
            )
        model_voltage = _number(model_records[index].get("voltage"))
        observable_voltage = _number(raw_row.get("voltage"))
        if model_voltage is None or observable_voltage is None:
            raise ValueError(
                f"Reviewed voltage_trajectories record_id {row_id!r} requires a "
                "finite model and observable voltage."
            )
        if model_voltage != observable_voltage:
            raise ValueError(
                f"Reviewed voltage_trajectories voltage mismatch for record_id "
                f"{row_id!r}."
            )
        observable_ids.append(row_id)
        observable_records.append(raw_row)
    if tuple(observable_ids) != model_record_ids:
        raise ValueError(
            "Reviewed voltage_trajectories observable IDs do not match the "
            "admitted model-record scope."
        )

    trajectories = observables.get("trajectories")
    if not isinstance(trajectories, Mapping):
        raise ValueError(
            "Reviewed voltage_trajectories trajectories must be an object."
        )
    trajectory_status = trajectories.get("status")
    if not isinstance(trajectory_status, str) or not trajectory_status:
        raise ValueError(
            "Reviewed voltage_trajectories trajectories status is unavailable."
        )
    n_records = len(model_records)
    full_voltage: list[float | None] | None = None
    mode: str | None = None
    fitted_centers: list[float | None] | None = None
    free_centers: list[float | None] | None = None
    imposed_linear: list[float | None] | None = None
    imposed_quadratic: list[float | None] | None = None
    if trajectory_status == "available":
        raw_voltage = _reviewed_voltage_series(
            trajectories.get("voltage"),
            location="Reviewed voltage_trajectories trajectories.voltage",
            length=n_records,
            required=True,
        )
        assert raw_voltage is not None
        if any(
            value is None or value != _number(model_records[index].get("voltage"))
            for index, value in enumerate(raw_voltage)
        ):
            raise ValueError(
                "Reviewed voltage_trajectories voltage axis does not match the "
                "admitted model records."
            )
        full_voltage = raw_voltage
        u0 = _number(trajectories.get("u0"))
        if u0 is None:
            raise ValueError(
                "Reviewed voltage_trajectories trajectories.u0 must be finite."
            )
        if u0 != _number(group.get("u0")):
            raise ValueError(
                "Reviewed voltage_trajectories origin disagrees with its "
                "admitted group."
            )
        expected_origin = _number(_mapping(settings).get("u0"))
        if expected_origin is None:
            admitted_voltages = np.unique([
                _number(record.get("voltage")) for record in model_records
            ])
            if not np.isfinite(admitted_voltages).all():
                raise ValueError("Reviewed trajectory origin requires admitted potentials.")
            expected_origin = float(np.mean(admitted_voltages))
        if u0 != expected_origin:
            raise ValueError(
                "Reviewed voltage_trajectories origin disagrees with sealed settings."
            )
        for name in ("u_relative_to_u0", "u_relative_to_reference"):
            relative = trajectories.get(name)
            if relative is not None:
                _reviewed_voltage_series(
                    relative,
                    location=f"Reviewed voltage_trajectories trajectories.{name}",
                    length=n_records,
                )
        center_modes = trajectories.get("center_modes")
        if not isinstance(center_modes, Mapping):
            raise ValueError(
                "Reviewed voltage_trajectories center_modes must be an object."
            )
        raw_mode = center_modes.get(component_role)
        if not isinstance(raw_mode, str) or raw_mode not in {
            "free",
            "linear",
            "quadratic",
        }:
            raise ValueError(
                f"Reviewed voltage_trajectories mode for role {component_role!r} "
                "is unavailable or unsupported."
            )
        mode = raw_mode

        fitted_root = trajectories.get("fitted_trajectories")
        if not isinstance(fitted_root, Mapping):
            raise ValueError(
                "Reviewed voltage_trajectories fitted trajectories are malformed."
            )
        fitted_map = fitted_root.get("centers_cm1")
        if not isinstance(fitted_map, Mapping) or component_role not in fitted_map:
            raise ValueError(
                f"Reviewed voltage_trajectories fitted centers are missing role "
                f"{component_role!r}."
            )
        fitted_centers = _reviewed_voltage_series(
            fitted_map.get(component_role),
            location=(
                "Reviewed voltage_trajectories "
                f"fitted_trajectories.centers_cm1.{component_role}"
            ),
            length=n_records,
            required=True,
        )

        def branch_series(
            branch_name: str,
        ) -> list[float | None] | None:
            branch = trajectories.get(branch_name)
            if branch is None:
                return None
            if not isinstance(branch, Mapping):
                raise ValueError(
                    f"Reviewed voltage_trajectories {branch_name} is malformed."
                )
            centers = branch.get("centers_cm1")
            if centers is None:
                return None
            if not isinstance(centers, Mapping):
                raise ValueError(
                    f"Reviewed voltage_trajectories {branch_name}.centers_cm1 "
                    "is malformed."
                )
            if component_role not in centers:
                return None
            return _reviewed_voltage_series(
                centers[component_role],
                location=(
                    "Reviewed voltage_trajectories "
                    f"{branch_name}.centers_cm1.{component_role}"
                ),
                length=n_records,
                required=True,
            )

        free_centers = branch_series("free_trajectories")
        imposed_linear = branch_series("imposed_linear_predictions")
        imposed_quadratic = branch_series("imposed_quadratic_predictions")

        reference_id = trajectories.get("u_ref_record_id")
        reference_voltage = _number(trajectories.get("reference_voltage"))
        reference_measured = trajectories.get("u_ref_is_measured_record")
        if not isinstance(reference_measured, bool):
            raise ValueError(
                "Reviewed voltage_trajectories u_ref_is_measured_record must be "
                "boolean."
            )
        if reference_id is not None:
            if (
                not isinstance(reference_id, str)
                or reference_id not in model_record_by_id
                or reference_measured is not True
            ):
                raise ValueError(
                    "Reviewed voltage_trajectories u_ref_record_id is outside "
                    "the admitted model-record scope."
                )
            expected_reference_voltage = _number(
                model_record_by_id[reference_id].get("voltage")
            )
            if (
                reference_voltage is None
                or expected_reference_voltage is None
                or reference_voltage != expected_reference_voltage
            ):
                raise ValueError(
                    "Reviewed voltage_trajectories reference voltage does not "
                    "match its admitted record."
                )
        elif reference_voltage is not None or reference_measured is True:
            raise ValueError(
                "Reviewed voltage_trajectories cannot retain measured reference "
                "metadata without a reference record ID."
            )
    elif trajectory_status == "unavailable":
        mode = None
    else:
        raise ValueError(
            f"Reviewed voltage_trajectories trajectories status {trajectory_status!r} "
            "is unsupported."
        )

    registration = observables.get("registration")
    if not isinstance(registration, Mapping):
        raise ValueError(
            "Reviewed voltage_trajectories registration must be an object."
        )
    registration_status = registration.get("status")
    if not isinstance(registration_status, str) or not registration_status:
        raise ValueError(
            "Reviewed voltage_trajectories registration status is unavailable."
        )
    if registration_status not in {"available", "unavailable"}:
        raise ValueError(
            f"Reviewed voltage_trajectories registration status "
            f"{registration_status!r} is unsupported."
        )
    raw_registration_series = registration.get("series")
    if not isinstance(raw_registration_series, list):
        raise ValueError(
            "Reviewed voltage_trajectories registration series must be an array."
        )
    registration_root_reason = registration.get("reason")
    if registration_status == "unavailable" and not raw_registration_series and (
        not isinstance(registration_root_reason, str)
        or not registration_root_reason
    ):
        raise ValueError(
            "Reviewed voltage_trajectories unavailable registration requires "
            "a stored reason."
        )
    if registration_status == "available" and not raw_registration_series:
        raise ValueError(
            "Reviewed voltage_trajectories available registration has no rows."
        )
    registration_records: list[Mapping[str, Any]] = []
    registration_ids: list[str] = []
    if raw_registration_series:
        if len(raw_registration_series) != n_records:
            raise ValueError(
                "Reviewed voltage_trajectories registration series must have the "
                "exact admitted model-record length."
            )
        curve_definition = registration.get("curve_definition")
        positive_shift_convention = registration.get(
            "positive_shift_convention"
        )
        reference_covariance_status = registration.get(
            "reference_covariance_status"
        )
        if curve_definition != "fitted_CC_envelope_on_target_native_window":
            raise ValueError(
                "Reviewed voltage_trajectories registration requires the stored "
                "fitted CC-envelope target-native-window curve definition."
            )
        if positive_shift_convention != "target_higher_wavenumber":
            raise ValueError(
                "Reviewed voltage_trajectories registration has an unsupported "
                "stored positive-shift convention."
            )
        if (
            reference_covariance_status
            != "not_propagated_point_estimate_only_unless_bootstrap"
        ):
            raise ValueError(
                "Reviewed voltage_trajectories registration has an unsupported "
                "stored reference-covariance status."
            )
        for index, raw_row in enumerate(raw_registration_series):
            if not isinstance(raw_row, Mapping):
                raise ValueError(
                    f"Reviewed voltage_trajectories registration row {index} is "
                    "malformed."
                )
            row_id = raw_row.get("record_id")
            if not isinstance(row_id, str) or not row_id.strip():
                raise ValueError(
                    f"Reviewed voltage_trajectories registration row {index} has "
                    "an invalid ID."
                )
            if row_id in registration_ids:
                raise ValueError(
                    f"Duplicate reviewed registration record_id {row_id!r}."
                )
            if row_id != model_record_ids[index]:
                raise ValueError(
                    "Reviewed voltage_trajectories registration rows must remain "
                    "in the exact original model-record order."
                )
            row_voltage = _number(raw_row.get("voltage"))
            model_voltage = _number(model_records[index].get("voltage"))
            if (
                row_voltage is None
                or model_voltage is None
                or row_voltage != model_voltage
            ):
                raise ValueError(
                    f"Reviewed voltage_trajectories registration voltage mismatch "
                    f"for record_id {row_id!r}."
                )
            row_status = raw_row.get("status")
            if not isinstance(row_status, str) or not row_status:
                raise ValueError(
                    f"Reviewed voltage_trajectories registration row {row_id!r} "
                    "has no status."
                )
            if row_status not in {
                "available",
                "unavailable",
                "reference",
                "qualified_boundary",
                "qualified_multiple_minima",
            }:
                raise ValueError(
                    f"Reviewed voltage_trajectories registration row {row_id!r} "
                    f"has unsupported status {row_status!r}."
                )
            row_reason = raw_row.get("reason")
            if row_status == "unavailable":
                if not isinstance(row_reason, str) or not row_reason:
                    raise ValueError(
                        f"Reviewed voltage_trajectories unavailable registration "
                        f"row {row_id!r} requires a stored reason."
                    )
            elif row_reason is not None and not isinstance(row_reason, str):
                raise ValueError(
                    f"Reviewed voltage_trajectories registration row {row_id!r} "
                    "has a non-text reason."
                )
            if (
                raw_row.get("positive_shift_convention")
                != "target_higher_wavenumber"
            ):
                raise ValueError(
                    f"Reviewed voltage_trajectories registration row {row_id!r} "
                    "has an unsupported stored positive-shift convention."
                )
            if (
                raw_row.get("reference_covariance_status")
                != "not_propagated_point_estimate_only_unless_bootstrap"
            ):
                raise ValueError(
                    f"Reviewed voltage_trajectories registration row {row_id!r} "
                    "has an unsupported stored reference-covariance status."
                )
            if row_status == "unavailable":
                if raw_row.get("shift_cm1") is not None:
                    raise ValueError(
                        f"Reviewed voltage_trajectories unavailable registration "
                        f"row {row_id!r} has a stored shift."
                    )
            else:
                shift = _number(raw_row.get("shift_cm1"))
                if shift is None:
                    raise ValueError(
                        f"Reviewed voltage_trajectories registration row {row_id!r} "
                        "has no finite stored shift."
                    )
            registration_ids.append(row_id)
            registration_records.append(raw_row)
        if tuple(registration_ids) != model_record_ids:
            raise ValueError(
                "Reviewed voltage_trajectories registration IDs do not match the "
                "admitted model-record scope."
            )
        registration_reference_id = registration.get("reference_record_id")
        registration_reference_voltage = _number(
            registration.get("reference_voltage")
        )
        registration_reference_measured = registration.get(
            "reference_is_measured_record"
        )
        if not isinstance(registration_reference_measured, bool):
            raise ValueError(
                "Reviewed voltage_trajectories registration measured-reference "
                "flag is unavailable."
            )
        if (
            not isinstance(registration_reference_id, str)
            or registration_reference_id not in model_record_by_id
            or registration_reference_measured is not True
        ):
            raise ValueError(
                "Reviewed voltage_trajectories registration reference ID is outside "
                "the admitted model-record scope."
            )
        expected_reference_voltage = _number(
            model_record_by_id[registration_reference_id].get("voltage")
        )
        if (
            registration_reference_voltage is None
            or expected_reference_voltage is None
            or registration_reference_voltage != expected_reference_voltage
        ):
            raise ValueError(
                "Reviewed voltage_trajectories registration reference voltage does "
                "not match its admitted record."
            )
        reference_rows = [
            row
            for row in registration_records
            if row.get("status") == "reference"
        ]
        if len(reference_rows) > 1:
            raise ValueError(
                "Reviewed voltage_trajectories registration has duplicate "
                "reference rows."
            )
        if reference_rows:
            reference_row = reference_rows[0]
            if (
                reference_row.get("record_id") != registration_reference_id
                or _number(reference_row.get("voltage"))
                != registration_reference_voltage
                or _number(reference_row.get("shift_cm1")) != 0.0
                or reference_row.get("reference_difference_is_identity") is not True
            ):
                raise ValueError(
                    "Reviewed voltage_trajectories registration reference identity "
                    "is inconsistent."
                )
        elif registration_status != "unavailable":
            raise ValueError(
                "Reviewed voltage_trajectories registration is missing its "
                "stored reference row."
            )
        if trajectory_status == "available":
            trajectory_reference_id = trajectories.get("u_ref_record_id")
            if trajectory_reference_id != registration_reference_id:
                raise ValueError(
                    "Reviewed voltage_trajectories trajectory and registration "
                    "reference IDs disagree."
                )
            if _number(trajectories.get("reference_voltage")) != registration_reference_voltage:
                raise ValueError(
                    "Reviewed voltage_trajectories trajectory and registration "
                    "reference voltages disagree."
                )
    selected_records = tuple(model_records[index] for index in selected_indices)
    selected_observables = tuple(
        observable_records[index] for index in selected_indices
    )
    selected_registration = (
        tuple(registration_records[index] for index in selected_indices)
        if registration_records
        else ()
    )
    return {
        "group": group,
        "model": model,
        "model_records": tuple(model_records),
        "observable_records": tuple(observable_records),
        "selected_records": selected_records,
        "selected_observables": selected_observables,
        "selected_registration": selected_registration,
        "selected_indices": tuple(selected_indices),
        "model_record_ids": model_record_ids,
        "trajectories": trajectories,
        "registration": registration,
        "trajectory_status": trajectory_status,
        "registration_records": tuple(registration_records),
        "registration_status": registration_status,
        "full_voltage": full_voltage,
        "mode": mode,
        "fitted_centers": fitted_centers,
        "free_centers": free_centers,
        "imposed_linear": imposed_linear,
        "imposed_quadratic": imposed_quadratic,
        "component_role": component_role,
        "component_candidate_id": component_candidate_id,
    }


def _selected_counterfactual_shapley_records(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    record_id: str,
) -> tuple[
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
]:
    """Resolve one target and its original reference from sealed C evidence.

    Counterfactual rows are keyed by record identity, never by their stored
    voltage.  The model's fitted-record array is the admitted scope for both
    the selected target and the counterfactual root reference.
    """

    group, model, _ = _selected_native_fit_record(
        payload,
        group_id=group_id,
        model_id=model_id,
        record_id=record_id,
    )
    admitted_records = _strict_model_records(model, model_id=model_id)
    admitted_by_id = {
        str(item["record_id"]): item for item in admitted_records
    }
    selected_record = admitted_by_id.get(record_id)
    if selected_record is None:
        # This is defensive (the native resolver already checks it), but keeps
        # the counterfactual contract explicit if the native path changes.
        raise ValueError(
            f"Unknown reviewed record_id {record_id!r} for model_id {model_id!r}."
        )

    observables = model.get("observables")
    if not isinstance(observables, Mapping):
        raise ValueError(
            f"Reviewed model {model_id!r} has no sealed observables payload."
        )
    counterfactuals = observables.get("counterfactuals")
    if not isinstance(counterfactuals, Mapping):
        raise ValueError(
            f"Reviewed model {model_id!r} has no sealed counterfactual payload."
        )
    if counterfactuals.get("status") != "available":
        reason = counterfactuals.get("reason")
        suffix = f": {reason}" if isinstance(reason, str) and reason else ""
        raise ValueError(
            f"Reviewed counterfactual Shapley diagnostics are unavailable{suffix}."
        )
    reference_id = counterfactuals.get("reference_record_id")
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError(
            "Reviewed counterfactual reference_record_id must be a non-empty ID."
        )
    reference_record = admitted_by_id.get(reference_id)
    if reference_record is None:
        raise ValueError(
            f"Reviewed counterfactual reference_record_id {reference_id!r} "
            f"is outside model_id {model_id!r} record scope."
        )
    selected_voltage = _number(selected_record.get("voltage"))
    if selected_voltage is None:
        raise ValueError(
            f"Reviewed selected record_id {record_id!r} has no finite voltage."
        )
    reference_voltage = _number(counterfactuals.get("reference_voltage"))
    fitted_reference_voltage = _number(reference_record.get("voltage"))
    if (
        reference_voltage is None
        or fitted_reference_voltage is None
        or reference_voltage != fitted_reference_voltage
    ):
        raise ValueError(
            f"Reviewed counterfactual reference voltage mismatch for "
            f"record_id {reference_id!r}."
        )
    raw_counterfactual_records = counterfactuals.get("records")
    if not isinstance(raw_counterfactual_records, list):
        raise ValueError("Reviewed counterfactual records must be an array.")
    target_rows: list[Mapping[str, Any]] = []
    seen_counterfactual_ids: set[str] = set()
    for index, raw_row in enumerate(raw_counterfactual_records):
        if not isinstance(raw_row, Mapping):
            raise ValueError(f"Reviewed counterfactual record {index} is malformed.")
        row_id = raw_row.get("record_id")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(
                f"Reviewed counterfactual record {index} has an invalid ID."
            )
        if row_id in seen_counterfactual_ids:
            raise ValueError(
                f"Duplicate reviewed counterfactual record_id {row_id!r}."
            )
        seen_counterfactual_ids.add(row_id)
        if row_id not in admitted_by_id:
            raise ValueError(
                f"Reviewed counterfactual record_id {row_id!r} is outside "
                f"model_id {model_id!r} record scope."
            )
        if row_id == record_id:
            target_rows.append(raw_row)
    if len(target_rows) != 1:
        if not target_rows:
            raise ValueError(
                f"Unknown reviewed counterfactual record_id {record_id!r} for "
                f"group_id {group_id!r}, model_id {model_id!r}."
            )
        raise ValueError(
            f"Duplicate reviewed counterfactual record_id {record_id!r}."
        )
    target_row = target_rows[0]
    target_voltage = _number(target_row.get("voltage"))
    if (
        target_voltage is None
        or target_voltage != selected_voltage
    ):
        raise ValueError(
            f"Reviewed counterfactual target voltage mismatch for "
            f"record_id {record_id!r}."
        )
    return group, model, selected_record, reference_record, target_row


def _reviewed_figure_size(
    figsize: tuple[float, float],
    *,
    family: str,
) -> tuple[float, float]:
    try:
        width, height = (float(figsize[0]), float(figsize[1]))
    except (TypeError, ValueError, IndexError) as error:
        raise ValueError(
            f"Reviewed {family} figsize must be a positive pair."
        ) from error
    if (
        isinstance(figsize, (str, bytes))
        or len(figsize) != 2
        or not np.isfinite(width)
        or not np.isfinite(height)
        or width <= 0
        or height <= 0
    ):
        raise ValueError(f"Reviewed {family} figsize must be a positive pair.")
    return width, height


def _reviewed_style_values(
    font_size_pt: float,
    line_width_pt: float,
    *,
    family: str,
) -> tuple[float, float]:
    try:
        font_size_value = float(font_size_pt)
        line_width_value = float(line_width_pt)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Reviewed {family} font size and line width must be finite numbers."
        ) from error
    if (
        not np.isfinite(font_size_value)
        or font_size_value < 7.0
        or not np.isfinite(line_width_value)
        or line_width_value < 0.8
    ):
        raise ValueError(
            f"Reviewed {family} font size must be at least 7 pt and line width "
            "must be at least 0.8 pt."
        )
    return font_size_value, line_width_value


def _selected_counterfactual_shapley_figure(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    record_id: str,
    figsize: tuple[float, float],
    font_size_pt: float = 8.0,
    line_width_pt: float = 0.8,
) -> Figure:
    """Build one fixed-size three-panel Shapley decomposition figure."""

    if not isinstance(payload, Mapping):
        raise TypeError("Reviewed potential-response plotting requires a mapping.")
    width, height = _reviewed_figure_size(
        figsize,
        family="counterfactual-shapley",
    )
    font_size_value, line_width_value = _reviewed_style_values(
        font_size_pt,
        line_width_pt,
        family="counterfactual-shapley",
    )
    (
        group,
        model,
        selected_record,
        reference_record,
        target_row,
    ) = _selected_counterfactual_shapley_records(
        payload,
        group_id=group_id,
        model_id=model_id,
        record_id=record_id,
    )
    observables = model["observables"]
    counterfactuals = observables["counterfactuals"]
    quantities = (
        ("apex_cm1", "Analytic summed-profile apex"),
        ("centroid_cm1", "Finite-window centroid"),
        ("registration_shift_cm1", "Rigid registration shift"),
    )
    features = ("center", "relative_proportion", "width")
    target_voltage = _number(target_row.get("voltage"))
    reference_voltage = _number(counterfactuals.get("reference_voltage"))
    target_status = target_row.get("status")
    target_reason = target_row.get("reason")
    reference_status = reference_record.get("status")
    if not isinstance(reference_status, str):
        reference_status = None
    if not isinstance(target_status, str):
        target_status = "unavailable"
    if not isinstance(target_reason, str) or not target_reason:
        target_reason = None
    with publication_rc_context(PublicationStyle(font_size=font_size_value)):
        figure = Figure(figsize=(width, height), layout="constrained")
        engine = figure.get_layout_engine()
        if engine is not None:
            engine.set(rect=_REVIEWED_SHAPLEY_PANEL_RECT)
        axes = figure.subplots(3, 1, squeeze=False)[:, 0]
        panel_artists: list[tuple[Any, Any]] = []
        status_renderer = FigureCanvasAgg(figure).get_renderer()
        shapley_map = target_row.get("shapley")
        for axis, (quantity, title) in zip(axes, quantities):
            axis.set_title(
                title,
                fontsize=font_size_value,
                pad=0.0,
                y=1.005,
            )
            decomposition = (
                _mapping(shapley_map).get(quantity)
                if isinstance(shapley_map, Mapping)
                else None
            )
            decomposition_map = _mapping(decomposition)
            raw_status = decomposition_map.get("status")
            decomposition_status = (
                raw_status if isinstance(raw_status, str) else "not_recorded"
            )
            raw_conservation = decomposition_map.get("conservation")
            conservation = (
                "true"
                if raw_conservation is True
                else "false"
                if raw_conservation is False
                else "not recorded"
            )
            values_map = decomposition_map.get("values")
            values: list[float] = []
            available = (
                target_status == "available"
                and decomposition_status == "available"
                and raw_conservation is True
                and isinstance(values_map, Mapping)
            )
            if available:
                for feature in features:
                    value = _number(values_map.get(feature))
                    if value is None:
                        available = False
                        break
                    values.append(value)
            reason = decomposition_map.get("reason")
            if not isinstance(reason, str) or not reason:
                if decomposition_status == "available" and raw_conservation is False:
                    reason = target_reason or "conservation_false"
                elif decomposition_status != "available" or target_status != "available":
                    reason = target_reason or "not_recorded"
                else:
                    reason = None
            panel_detail_parts = [
                f"status: {decomposition_status}",
                f"conservation: {conservation}",
            ]
            if reason is not None:
                panel_detail_parts.append(f"reason: {reason}")
            panel_detail = fill(
                "; ".join(panel_detail_parts),
                width=max(
                    18,
                    int(width * 72 * 0.72 / (font_size_value * 0.60)),
                ),
                break_long_words=True,
                break_on_hyphens=False,
            )
            panel_artist = axis.text(
                0.01,
                1.005,
                panel_detail,
                transform=axis.transAxes,
                ha="left",
                va="bottom",
                fontsize=font_size_value,
                color="#526965",
                wrap=False,
                clip_on=False,
            )
            panel_artists.append((axis, panel_artist))
            # Stack the title above the measured status block in physical
            # units, independent of the data axes' constrained-layout height.
            status_height = panel_artist.get_window_extent(status_renderer).height
            axis.title.set_verticalalignment("bottom")
            axis.title.set_transform(
                axis.transAxes
                + ScaledTranslation(
                    0.0,
                    status_height / figure.dpi + 4.0 / 72.0,
                    figure.dpi_scale_trans,
                )
            )
            if available:
                # Zero is a recorded contribution, not a missing-value marker.
                axis.bar(
                    list(features),
                    values,
                    color="#0072B2",
                    edgecolor="#163A37",
                    linewidth=line_width_pt,
                )
                axis.axhline(
                    0.0,
                    color="#777777",
                    linewidth=line_width_pt,
                )
                for feature, value in zip(features, values):
                    if value == 0.0:
                        # A short baseline marker keeps an actual zero
                        # distinguishable from an unavailable panel.
                        axis.plot(
                            [feature],
                            [0.0],
                            marker="_",
                            markersize=7.0,
                            markeredgewidth=line_width_value,
                            color="#163A37",
                            linestyle="None",
                        )
            axis.set_ylabel("Contribution (cm⁻¹)")
            axis.set_xlabel("Feature")
            axis.yaxis.set_major_formatter("{x:g}")
            axis.grid(True, axis="y", alpha=0.24, linewidth=line_width_value)
            axis.tick_params(width=line_width_value, labelsize=font_size_value)
            for spine in axis.spines.values():
                spine.set_linewidth(line_width_value)
        target_voltage_text = (
            f"{target_voltage:g} V" if target_voltage is not None else "voltage unavailable"
        )
        reference_voltage_text = (
            f"{reference_voltage:g} V"
            if reference_voltage is not None
            else "voltage unavailable"
        )
        reference_status_text = (
            reference_status if reference_status is not None else "not recorded"
        )
        target_status_text = f"target status: {target_status}"
        if target_status != "available":
            target_status_text += f" ({target_reason or 'not_recorded'})"
        quality_context: list[str] = []
        for label, source in (("group", group), ("model", model)):
            status = source.get("status")
            if isinstance(status, str) and status:
                quality_context.append(f"{label} status: {status}")
            if "flags" in source:
                flags = source.get("flags")
                if isinstance(flags, Sequence) and not isinstance(
                    flags, (str, bytes, bytearray)
                ):
                    flag_values = [str(flag) for flag in flags]
                    quality_context.append(
                        f"{label} flags: "
                        f"{', '.join(flag_values) if flag_values else 'none recorded'}"
                    )
        quality_context_text = (
            " Quality context: " + "; ".join(quality_context) + "."
            if quality_context
            else ""
        )
        caption = fill(
            (
                f"Selection: {group_id} · {model_id}; target: {record_id} "
                f"({target_voltage_text}); original reference: "
                f"{counterfactuals['reference_record_id']} "
                f"({reference_voltage_text}, status: {reference_status_text}); "
                f"{target_status_text}. Stored decompositions are in cm⁻¹; "
                f"{quality_context_text}"
                " no uncertainty or confidence interval is implied. "
                "Descriptive uncalibrated profile recomposition, not a causal "
                "or mechanism assignment."
            ),
            width=max(1, int(width * 72 * 0.96 / (font_size_value * 0.60))),
            break_long_words=True,
            break_on_hyphens=False,
        )
        caption_artist = figure.text(
            0.01,
            0.015,
            caption,
            fontsize=font_size_value,
            color="#526965",
            wrap=False,
            va="bottom",
        )
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        inverse = figure.transFigure.inverted()
        caption_bbox = caption_artist.get_window_extent(renderer).transformed(inverse)
        if (
            caption_bbox.x0 < _REVIEWED_SHAPLEY_CAPTION_RECT[0] - 1e-6
            or caption_bbox.x1 > _REVIEWED_SHAPLEY_CAPTION_RECT[2] + 1e-6
            or caption_bbox.y0 < _REVIEWED_SHAPLEY_CAPTION_RECT[1] - 1e-6
            or caption_bbox.y1 > _REVIEWED_SHAPLEY_CAPTION_RECT[3] + 1e-6
        ):
            raise ValueError(
                "Reviewed counterfactual-Shapley caption exceeds its allocated "
                "fixed-page area."
            )
        for axis in axes:
            axis_rect = axis.get_position()
            title_bbox = axis.title.get_window_extent(renderer).transformed(inverse)
            if (
                title_bbox.x0 < axis_rect.x0 - 1e-6
                or title_bbox.x1 > axis_rect.x1 + 1e-6
                or title_bbox.y0 < axis_rect.y1 - 1e-6
                or title_bbox.y1 > 1.0 + 1e-6
            ):
                raise ValueError(
                    "Reviewed counterfactual-Shapley quantity title exceeds "
                    "its dedicated header band."
                )
            position = axis.get_position()
            if (
                position.x0 < -1e-6
                or position.x1 > 1.0 + 1e-6
                or position.y0 < _REVIEWED_SHAPLEY_PANEL_RECT[1] - 1e-6
                or position.y1
                > _REVIEWED_SHAPLEY_PANEL_RECT[1]
                + _REVIEWED_SHAPLEY_PANEL_RECT[3]
                + 1e-6
            ):
                raise ValueError(
                    "Reviewed counterfactual-Shapley panels exceed the fixed-page "
                    "layout."
                )
            panel_artist = next(
                artist
                for owner, artist in panel_artists
                if owner is axis
            )
            panel_bbox = panel_artist.get_window_extent(renderer).transformed(inverse)
            if (
                panel_bbox.x0 < axis_rect.x0 - 1e-6
                or panel_bbox.x1 > axis_rect.x1 + 1e-6
                or panel_bbox.y0 < axis_rect.y1 - 1e-6
                or panel_bbox.y1 > 1.0 + 1e-6
                or panel_bbox.overlaps(axis_rect)
            ):
                raise ValueError(
                    "Reviewed counterfactual-Shapley status text exceeds its "
                    "own fixed-page panel/header band."
                )
            if panel_bbox.overlaps(title_bbox):
                raise ValueError(
                    "Reviewed counterfactual-Shapley status text exceeds its "
                    "own fixed-page panel/header band (quantity title overlap)."
                )
            for other_axis in axes:
                if other_axis is axis:
                    continue
                if panel_bbox.overlaps(other_axis.get_position()):
                    raise ValueError(
                        "Reviewed counterfactual-Shapley status text exceeds its "
                        "own fixed-page panel/header band (adjacent data overlap)."
                    )
            for other_axis in axes:
                blockers = (
                    [other_axis.title, other_axis.xaxis.label, other_axis.yaxis.label]
                    + list(other_axis.get_xticklabels())
                    + list(other_axis.get_yticklabels())
                )
                for blocker in blockers:
                    if not blocker.get_text():
                        continue
                    blocker_bbox = blocker.get_window_extent(renderer).transformed(
                        inverse
                    )
                    if panel_bbox.overlaps(blocker_bbox):
                        raise ValueError(
                            "Reviewed counterfactual-Shapley status text exceeds "
                            "its own fixed-page panel/header band (adjacent "
                            "label overlap)."
                        )
        if any(caption_bbox.overlaps(axis.get_position()) for axis in axes):
            raise ValueError(
                "Reviewed counterfactual-Shapley caption obscures stored panels."
            )
        # Keep these local references alive through the extent checks while
        # making it explicit that the selected reference is part of the scope.
        _ = (group, selected_record, reference_record)
        return figure


def _selected_area_width_figure(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    record_id: str,
    figsize: tuple[float, float],
    font_size_pt: float = 8.0,
    line_width_pt: float = 0.8,
    component_role: str | None = None,
    component_candidate_id: str | None = None,
    ratio_numerator: str | None = None,
    ratio_denominator: str | None = None,
) -> Figure:
    """Build the closed, selected area/width figure from stored quantities."""

    if not isinstance(payload, Mapping):
        raise TypeError("Reviewed potential-response plotting requires a mapping.")
    width, height = _reviewed_figure_size(figsize, family="area-widths")
    font_size_value, line_width_value = _reviewed_style_values(
        font_size_pt,
        line_width_pt,
        family="area-widths",
    )
    (
        group,
        model,
        selected_record,
        observable_row,
        metric,
        mode,
    ) = _selected_area_width_records(
        payload,
        group_id=group_id,
        model_id=model_id,
        record_id=record_id,
        component_role=component_role,
        component_candidate_id=component_candidate_id,
        ratio_numerator=ratio_numerator,
        ratio_denominator=ratio_denominator,
    )

    def status_text(source: Mapping[str, Any]) -> str:
        value = source.get("status")
        return value if isinstance(value, str) and value else "not recorded"

    def flags_text(source: Mapping[str, Any]) -> str:
        values = source.get("flags")
        if not isinstance(values, Sequence) or isinstance(
            values, (str, bytes, bytearray)
        ):
            return "not recorded"
        rendered = [str(value) for value in values]
        return ", ".join(dict.fromkeys(rendered)) if rendered else "none recorded"

    selected_voltage = _number(selected_record.get("voltage"))
    voltage_text = (
        f"{selected_voltage:g} V" if selected_voltage is not None else "not recorded"
    )
    quality_text = (
        f"group status={status_text(group)}, flags={flags_text(group)}; "
        f"model status={status_text(model)}, flags={flags_text(model)}; "
        f"record status={status_text(selected_record)}, "
        f"flags={flags_text(selected_record)}"
    )
    area_value = _number(metric.get("full_axis_area"))
    width_value = _number(metric.get("observed_fwhm_cm1"))
    area_status = metric.get("area_status")
    area_status_text = (
        area_status if isinstance(area_status, str) and area_status else "not recorded"
    )
    observed_width_status = metric.get("observed_fwhm_status")
    observed_width_status_text = (
        observed_width_status
        if isinstance(observed_width_status, str) and observed_width_status
        else "not recorded"
    )
    separation_status = metric.get("separation_status")
    separation_status_text = (
        separation_status
        if isinstance(separation_status, str) and separation_status
        else "not recorded"
    )
    detection_evidence = metric.get("detection_evidence")
    detection_status_text = "not recorded"
    detection_reason_text: str | None = None
    if isinstance(detection_evidence, Mapping):
        raw_detection_status = detection_evidence.get("status")
        if isinstance(raw_detection_status, str) and raw_detection_status:
            detection_status_text = raw_detection_status
        raw_detection_reason = detection_evidence.get("reason")
        if isinstance(raw_detection_reason, str) and raw_detection_reason:
            detection_reason_text = raw_detection_reason
    continuous_envelope = metric.get("continuous_envelope")
    width_reason_text: str | None = None
    if isinstance(continuous_envelope, Mapping):
        raw_width_reason = continuous_envelope.get("reason")
        if isinstance(raw_width_reason, str) and raw_width_reason:
            width_reason_text = raw_width_reason
    reason = metric.get("reason")
    reason_text = reason if isinstance(reason, str) and reason else None

    with publication_rc_context(PublicationStyle(font_size=font_size_value)):
        figure = Figure(figsize=(width, height), layout="constrained")

        def layout_error(message: str) -> None:
            figure.clear()
            figure.set_canvas(None)
            raise ValueError(message)

        engine = figure.get_layout_engine()
        if engine is not None:
            engine.set(rect=_REVIEWED_AREA_WIDTHS_PANEL_RECT)
        header_artists: list[tuple[Any, Any]] = []
        header_renderer = FigureCanvasAgg(figure).get_renderer()
        if mode == "component":
            axes = figure.subplots(2, 1, squeeze=False)[:, 0]
            assert component_role is not None
            candidate_text = (
                component_candidate_id
                if component_candidate_id is not None
                else str(metric.get("candidate_id", "not recorded"))
            )
            titles = (
                "Recorded full-axis area\n(counts*cm^-1)",
                "Analytic observed FWHM\n(cm^-1)",
            )
            values = (area_value, width_value)
            ylabels = ("Area (counts*cm^-1)", "FWHM (cm^-1)")
            for axis, title, value, ylabel in zip(axes, titles, values, ylabels):
                axis.set_title(
                    title,
                    fontsize=font_size_value,
                    pad=0.0,
                    y=1.005,
                )
                if value is None:
                    # Availability is carried by the measured header; keep
                    # status text out of the data rectangle.
                    axis.set_xticks([])
                    axis.set_yticks([])
                else:
                    axis.bar(
                        ["selected"],
                        [value],
                        color="#0072B2",
                        edgecolor="#163A37",
                        linewidth=line_width_value,
                    )
                    if value == 0.0:
                        axis.plot(
                            ["selected"],
                            [0.0],
                            marker="_",
                            markersize=8.0,
                            markeredgewidth=line_width_value,
                            color="#163A37",
                            linestyle="None",
                        )
                axis.set_ylabel(ylabel)
                axis.yaxis.set_major_formatter("{x:g}")
                axis.set_xlabel(f"{component_role} · {candidate_text}")
                axis.grid(True, axis="y", alpha=0.24, linewidth=line_width_value)
                axis.tick_params(width=line_width_value, labelsize=font_size_value)
                for spine in axis.spines.values():
                    spine.set_linewidth(line_width_value)
            area_value_text = (
                f"{area_value:g}" if area_value is not None else "unavailable"
            )
            width_value_text = (
                f"{width_value:g}" if width_value is not None else "unavailable"
            )
            area_header = (
                f"value={area_value_text}; area status={area_status_text}; "
                f"separation={separation_status_text}; "
                f"detection={detection_status_text}"
            )
            width_header = (
                f"value={width_value_text}; width status={observed_width_status_text}"
            )
            # Keep status in a measured header band above the data panels,
            # matching the accepted Shapley layout rather than packing it into
            # the caption or hiding it in an axes fraction.
            for axis, header_text in zip(axes, (area_header, width_header)):
                header_artist = axis.text(
                    0.01,
                    1.005,
                    fill(
                        header_text,
                        width=max(
                            18,
                            int(
                                width
                                * 72
                                * 0.75
                                / (font_size_value * 0.60)
                            ),
                        ),
                        break_long_words=True,
                        break_on_hyphens=False,
                    ),
                    transform=axis.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=font_size_value,
                    color="#526965",
                    wrap=False,
                    clip_on=False,
                )
                header_artists.append((axis, header_artist))
                status_height = header_artist.get_window_extent(
                    header_renderer
                ).height
                axis.title.set_verticalalignment("bottom")
                axis.title.set_transform(
                    axis.transAxes
                    + ScaledTranslation(
                        0.0,
                        status_height / figure.dpi + 4.0 / 72.0,
                        figure.dpi_scale_trans,
                    )
                )
            caption = (
                f"Selection: {group_id} · {model_id} · {record_id} "
                f"({voltage_text}); component role: {component_role}; "
                f"candidate: {candidate_text}; {quality_text}. "
                "Model-conditional stored quantities; no calibration inferred."
            )
            # Keep all recorded status/provenance text outside the data axes.
            # No raw parameter width is mentioned.
            if reason_text is not None:
                caption += f" Reason: {reason_text}."
            if detection_reason_text is not None:
                caption += f" Detection reason: {detection_reason_text}."
            if width_reason_text is not None:
                caption += f" Width reason: {width_reason_text}."
        else:
            axes = figure.subplots(1, 1, squeeze=False)[0]
            axis = axes[0]
            assert ratio_numerator is not None and ratio_denominator is not None
            ratio_id = f"{ratio_numerator}/{ratio_denominator}"
            ratio_status = metric.get("status")
            ratio_status_text = (
                ratio_status
                if isinstance(ratio_status, str) and ratio_status
                else "not recorded"
            )
            log_status = metric.get("log_status")
            log_status_text = (
                log_status if isinstance(log_status, str) and log_status else "not recorded"
            )
            ratio_value = _number(metric.get("value"))
            axis.set_title(
                f"Stored area ratio: {ratio_id}",
                fontsize=font_size_value,
                pad=3.0,
            )
            if ratio_status_text == "available" and ratio_value is not None:
                axis.bar(
                    ["selected"],
                    [ratio_value],
                    color="#0072B2",
                    edgecolor="#163A37",
                    linewidth=line_width_value,
                )
                if ratio_value == 0.0:
                    axis.plot(
                        ["selected"],
                        [0.0],
                        marker="_",
                        markersize=8.0,
                        markeredgewidth=line_width_value,
                        color="#163A37",
                        linestyle="None",
                    )
            else:
                # Availability is carried by the measured header; keep
                # status text out of the data rectangle.
                axis.set_xticks([])
                axis.set_yticks([])
            axis.set_ylabel("Stored ratio (dimensionless)")
            axis.yaxis.set_major_formatter("{x:g}")
            axis.set_xlabel(ratio_id)
            axis.grid(True, axis="y", alpha=0.24, linewidth=line_width_value)
            axis.tick_params(width=line_width_value, labelsize=font_size_value)
            for spine in axis.spines.values():
                spine.set_linewidth(line_width_value)
            ratio_header = (
                f"eligibility/status={ratio_status_text}; "
                f"log status={log_status_text}"
            )
            ratio_reason = metric.get("reason")
            if isinstance(ratio_reason, str) and ratio_reason:
                ratio_header += f"; reason={ratio_reason}"
            header_artist = axis.text(
                0.01,
                1.005,
                fill(
                    ratio_header,
                    width=max(
                        18,
                        int(
                            width * 72 * 0.92 / (font_size_value * 0.60)
                        ),
                    ),
                    break_long_words=True,
                    break_on_hyphens=False,
                ),
                transform=axis.transAxes,
                ha="left",
                va="bottom",
                fontsize=font_size_value,
                color="#526965",
                wrap=False,
                clip_on=False,
            )
            header_artists.append((axis, header_artist))
            status_height = header_artist.get_window_extent(header_renderer).height
            axis.title.set_verticalalignment("bottom")
            axis.title.set_transform(
                axis.transAxes
                + ScaledTranslation(
                    0.0,
                    status_height / figure.dpi + 4.0 / 72.0,
                    figure.dpi_scale_trans,
                )
            )
            ratio_value_text = (
                f"{ratio_value:g}"
                if ratio_status_text == "available" and ratio_value is not None
                else "unavailable"
            )
            caption = (
                f"Selection: {group_id} · {model_id} · {record_id} "
                f"({voltage_text}); ordered stored ratio: {ratio_id}; "
                f"ratio (dimensionless)={ratio_value_text}; "
                f"{quality_text}. Stored detected-positive-separated area "
                "ratio; no calibration inferred."
            )

        caption_artist = figure.text(
            0.01,
            0.015,
            fill(
                caption,
                width=max(
                    1,
                    int(width * 72 * 0.96 / (font_size_value * 0.60)),
                ),
                break_long_words=True,
                break_on_hyphens=False,
            ),
            fontsize=font_size_value,
            color="#526965",
            wrap=False,
            va="bottom",
        )
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        inverse = figure.transFigure.inverted()
        caption_bbox = caption_artist.get_window_extent(renderer).transformed(inverse)
        if (
            caption_bbox.x0 < _REVIEWED_AREA_WIDTHS_CAPTION_RECT[0] - 1e-6
            or caption_bbox.x1 > _REVIEWED_AREA_WIDTHS_CAPTION_RECT[2] + 1e-6
            or caption_bbox.y0 < _REVIEWED_AREA_WIDTHS_CAPTION_RECT[1] - 1e-6
            or caption_bbox.y1 > _REVIEWED_AREA_WIDTHS_CAPTION_RECT[3] + 1e-6
        ):
            layout_error(
                "Reviewed area-widths caption exceeds its allocated fixed-page area."
            )
        for axis in axes:
            position = axis.get_position()
            if (
                position.x0 < -1e-6
                or position.x1 > 1.0 + 1e-6
                or position.y0 < _REVIEWED_AREA_WIDTHS_PANEL_RECT[1] - 1e-6
                or position.y1
                > _REVIEWED_AREA_WIDTHS_PANEL_RECT[1]
                + _REVIEWED_AREA_WIDTHS_PANEL_RECT[3]
                + 1e-6
            ):
                layout_error(
                    "Reviewed area-widths panels exceed the fixed-page layout."
                )
            title_bbox = axis.title.get_window_extent(renderer).transformed(inverse)
            if (
                title_bbox.x0 < position.x0 - 1e-6
                or title_bbox.x1 > position.x1 + 1e-6
                or title_bbox.y0 < position.y1 - 1e-6
                or title_bbox.y1 > 1.0 + 1e-6
            ):
                layout_error(
                    "Reviewed area-widths quantity title exceeds its header band."
                )
            header_artist = next(
                artist for owner, artist in header_artists if owner is axis
            )
            header_bbox = header_artist.get_window_extent(renderer).transformed(
                inverse
            )
            if (
                header_bbox.x0 < position.x0 - 1e-6
                or header_bbox.x1 > position.x1 + 1e-6
                or header_bbox.y0 < position.y1 - 1e-6
                or header_bbox.y1 > 1.0 + 1e-6
                or header_bbox.overlaps(position)
                or header_bbox.overlaps(title_bbox)
            ):
                layout_error(
                    "Reviewed area-widths status text exceeds its measured "
                    "header band."
                )
            for other_axis in axes:
                if other_axis is axis:
                    continue
                if header_bbox.overlaps(other_axis.get_position()):
                    layout_error(
                        "Reviewed area-widths status text exceeds an adjacent "
                        "data panel."
                    )
            label_artists = (
                [
                    axis.xaxis.label,
                    axis.yaxis.label,
                    axis.xaxis.get_offset_text(),
                    axis.yaxis.get_offset_text(),
                ]
                + list(axis.get_xticklabels())
                + list(axis.get_yticklabels())
            )
            for label_artist in label_artists:
                if not label_artist.get_text():
                    continue
                label_bbox = label_artist.get_window_extent(renderer).transformed(
                    inverse
                )
                if (
                    label_bbox.x0 < 0.0 - 1e-6
                    or label_bbox.x1 > 1.0 + 1e-6
                    or label_bbox.y0 < 0.0 - 1e-6
                    or label_bbox.y1 > 1.0 + 1e-6
                ):
                    layout_error(
                        "Reviewed area-widths axis label exceeds the fixed-page "
                        "bounds."
                    )
                if label_bbox.overlaps(caption_bbox):
                    layout_error(
                        "Reviewed area-widths axis label collides with the "
                        "caption."
                    )
                if label_bbox.overlaps(header_bbox) or label_bbox.overlaps(
                    title_bbox
                ):
                    layout_error(
                        "Reviewed area-widths axis label collides with its "
                        "header."
                    )
                for other_axis in axes:
                    if other_axis is axis:
                        continue
                    if label_bbox.overlaps(other_axis.get_position()):
                        layout_error(
                            "Reviewed area-widths axis label collides with an "
                            "adjacent data panel."
                        )
        if any(caption_bbox.overlaps(axis.get_position()) for axis in axes):
            layout_error("Reviewed area-widths caption obscures stored data.")
        return figure


def _selected_voltage_trajectories_figure(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    record_ids: tuple[str, ...],
    component_role: str,
    component_candidate_id: str,
    figsize: tuple[float, float],
    font_size_pt: float = 8.0,
    line_width_pt: float = 0.8,
) -> Figure:
    """Build the closed, selected stored center/registration figure."""

    if not isinstance(payload, Mapping):
        raise TypeError("Reviewed potential-response plotting requires a mapping.")
    width, height = _reviewed_figure_size(
        figsize,
        family="voltage-trajectories",
    )
    font_size_value, line_width_value = _reviewed_style_values(
        font_size_pt,
        line_width_pt,
        family="voltage-trajectories",
    )
    resolved = _selected_voltage_trajectory_records(
        payload,
        group_id=group_id,
        model_id=model_id,
        record_ids=record_ids,
        component_role=component_role,
        component_candidate_id=component_candidate_id,
    )
    group = resolved["group"]
    model = resolved["model"]
    trajectories = resolved["trajectories"]
    registration = resolved["registration"]
    selected_indices = resolved["selected_indices"]
    selected_records = resolved["selected_records"]
    selected_observables = resolved["selected_observables"]
    selected_registration = resolved["selected_registration"]
    trajectory_status = resolved["trajectory_status"]
    registration_status = resolved["registration_status"]
    mode = resolved["mode"]
    full_voltage = resolved["full_voltage"]
    if full_voltage is None:
        x_values = [
            _number(record.get("voltage"))
            for record in resolved["model_records"]
        ]
    else:
        x_values = list(full_voltage)
    if any(value is None for value in x_values):
        raise ValueError(
            "Reviewed voltage_trajectories selected axes require finite voltages."
        )
    selected_x = np.asarray(
        [float(x_values[index]) for index in selected_indices],
        dtype=float,
    )

    def selected_values(
        values: list[float | None] | None,
    ) -> np.ndarray | None:
        if values is None:
            return None
        return np.asarray(
            [
                np.nan if values[index] is None else float(values[index])
                for index in selected_indices
            ],
            dtype=float,
        )

    def status_text(source: Mapping[str, Any]) -> str:
        value = source.get("status")
        return value if isinstance(value, str) and value else "not recorded"

    def flags_text(source: Mapping[str, Any]) -> str:
        values = source.get("flags")
        if not isinstance(values, Sequence) or isinstance(
            values, (str, bytes, bytearray)
        ):
            return "not recorded"
        rendered = [str(value) for value in values]
        return ", ".join(dict.fromkeys(rendered)) if rendered else "none recorded"

    def branch_text(values: list[float | None] | None) -> str:
        return "stored" if values is not None else "not recorded"

    def add_stored_series(
        axis: Any,
        values: list[float | None] | None,
        *,
        label: str,
        color: str,
        linestyle: str = "-",
        marker: str = "o",
    ) -> bool:
        selected = selected_values(values)
        if selected is None or not np.isfinite(selected).any():
            return False
        axis.plot(
            selected_x,
            selected,
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=line_width_value,
            markersize=3.5,
            label=label,
        )
        return True

    with publication_rc_context(PublicationStyle(font_size=font_size_value)):
        figure = Figure(figsize=(width, height), layout="constrained")

        def layout_error(message: str) -> None:
            figure.clear()
            figure.set_canvas(None)
            raise ValueError(message)

        engine = figure.get_layout_engine()
        if engine is not None:
            engine.set(rect=_REVIEWED_VOLTAGE_TRAJECTORIES_PANEL_RECT)
        axes = figure.subplots(2, 1, squeeze=False)[:, 0]
        center_axis, registration_axis = axes
        for axis in axes:
            axis.xaxis.set_major_formatter("{x:g}")
            axis.yaxis.set_major_formatter("{x:g}")
        center_axis.set_title(
            f"Stored center\n{component_role} · {component_candidate_id}",
            fontsize=font_size_value,
            pad=0.0,
            y=1.005,
        )
        center_axis.set_xlabel("Applied voltage (V)", fontsize=font_size_value)
        center_axis.set_ylabel("Center (cm⁻¹)", fontsize=font_size_value)
        registration_reference_id = registration.get("reference_record_id")
        registration_reference_voltage = _number(
            registration.get("reference_voltage")
        )
        trajectory_reference_id = trajectories.get("u_ref_record_id")
        trajectory_reference_voltage = _number(
            trajectories.get("reference_voltage")
        )
        registration_axis.set_title(
            "Stored CC-envelope registration",
            fontsize=font_size_value,
            pad=0.0,
            y=1.005,
        )

        center_plotted = False
        if trajectory_status == "available":
            center_plotted = add_stored_series(
                center_axis,
                resolved["fitted_centers"],
                label="stored fitted center",
                color="#163A37",
            )
            if mode == "free":
                center_plotted = (
                    add_stored_series(
                        center_axis,
                        resolved["free_centers"],
                        label="stored free center",
                        color="#0072B2",
                    )
                    or center_plotted
                )
            center_plotted = (
                add_stored_series(
                    center_axis,
                    resolved["imposed_linear"],
                    label="imposed linear prediction",
                    color="#D55E00",
                    linestyle="--",
                )
                or center_plotted
            )
            center_plotted = (
                add_stored_series(
                    center_axis,
                    resolved["imposed_quadratic"],
                    label="imposed quadratic prediction",
                    color="#009E73",
                    linestyle=":",
                )
                or center_plotted
            )
        if not center_plotted:
            center_axis.text(
                0.5,
                0.5,
                "Unavailable: no stored center values",
                transform=center_axis.transAxes,
                ha="center",
                va="center",
                fontsize=font_size_value,
            )
            center_axis.set_xticks([])
            center_axis.set_yticks([])
        else:
            center_axis.legend(
                fontsize=max(7.0, font_size_value),
                loc="upper left",
                frameon=False,
            )
        center_axis.grid(True, alpha=0.24, linewidth=line_width_value)

        registration_axis.set_xlabel(
            "Applied voltage (V)", fontsize=font_size_value
        )
        registration_axis.set_ylabel(
            "Registration shift (cm⁻¹)", fontsize=font_size_value
        )
        registration_values: list[float | None] = [
            _number(row.get("shift_cm1")) for row in selected_registration
        ]
        registration_plotted = False
        if selected_registration and registration_status in {"available", "unavailable"}:
            registration_array = np.asarray(
                [
                    np.nan if value is None else float(value)
                    for value in registration_values
                ],
                dtype=float,
            )
            if np.isfinite(registration_array).any():
                registration_axis.plot(
                    selected_x,
                    registration_array,
                    color="#0072B2",
                    linestyle="-",
                    marker="o",
                    linewidth=line_width_value,
                    markersize=3.5,
                    label="stored registration shift",
                )
                registration_plotted = True
        if not registration_plotted:
            registration_axis.text(
                0.5,
                0.5,
                "Unavailable: no stored registration values",
                transform=registration_axis.transAxes,
                ha="center",
                va="center",
                fontsize=font_size_value,
            )
            registration_axis.set_xticks([])
            registration_axis.set_yticks([])
        else:
            registration_axis.legend(
                fontsize=max(7.0, font_size_value),
                loc="upper left",
                frameon=False,
            )
        registration_axis.grid(True, alpha=0.24, linewidth=line_width_value)

        trajectory_header = fill(
            (
                f"status={trajectory_status}; mode={mode or 'not recorded'}; "
                f"stored fitted={branch_text(resolved['fitted_centers'])}; "
                f"free={branch_text(resolved['free_centers']) if mode == 'free' else 'not used'}; "
                f"linear={branch_text(resolved['imposed_linear'])}; "
                f"quadratic={branch_text(resolved['imposed_quadratic'])}"
            ),
            width=max(16, int(width * 72 * 0.75 / (font_size_value * 0.60))),
            break_long_words=True,
            break_on_hyphens=False,
        )
        registration_statuses = [
            row.get("status")
            for row in selected_registration
            if isinstance(row.get("status"), str)
        ]
        registration_reason = registration.get("reason")
        if not isinstance(registration_reason, str) or not registration_reason:
            registration_reason = "not recorded"
        registration_reasons = [
            row.get("reason")
            for row in selected_registration
            if isinstance(row.get("reason"), str) and row.get("reason")
        ]
        original_reference_status = "not recorded"
        original_reference_reason = "none"
        if isinstance(registration_reference_id, str):
            for row in resolved["registration_records"]:
                if row.get("record_id") == registration_reference_id:
                    value = row.get("status")
                    if isinstance(value, str) and value:
                        original_reference_status = value
                    reason = row.get("reason")
                    if isinstance(reason, str) and reason:
                        original_reference_reason = reason
                    break
        registration_header = fill(
            (
                f"status={registration_status}; selected statuses="
                f"{', '.join(dict.fromkeys(registration_statuses)) or 'none'}; "
                f"root reason={registration_reason}; "
                f"row reasons={', '.join(dict.fromkeys(registration_reasons)) or 'none'}; "
                f"reference={original_reference_status}"
            ),
            width=max(16, int(width * 72 * 0.75 / (font_size_value * 0.60))),
            break_long_words=True,
            break_on_hyphens=False,
        )
        header_artists: list[tuple[Any, Any]] = []
        header_renderer = FigureCanvasAgg(figure).get_renderer()
        for axis, header_text in (
            (center_axis, trajectory_header),
            (registration_axis, registration_header),
        ):
            header_artist = axis.text(
                0.01,
                1.005,
                header_text,
                transform=axis.transAxes,
                ha="left",
                va="bottom",
                fontsize=font_size_value,
                color="#526965",
                wrap=False,
                clip_on=False,
            )
            header_artists.append((axis, header_artist))
            status_height = header_artist.get_window_extent(header_renderer).height
            title_offset = status_height / figure.dpi + 4.0 / 72.0
            legend = axis.get_legend()
            if legend is not None:
                legend.set_loc("lower left")
                legend.borderaxespad = 0.0
                legend.set_bbox_to_anchor(
                    (0.0, 1.005),
                    transform=axis.transAxes
                    + ScaledTranslation(
                        0.0, title_offset, figure.dpi_scale_trans,
                    ),
                )
                title_offset += (
                    legend.get_window_extent(header_renderer).height / figure.dpi
                    + 4.0 / 72.0
                )
            axis.title.set_verticalalignment("bottom")
            axis.title.set_transform(
                axis.transAxes
                + ScaledTranslation(
                    0.0,
                    title_offset,
                    figure.dpi_scale_trans,
                )
            )
            axis.tick_params(
                width=line_width_value,
                labelsize=font_size_value,
            )
            for spine in axis.spines.values():
                spine.set_linewidth(line_width_value)

        record_ordinals = {
            record_id: index + 1
            for index, record_id in enumerate(resolved["model_record_ids"])
        }

        def display_record_id(record_id: str) -> str:
            parts = record_id.replace("\\", "/").rsplit("/", 1)
            if len(parts) == 1:
                return record_id
            return f"r{record_ordinals[record_id]}"

        path_labels = any(
            "/" in record_id or "\\" in record_id
            for record_id in (
                *record_ids, trajectory_reference_id or "", registration_reference_id or "",
            )
        )
        identity_note = (
            "rN maps to bound model-record order; full IDs are in data. "
            if path_labels else ""
        )
        u0 = _number(trajectories.get("u0"))
        u0_text = f"{u0:.17g} V" if u0 is not None else "unavailable"
        trajectory_reference_label = (
            f"{display_record_id(trajectory_reference_id)} @ {trajectory_reference_voltage:g} V"
            if isinstance(trajectory_reference_id, str)
            and trajectory_reference_voltage is not None
            else "unavailable"
        )
        registration_reference_label = (
            f"{display_record_id(registration_reference_id)} @ {registration_reference_voltage:g} V"
            if isinstance(registration_reference_id, str)
            and registration_reference_voltage is not None
            else "unavailable"
        )
        if (
            trajectory_reference_id is not None
            and trajectory_reference_id == registration_reference_id
            and trajectory_reference_voltage == registration_reference_voltage
        ):
            reference_text = (
                f"Trajectory/registration Uref={trajectory_reference_label}"
            )
        else:
            reference_text = (
                f"Trajectory Uref={trajectory_reference_label}; "
                f"registration Uref={registration_reference_label}"
            )
        selected_scope = ", ".join(display_record_id(record_id) for record_id in record_ids)
        selected_statuses = [
            status_text(row)
            for row in selected_records
        ]
        observable_statuses = [
            row.get("status")
            for row in selected_observables
            if isinstance(row.get("status"), str)
        ]
        selected_record_flags = [flags_text(row) for row in selected_records]
        caption = fill(
            (
                f"Selection {group_id} · {model_id}; role={component_role}; "
                f"candidate={component_candidate_id}; selected IDs=[{selected_scope}]. "
                f"Full model context: {len(resolved['model_record_ids'])} admitted "
                f"records retained in bound evidence. {identity_note}U0={u0_text}; "
                f"{reference_text}. Group="
                f"{status_text(group)}, flags={flags_text(group)}; model="
                f"{status_text(model)}, flags={flags_text(model)}; record status="
                f"{', '.join(dict.fromkeys(selected_statuses))}; "
                f"record-flags={', '.join(dict.fromkeys(selected_record_flags))}; "
                f"observables={', '.join(dict.fromkeys(observable_statuses)) or 'none'}; "
                f"registration reference={original_reference_status}/"
                f"{original_reference_reason}; "
                f"shift="
                f"{registration.get('positive_shift_convention', 'not recorded')}; "
                f"covariance="
                f"{registration.get('reference_covariance_status', 'not recorded')}. "
                "Stored values only; imposed predictions are not linearity "
                "evidence. Not scientific acceptance."
            ),
            width=max(
                1,
                int(width * 72 * 0.96 / (font_size_value * 0.60)),
            ),
            break_long_words=True,
            break_on_hyphens=False,
        )
        caption_artist = figure.text(
            0.01,
            0.015,
            caption,
            fontsize=font_size_value,
            color="#526965",
            wrap=False,
            va="bottom",
        )
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        # Settle locator and label positions before inspecting final extents.
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        inverse = figure.transFigure.inverted()
        caption_bbox = caption_artist.get_window_extent(renderer).transformed(inverse)
        if (
            caption_bbox.x0
            < _REVIEWED_VOLTAGE_TRAJECTORIES_CAPTION_RECT[0] - 1e-6
            or caption_bbox.x1
            > _REVIEWED_VOLTAGE_TRAJECTORIES_CAPTION_RECT[2] + 1e-6
            or caption_bbox.y0
            < _REVIEWED_VOLTAGE_TRAJECTORIES_CAPTION_RECT[1] - 1e-6
            or caption_bbox.y1
            > _REVIEWED_VOLTAGE_TRAJECTORIES_CAPTION_RECT[3] + 1e-6
        ):
            layout_error(
                "Reviewed voltage-trajectories caption exceeds its allocated "
                "fixed-page area."
            )

        def visible_tick_labels(axis: Any) -> list[Any]:
            # Axis drawing omits locator ticks outside the current view limits.
            labels = []
            for locations, artists, bounds in (
                (axis.get_xticks(), axis.get_xticklabels(), axis.get_xlim()),
                (axis.get_yticks(), axis.get_yticklabels(), axis.get_ylim()),
            ):
                lower, upper = sorted(bounds)
                labels.extend(
                    artist
                    for location, artist in zip(locations, artists, strict=True)
                    if lower <= location <= upper and artist.get_visible()
                )
            return labels

        for axis in axes:
            position = axis.get_position()
            if (
                position.x0 < -1e-6
                or position.x1 > 1.0 + 1e-6
                or position.y0
                < _REVIEWED_VOLTAGE_TRAJECTORIES_PANEL_RECT[1] - 1e-6
                or position.y1
                > _REVIEWED_VOLTAGE_TRAJECTORIES_PANEL_RECT[1]
                + _REVIEWED_VOLTAGE_TRAJECTORIES_PANEL_RECT[3]
                + 1e-6
            ):
                layout_error(
                    "Reviewed voltage-trajectories panels exceed the fixed-page "
                    "layout."
                )
            title_bbox = axis.title.get_window_extent(renderer).transformed(inverse)
            if (
                title_bbox.x0 < position.x0 - 1e-6
                or title_bbox.x1 > position.x1 + 1e-6
                or title_bbox.y0 < position.y1 - 1e-6
                or title_bbox.y1 > 1.0 + 1e-6
            ):
                layout_error(
                    "Reviewed voltage-trajectories title exceeds its header band."
                )
            header_artist = next(
                artist for owner, artist in header_artists if owner is axis
            )
            header_bbox = header_artist.get_window_extent(renderer).transformed(
                inverse
            )
            if (
                header_bbox.x0 < position.x0 - 1e-6
                or header_bbox.x1 > position.x1 + 1e-6
                or header_bbox.y0 < position.y1 - 1e-6
                or header_bbox.y1 > 1.0 + 1e-6
                or header_bbox.overlaps(position)
                or header_bbox.overlaps(title_bbox)
            ):
                layout_error(
                    "Reviewed voltage-trajectories status text exceeds its "
                    "measured header band."
                )
            for other_axis in axes:
                if other_axis is axis:
                    continue
                if header_bbox.overlaps(other_axis.get_position()):
                    layout_error(
                        "Reviewed voltage-trajectories status text exceeds an "
                        "adjacent data panel."
                    )
                blockers = (
                    [other_axis.title, other_axis.xaxis.label, other_axis.yaxis.label]
                    + visible_tick_labels(other_axis)
                )
                for blocker in blockers:
                    if not blocker.get_text():
                        continue
                    blocker_bbox = blocker.get_window_extent(renderer).transformed(
                        inverse
                    )
                    if header_bbox.overlaps(blocker_bbox):
                        layout_error(
                            "Reviewed voltage-trajectories status text exceeds an "
                            "adjacent axis label."
                        )
            legend = axis.get_legend()
            if legend is not None:
                legend_bbox = legend.get_window_extent(renderer).transformed(inverse)
                if (
                    legend_bbox.x0 < position.x0 - 1e-6
                    or legend_bbox.x1 > position.x1 + 1e-6
                    or legend_bbox.y0 < position.y1 - 1e-6
                    or legend_bbox.y1 > 1.0 + 1e-6
                    or legend_bbox.overlaps(caption_bbox)
                    or legend_bbox.overlaps(header_bbox)
                    or legend_bbox.overlaps(title_bbox)
                ):
                    layout_error(
                        "Reviewed voltage-trajectories legend exceeds its "
                        "dedicated header band."
                    )
                for other_axis in axes:
                    if other_axis is axis:
                        continue
                    if legend_bbox.overlaps(other_axis.get_position()):
                        layout_error(
                            "Reviewed voltage-trajectories legend overlaps an "
                            "adjacent data panel."
                        )
            label_artists = (
                [
                    axis.xaxis.label,
                    axis.yaxis.label,
                    axis.xaxis.get_offset_text(),
                    axis.yaxis.get_offset_text(),
                ]
                + visible_tick_labels(axis)
            )
            for label_artist in label_artists:
                if not label_artist.get_text():
                    continue
                label_bbox = label_artist.get_window_extent(renderer).transformed(
                    inverse
                )
                if (
                    label_bbox.x0 < 0.0 - 1e-6
                    or label_bbox.x1 > 1.0 + 1e-6
                    or label_bbox.y0 < 0.0 - 1e-6
                    or label_bbox.y1 > 1.0 + 1e-6
                    or label_bbox.overlaps(caption_bbox)
                    or label_bbox.overlaps(header_bbox)
                    or label_bbox.overlaps(title_bbox)
                ):
                    layout_error(
                        "Reviewed voltage-trajectories axis label exceeds the "
                        "fixed-page layout."
                    )
                for other_axis in axes:
                    if other_axis is axis:
                        continue
                    if label_bbox.overlaps(other_axis.get_position()):
                        layout_error(
                            "Reviewed voltage-trajectories axis label collides "
                            "with an adjacent data panel."
                        )
                    other_header = next(
                        artist
                        for owner, artist in header_artists
                        if owner is other_axis
                    )
                    other_header_bbox = other_header.get_window_extent(
                        renderer
                    ).transformed(inverse)
                    if label_bbox.overlaps(other_header_bbox):
                        layout_error(
                            "Reviewed voltage-trajectories axis label collides "
                            "with an adjacent status header."
                        )
        if any(caption_bbox.overlaps(axis.get_position()) for axis in axes):
            layout_error("Reviewed voltage-trajectories caption obscures stored panels.")
        return figure


def _selected_component_metric_rows(selected: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Project existing component quantities, retaining their recorded statuses."""
    rows = []
    role = selected["component_role"]
    for record, observable, index in zip(
        selected["selected_records"], selected["selected_observables"],
        selected["selected_indices"], strict=True,
    ):
        component = _mapping(_mapping(observable.get("components")).get(role))
        envelope = _mapping(component.get("continuous_envelope"))
        detection = _mapping(component.get("detection_evidence"))
        centers = selected["fitted_centers"]
        values = (
            (
                "fitted_center_cm1", "cm^-1",
                centers[index] if centers is not None else None,
                selected["trajectory_status"], selected["trajectories"].get("reason"),
            ),
            (
                "observed_apex_value", "counts", component.get("observed_apex_value"),
                envelope.get("status", observable.get("status")),
                envelope.get("reason", observable.get("reason")),
            ),
            (
                "full_axis_area", "counts*cm^-1", component.get("full_axis_area"),
                component.get("area_status", observable.get("status")),
                detection.get("reason", observable.get("reason")),
            ),
            (
                "observed_fwhm_cm1", "cm^-1", component.get("observed_fwhm_cm1"),
                component.get("observed_fwhm_status", observable.get("status")),
                envelope.get("reason", observable.get("reason")),
            ),
        )
        for name, unit, value, status, reason in values:
            rows.append({
                "record_id": record["record_id"],
                "voltage": record.get("voltage"),
                "observable": name,
                "unit": unit,
                "value": value,
                "status": status if isinstance(status, str) else "unavailable",
                "reason": reason,
            })
    return rows


def _selected_component_metrics_figure(
    selected: Mapping[str, Any],
    *,
    figsize: tuple[float, float],
    font_size_pt: float,
    line_width_pt: float,
) -> Figure:
    """Render stored potential-dependent quantities without producing observables."""
    width, height = _reviewed_figure_size(figsize, family="component metrics")
    font_size, line_width = _reviewed_style_values(
        font_size_pt, line_width_pt, family="component metrics",
    )
    rows = _selected_component_metric_rows(selected)
    with publication_rc_context(PublicationStyle(font_size=font_size)):
        figure = Figure(figsize=(width, height), layout="constrained")
        figure.get_layout_engine().set(rect=(0.0, 0.18, 1.0, 0.74))
        axes = figure.subplots(2, 2).ravel()
        for axis, (name, label) in zip(axes, (
            ("fitted_center_cm1", r"Fitted center (cm$^{-1}$)"),
            ("observed_apex_value", "Fitted component apex (counts)"),
            ("full_axis_area", r"Whole-axis area (counts cm$^{-1}$)"),
            ("observed_fwhm_cm1", r"Observed FWHM (cm$^{-1}$)"),
        ), strict=True):
            points = [
                row for row in rows
                if row["observable"] == name
                and _number(row["voltage"]) is not None
                and _number(row["value"]) is not None
            ]
            axis.plot(
                [row["voltage"] for row in points],
                [row["value"] for row in points],
                linestyle="none", marker="o", markersize=3,
                linewidth=line_width, color="#0072B2",
            )
            axis.set_xlabel("Applied potential (V)")
            axis.set_ylabel(label)
            axis.grid(linewidth=line_width, alpha=0.2)
        title_artist = figure.suptitle(
            f"{selected['group']['group_id']} / {selected['model']['model_id']} / "
            f"{selected['component_role']}",
            fontsize=font_size,
        )
        unavailable = sum(_number(row["value"]) is None for row in rows)
        caption_artist = figure.text(
            0.02, 0.03,
            f"Stored conditional component values; {len(selected['selected_records'])} records.\n"
            f"{unavailable} unavailable values are omitted, not zero. No new uncertainty is calculated.\n"
            "Uncalibrated observed profile; no mechanism or linearity claim.\n"
            "Exact record identities, statuses and reference bindings accompany the numeric data.",
            fontsize=font_size, va="bottom",
        )
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        inverse = figure.transFigure.inverted()
        # Axis tight bounds include drawn ticks, not spare locator ticks outside
        # the current view interval that remain in the artist tree.
        boxes = [axis.get_tightbbox(renderer) for axis in axes]
        boxes.extend(artist.get_window_extent(renderer) for artist in (title_artist, caption_artist))
        for box in boxes:
            bounds = box.transformed(inverse)
            if bounds.x0 < -1e-6 or bounds.y0 < -1e-6 or bounds.x1 > 1 + 1e-6 or bounds.y1 > 1 + 1e-6:
                figure.clear()
                figure.set_canvas(None)
                raise ValueError("Reviewed component metric text exceeds the fixed-page layout.")
        return figure


def build_selected_potential_response_figure(
    payload: Mapping[str, Any],
    *,
    group_id: str,
    model_id: str,
    figsize: tuple[float, float],
    record_id: str | None = None,
    font_size_pt: float = 8.0,
    line_width_pt: float = 0.8,
    figure_id: str = "native_fit_residual",
    component_role: str | None = None,
    component_candidate_id: str | None = None,
    ratio_numerator: str | None = None,
    ratio_denominator: str | None = None,
    record_ids: tuple[str, ...] | None = None,
    trajectory_content: str | None = None,
) -> Figure:
    """Build one reviewed fixed-page figure at its final page size.

    This renderer is deliberately separate from
    :func:`_plot_native_fit_residual`: the ordinary seven-family report keeps
    its historical diagnostic (including first-row selection and ACF), while
    this reviewed path accepts one fully-qualified row or an explicitly
    ordered voltage-trajectory subsequence and plots only stored values for
    the selected closed family.
    """

    if figure_id == "voltage_trajectories":
        if record_id is not None:
            raise ValueError(
                "Reviewed voltage_trajectories requires record_id to be None."
            )
        if ratio_numerator is not None or ratio_denominator is not None:
            raise ValueError(
                "Reviewed voltage_trajectories does not accept ratio fields."
            )
        if record_ids is None:
            raise ValueError(
                "Reviewed voltage_trajectories requires record_ids."
            )
        if trajectory_content is not None:
            if trajectory_content != "component_metrics":
                raise ValueError("Unsupported reviewed trajectory content.")
            selected = _selected_voltage_trajectory_records(
                payload, group_id=group_id, model_id=model_id,
                record_ids=record_ids, component_role=component_role,
                component_candidate_id=component_candidate_id,
            )
            return _selected_component_metrics_figure(
                selected, figsize=figsize, font_size_pt=font_size_pt,
                line_width_pt=line_width_pt,
            )
        return _selected_voltage_trajectories_figure(
            payload,
            group_id=group_id,
            model_id=model_id,
            record_ids=record_ids,
            component_role=component_role,
            component_candidate_id=component_candidate_id,
            figsize=figsize,
            font_size_pt=font_size_pt,
            line_width_pt=line_width_pt,
        )
    if trajectory_content is not None:
        raise ValueError("Only reviewed voltage trajectories accept content selection.")
    if record_ids is not None:
        raise ValueError(
            f"Reviewed figure {figure_id!r} does not accept record_ids."
        )
    if figure_id != "area_widths" and any(
        value is not None
        for value in (
            component_role,
            component_candidate_id,
            ratio_numerator,
            ratio_denominator,
        )
    ):
        raise ValueError(
            f"Reviewed figure {figure_id!r} does not accept area-width "
            "selection fields."
        )
    if figure_id == "counterfactual_shapley":
        return _selected_counterfactual_shapley_figure(
            payload,
            group_id=group_id,
            model_id=model_id,
            record_id=record_id,
            figsize=figsize,
            font_size_pt=font_size_pt,
            line_width_pt=line_width_pt,
        )
    if figure_id == "area_widths":
        return _selected_area_width_figure(
            payload,
            group_id=group_id,
            model_id=model_id,
            record_id=record_id,
            figsize=figsize,
            font_size_pt=font_size_pt,
            line_width_pt=line_width_pt,
            component_role=component_role,
            component_candidate_id=component_candidate_id,
            ratio_numerator=ratio_numerator,
            ratio_denominator=ratio_denominator,
        )
    if figure_id != "native_fit_residual":
        raise ValueError(f"Unsupported reviewed figure ID: {figure_id!r}.")
    if not isinstance(payload, Mapping):
        raise TypeError("Reviewed potential-response plotting requires a mapping.")
    try:
        width, height = (float(figsize[0]), float(figsize[1]))
    except (TypeError, ValueError, IndexError) as error:
        raise ValueError("Reviewed native-fit figsize must be a positive pair.") from error
    if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("Reviewed native-fit figsize must be a positive pair.")
    try:
        font_size_value = float(font_size_pt)
        line_width_value = float(line_width_pt)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Reviewed native-fit font size and line width must be finite numbers."
        ) from error
    if (
        not np.isfinite(font_size_value)
        or font_size_value < 7.0
        or not np.isfinite(line_width_value)
        or line_width_value < 0.8
    ):
        raise ValueError(
            "Reviewed native-fit font size must be at least 7 pt and line width "
            "must be at least 0.8 pt."
        )
    group, model, record = _selected_native_fit_record(
        payload,
        group_id=group_id,
        model_id=model_id,
        record_id=record_id,
    )
    x = _array(record.get("x"))
    y = _array(record.get("y"))
    fitted = _array(record.get("fitted"))
    residual = _array(record.get("residual"))
    if (
        x is None
        or y is None
        or fitted is None
        or residual is None
        or x.ndim != 1
        or y.shape != x.shape
        or fitted.shape != x.shape
        or residual.ndim != 1
        or residual.shape != x.shape
    ):
        raise ValueError(
            "Selected reviewed native-fit record requires finite x, y, fitted, "
            "and raw residual arrays with identical one-dimensional shapes."
        )
    if isinstance(figsize, (str, bytes)) or len(figsize) != 2:
        raise ValueError("Reviewed native-fit figsize must be a positive pair.")

    # PublicationStyle is applied while constructing the artists, rather than
    # resizing an already-rendered diagnostic at export time.
    font_size_pt = font_size_value
    line_width_pt = line_width_value
    with publication_rc_context(PublicationStyle(font_size=font_size_pt)):
        figure = Figure(figsize=(width, height), layout="constrained")
        engine = figure.get_layout_engine()
        if engine is not None:
            engine.set(rect=_REVIEWED_PANEL_RECT)
        axes = figure.subplots(2, 1, squeeze=False)[:, 0]
        observed_axis, residual_axis = axes

        observed_axis.plot(
            x, y, color="#6B7775", linewidth=line_width_pt, label="observed native"
        )
        observed_axis.plot(
            x,
            fitted,
            color="#163A37",
            linewidth=line_width_pt,
            label="stored model (fitted)",
        )
        baseline = _array(record.get("baseline"))
        baseline_plotted = False
        if baseline is not None and baseline.shape == x.shape:
            observed_axis.plot(
                x,
                baseline,
                color="#AA8370",
                linewidth=line_width_pt,
                label="stored background",
            )
            baseline_plotted = True
        component_count = 0
        components = record.get("components")
        if isinstance(components, Mapping):
            components = list(components.values())
        if isinstance(components, Sequence) and not isinstance(
            components, (str, bytes, bytearray)
        ):
            for index, component in enumerate(components):
                curve = _array(component)
                if curve is None or curve.shape != x.shape:
                    continue
                observed_axis.plot(
                    x,
                    curve,
                    linewidth=line_width_pt,
                    linestyle="--",
                    color=_COLORS[index % len(_COLORS)],
                    label=f"stored component {index + 1}",
                )
                component_count += 1
        observed_axis.set_ylabel("Intensity (counts)")
        title_artist = observed_axis.set_title(
            fill(
                f"{group_id} · {model_id} · {record_id}",
                width=max(1, int(width * 72 * 0.70 / (font_size_pt * 0.6))),
                break_long_words=True,
                break_on_hyphens=False,
            ),
            fontsize=font_size_pt,
        )
        observed_axis.grid(True, alpha=0.24, linewidth=line_width_pt)
        for spine in observed_axis.spines.values():
            spine.set_linewidth(line_width_pt)
        observed_axis.tick_params(width=line_width_pt)
        legend_artist = observed_axis.legend(
            fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32)
        )

        residual_axis.plot(
            x,
            residual,
            color=_COLORS[0],
            linewidth=line_width_pt,
            label="stored raw residual",
        )
        residual_axis.axhline(0.0, color="#777777", linewidth=line_width_pt)
        residual_axis.set_xlabel("Raman shift (cm⁻¹)")
        residual_axis.set_ylabel("Raw residual (counts)")
        residual_axis.grid(True, alpha=0.24, linewidth=line_width_pt)
        for spine in residual_axis.spines.values():
            spine.set_linewidth(line_width_pt)
        residual_axis.tick_params(width=line_width_pt)

        status_values = []
        for source in (group, model, record):
            status = source.get("status")
            if status is not None:
                status_values.append(str(status))
        flags: list[str] = []
        for source in (group, model, record):
            values = source.get("flags")
            if isinstance(values, Sequence) and not isinstance(
                values, (str, bytes, bytearray)
            ):
                flags.extend(str(value) for value in values)
        status_text = ", ".join(dict.fromkeys(status_values)) or "unavailable"
        flags_text = ", ".join(dict.fromkeys(flags)) if flags else "none recorded"
        component_text = (
            f"{component_count} stored component curve(s)"
            if component_count
            else "stored component curves unavailable"
        )
        baseline_text = (
            "stored background curve"
            if baseline_plotted
            else "stored background curve unavailable"
        )
        caption = fill(
            (
                f"Status: {status_text}; flags: {flags_text}. "
                "Conditional observed profile; not scientific acceptance. "
                f"{baseline_text}; {component_text}. "
                "Stored raw residuals shown; whitened residuals not shown. "
                "ACF not computed."
            ),
            width=max(1, int(width * 72 * 0.96 / (font_size_pt * 0.6))),
            break_long_words=False,
            break_on_hyphens=False,
        )
        caption_artist = figure.text(
            0.01,
            0.015,
            caption,
            fontsize=font_size_pt,
            color="#526965",
            wrap=False,
            va="bottom",
        )
        # Render once with the actual Agg artist renderer and reject content
        # that escapes its allocated fixed-page region.  This is intentionally
        # a hard failure: IDs and flags remain truthful rather than being
        # silently dropped, elided, or shrunk to fit.
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        inverse = figure.transFigure.inverted()
        caption_bbox = caption_artist.get_window_extent(renderer).transformed(inverse)
        if (
            caption_bbox.x0 < _REVIEWED_CAPTION_RECT[0] - 1e-6
            or caption_bbox.x1 > _REVIEWED_CAPTION_RECT[2] + 1e-6
            or caption_bbox.y0 < _REVIEWED_CAPTION_RECT[1] - 1e-6
            or caption_bbox.y1 > _REVIEWED_CAPTION_RECT[3] + 1e-6
        ):
            raise ValueError(
                "Reviewed native-fit caption exceeds its allocated fixed-page area."
            )
        title_bbox = title_artist.get_window_extent(renderer).transformed(inverse)
        if (
            title_bbox.x0 < 0.0 - 1e-6
            or title_bbox.x1 > 1.0 + 1e-6
            or title_bbox.y0 < _REVIEWED_PANEL_RECT[1] - 1e-6
            or title_bbox.y1 > 1.0 + 1e-6
        ):
            raise ValueError(
                "Reviewed native-fit selection label exceeds the fixed-page layout."
            )
        legend_bbox = legend_artist.get_window_extent(renderer).transformed(inverse)
        if (
            legend_bbox.x0 < 0.0
            or legend_bbox.x1 > 1.0
            or legend_bbox.y0 < _REVIEWED_PANEL_RECT[1]
            or legend_bbox.y1 > 1.0
            or any(legend_bbox.overlaps(axis.get_position()) for axis in axes)
            or any(
                axis.xaxis.label.get_text()
                and legend_bbox.overlaps(
                    axis.xaxis.label.get_window_extent(renderer).transformed(inverse)
                )
                for axis in axes
            )
        ):
            raise ValueError(
                "Reviewed native-fit legend exceeds its layout or obscures stored curves."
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


__all__ = [
    "MODEL_ORDER",
    "build_potential_response_figures",
    "build_selected_potential_response_figure",
    "figure_svg_bytes",
]
