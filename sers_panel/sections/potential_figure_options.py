"""Explicit choices in the producer's group, model and record order."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from sers_core.ui_text import tr

MULTI_RECORD_FIGURES = frozenset({"voltage_trajectories", "component_metrics"})


def preparable_figures() -> dict[str, str]:
    """Figure ids the reviewed lane can prepare, with their display labels."""
    return {
        "native_fit_residual": tr("Native fit residual", "원자료 피팅 잔차"),
        "counterfactual_shapley": tr("Counterfactual Shapley", "반사실적 Shapley 기여"),
        "area_widths": tr("Area · width of the selected component", "선택 성분의 면적·폭"),
        "voltage_trajectories": tr("Stored center trajectories", "저장된 중심 궤적"),
        "component_metrics": tr("Position · height · area · FWHM by potential",
                                "전위별 위치·높이·면적·FWHM"),
    }


def figure_type_placeholder() -> str:
    return tr("Choose · figure type", "선택 · 그림 종류")


def figure_group_placeholder() -> str:
    return tr("Choose · group ID", "선택 · group ID")


def figure_model_placeholder() -> str:
    return tr("Choose · model ID", "선택 · model ID")


def figure_record_placeholder() -> str:
    return tr("Choose · record ID", "선택 · record ID")


def _potential_figure_payload(result: Any) -> Mapping[str, Any] | None:
    """Return the published result payload without projecting or sorting it."""
    if result is None:
        return None
    to_payload = getattr(result, "to_payload", None)
    if not callable(to_payload):
        return None
    payload = to_payload()
    return payload if isinstance(payload, Mapping) else None


def _figure_groups(payload: Mapping[str, Any] | None) -> tuple[Mapping[str, Any], ...]:
    """Keep the producer's group order for explicit figure scope controls."""
    if payload is None:
        return ()
    groups = payload.get("groups")
    if not isinstance(groups, (list, tuple)):
        return ()
    return tuple(group for group in groups if isinstance(group, Mapping))


def _group_models(
    payload: Mapping[str, Any] | None,
    group_id: str | None,
) -> Mapping[str, Any]:
    """Ambiguous group IDs cannot authorize a model or its records."""
    if not group_id:
        return {}
    groups = [group for group in _figure_groups(payload) if group.get("group_id") == group_id]
    if len(groups) != 1:
        return {}
    models = groups[0].get("models")
    return models if isinstance(models, Mapping) else {}


def _add_option(options: dict[str, str | None], label: str, value: str) -> None:
    while label in options:
        label += " · duplicate"
    options[label] = value


def _figure_group_options(
    payload: Mapping[str, Any] | None,
) -> dict[str, str | None]:
    options: dict[str, str | None] = {figure_group_placeholder(): None}
    for index, group in enumerate(_figure_groups(payload), start=1):
        group_id = group.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            continue
        _add_option(options, f"{index} · {group_id}", group_id)
    return options


def _figure_model_options(
    payload: Mapping[str, Any] | None,
    group_id: str | None,
) -> dict[str, str | None]:
    options: dict[str, str | None] = {figure_model_placeholder(): None}
    models = _group_models(payload, group_id)
    for index, (model_key, model) in enumerate(models.items(), start=1):
        model_id = model_key
        if isinstance(model, Mapping) and isinstance(model.get("model_id"), str):
            model_id = model.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        _add_option(options, f"{index} · {model_id}", model_id)
    return options


def _figure_record_options(
    payload: Mapping[str, Any] | None,
    group_id: str | None,
    model_id: str | None,
) -> dict[str, str | None]:
    options: dict[str, str | None] = {figure_record_placeholder(): None}
    if not model_id:
        return options
    model = _group_models(payload, group_id).get(model_id)
    if not isinstance(model, Mapping):
        return options
    records = model.get("records")
    if not isinstance(records, (list, tuple)):
        return options
    for index, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            continue
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            continue
        voltage = record.get("voltage")
        voltage_text = ""
        if (
            isinstance(voltage, (int, float))
            and not isinstance(voltage, bool)
            and math.isfinite(float(voltage))
        ):
            voltage_text = f" · {float(voltage):g} V"
        # The ordinal and record ID both remain visible.  Voltage is context,
        # never the identity, so equal voltages cannot collapse into one row.
        _add_option(options, f"{index} · {record_id}{voltage_text}", record_id)
    return options
