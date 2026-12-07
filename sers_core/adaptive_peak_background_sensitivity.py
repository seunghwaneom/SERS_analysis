"""Compare fixed exploratory models across residual-background policies.

The input pool is held fixed. This diagnostic compares none/constant/linear
residual backgrounds; it does not measure robustness to preprocessing baselines,
establish component identity, or provide calibrated uncertainty.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any


_MODES = ("none", "constant", "linear")


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _index_models(models: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    indexed = {}
    for model in models:
        if not isinstance(model, Mapping):
            raise ValueError("Background comparisons require model mappings.")
        choice = model.get("choice_id")
        if not isinstance(choice, str) or not choice or choice in indexed:
            raise ValueError("Background comparison choice IDs must be unique nonempty strings.")
        count = model.get("component_count")
        if type(count) is not int or count < 1:
            raise ValueError("Background comparison component counts must be positive integers.")
        if any(not isinstance(model.get(key), str) or not model[key] for key in ("family", "shape_policy")):
            raise ValueError("Background comparisons require family and shape policy.")
        parameters = model.get("n_parameters")
        if type(parameters) is not int or parameters < 0:
            raise ValueError("Background comparisons require nonnegative parameter counts.")
        indexed[choice] = model
    return indexed


def _index_rows(model: Mapping[str, Any] | None) -> dict[int, Mapping[str, Any]]:
    if model is None:
        return {}
    indexed = {}
    for row in model.get("rows", ()):
        if not isinstance(row, Mapping):
            raise ValueError("Background fit rows must be mappings.")
        index = row.get("record_index")
        if type(index) is not int or index < 0 or index in indexed:
            raise ValueError("Background fit record indices must be unique nonnegative integers.")
        indexed[index] = row
    return indexed


def _centers(
    row: Mapping[str, Any] | None, count: int, *, fit_success: bool,
) -> list[float | None]:
    values = None if row is None else row.get("centers_cm1")
    if not fit_success or not isinstance(values, (list, tuple)) or len(values) != count:
        return [None] * count
    return [_finite(value) for value in values]


def _difference(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else _finite(first - second)


def summarize_background_sensitivity(
    linear_models: Sequence[Mapping[str, Any]],
    alternate_models_by_mode: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Summarize residual-background changes without fitting or changing inputs.

    Both alternate modes must be supplied. Missing choices count as unsuccessful
    comparisons in their mode. Success in count/ranking summaries requires both
    ``fit_success`` and finite AICc; raw optimizer success is retained separately.
    Center deltas use each fixed choice's sorted component slots, never another
    model's centers. Failed/missing fit rows stay unavailable. A center span
    requires at least two successful modes with that slot available.
    """
    if set(alternate_models_by_mode) != {"none", "constant"}:
        raise ValueError("Supply exactly the none and constant alternate background modes.")
    reference = _index_models(linear_models)
    if not reference:
        raise ValueError("Background sensitivity requires a nonempty fixed linear model pool.")
    by_mode = {"linear": reference}
    for mode in _MODES[:2]:
        indexed = _index_models(alternate_models_by_mode[mode])
        if set(indexed) - set(reference):
            raise ValueError("Alternate background models must belong to the fixed linear pool.")
        for choice, model in indexed.items():
            if any(model[key] != reference[choice][key] for key in ("family", "component_count", "shape_policy")):
                raise ValueError("A fixed background comparison choice cannot change family, component count or shape policy.")
        by_mode[mode] = indexed

    summaries = []
    mode_counts = {}
    for mode in _MODES:
        ranked = []
        for choice in reference:
            model = by_mode[mode].get(choice)
            aicc = None if model is None else _finite(model.get("aicc"))
            if model is not None and model.get("fit_success") is True and aicc is not None:
                ranked.append((aicc, model["n_parameters"], choice))
        ranking = [item[2] for item in sorted(ranked)]
        mode_counts[mode] = len(reference) - len(ranking)
        summaries.append({
            "mode": mode,
            "attempted_fit_count": 0 if mode == "linear" else len(reference),
            "reused_fit_count": len(reference) if mode == "linear" else 0,
            "successful_fit_count": len(ranking),
            "failed_fit_count": mode_counts[mode],
            "ranking": ranking,
            "best_choice_id": ranking[0] if ranking else None,
        })

    comparisons = []
    for choice, original in reference.items():
        count = original["component_count"]
        rows_by_mode = {mode: _index_rows(by_mode[mode].get(choice)) for mode in _MODES}
        indices = sorted({index for indexed in rows_by_mode.values() for index in indexed})
        centers_by_mode = {}
        for mode in _MODES:
            model = by_mode[mode].get(choice)
            success = model is not None and model.get("fit_success") is True
            centers_by_mode[mode] = {
                index: _centers(rows_by_mode[mode].get(index), count, fit_success=success)
                for index in indices
            }
        mode_details = []
        for mode in _MODES:
            model = by_mode[mode].get(choice)
            success = model is not None and model.get("fit_success") is True
            aicc = None if model is None else _finite(model.get("aicc"))
            details = []
            for index in indices:
                row = rows_by_mode[mode].get(index)
                coefficients = None if row is None or not success else row.get("background_coefficients")
                if isinstance(coefficients, (list, tuple)):
                    coefficients = [_finite(value) for value in coefficients]
                    if any(value is None for value in coefficients):
                        coefficients = None
                else:
                    coefficients = None
                details.append({
                    "record_index": index,
                    "centers_cm1": list(centers_by_mode[mode][index]),
                    "delta_vs_linear_cm1": [
                        _difference(value, baseline)
                        for value, baseline in zip(centers_by_mode[mode][index], centers_by_mode["linear"][index], strict=True)
                    ],
                    "background_coefficients": coefficients,
                })
            mode_details.append({
                "mode": mode, "fit_success": success, "ranking_eligible": success and aicc is not None,
                "aicc": aicc, "n_parameters": None if model is None else model["n_parameters"],
                "centers_by_record": details,
            })
        spans = []
        for index in indices:
            values = [[centers_by_mode[mode][index][component] for mode in _MODES
                       if centers_by_mode[mode][index][component] is not None]
                      for component in range(count)]
            spans.append({
                "record_index": index,
                "span_cm1": [_difference(max(items), min(items)) if len(items) >= 2 else None for items in values],
                "successful_mode_counts": [len(items) for items in values],
            })
        comparisons.append({
            "choice_id": choice, "family": original["family"],
            "component_count": count, "shape_policy": original["shape_policy"],
            "modes": mode_details, "center_spans_by_record": spans,
            "maximum_center_span_cm1": max(
                (value for row in spans for value in row["span_cm1"] if value is not None),
                default=None,
            ),
        })
    return {
        "status": "computed", "reference_mode": "linear", "modes": list(_MODES),
        "attempted_fit_count": 2 * len(reference),
        "failed_fit_count": mode_counts["none"] + mode_counts["constant"],
        "fit_count_policy": "Successful comparisons require optimizer success and finite AICc; unavailable AICc counts as failed comparison.",
        "selection_policy": ["aicc", "n_parameters", "choice_id"],
        "modes_summary": summaries, "models": comparisons,
        "interpretation": "Residual-background sensitivity within a fixed model pool and sorted component slots; no preprocessing-baseline robustness, chemical identity or calibrated uncertainty claim.",
    }
