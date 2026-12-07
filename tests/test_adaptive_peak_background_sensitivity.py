from __future__ import annotations

from copy import deepcopy
import json

import pytest

from sers_core.adaptive_peak_background_sensitivity import summarize_background_sensitivity


def _model(choice, count=1, centers=None, *, success=True, aicc=10.0, parameters=6):
    rows = [{"record_index": index, "centers_cm1": list(values), "background_coefficients": [0.1, 0.2]}
            for index, values in (centers if centers is not None else [(0, [100.0] * count)])]
    return {"choice_id": choice, "family": "pseudo_voigt", "component_count": count,
            "shape_policy": "shared", "fit_success": success, "aicc": aicc,
            "n_parameters": parameters, "rows": rows}


def test_fixed_choice_and_record_order_preserve_component_count_and_inputs() -> None:
    linear = [_model("two", 2, [(1, [20.0, 30.0]), (0, [10.0, 15.0])]),
              _model("one", 1, [(0, [100.0])])]
    alternate = {
        "none": [_model("one", 1, [(0, [105.0])]),
                 _model("two", 2, [(0, [12.0, 14.0]), (1, [21.0, 32.0])])],
        "constant": [_model("two", 2, [(1, [19.0, 31.0]), (0, [11.0, 16.0])]),
                     _model("one", 1, [(0, [102.0])])],
    }
    before = deepcopy((linear, alternate))
    result = summarize_background_sensitivity(linear, alternate)
    assert (linear, alternate) == before
    two, one = result["models"]
    assert two["choice_id"] == "two"
    assert two["modes"][0]["centers_by_record"][0]["delta_vs_linear_cm1"] == [2.0, -1.0]
    assert two["center_spans_by_record"][0] == {
        "record_index": 0, "span_cm1": [2.0, 2.0], "successful_mode_counts": [3, 3],
    }
    assert one["center_spans_by_record"][0]["span_cm1"] == [5.0]
    assert two["maximum_center_span_cm1"] == 2.0
    assert one["maximum_center_span_cm1"] == 5.0
    assert result["attempted_fit_count"] == 4
    assert result["failed_fit_count"] == 0
    assert result["modes_summary"][2]["attempted_fit_count"] == 0
    assert result["modes_summary"][2]["reused_fit_count"] == 2
    json.dumps(result, allow_nan=False)


def test_failed_models_missing_rows_and_unavailable_aicc_are_explicit() -> None:
    linear = [_model("one", centers=[(0, [100.0]), (1, [200.0])]), _model("two", 2)]
    alternate = {
        "none": [_model("one", centers=[(0, [999.0])], success=False)],
        "constant": [_model("one", centers=[(1, [201.0])], aicc=None), _model("two", 2, success=False)],
    }
    result = summarize_background_sensitivity(linear, alternate)
    assert result["failed_fit_count"] == 4
    one, two = result["models"]
    assert one["modes"][0]["centers_by_record"][0]["centers_cm1"] == [None]
    assert one["modes"][1]["fit_success"] is True
    assert one["modes"][1]["ranking_eligible"] is False
    assert one["modes"][1]["centers_by_record"][0]["delta_vs_linear_cm1"] == [None]
    assert one["center_spans_by_record"][0]["span_cm1"] == [None]
    assert one["center_spans_by_record"][1]["span_cm1"] == [1.0]
    assert two["modes"][0]["n_parameters"] is None
    assert two["center_spans_by_record"][0]["span_cm1"] == [None, None]
    assert two["maximum_center_span_cm1"] is None
    json.dumps(result, allow_nan=False)


def test_rank_ties_follow_parameter_count_then_choice_id() -> None:
    models = [_model("a", parameters=8), _model("z", parameters=6), _model("b", parameters=6)]
    result = summarize_background_sensitivity(models, {"none": models[::-1], "constant": models})
    assert all(mode["ranking"] == ["b", "z", "a"] for mode in result["modes_summary"])


@pytest.mark.parametrize("change", ["duplicate", "unknown", "component_count", "family", "shape_policy"])
def test_rejects_pool_or_model_identity_changes(change) -> None:
    linear = [_model("one")]
    other = _model("one")
    values = [other]
    if change == "duplicate":
        values.append(deepcopy(other))
    elif change == "unknown":
        other["choice_id"] = "unknown"
    elif change == "component_count":
        other["component_count"] = 2
    else:
        other[change] = "different"
    with pytest.raises(ValueError):
        summarize_background_sensitivity(linear, {"none": values, "constant": []})


def test_nonfinite_or_incomplete_centers_remain_null_without_zero_substitution() -> None:
    linear = [_model("two", 2, [(0, [1.0, 2.0])])]
    alternate = {"none": [_model("two", 2, [(0, [float("nan"), 3.0])], aicc=float("inf"))],
                 "constant": [_model("two", 2, [(0, [4.0])])]}
    result = summarize_background_sensitivity(linear, alternate)
    model = result["models"][0]
    assert model["modes"][0]["aicc"] is None
    assert model["modes"][0]["centers_by_record"][0]["centers_cm1"] == [None, 3.0]
    assert model["modes"][1]["centers_by_record"][0]["centers_cm1"] == [None, None]
    assert model["center_spans_by_record"][0]["span_cm1"] == [None, 1.0]
    json.dumps(result, allow_nan=False)
