from dataclasses import FrozenInstanceError, replace
import json

import pytest

from sers_core.publication_inference import (
    ARITHMETIC_AGGREGATE_PRODUCER,
    CONDITIONAL_AGGREGATE_PRODUCER,
    CONDITIONAL_GLS_ASSUMPTIONS,
    CONDITIONAL_GLS_PRODUCER,
    CONDITIONAL_INTERVAL_TYPE,
    DESCRIPTIVE_OLS_PRODUCER,
    SlopeInference,
)


def _conditional() -> SlopeInference:
    return SlopeInference(
        quantity_kind="design_projection",
        estimator_kind="native_weight_gls",
        uncertainty_kind="conditional_fit_covariance",
        voltage_range_v=(-0.4, 0.4),
        center_definition="component fitted location parameter",
        target_population="observed_spot_slope",
        producer_id=CONDITIONAL_GLS_PRODUCER,
        interval_status="available",
        confidence_level=0.95,
        conditioning=CONDITIONAL_GLS_ASSUMPTIONS,
        plug_in_covariance=True,
    )


def test_conditional_roundtrip_retains_unknown_independence_and_separate_claims():
    contract = _conditional()
    restored = SlopeInference.from_dict(json.loads(json.dumps(contract.to_dict())))
    assert restored == contract
    assert restored.independent_unit_count is None
    assert restored.target_id is None
    assert restored.linear_trend_adequacy == "not_assessed"
    assert restored.potential_effect_attribution == "unresolved"
    assert restored.alignment_state == "unresolved"
    restored.validate_result("correlated_gls", CONDITIONAL_INTERVAL_TYPE, True, 3)
    with pytest.raises(FrozenInstanceError):
        restored.target_population = "independent_electrode_population"


@pytest.mark.parametrize("change", [
    {"uncertainty_kind": "hierarchical"},
    {"uncertainty_kind": "full_pipeline_bootstrap"},
    {"uncertainty_kind": "profile"},
    {"producer_id": "unimplemented_hierarchical/v1"},
    {"quantity_kind": "local_derivative"},
    {"estimator_kind": "fixed_target_projection"},
    {"target_population": "independent_electrode_population"},
    {"plug_in_covariance": False},
    {"conditioning": []},
    {"alignment_state": "aligned"},
    {"confidence_level": 0.90},
])
def test_conditional_interval_cannot_be_relabelled_into_unproduced_claim(change):
    payload = _conditional().to_dict()
    payload.update(change)
    with pytest.raises(ValueError):
        SlopeInference.from_dict(payload)


def test_descriptive_fallback_has_no_interval_and_preserves_unavailability_reason():
    contract = SlopeInference(
        quantity_kind="design_projection",
        estimator_kind="descriptive_ols",
        uncertainty_kind="none",
        voltage_range_v=(-0.4, 0.4),
        center_definition="component fitted location parameter",
        target_population="observed_spot_slope",
        producer_id=DESCRIPTIVE_OLS_PRODUCER,
        uncertainty_unavailable_reason="correlated_center_covariance_unavailable",
    )
    contract.validate_result("descriptive_ols", None, False, 3)
    assert contract.confidence_level is None
    assert SlopeInference.from_dict(contract.to_dict()) == contract
    with pytest.raises(ValueError):
        contract.validate_result("descriptive_ols", CONDITIONAL_INTERVAL_TYPE, True, 3)


def test_unimplemented_interval_request_is_explicitly_unsupported():
    contract = SlopeInference(
        quantity_kind="design_projection",
        estimator_kind="native_weight_gls",
        uncertainty_kind="full_pipeline_bootstrap",
        voltage_range_v=(-0.4, 0.4),
        center_definition="component fitted location parameter",
        target_population="observed_spot_slope",
        producer_id="unimplemented_bootstrap/v1",
        interval_status="unsupported",
        uncertainty_unavailable_reason="producer_not_implemented",
    )
    assert SlopeInference.from_dict(contract.to_dict()) == contract
    with pytest.raises(ValueError):
        replace(contract, interval_status="available", confidence_level=0.95)


@pytest.mark.parametrize("bounds,count", [(None, 0), ((0.1, 0.1), 1), ((0.1, 0.2), 2)])
def test_ineligible_design_records_no_invented_estimator(bounds, count):
    contract = SlopeInference(
        quantity_kind="design_projection",
        estimator_kind="none",
        uncertainty_kind="none",
        voltage_range_v=bounds,
        center_definition="component fitted location parameter",
        target_population="observed_spot_slope",
        uncertainty_unavailable_reason="fewer_than_three_distinct_voltages",
    )
    contract.validate_result("none", None, False, count)
    assert contract.producer_id is None
    with pytest.raises(ValueError):
        _conditional().validate_result("correlated_gls", CONDITIONAL_INTERVAL_TYPE, True, count)


@pytest.mark.parametrize("change", [
    {"confidence_level": float("nan")},
    {"voltage_range_v": [0.0, float("inf")]},
    {"voltage_range_v": [1.0, -1.0]},
    {"independent_unit_count": True},
    {"independent_unit_count": -1},
    {"units": "cm^-1 mV^-1"},
    {"target_id": "not-a-sha256"},
    {"unknown_field": "ignored?"},
])
def test_closed_json_rejects_nonfinite_and_invalid_field_values(change):
    payload = _conditional().to_dict()
    payload.update(change)
    with pytest.raises(ValueError):
        SlopeInference.from_dict(payload)


def test_result_method_and_interval_type_must_match_recorded_producer():
    contract = _conditional()
    with pytest.raises(ValueError):
        contract.validate_result("descriptive_ols", CONDITIONAL_INTERVAL_TYPE, True, 3)
    with pytest.raises(ValueError):
        contract.validate_result("correlated_gls", "experimental population 95% interval", True, 3)
    with pytest.raises(ValueError):
        contract.validate_result("correlated_gls", None, False, 3)


def test_aggregate_conditional_contract_does_not_invent_a_common_voltage_range():
    contract = replace(
        _conditional(),
        producer_id=CONDITIONAL_AGGREGATE_PRODUCER,
        target_population="observed_spot_slopes",
        voltage_range_v=None,
    )
    contract.validate_result("correlated_gls_spot_slopes", CONDITIONAL_INTERVAL_TYPE, True, None)
    contract.validate_result("single_spot", CONDITIONAL_INTERVAL_TYPE, True, None)
    assert SlopeInference.from_dict(contract.to_dict()).voltage_range_v is None
    with pytest.raises(ValueError):
        contract.validate_result("correlated_gls_spot_slopes", CONDITIONAL_INTERVAL_TYPE, True, 3)


def test_arithmetic_aggregate_point_fallback_is_not_an_ols_producer_or_interval():
    contract = SlopeInference(
        quantity_kind="design_projection",
        estimator_kind="equal_observed_mean",
        uncertainty_kind="none",
        voltage_range_v=None,
        center_definition="component fitted location parameter",
        target_population="observed_spot_slopes",
        producer_id=ARITHMETIC_AGGREGATE_PRODUCER,
        uncertainty_unavailable_reason="correlated_covariance_unavailable",
    )
    contract.validate_result("arithmetic_mean_spot_slopes", None, False, None)
    assert SlopeInference.from_dict(contract.to_dict()) == contract
    with pytest.raises(ValueError):
        replace(contract, estimator_kind="descriptive_ols")


def test_mutable_input_lists_are_frozen_and_optional_references_remain_exact():
    payload = _conditional().to_dict()
    payload.update(target_id="a" * 64, estimator_id="b" * 64, estimate_id="c" * 64)
    contract = SlopeInference.from_dict(payload)
    payload["voltage_range_v"][0] = -99.0
    payload["conditioning"].clear()
    assert contract.voltage_range_v == (-0.4, 0.4)
    assert contract.conditioning == CONDITIONAL_GLS_ASSUMPTIONS
    assert contract.to_dict()["estimate_id"] == "c" * 64


@pytest.mark.parametrize("changes", [
    pytest.param({}, id="conditional-spot"),
    pytest.param({
        "producer_id": CONDITIONAL_AGGREGATE_PRODUCER,
        "target_population": "observed_spot_slopes",
    }, id="conditional-aggregate"),
    pytest.param({
        "estimator_kind": "descriptive_ols",
        "uncertainty_kind": "none",
        "producer_id": DESCRIPTIVE_OLS_PRODUCER,
        "interval_status": "unavailable",
        "confidence_level": None,
        "uncertainty_unavailable_reason": "correlated_center_covariance_unavailable",
    }, id="descriptive-spot"),
    pytest.param({
        "estimator_kind": "equal_observed_mean",
        "uncertainty_kind": "none",
        "producer_id": ARITHMETIC_AGGREGATE_PRODUCER,
        "target_population": "observed_spot_slopes",
        "interval_status": "unavailable",
        "confidence_level": None,
        "uncertainty_unavailable_reason": "correlated_covariance_unavailable",
    }, id="arithmetic-aggregate"),
    pytest.param({
        "estimator_kind": "none",
        "uncertainty_kind": "none",
        "producer_id": None,
        "interval_status": "unavailable",
        "confidence_level": None,
        "uncertainty_unavailable_reason": "fewer_than_three_distinct_voltages",
    }, id="ineligible"),
    pytest.param({
        "uncertainty_kind": "hierarchical",
        "producer_id": "unimplemented_hierarchical/v1",
        "interval_status": "unsupported",
        "confidence_level": None,
        "uncertainty_unavailable_reason": "producer_not_implemented",
    }, id="unsupported"),
])
def test_unverified_independent_count_cannot_be_added_to_existing_contract(changes):
    payload = _conditional().to_dict()
    payload.update(changes)
    assert SlopeInference.from_dict(payload).independent_unit_count is None
    payload["independent_unit_count"] = 5
    with pytest.raises(ValueError, match="verified experimental unit basis"):
        SlopeInference.from_dict(payload)
