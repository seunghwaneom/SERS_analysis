from __future__ import annotations

from dataclasses import replace
from typing import Literal, assert_never
import pytest
from test_nir_publication_recovery import _scorer


@pytest.mark.parametrize(
    "fault",
    (
        "duplicate_truth_record",
        "duplicate_prediction_record",
        "duplicate_truth_component",
        "duplicate_prediction_component",
        "duplicate_quantity_index",
        "out_of_range_quantity_index",
    ),
)
def test_duplicate_or_invalid_identities_are_rejected(fault: Literal["duplicate_truth_record", "duplicate_prediction_record", "duplicate_truth_component", "duplicate_prediction_component", "duplicate_quantity_index", "out_of_range_quantity_index"]) -> None:
    # Given: valid input altered to contain one identity/index contract violation.
    scorer = _scorer()
    from sers_core.nir_publication_recovery_types import RecoveryInputError
    from nir_publication_recovery_fixture import protocol, records

    truths, predictions = records(2)
    match fault:
        case "duplicate_truth_record":
            truths = (truths[0], truths[0])
        case "duplicate_prediction_record":
            predictions = (predictions[0], predictions[0])
        case "duplicate_truth_component":
            component = truths[0].components[0]
            truths = (
                replace(truths[0], components=(component, component)),
                truths[1],
            )
        case "duplicate_prediction_component":
            component = predictions[0].components[0]
            predictions = (
                replace(predictions[0], components=(component, component)),
                predictions[1],
            )
        case "duplicate_quantity_index":
            second = replace(
                predictions[0].components[0],
                component_id=predictions[1].components[0].component_id,
            )
            predictions = (
                replace(predictions[0], components=(predictions[0].components[0], second)),
                predictions[1],
            )
        case "out_of_range_quantity_index":
            component = replace(
                predictions[0].components[0],
                quantity_index=2,
            )
            predictions = (
                replace(predictions[0], components=(component,)),
                predictions[1],
            )
        case unreachable:
            assert_never(unreachable)

    # When/Then: scoring rejects the malformed identity boundary.
    with pytest.raises(RecoveryInputError) as raised:
        scorer(truths, predictions, protocol())
    assert raised.value.code == fault


def test_protocol_supplies_thresholds_and_recovery_tolerances() -> None:
    # Given: stricter validated threshold and center tolerance values.
    scorer = _scorer()
    from nir_publication_recovery_fixture import protocol, records

    case = protocol()
    strict_specs = tuple(
        replace(item, threshold=0.97)
        if item.metric_id == "strong_recovery_lower_min"
        else item
        for item in case.metric_specs
    )
    case = replace(
        case,
        metric_specs=strict_specs,
        recovery=replace(case.recovery, center_absolute_floor_cm1=0.4, center_fraction_of_true_fwhm=0.04),
    )
    truths, predictions = records(100)

    # When: scoring consumes the supplied validated case.
    score = scorer(truths, predictions, case)

    # Then: no internal default overrides its tolerance or threshold.
    metric = next(
        item
        for item in score.metrics
        if item.metric_id == "strong_recovery_lower_min"
    )
    center = next(
        item for item in metric.denominators if item.label == "center_cm1"
    )
    assert center.successes == 0
    assert metric.threshold == 0.97
    assert metric.passed is False
