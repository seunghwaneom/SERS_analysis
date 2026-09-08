from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Literal, assert_never

import pytest

from sers_core import pipeline
from sers_core.nir_publication_quantity_types import (
    PublicationComponent,
    PublicationQuantities,
)

if TYPE_CHECKING:
    from sers_core.nir_publication_recovery_types import (
        RecoveryPredictionRecord,
        RecoveryScore,
        RecoveryTruthRecord,
        ValidatedRecoveryProtocolCase,
    )


def _scorer() -> Callable[
    [
        tuple[RecoveryTruthRecord, ...],
        tuple[RecoveryPredictionRecord, ...],
        ValidatedRecoveryProtocolCase,
    ],
    RecoveryScore,
]:
    return pipeline.score_publication_recovery


def test_all_eight_metrics_use_frozen_formulas_and_protocol_identity() -> None:
    # Given: the existing pipeline scorer seam and a validated protocol case.
    scorer = _scorer()
    from nir_publication_recovery_fixture import protocol, records

    case = protocol()
    truths, predictions = records(100)

    # When: 97 of 100 intervals cover and all estimates recover truth.
    score = scorer(truths, predictions, case)

    # Then: all formulas, decisions, and protocol identity are retained.
    metrics = {item.metric_id: item for item in score.metrics}
    assert score.protocol_id == case.protocol_id
    assert score.protocol_sha256 == case.protocol_sha256
    assert score.case_id == case.case_id
    assert len(metrics) == 8
    assert metrics["strong_recovery_lower_min"].value == pytest.approx(
        0.9630065017930143
    )
    assert metrics["marginal_recovery_lower_min"].value == pytest.approx(
        0.9630065017930143
    )
    assert metrics["coverage_lower_min"].value == pytest.approx(
        0.9154806357094724
    )
    assert metrics["nominal_coverage_contained"].value == 1.0
    assert metrics["marginal_coverage_min"].value == pytest.approx(0.97)
    assert metrics["marginal_coverage_max"].value == pytest.approx(0.97)
    assert metrics["informative_interval_fraction_min"].value == 1.0
    assert metrics["challenging_claims_supported"].value is None
    assert metrics["challenging_claims_supported"].passed is None
    assert metrics["challenging_claims_supported"].reasons[0].code == (
        "challenging_not_applicable"
    )


def test_missing_strong_prediction_remains_in_truth_denominators() -> None:
    # Given: one additional strong truth record without a prediction.
    scorer = _scorer()
    from nir_publication_recovery_fixture import (
        missing_record,
        protocol,
        records,
    )

    truths, predictions = records(100)

    # When: recovery is scored with the missing strong truth retained.
    score = scorer(truths + (missing_record(truths[0]),), predictions, protocol())

    # Then: every strong-truth quantity has 100 successes among 101 truths.
    metric = next(
        item
        for item in score.metrics
        if item.metric_id == "strong_recovery_lower_min"
    )
    center = next(
        item for item in metric.denominators if item.label == "center_cm1"
    )
    assert (center.successes, center.total) == (100, 101)
    assert metric.value == pytest.approx(0.9460328420055449)
    assert metric.reasons[0].code == "missing_or_unsupported_strong"
    assert metric.reasons[0].count == 1


def test_miscoverage_and_uninformatively_wide_intervals_are_separate() -> None:
    # Given: a recovered estimate with a covering but excessively wide interval.
    scorer = _scorer()
    from nir_publication_recovery_fixture import protocol, records

    truths, predictions = records(1, uncovered=0)
    source = predictions[0].quantities.components[0]
    wide = replace(
        source,
        standard_errors=(20.0, 20.0, 200.0, 400.0),
    )
    prediction = replace(
        predictions[0],
        quantities=replace(predictions[0].quantities, components=(wide,)),
    )

    # When: the interval is scored.
    score = scorer(truths, (prediction,), protocol())

    # Then: coverage succeeds while informativeness fails.
    coverage = next(
        item for item in score.metrics if item.metric_id == "coverage_lower_min"
    )
    informative = next(
        item
        for item in score.metrics
        if item.metric_id == "informative_interval_fraction_min"
    )
    assert all(item.successes == 1 for item in coverage.denominators)
    assert all(item.successes == 0 for item in informative.denominators)


def test_pair_matching_excludes_extra_claim_from_strong_truth_denominator() -> None:
    # Given: access to the existing seam before importing new scorer types.
    scorer = _scorer()
    from sers_core.nir_publication_recovery_types import (
        ComponentId,
        PredictedComponent,
        RecoveryPredictionRecord,
        RecoveryTruthComponent,
        RecoveryTruthRecord,
        RecordId,
    )
    from nir_publication_recovery_fixture import protocol

    record_id = RecordId("pair")
    truths = (
        RecoveryTruthRecord(
            record_id,
            "gaussian",
            "gaussian",
            "linear",
            1.0,
            (
                RecoveryTruthComponent(
                    ComponentId("left"), 100.0, 8.0, 80.0, 160.0, 12.0
                ),
                RecoveryTruthComponent(
                    ComponentId("right"), 112.0, 8.0, 60.0, 120.0, 12.0
                ),
            ),
        ),
    )
    quantities = PublicationQuantities(
        (
            PublicationComponent(111.8, 8.0, 60.0, 120.0, (0.1,) * 4),
            PublicationComponent(100.2, 8.0, 80.0, 160.0, (0.1,) * 4),
            PublicationComponent(140.0, 8.0, 20.0, 40.0, (0.1,) * 4),
        ),
        None,
        "conditional_local",
        None,
    )
    predictions = (
        RecoveryPredictionRecord(
            record_id,
            quantities,
            tuple(
                PredictedComponent(ComponentId(name), index, True)
                for index, name in enumerate(
                    ("near-right", "near-left", "extra")
                )
            ),
        ),
    )

    # When: minimum-distance one-to-one matching is performed.
    score = scorer(truths, predictions, protocol())

    # Then: the pair is 2/2 and the extra claim is separately accounted.
    metric = next(
        item
        for item in score.metrics
        if item.metric_id == "strong_recovery_lower_min"
    )
    center = next(
        item for item in metric.denominators if item.label == "center_cm1"
    )
    assert (center.successes, center.total) == (2, 2)
    matches = {
        item.truth_component_id: item.predicted_component_id
        for item in score.accounting
        if item.status == "matched"
    }
    assert matches == {
        ComponentId("left"): ComponentId("near-left"),
        ComponentId("right"): ComponentId("near-right"),
    }
    assert score.extra_claims[0].predicted_component_id == ComponentId("extra")


def test_empty_strong_population_cannot_establish_coverage() -> None:
    # Given: only challenging truth records.
    scorer = _scorer()
    from nir_publication_recovery_fixture import protocol, records

    truths, predictions = records(99, strong=False)

    # When: the benchmark is scored.
    score = scorer(truths, predictions, protocol())

    # Then: nominal strong coverage is explicitly not established.
    metric = next(
        item
        for item in score.metrics
        if item.metric_id == "nominal_coverage_contained"
    )
    assert metric.value is None
    assert metric.passed is None
    assert metric.reasons[0].code == "empty_strong_population"


def test_challenging_claim_requires_one_hundred_independent_records() -> None:
    # Given: 99 valid independently identified supported challenging records.
    scorer = _scorer()
    from nir_publication_recovery_fixture import protocol, records

    truths, predictions = records(99, strong=False)

    # When: the claimed challenging regime is scored.
    score = scorer(truths, predictions, protocol())

    # Then: the nonempty regime fails the independent-support requirement.
    metric = next(
        item
        for item in score.metrics
        if item.metric_id == "challenging_claims_supported"
    )
    assert metric.value == 0.0
    assert metric.passed is False
    assert metric.reasons[0].code == (
        "challenging_insufficient_independent_records"
    )
    assert metric.reasons[0].count == 99
    assert metric.reasons[0].required == 100


def test_challenging_claim_applies_same_recovery_and_interval_checks() -> None:
    # Given: 100 supported challenging records with completely miscovered intervals.
    scorer = _scorer()
    from nir_publication_recovery_fixture import protocol, records

    truths, predictions = records(100, strong=False, uncovered=100)

    # When: the challenging regime is scored.
    score = scorer(truths, predictions, protocol())

    # Then: sufficient record count cannot bypass calibration criteria.
    metric = next(
        item
        for item in score.metrics
        if item.metric_id == "challenging_claims_supported"
    )
    assert metric.value == 0.0
    assert metric.reasons[0].code == "challenging_criteria_failed"
