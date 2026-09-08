"""Frozen null and known-change voltage-effect metrics."""
from __future__ import annotations

import math
from typing import Final, assert_never

from scipy.stats import binomtest

from .nir_publication_effect_types import (
    CohortEffect,
    EffectAnalysis,
    EffectCase,
    EffectInputError,
    EffectMetricResult,
    EffectScoringInput,
    EffectValidationScore,
    KnownEffectTruth,
    MetricDenominator,
    MetricId,
    QuantityEffect,
    QuantityName,
    ValidatedEffectProtocol,
)

_QUANTITIES: Final[tuple[QuantityName, ...]] = (
    "center_cm1", "fwhm_cm1", "height", "area",
)


def _quantity(cohort: CohortEffect, name: QuantityName) -> QuantityEffect:
    return next(item for item in cohort.quantities if item.quantity == name)


def _truth(truth: KnownEffectTruth, name: QuantityName) -> float | None:
    match name:
        case "center_cm1":
            return truth.effects.center_cm1
        case "fwhm_cm1":
            return truth.effects.fwhm_cm1
        case "height":
            return truth.effects.height
        case "area":
            return truth.effects.area
        case unreachable:
            assert_never(unreachable)


def _wilson(successes: int, total: int, level: float) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    interval = binomtest(successes, total).proportion_ci(
        confidence_level=level, method="wilson",
    )
    return float(interval.low), float(interval.high)


def _result(
    metric_id: MetricId,
    value: float,
    denominators: tuple[MetricDenominator, ...],
    protocol: ValidatedEffectProtocol,
) -> EffectMetricResult:
    specification = next(item for item in protocol.metric_specs if item.metric_id == metric_id)
    match specification.direction:
        case "minimum":
            passed = value >= specification.threshold
        case "maximum":
            passed = value <= specification.threshold
        case unreachable:
            assert_never(unreachable)
    return EffectMetricResult(
        metric_id, value, denominators, specification.threshold,
        specification.direction, passed,
    )


def _null_metrics(
    analysis: EffectAnalysis, protocol: ValidatedEffectProtocol,
) -> tuple[EffectMetricResult, EffectMetricResult]:
    expected = protocol.null_case.cohorts
    denominators: list[MetricDenominator] = []
    positive = 0
    negative = 0
    for name in _QUANTITIES:
        effects = tuple(_quantity(cohort, name) for cohort in analysis.cohorts)
        declarations = sum(item.direction in {"positive", "negative"} for item in effects)
        supported = sum(item.direction != "unsupported" for item in effects)
        positive += sum(item.direction == "positive" for item in effects)
        negative += sum(item.direction == "negative" for item in effects)
        denominators.append(MetricDenominator(name, declarations, expected, expected - supported))
    any_declarations = sum(
        any(item.direction in {"positive", "negative"} for item in cohort.quantities)
        for cohort in analysis.cohorts
    )
    fully_supported = sum(
        all(item.direction != "unsupported" for item in cohort.quantities)
        for cohort in analysis.cohorts
    )
    denominators.append(
        MetricDenominator("any_quantity", any_declarations, expected, expected - fully_supported)
    )
    upper = max(
        _wilson(item.successes, item.total, protocol.wilson_level)[1]
        for item in denominators
    )
    sign_total = positive + negative
    sign_p = (
        1.0
        if sign_total < 10
        else float(binomtest(positive, sign_total, 0.5).pvalue)
    )
    sign_denominator = (
        MetricDenominator("positive_false_declarations", positive, sign_total, 0),
        MetricDenominator("negative_false_declarations", negative, sign_total, 0),
    )
    return (
        _result("null_effect_upper_max", upper, tuple(denominators), protocol),
        _result("null_sign_symmetry_p", sign_p, sign_denominator, protocol),
    )


def _known_metric(
    analysis: EffectAnalysis,
    truths: tuple[KnownEffectTruth, ...],
    protocol: ValidatedEffectProtocol,
) -> EffectMetricResult:
    cohorts = {item.cohort_id: item for item in analysis.cohorts}
    denominators: list[MetricDenominator] = []
    for name in _QUANTITIES:
        assessed = tuple(
            (truth, value)
            for truth in truths
            if (value := _truth(truth, name)) is not None
            and math.isfinite(value)
            and value != 0.0
        )
        successes = 0
        unsupported = 0
        for truth, value in assessed:
            cohort = cohorts.get(truth.cohort_id)
            effect = None if cohort is None else _quantity(cohort, name)
            if effect is None or effect.direction == "unsupported":
                unsupported += 1
            elif (value > 0.0 and effect.direction == "positive") or (
                value < 0.0 and effect.direction == "negative"
            ):
                successes += 1
        denominators.append(MetricDenominator(name, successes, len(assessed), unsupported))
    lower = min(
        _wilson(item.successes, item.total, protocol.wilson_level)[0]
        for item in denominators
        if item.total > 0
    )
    return _result("known_change_recovery_lower_min", lower, tuple(denominators), protocol)


def _validate_analysis(
    analysis: EffectAnalysis,
    case: EffectCase,
    interval_level: float,
) -> None:
    if analysis.case_id != case.case_id:
        raise EffectInputError("analysis_case_mismatch", analysis.case_id)
    if analysis.interval_level != interval_level:
        raise EffectInputError("analysis_interval_mismatch", analysis.case_id)
    cohort_ids = [item.cohort_id for item in analysis.cohorts]
    if len(cohort_ids) != len(set(cohort_ids)):
        raise EffectInputError("duplicate_cohort", analysis.case_id)
    if len(cohort_ids) > case.cohorts:
        raise EffectInputError("excess_cohorts", analysis.case_id)


def score_voltage_effects(request: EffectScoringInput) -> EffectValidationScore:
    """Score only the three frozen null/known-change metrics."""
    _validate_analysis(
        request.null_analysis,
        request.protocol.null_case,
        request.protocol.interval_level,
    )
    _validate_analysis(
        request.known_analysis,
        request.protocol.known_case,
        request.protocol.interval_level,
    )
    truth_ids = [item.cohort_id for item in request.known_truths]
    truth_id_set = set(truth_ids)
    if len(truth_ids) != len(truth_id_set):
        raise EffectInputError("duplicate_known_truth", None)
    if len(truth_ids) != request.protocol.known_case.cohorts:
        raise EffectInputError("known_truth_count_mismatch", None)
    unknown = next(
        (
            item.cohort_id
            for item in request.known_analysis.cohorts
            if item.cohort_id not in truth_id_set
        ),
        None,
    )
    if unknown is not None:
        raise EffectInputError("unknown_truth_cohort", unknown)

    null_metrics = _null_metrics(request.null_analysis, request.protocol)
    known_metric = _known_metric(
        request.known_analysis, request.known_truths, request.protocol,
    )
    return EffectValidationScore(
        request.protocol.protocol_id, request.protocol.protocol_sha256,
        (*null_metrics, known_metric),
    )
