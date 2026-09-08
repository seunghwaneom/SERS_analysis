"""Collect the eight frozen synthetic metric evidence records."""
from __future__ import annotations

from .nir_publication_recovery_bounds import (
    MetricEvidence, _criteria_pass, _maximum_fraction, _minimum_fraction,
    _minimum_lower, _nominal_contained,
)
from .nir_publication_recovery_rates import bundle
from .nir_publication_recovery_types import MetricReason, RecoveryTrial, ValidatedRecoveryProtocolCase


def calculate_evidence(
    trials: tuple[RecoveryTrial, ...],
    case: ValidatedRecoveryProtocolCase,
) -> tuple[MetricEvidence, ...]:
    strong = tuple(item for item in trials if item.strong)
    strong_rates = bundle(strong, case)
    missing = sum(
        item.prediction is None
        or not item.prediction.supported_before_truth
        for item in strong
    )
    empty_marginals = sum(
        item.total == 0 for item in strong_rates.marginal_recovery
    )
    strong_reasons = tuple(
        reason
        for reason in (
            (
                MetricReason("empty_strong_population", 0)
                if not strong
                else None
            ),
            (
                MetricReason("missing_or_unsupported_strong", missing)
                if missing
                else None
            ),
            (
                MetricReason("empty_declared_marginal", empty_marginals)
                if empty_marginals
                else None
            ),
        )
        if reason is not None
    )
    evidence = [
        MetricEvidence(
            "strong_recovery_lower_min",
            _minimum_lower(
                strong_rates.recovery,
                case.intervals.wilson_level,
            ),
            strong_rates.recovery,
            strong_reasons,
        ),
        MetricEvidence(
            "marginal_recovery_lower_min",
            _minimum_lower(
                strong_rates.marginal_recovery,
                case.intervals.wilson_level,
            ),
            strong_rates.marginal_recovery,
            strong_reasons,
        ),
        MetricEvidence(
            "coverage_lower_min",
            _minimum_lower(
                strong_rates.coverage,
                case.intervals.wilson_level,
            ),
            strong_rates.coverage,
            strong_reasons,
        ),
        MetricEvidence(
            "nominal_coverage_contained",
            _nominal_contained(strong_rates, case),
            strong_rates.coverage,
            strong_reasons,
        ),
        MetricEvidence(
            "marginal_coverage_min",
            _minimum_fraction(strong_rates.marginal_coverage),
            strong_rates.marginal_coverage,
            strong_reasons,
        ),
        MetricEvidence(
            "marginal_coverage_max",
            _maximum_fraction(strong_rates.marginal_coverage),
            strong_rates.marginal_coverage,
            strong_reasons,
        ),
        MetricEvidence(
            "informative_interval_fraction_min",
            _minimum_fraction(strong_rates.informative),
            strong_rates.informative,
            strong_reasons,
        ),
    ]
    challenging = tuple(
        item
        for item in trials
        if not item.strong
        and item.prediction is not None
        and item.prediction.supported_before_truth
    )
    challenging_rates = bundle(challenging, case)
    independent = len({item.record_id for item in challenging})
    if not challenging:
        challenging_value = None
        challenging_reasons = (
            MetricReason("challenging_not_applicable", 0),
        )
    elif independent < case.challenging_minimum_independent_records:
        challenging_value = 0.0
        challenging_reasons = (
            MetricReason(
                "challenging_insufficient_independent_records",
                independent,
                case.challenging_minimum_independent_records,
            ),
        )
    elif _criteria_pass(challenging_rates, case):
        challenging_value = 1.0
        challenging_reasons = ()
    else:
        challenging_value = 0.0
        challenging_reasons = (
            MetricReason("challenging_criteria_failed", independent),
        )
    challenging_denominators = (
        challenging_rates.recovery
        + challenging_rates.marginal_recovery
        + challenging_rates.coverage
        + challenging_rates.marginal_coverage
        + challenging_rates.informative
    )
    evidence.append(
        MetricEvidence(
            "challenging_claims_supported",
            challenging_value,
            challenging_denominators,
            challenging_reasons,
        )
    )
    return tuple(evidence)
