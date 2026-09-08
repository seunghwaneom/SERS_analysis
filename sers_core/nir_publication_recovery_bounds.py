"""Calculate the eight frozen synthetic recovery metric values."""
from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

from .nir_publication_recovery_rates import (
    RateBundle,
    bundle,
    fraction,
    wilson,
)
from .nir_publication_recovery_types import (
    MetricDenominator,
    MetricId,
    MetricReason,
    RecoveryTrial,
    ValidatedRecoveryProtocolCase,
)


@dataclass(frozen=True, slots=True)
class MetricEvidence:
    metric_id: MetricId
    value: float | None
    denominators: tuple[MetricDenominator, ...]
    reasons: tuple[MetricReason, ...]


def _minimum_lower(
    denominators: tuple[MetricDenominator, ...],
    level: float,
) -> float | None:
    bounds = tuple(wilson(item, level) for item in denominators)
    if any(item is None for item in bounds):
        return None
    return min(item[0] for item in bounds if item is not None)


def _minimum_fraction(
    denominators: tuple[MetricDenominator, ...],
) -> float | None:
    values = tuple(fraction(item) for item in denominators)
    if any(item is None for item in values):
        return None
    return min(item for item in values if item is not None)


def _maximum_fraction(
    denominators: tuple[MetricDenominator, ...],
) -> float | None:
    values = tuple(fraction(item) for item in denominators)
    if any(item is None for item in values):
        return None
    return max(item for item in values if item is not None)


def _nominal_contained(
    rates: RateBundle,
    case: ValidatedRecoveryProtocolCase,
) -> float | None:
    bounds = tuple(
        wilson(item, case.intervals.wilson_level)
        for item in rates.coverage
    )
    if any(item is None for item in bounds):
        return None
    return float(
        all(
            item[0] <= case.intervals.nominal_level <= item[1]
            for item in bounds
            if item is not None
        )
    )


def _criteria_pass(
    rates: RateBundle,
    case: ValidatedRecoveryProtocolCase,
) -> bool:
    values = (
        _minimum_lower(
            rates.recovery,
            case.intervals.wilson_level,
        ),
        _minimum_lower(
            rates.marginal_recovery,
            case.intervals.wilson_level,
        ),
        _minimum_lower(
            rates.coverage,
            case.intervals.wilson_level,
        ),
        _nominal_contained(rates, case),
        _minimum_fraction(rates.marginal_coverage),
        _maximum_fraction(rates.marginal_coverage),
        _minimum_fraction(rates.informative),
    )
    if any(value is None for value in values):
        return False
    values_by_id = dict(zip((
        "strong_recovery_lower_min", "marginal_recovery_lower_min",
        "coverage_lower_min", "nominal_coverage_contained", "marginal_coverage_min",
        "marginal_coverage_max", "informative_interval_fraction_min",
    ), values, strict=True))
    for specification in case.metric_specs:
        if specification.metric_id == "challenging_claims_supported":
            continue
        value = values_by_id[specification.metric_id]
        if value is None:
            return False
        match specification.direction:
            case "minimum":
                if value < specification.threshold:
                    return False
            case "maximum":
                if value > specification.threshold:
                    return False
            case unreachable:
                assert_never(unreachable)
    return True
