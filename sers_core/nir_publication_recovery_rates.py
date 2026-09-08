"""Quantity outcomes and declared recovery marginal denominators."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Final, Literal, assert_never

from scipy.stats import binomtest

from .nir_publication_recovery_types import (
    MetricDenominator,
    QuantityName,
    RecoveryTrial,
    ValidatedRecoveryProtocolCase,
)


QUANTITIES: Final[tuple[QuantityName, ...]] = (
    "center_cm1",
    "fwhm_cm1",
    "height",
    "area",
)
RateKind = Literal["recovery", "coverage", "informative"]


@dataclass(frozen=True, slots=True)
class RateBundle:
    recovery: tuple[MetricDenominator, ...]
    marginal_recovery: tuple[MetricDenominator, ...]
    coverage: tuple[MetricDenominator, ...]
    marginal_coverage: tuple[MetricDenominator, ...]
    informative: tuple[MetricDenominator, ...]


def _estimate(
    trial: RecoveryTrial,
    quantity: QuantityName,
) -> tuple[float, float, float | None] | None:
    if (
        trial.prediction is None
        or trial.quantities is None
        or not trial.prediction.supported_before_truth
    ):
        return None
    component = trial.quantities.components[trial.prediction.quantity_index]
    match quantity:
        case "center_cm1":
            truth, value, index = (
                trial.truth.center_cm1,
                component.center_cm1,
                0,
            )
        case "fwhm_cm1":
            truth, value, index = (
                trial.truth.fwhm_cm1,
                component.fwhm_cm1,
                1,
            )
        case "height":
            truth, value, index = trial.truth.height, component.height, 2
        case "area":
            truth, value, index = trial.truth.area, component.area, 3
        case unreachable:
            assert_never(unreachable)
    if not math.isfinite(truth) or not math.isfinite(value):
        return None
    errors = component.standard_errors
    standard_error = None if errors is None else errors[index]
    return truth, value, standard_error


def _passes(
    trial: RecoveryTrial,
    quantity: QuantityName,
    kind: RateKind,
    case: ValidatedRecoveryProtocolCase,
) -> bool:
    estimate = _estimate(trial, quantity)
    if estimate is None:
        return False
    truth, value, standard_error = estimate
    center_tolerance = max(
        case.recovery.center_absolute_floor_cm1,
        case.recovery.center_fraction_of_true_fwhm
        * trial.truth.fwhm_cm1,
    )
    match quantity:
        case "center_cm1":
            recovered = abs(value - truth) <= center_tolerance
            informative_limit = center_tolerance
            half_width = True
        case "fwhm_cm1":
            recovered = (
                abs(value - truth) / truth
                <= case.recovery.fwhm_relative
            )
            informative_limit = (
                case.intervals.fwhm_full_width_relative * truth
            )
            half_width = False
        case "height":
            recovered = (
                abs(value - truth) / truth
                <= case.recovery.height_relative
            )
            informative_limit = (
                case.intervals.height_full_width_relative * truth
            )
            half_width = False
        case "area":
            recovered = (
                abs(value - truth) / truth
                <= case.recovery.support_area_relative
            )
            informative_limit = (
                case.intervals.area_full_width_relative * truth
            )
            half_width = False
        case unreachable:
            assert_never(unreachable)
    if kind == "recovery":
        return recovered
    if (
        standard_error is None
        or not math.isfinite(standard_error)
        or standard_error < 0.0
    ):
        return False
    z_value = NormalDist().inv_cdf(
        (1.0 + case.intervals.nominal_level) / 2.0
    )
    if kind == "coverage":
        return (
            value - z_value * standard_error
            <= truth
            <= value + z_value * standard_error
        )
    width = z_value * standard_error
    if not half_width:
        width *= 2.0
    return width <= informative_limit


def denominators(
    trials: tuple[RecoveryTrial, ...],
    kind: RateKind,
    case: ValidatedRecoveryProtocolCase,
    *,
    marginal: bool,
) -> tuple[MetricDenominator, ...]:
    groups: dict[str, list[RecoveryTrial]] = {
        quantity: [] for quantity in QUANTITIES
    }
    if marginal:
        for quantity in QUANTITIES:
            for dimension, levels in (
                ("shape", case.marginals.shapes),
                ("noise", case.marginals.noises),
                ("baseline", case.marginals.baselines),
            ):
                for level in levels:
                    groups[f"{quantity}|{dimension}={level}"] = []
    for trial in trials:
        for quantity in QUANTITIES:
            groups[quantity].append(trial)
            if marginal:
                groups[f"{quantity}|shape={trial.shape}"].append(trial)
                groups[f"{quantity}|noise={trial.noise}"].append(trial)
                groups[f"{quantity}|baseline={trial.baseline}"].append(trial)
    result = []
    for label, members in groups.items():
        quantity = next(
            item
            for item in QUANTITIES
            if label == item or label.startswith(f"{item}|")
        )
        result.append(
            MetricDenominator(
                label,
                sum(_passes(item, quantity, kind, case) for item in members),
                len(members),
            )
        )
    return tuple(result)


def bundle(
    trials: tuple[RecoveryTrial, ...],
    case: ValidatedRecoveryProtocolCase,
) -> RateBundle:
    return RateBundle(
        denominators(trials, "recovery", case, marginal=False),
        denominators(trials, "recovery", case, marginal=True),
        denominators(trials, "coverage", case, marginal=False),
        denominators(trials, "coverage", case, marginal=True),
        denominators(trials, "informative", case, marginal=False),
    )


def wilson(
    item: MetricDenominator,
    level: float,
) -> tuple[float, float] | None:
    if item.total == 0:
        return None
    lower, upper = binomtest(
        item.successes,
        item.total,
    ).proportion_ci(confidence_level=level, method="wilson")
    return float(lower), float(upper)


def fraction(item: MetricDenominator) -> float | None:
    if item.total == 0:
        return None
    return item.successes / item.total
