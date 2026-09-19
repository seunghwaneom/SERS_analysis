"""Predeclared hierarchical voltage-effect contrast estimation."""
from __future__ import annotations

import math
from statistics import fmean, stdev
from typing import Final, assert_never

from scipy.stats import t

from .nir_publication_effect_types import (
    CohortEffect,
    CohortId,
    Direction,
    EffectAnalysis,
    EffectCase,
    EffectInputError,
    EffectMethod,
    EffectObservation,
    EffectValues,
    FittingUncertainty,
    QuantityEffect,
    QuantityName,
    ScanContrast,
    ScanId,
    SpotContrast,
    SpotId,
)

_QUANTITIES: Final[tuple[QuantityName, ...]] = (
    "center_cm1",
    "fwhm_cm1",
    "height",
    "area",
)


def _value(values: EffectValues, quantity: QuantityName) -> float | None:
    match quantity:
        case "center_cm1":
            return values.center_cm1
        case "fwhm_cm1":
            return values.fwhm_cm1
        case "height":
            return values.height
        case "area":
            return values.area
        case unreachable:
            assert_never(unreachable)


def _relative_value(observation: EffectObservation, quantity: QuantityName) -> float | None:
    value = _value(observation.values, quantity)
    reference = _value(observation.reference_values, quantity)
    if value is None or reference is None or not math.isfinite(value) or not math.isfinite(reference):
        return None
    match quantity:
        case "center_cm1" | "fwhm_cm1":
            return value - reference
        case "height" | "area":
            return None if reference == 0.0 else value / reference
        case unreachable:
            assert_never(unreachable)


def _ordinary_span_effect(voltage: tuple[float, ...], values: tuple[float, ...]) -> float:
    mean_voltage = fmean(voltage)
    mean_value = fmean(values)
    denominator = sum((item - mean_voltage) ** 2 for item in voltage)
    slope = sum(
        (x_value - mean_voltage) * (y_value - mean_value)
        for x_value, y_value in zip(voltage, values, strict=True)
    ) / denominator
    return slope * (max(voltage) - min(voltage))


def _scan_contrast(
    observations: tuple[EffectObservation, ...],
    quantity: QuantityName,
    grid: tuple[float, ...],
) -> ScanContrast:
    ordered = tuple(sorted(observations, key=lambda item: (item.voltage_v, item.record_id)))
    values = tuple(_relative_value(item, quantity) for item in ordered)
    observed_grid = tuple(item.voltage_v for item in ordered)
    references = {item.reference_record_id for item in ordered}
    supported = (
        observed_grid == grid
        and len(references) == 1
        and all(item is not None for item in values)
    )
    effect = None
    if supported:
        effect = _ordinary_span_effect(grid, tuple(item for item in values if item is not None))
    first = ordered[0]
    return ScanContrast(
        first.spot_id,
        first.scan_id,
        tuple(item.record_id for item in ordered),
        tuple(item.reference_record_id for item in ordered),
        effect,
    )


def _fitting_uncertainty(
    observations: tuple[EffectObservation, ...], quantity: QuantityName,
) -> tuple[FittingUncertainty, ...]:
    return tuple(
        FittingUncertainty(
            item.record_id,
            item.reference_record_id,
            _value(item.standard_errors, quantity),
            _value(item.reference_standard_errors, quantity),
        )
        for item in observations
    )


def _quantity_effect(
    observations: tuple[EffectObservation, ...],
    quantity: QuantityName,
    method: EffectMethod,
) -> QuantityEffect:
    case = method.case
    grouped: dict[tuple[str, str], list[EffectObservation]] = {}
    for item in observations:
        grouped.setdefault((item.spot_id, item.scan_id), []).append(item)
    scans = tuple(
        _scan_contrast(tuple(items), quantity, case.voltage_grid_v)
        for _, items in sorted(grouped.items())
    )
    by_spot: dict[str, list[ScanContrast]] = {}
    for scan in scans:
        by_spot.setdefault(scan.spot_id, []).append(scan)
    spot_effects: list[SpotContrast] = []
    for spot_id, members in sorted(by_spot.items()):
        effects = tuple(item.effect for item in members)
        if len(members) != case.scans_per_spot or any(item is None for item in effects):
            continue
        supported = tuple(item for item in effects if item is not None)
        spot_effects.append(
            SpotContrast(
                members[0].spot_id,
                tuple(members),
                fmean(supported),
                stdev(supported) if len(supported) > 1 else 0.0,
            )
        )
    reasons: list[str] = []
    if len(by_spot) != case.physical_spots:
        reasons.append("physical_spot_count_mismatch")
    if len(spot_effects) != case.physical_spots:
        reasons.append("missing_or_unsupported_scan_contrast")
    uncertainty = _fitting_uncertainty(observations, quantity)
    if reasons:
        return QuantityEffect(quantity, "unsupported", None, None, None, tuple(spot_effects), None, uncertainty, tuple(reasons))
    effects = tuple(item.effect for item in spot_effects)
    estimate = fmean(effects)
    between = stdev(effects)
    degrees = len(effects) - 1
    critical = float(t.ppf((1.0 + method.interval_level) / 2.0, degrees))
    half_width = critical * between / math.sqrt(len(effects))
    interval = (estimate - half_width, estimate + half_width)
    direction: Direction = "none"
    if interval[0] > 0.0:
        direction = "positive"
    elif interval[1] < 0.0:
        direction = "negative"
    return QuantityEffect(
        quantity, direction, estimate, interval, degrees, tuple(spot_effects),
        between, uncertainty, (),
    )


def infer_voltage_effects(
    observations: tuple[EffectObservation, ...],
    case: EffectCase,
    interval_level: float,
) -> EffectAnalysis:
    """Estimate effects without access to independent known-change truth."""
    record_ids = [item.record_id for item in observations]
    if len(record_ids) != len(set(record_ids)):
        raise EffectInputError("duplicate_record", None)
    scan_references: dict[
        tuple[CohortId, SpotId, ScanId], EffectValues
    ] = {}
    for item in observations:
        scan_key = (item.cohort_id, item.spot_id, item.scan_id)
        reference = scan_references.get(scan_key)
        if reference is not None and reference != item.reference_values:
            raise EffectInputError(
                "inconsistent_scan_reference", item.scan_id,
            )
        scan_references[scan_key] = item.reference_values

    method = EffectMethod(case, interval_level)
    grouped: dict[CohortId, list[EffectObservation]] = {}
    for item in observations:
        grouped.setdefault(item.cohort_id, []).append(item)
    cohorts = tuple(
        CohortEffect(
            cohort_id,
            tuple(items),
            tuple(
                _quantity_effect(tuple(items), quantity, method)
                for quantity in _QUANTITIES
            ),
        )
        for cohort_id, items in sorted(grouped.items())
    )
    return EffectAnalysis(case.case_id, interval_level, cohorts)
