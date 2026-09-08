from __future__ import annotations

from typing import Final

from sers_core.nir_publication_effect_types import (
    CohortId,
    EffectCase,
    EffectKind,
    EffectMetricSpec,
    EffectObservation,
    EffectValues,
    KnownEffectTruth,
    RecordId,
    ScanId,
    SpotId,
    ValidatedEffectProtocol,
)

GRID: Final = (-0.4, 0.0, 0.4)


def case(
    kind: EffectKind = "known_voltage_change_recovery",
    cohorts: int = 1,
    grid: tuple[float, ...] = GRID,
) -> EffectCase:
    case_id = "known" if kind == "known_voltage_change_recovery" else "null"
    return EffectCase(case_id, kind, cohorts, 3, 2, grid)


def protocol(
    null_cohorts: int = 1,
    known_cohorts: int = 1,
) -> ValidatedEffectProtocol:
    return ValidatedEffectProtocol(
        "fixture", "a" * 64, 0.9875, 0.95,
        case("null_voltage_effect", null_cohorts),
        case("known_voltage_change_recovery", known_cohorts),
        (
            EffectMetricSpec("null_effect_upper_max", 0.8, "maximum"),
            EffectMetricSpec("null_sign_symmetry_p", 0.01, "minimum"),
            EffectMetricSpec("known_change_recovery_lower_min", 0.1, "minimum"),
        ),
    )


def observations(
    cohort: str = "cohort-0",
    effects: tuple[float, float, float, float] = (8.0, 4.0, 0.4, 0.8),
    spot_offsets: tuple[float, ...] = (-0.01, 0.0, 0.01),
    grid: tuple[float, ...] = GRID,
) -> tuple[EffectObservation, ...]:
    rows: list[EffectObservation] = []
    references = EffectValues(100.0, 10.0, 100.0, 200.0)
    errors = EffectValues(0.1, 0.2, 1.0, 2.0)
    span = max(grid) - min(grid)
    midpoint = (max(grid) + min(grid)) / 2.0
    for spot, offset in enumerate(spot_offsets):
        for scan in range(2):
            scan_shift = -0.1 if scan == 0 else 0.1
            adjusted = tuple(value + offset + scan_shift for value in effects)
            for voltage in grid:
                fraction = (voltage - midpoint) / span
                values = EffectValues(
                    100.0 + adjusted[0] * fraction,
                    10.0 + adjusted[1] * fraction,
                    100.0 * (1.0 + adjusted[2] * fraction),
                    200.0 * (1.0 + adjusted[3] * fraction),
                )
                rows.append(
                    EffectObservation(
                        RecordId(f"r-{cohort}-{spot}-{scan}-{voltage}"),
                        CohortId(cohort), SpotId(f"spot-{spot}"), ScanId(f"scan-{scan}"),
                        RecordId(f"ref-{cohort}-{spot}-{scan}"), voltage,
                        values, references, errors, errors,
                    )
                )
    return tuple(rows)


def truth(
    cohort: str = "cohort-0",
    effects: tuple[float, float, float, float] = (8.0, 4.0, 0.4, 0.8),
) -> KnownEffectTruth:
    return KnownEffectTruth(CohortId(cohort), EffectValues(*effects))
