"""Typed contracts for hierarchical voltage-effect inference and scoring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NewType

CohortId = NewType("CohortId", str)
RecordId = NewType("RecordId", str)
SpotId = NewType("SpotId", str)
ScanId = NewType("ScanId", str)
QuantityName = Literal["center_cm1", "fwhm_cm1", "height", "area"]
Direction = Literal["negative", "none", "positive", "unsupported"]
MetricId = Literal[
    "null_effect_upper_max",
    "null_sign_symmetry_p",
    "known_change_recovery_lower_min",
]
MetricDirection = Literal["minimum", "maximum"]
EffectKind = Literal["null_voltage_effect", "known_voltage_change_recovery"]
EffectInputErrorCode = Literal[
    "analysis_case_mismatch",
    "analysis_interval_mismatch",
    "duplicate_cohort",
    "duplicate_known_truth",
    "duplicate_record",
    "excess_cohorts",
    "inconsistent_scan_reference",
    "known_truth_count_mismatch",
    "unknown_truth_cohort",
]


class EffectInputError(ValueError):
    """Malformed voltage-effect inference or scoring input."""

    code: EffectInputErrorCode
    identity: str | None

    def __init__(self, code: EffectInputErrorCode, identity: str | None) -> None:
        self.code = code
        self.identity = identity
        super().__init__(f"{code}: {identity}")


@dataclass(frozen=True, slots=True)
class EffectValues:
    center_cm1: float | None
    fwhm_cm1: float | None
    height: float | None
    area: float | None


@dataclass(frozen=True, slots=True)
class EffectObservation:
    """One fitted component and its validated within-scan reference."""

    record_id: RecordId
    cohort_id: CohortId
    spot_id: SpotId
    scan_id: ScanId
    reference_record_id: RecordId
    voltage_v: float
    values: EffectValues
    reference_values: EffectValues
    standard_errors: EffectValues
    reference_standard_errors: EffectValues


@dataclass(frozen=True, slots=True)
class EffectMetricSpec:
    metric_id: MetricId
    threshold: float
    direction: MetricDirection


@dataclass(frozen=True, slots=True)
class EffectCase:
    case_id: str
    kind: EffectKind
    cohorts: int
    physical_spots: int
    scans_per_spot: int
    voltage_grid_v: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EffectMethod:
    case: EffectCase
    interval_level: float


@dataclass(frozen=True, slots=True)
class ValidatedEffectProtocol:
    protocol_id: str
    protocol_sha256: str
    interval_level: float
    wilson_level: float
    null_case: EffectCase
    known_case: EffectCase
    metric_specs: tuple[EffectMetricSpec, ...]


@dataclass(frozen=True, slots=True)
class ScanContrast:
    spot_id: SpotId
    scan_id: ScanId
    record_ids: tuple[RecordId, ...]
    reference_record_ids: tuple[RecordId, ...]
    effect: float | None


@dataclass(frozen=True, slots=True)
class SpotContrast:
    spot_id: SpotId
    scan_effects: tuple[ScanContrast, ...]
    effect: float
    within_spot_scan_sd: float


@dataclass(frozen=True, slots=True)
class FittingUncertainty:
    record_id: RecordId
    reference_record_id: RecordId
    standard_error: float | None
    reference_standard_error: float | None


@dataclass(frozen=True, slots=True)
class QuantityEffect:
    quantity: QuantityName
    direction: Direction
    estimate: float | None
    interval: tuple[float, float] | None
    student_df: int | None
    spot_effects: tuple[SpotContrast, ...]
    between_spot_sd: float | None
    fitting_uncertainty: tuple[FittingUncertainty, ...]
    unsupported_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CohortEffect:
    cohort_id: CohortId
    observations: tuple[EffectObservation, ...]
    quantities: tuple[QuantityEffect, ...]


@dataclass(frozen=True, slots=True)
class EffectAnalysis:
    case_id: str
    interval_level: float
    cohorts: tuple[CohortEffect, ...]


@dataclass(frozen=True, slots=True)
class KnownEffectTruth:
    cohort_id: CohortId
    effects: EffectValues


@dataclass(frozen=True, slots=True)
class MetricDenominator:
    label: str
    successes: int
    total: int
    unsupported: int


@dataclass(frozen=True, slots=True)
class EffectMetricResult:
    metric_id: MetricId
    value: float
    denominators: tuple[MetricDenominator, ...]
    threshold: float
    direction: MetricDirection
    passed: bool


@dataclass(frozen=True, slots=True)
class EffectScoringInput:
    null_analysis: EffectAnalysis
    known_analysis: EffectAnalysis
    known_truths: tuple[KnownEffectTruth, ...]
    protocol: ValidatedEffectProtocol


@dataclass(frozen=True, slots=True)
class EffectValidationScore:
    protocol_id: str
    protocol_sha256: str
    metrics: tuple[EffectMetricResult, ...]
