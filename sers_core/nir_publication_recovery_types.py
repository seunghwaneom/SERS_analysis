"""Immutable contracts for synthetic publication recovery scoring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NewType

from .nir_publication_quantity_types import PublicationQuantities


RecordId = NewType("RecordId", str)
ComponentId = NewType("ComponentId", str)
QuantityName = Literal["center_cm1", "fwhm_cm1", "height", "area"]
MetricDirection = Literal["minimum", "maximum"]
AccountingStatus = Literal["matched", "missed"]
MetricId = Literal[
    "strong_recovery_lower_min",
    "marginal_recovery_lower_min",
    "coverage_lower_min",
    "nominal_coverage_contained",
    "marginal_coverage_min",
    "marginal_coverage_max",
    "informative_interval_fraction_min",
    "challenging_claims_supported",
]
RecoveryInputErrorCode = Literal[
    "duplicate_truth_record",
    "duplicate_prediction_record",
    "duplicate_truth_component",
    "duplicate_prediction_component",
    "duplicate_quantity_index",
    "out_of_range_quantity_index",
    "undeclared_marginal",
]
MetricReasonCode = Literal[
    "missing_or_unsupported_strong",
    "empty_strong_population",
    "empty_declared_marginal",
    "challenging_not_applicable",
    "challenging_insufficient_independent_records",
    "challenging_criteria_failed",
]


class RecoveryInputError(ValueError):
    code: RecoveryInputErrorCode
    record_id: RecordId | None

    def __init__(
        self,
        code: RecoveryInputErrorCode,
        record_id: RecordId | None,
    ) -> None:
        self.code = code
        self.record_id = record_id
        super().__init__(f"{code}: {record_id}")


@dataclass(frozen=True, slots=True)
class MetricSpec:
    metric_id: MetricId
    threshold: float
    direction: MetricDirection


@dataclass(frozen=True, slots=True)
class RecoveryTolerances:
    center_absolute_floor_cm1: float
    center_fraction_of_true_fwhm: float
    fwhm_relative: float
    height_relative: float
    support_area_relative: float


@dataclass(frozen=True, slots=True)
class IntervalRules:
    nominal_level: float
    wilson_level: float
    fwhm_full_width_relative: float
    height_full_width_relative: float
    area_full_width_relative: float


@dataclass(frozen=True, slots=True)
class StrongBandRules:
    minimum_snr: float
    minimum_separation_larger_fwhm: float
    minimum_samples_across_fwhm: float


@dataclass(frozen=True, slots=True)
class MarginalLevels:
    shapes: tuple[str, ...]
    noises: tuple[str, ...]
    baselines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ValidatedRecoveryProtocolCase:
    protocol_id: str
    protocol_sha256: str
    case_id: str
    metric_specs: tuple[MetricSpec, ...]
    recovery: RecoveryTolerances
    intervals: IntervalRules
    strong: StrongBandRules
    marginals: MarginalLevels
    challenging_minimum_independent_records: int


@dataclass(frozen=True, slots=True)
class RecoveryTruthComponent:
    component_id: ComponentId
    center_cm1: float
    fwhm_cm1: float
    height: float
    area: float
    snr: float


@dataclass(frozen=True, slots=True)
class RecoveryTruthRecord:
    record_id: RecordId
    shape: str
    noise: str
    baseline: str
    sampling_step_cm1: float
    components: tuple[RecoveryTruthComponent, ...]


@dataclass(frozen=True, slots=True)
class PredictedComponent:
    component_id: ComponentId
    quantity_index: int
    supported_before_truth: bool


@dataclass(frozen=True, slots=True)
class RecoveryPredictionRecord:
    record_id: RecordId
    quantities: PublicationQuantities
    components: tuple[PredictedComponent, ...]


@dataclass(frozen=True, slots=True)
class MetricDenominator:
    label: str
    successes: int
    total: int


@dataclass(frozen=True, slots=True)
class MetricReason:
    code: MetricReasonCode
    count: int
    required: int | None = None


@dataclass(frozen=True, slots=True)
class RecoveryMetricResult:
    metric_id: MetricId
    value: float | None
    denominators: tuple[MetricDenominator, ...]
    reasons: tuple[MetricReason, ...]
    threshold: float
    direction: MetricDirection
    passed: bool | None


@dataclass(frozen=True, slots=True)
class ComponentAccounting:
    record_id: RecordId
    truth_component_id: ComponentId
    predicted_component_id: ComponentId | None
    status: AccountingStatus
    supported_before_truth: bool


@dataclass(frozen=True, slots=True)
class ExtraClaim:
    record_id: RecordId
    predicted_component_id: ComponentId
    supported_before_truth: bool


@dataclass(frozen=True, slots=True)
class RecoveryScore:
    protocol_id: str
    protocol_sha256: str
    case_id: str
    metrics: tuple[RecoveryMetricResult, ...]
    accounting: tuple[ComponentAccounting, ...]
    extra_claims: tuple[ExtraClaim, ...]


@dataclass(frozen=True, slots=True)
class RecoveryTrial:
    record_id: RecordId
    truth: RecoveryTruthComponent
    prediction: PredictedComponent | None
    quantities: PublicationQuantities | None
    shape: str
    noise: str
    baseline: str
    strong: bool
