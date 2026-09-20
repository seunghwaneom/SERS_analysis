"""Parse the frozen synthetic-recovery benchmark case."""
from __future__ import annotations

from pathlib import Path
from typing import assert_never

from sers_core.nir_publication_corpus_types import load_frozen_corpus_protocol
from .nir_candidate_inputs import CandidateDriverError
from sers_core.nir_publication_protocol_fields import array, mapping, required, text
from sers_core.nir_publication_types import JsonObject
from sers_core.nir_publication_recovery_types import (
    IntervalRules,
    MarginalLevels,
    MetricDirection,
    MetricId,
    MetricSpec,
    RecoveryTolerances,
    StrongBandRules,
    ValidatedRecoveryProtocolCase,
)

_RECOVERY_METRICS: tuple[MetricId, ...] = (
    "strong_recovery_lower_min",
    "marginal_recovery_lower_min",
    "coverage_lower_min",
    "nominal_coverage_contained",
    "marginal_coverage_min",
    "marginal_coverage_max",
    "informative_interval_fraction_min",
    "challenging_claims_supported",
)


def _number(row: JsonObject, key: str) -> float:
    value = required(row, key, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CandidateDriverError(f"Frozen protocol field {key} must be numeric.")
    return float(value)


def load_recovery_protocol(path: Path) -> ValidatedRecoveryProtocolCase:
    """Load recovery rules and thresholds from the self-hashed protocol."""
    frozen = load_frozen_corpus_protocol(path)
    case = frozen.case("synthetic-spectrum-grid-v1")
    definitions = mapping(required(frozen.payload, "metric_definitions", "protocol"), "metric_definitions")
    thresholds = mapping(required(frozen.payload, "concrete_thresholds", "protocol"), "thresholds")
    tolerances = mapping(required(case, "recovery_tolerances", "synthetic case"), "recovery_tolerances")
    intervals = mapping(required(case, "interval_rules", "synthetic case"), "interval_rules")
    factors = mapping(required(case, "factors", "synthetic case"), "factors")
    specs: list[MetricSpec] = []
    for metric_id in _RECOVERY_METRICS:
        definition = mapping(required(definitions, metric_id, "metric_definitions"), metric_id)
        direction_value = text(required(definition, "acceptance_direction", metric_id), "direction")
        match direction_value:
            case "minimum" | "maximum":
                direction: MetricDirection = direction_value
            case unreachable:
                assert_never(unreachable)
        specs.append(MetricSpec(metric_id, _number(thresholds, metric_id), direction))
    return ValidatedRecoveryProtocolCase(
        protocol_id=text(required(frozen.payload, "protocol_id", "protocol"), "protocol_id"),
        protocol_sha256=frozen.protocol_sha256,
        case_id=text(required(case, "case_id", "synthetic case"), "case_id"),
        metric_specs=tuple(specs),
        recovery=RecoveryTolerances(
            _number(tolerances, "center_absolute_floor_cm1"),
            _number(tolerances, "center_fraction_of_true_fwhm"),
            _number(tolerances, "fwhm_relative"),
            _number(tolerances, "height_relative"),
            _number(tolerances, "support_area_relative"),
        ),
        intervals=IntervalRules(
            _number(intervals, "nominal_level"),
            _number(intervals, "wilson_level"),
            _number(intervals, "fwhm_full_width_relative"),
            _number(intervals, "height_full_width_relative"),
            _number(intervals, "area_full_width_relative"),
        ),
        strong=StrongBandRules(10.0, 1.5, 6.0),
        marginals=MarginalLevels(
            tuple(text(item, "shape") for item in array(required(factors, "shape", "factors"), "shape")),
            tuple(text(item, "noise") for item in array(required(factors, "noise", "factors"), "noise")),
            tuple(text(item, "baseline") for item in array(required(factors, "baseline", "factors"), "baseline")),
        ),
        challenging_minimum_independent_records=100,
    )
