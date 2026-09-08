"""Apply validated frozen protocol decisions to calculated metric evidence."""
from __future__ import annotations

from typing import assert_never

from .nir_publication_recovery_metrics import MetricEvidence
from .nir_publication_recovery_types import (
    RecoveryMetricResult,
    ValidatedRecoveryProtocolCase,
)


def assemble_results(
    evidence: tuple[MetricEvidence, ...],
    case: ValidatedRecoveryProtocolCase,
) -> tuple[RecoveryMetricResult, ...]:
    results = []
    for item in evidence:
        specification = next(
            spec
            for spec in case.metric_specs
            if spec.metric_id == item.metric_id
        )
        if item.value is None:
            passed = None
        else:
            match specification.direction:
                case "minimum":
                    passed = item.value >= specification.threshold
                case "maximum":
                    passed = item.value <= specification.threshold
                case unreachable:
                    assert_never(unreachable)
        results.append(
            RecoveryMetricResult(
                item.metric_id,
                item.value,
                item.denominators,
                item.reasons,
                specification.threshold,
                specification.direction,
                passed,
            )
        )
    return tuple(results)
