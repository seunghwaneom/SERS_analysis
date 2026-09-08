from __future__ import annotations

from dataclasses import replace

from sers_core.nir_publication_quantity_types import (
    PublicationComponent,
    PublicationQuantities,
)
from sers_core.nir_publication_recovery_types import (
    ComponentId,
    IntervalRules,
    MarginalLevels,
    MetricSpec,
    PredictedComponent,
    RecoveryPredictionRecord,
    RecoveryTolerances,
    RecoveryTruthComponent,
    RecoveryTruthRecord,
    RecordId,
    StrongBandRules,
    ValidatedRecoveryProtocolCase,
)


def protocol() -> ValidatedRecoveryProtocolCase:
    return ValidatedRecoveryProtocolCase(
        protocol_id="fixture-protocol",
        protocol_sha256="a" * 64,
        case_id="synthetic-spectrum-grid-v1",
        metric_specs=(
            MetricSpec("strong_recovery_lower_min", 0.90, "minimum"),
            MetricSpec("marginal_recovery_lower_min", 0.85, "minimum"),
            MetricSpec("coverage_lower_min", 0.90, "minimum"),
            MetricSpec("nominal_coverage_contained", 1.0, "minimum"),
            MetricSpec("marginal_coverage_min", 0.90, "minimum"),
            MetricSpec("marginal_coverage_max", 0.99, "maximum"),
            MetricSpec("informative_interval_fraction_min", 0.80, "minimum"),
            MetricSpec("challenging_claims_supported", 1.0, "minimum"),
        ),
        recovery=RecoveryTolerances(1.0, 0.05, 0.15, 0.15, 0.20),
        intervals=IntervalRules(0.95, 0.95, 0.30, 0.40, 0.45),
        strong=StrongBandRules(10.0, 1.5, 6.0),
        marginals=MarginalLevels(
            shapes=("gaussian",),
            noises=("gaussian",),
            baselines=("linear",),
        ),
        challenging_minimum_independent_records=100,
    )


def records(
    count: int,
    *,
    strong: bool = True,
    uncovered: int = 3,
) -> tuple[
    tuple[RecoveryTruthRecord, ...],
    tuple[RecoveryPredictionRecord, ...],
]:
    truths = []
    predictions = []
    for index in range(count):
        record_id = RecordId(f"record-{index}")
        truth = RecoveryTruthComponent(
            ComponentId(f"truth-{index}"),
            center_cm1=100.0,
            fwhm_cm1=10.0,
            height=100.0,
            area=200.0,
            snr=12.0 if strong else 6.0,
        )
        truths.append(
            RecoveryTruthRecord(
                record_id,
                shape="gaussian",
                noise="gaussian",
                baseline="linear",
                sampling_step_cm1=1.0,
                components=(truth,),
            )
        )
        standard_errors = (
            (0.001, 0.001, 0.001, 0.001)
            if index < uncovered
            else (0.5, 0.5, 5.0, 10.0)
        )
        quantities = PublicationQuantities(
            (
                PublicationComponent(
                    center_cm1=100.5,
                    fwhm_cm1=10.1,
                    height=101.0,
                    area=202.0,
                    standard_errors=standard_errors,
                ),
            ),
            None,
            "conditional_local",
            None,
        )
        predictions.append(
            RecoveryPredictionRecord(
                record_id,
                quantities,
                (
                    PredictedComponent(
                        ComponentId(f"claim-{index}"),
                        quantity_index=0,
                        supported_before_truth=True,
                    ),
                ),
            )
        )
    return tuple(truths), tuple(predictions)


def missing_record(source: RecoveryTruthRecord) -> RecoveryTruthRecord:
    component = replace(
        source.components[0],
        component_id=ComponentId("missing-truth"),
    )
    return replace(
        source,
        record_id=RecordId("missing-record"),
        components=(component,),
    )

