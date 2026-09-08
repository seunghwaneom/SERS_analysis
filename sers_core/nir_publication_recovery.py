"""Validate identities, match components, and score synthetic recovery."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .nir_publication_recovery_decisions import assemble_results
from .nir_publication_recovery_metrics import calculate_evidence
from .nir_publication_recovery_types import (
    ComponentAccounting,
    ExtraClaim,
    RecoveryInputError,
    RecoveryPredictionRecord,
    RecoveryScore,
    RecoveryTrial,
    RecoveryTruthRecord,
    ValidatedRecoveryProtocolCase,
)


def _reject_duplicates(
    truths: tuple[RecoveryTruthRecord, ...],
    predictions: tuple[RecoveryPredictionRecord, ...],
    case: ValidatedRecoveryProtocolCase,
) -> None:
    truth_ids = [item.record_id for item in truths]
    if len(truth_ids) != len(set(truth_ids)):
        raise RecoveryInputError("duplicate_truth_record", None)
    prediction_ids = [item.record_id for item in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise RecoveryInputError("duplicate_prediction_record", None)
    for truth in truths:
        component_ids = [
            component.component_id for component in truth.components
        ]
        if len(component_ids) != len(set(component_ids)):
            raise RecoveryInputError(
                "duplicate_truth_component",
                truth.record_id,
            )
        if (
            truth.shape not in case.marginals.shapes
            or truth.noise not in case.marginals.noises
            or truth.baseline not in case.marginals.baselines
        ):
            raise RecoveryInputError("undeclared_marginal", truth.record_id)
    for prediction in predictions:
        component_ids = [
            component.component_id for component in prediction.components
        ]
        if len(component_ids) != len(set(component_ids)):
            raise RecoveryInputError(
                "duplicate_prediction_component",
                prediction.record_id,
            )
        indices = [
            component.quantity_index for component in prediction.components
        ]
        if len(indices) != len(set(indices)):
            raise RecoveryInputError(
                "duplicate_quantity_index",
                prediction.record_id,
            )
        quantity_count = len(prediction.quantities.components)
        if any(index < 0 or index >= quantity_count for index in indices):
            raise RecoveryInputError(
                "out_of_range_quantity_index",
                prediction.record_id,
            )


def _strong_flags(
    truth: RecoveryTruthRecord,
    case: ValidatedRecoveryProtocolCase,
) -> tuple[bool, ...]:
    result = []
    for index, component in enumerate(truth.components):
        resolved = len(truth.components) == 1 or all(
            abs(component.center_cm1 - other.center_cm1)
            >= case.strong.minimum_separation_larger_fwhm
            * max(component.fwhm_cm1, other.fwhm_cm1)
            for other_index, other in enumerate(truth.components)
            if other_index != index
        )
        result.append(
            component.snr >= case.strong.minimum_snr
            and resolved
            and (
                component.fwhm_cm1 / truth.sampling_step_cm1
                >= case.strong.minimum_samples_across_fwhm
            )
        )
    return tuple(result)


def _record_trials(
    truth: RecoveryTruthRecord,
    prediction: RecoveryPredictionRecord | None,
    case: ValidatedRecoveryProtocolCase,
) -> tuple[
    tuple[RecoveryTrial, ...],
    tuple[ExtraClaim, ...],
]:
    claims = () if prediction is None else prediction.components
    quantities = None if prediction is None else prediction.quantities
    strong = _strong_flags(truth, case)
    matched: dict[int, int] = {}
    if claims:
        predicted_centers = np.asarray(
            [
                prediction.quantities.components[
                    claim.quantity_index
                ].center_cm1
                for claim in claims
            ],
            dtype=float,
        )
        true_centers = np.asarray(
            [item.center_cm1 for item in truth.components],
            dtype=float,
        )
        limits = np.asarray(
            [item.fwhm_cm1 / 2.0 for item in truth.components],
            dtype=float,
        )
        distances = np.abs(
            true_centers[:, np.newaxis]
            - predicted_centers[np.newaxis, :]
        )
        allowed = distances <= limits[:, np.newaxis]
        penalty = (float(np.max(limits)) + 1.0) * (
            min(len(truth.components), len(claims)) + 1
        )
        rows, columns = linear_sum_assignment(
            np.where(allowed, distances, penalty)
        )
        matched = {
            int(row): int(column)
            for row, column in zip(rows, columns, strict=True)
            if allowed[row, column]
        }
    trials = tuple(
        RecoveryTrial(
            truth.record_id,
            component,
            (
                None
                if index not in matched
                else claims[matched[index]]
            ),
            quantities,
            truth.shape,
            truth.noise,
            truth.baseline,
            strong[index],
        )
        for index, component in enumerate(truth.components)
    )
    used = set(matched.values())
    extras = tuple(
        ExtraClaim(
            truth.record_id,
            claim.component_id,
            claim.supported_before_truth,
        )
        for index, claim in enumerate(claims)
        if index not in used
    )
    return trials, extras


def score_publication_recovery(
    truths: tuple[RecoveryTruthRecord, ...],
    predictions: tuple[RecoveryPredictionRecord, ...],
    case: ValidatedRecoveryProtocolCase,
) -> RecoveryScore:
    """Score predeclared predictions against separately supplied truth."""
    _reject_duplicates(truths, predictions, case)
    predictions_by_record = {
        item.record_id: item for item in predictions
    }
    record_results = tuple(
        _record_trials(
            truth,
            predictions_by_record.get(truth.record_id),
            case,
        )
        for truth in truths
    )
    trials = tuple(
        trial
        for record_trials, _ in record_results
        for trial in record_trials
    )
    extras = tuple(
        extra
        for _, record_extras in record_results
        for extra in record_extras
    )
    truth_ids = {truth.record_id for truth in truths}
    extras += tuple(
        ExtraClaim(
            prediction.record_id,
            claim.component_id,
            claim.supported_before_truth,
        )
        for prediction in predictions
        if prediction.record_id not in truth_ids
        for claim in prediction.components
    )
    accounting = tuple(
        ComponentAccounting(
            trial.record_id,
            trial.truth.component_id,
            (
                None
                if trial.prediction is None
                else trial.prediction.component_id
            ),
            "missed" if trial.prediction is None else "matched",
            (
                False
                if trial.prediction is None
                else trial.prediction.supported_before_truth
            ),
        )
        for trial in trials
    )
    evidence = calculate_evidence(trials, case)
    return RecoveryScore(
        case.protocol_id,
        case.protocol_sha256,
        case.case_id,
        assemble_results(evidence, case),
        accounting,
        extras,
    )
