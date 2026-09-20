"""Persist complete truth-free benchmark predictions and numerical evidence."""
from __future__ import annotations

from dataclasses import asdict, fields
import json
from pathlib import Path
from typing import Literal

import numpy as np

from .nir_benchmark_arrays import fit_parameter_values, numerical_projection
from .nir_candidate_inputs import file_sha256, write_json
from .nir_candidate_projection import json_safe
from sers_core.nir_publication_benchmark_types import (
    BenchmarkObservationResult,
    PublicationBenchmarkResult,
)
from sers_core.nir_publication_types import JsonObject
from sers_core.pipeline import _thaw_staged_json
from sers_core.scenarios import _staged_plain

AssociationStatus = Literal["associated", "missing_or_unsupported", "ambiguous", "not_applicable"]


def _association(item: BenchmarkObservationResult) -> AssociationStatus:
    if item.identity.kind == "synthetic_recovery_and_intervals":
        return "not_applicable"
    prediction = item.prediction
    if prediction is None:
        return "missing_or_unsupported"
    supported = tuple(component for component in prediction.components if component.supported_before_truth)
    if len(supported) == 1 and len(prediction.components) == 1:
        return "associated"
    return "ambiguous" if len(prediction.components) > 1 else "missing_or_unsupported"


def _assessment(assessment) -> JsonObject | None:
    if assessment is None:
        return None
    return {
        "record_count": assessment.record_count,
        "n_points": assessment.n_points,
        "n_parameters": assessment.n_parameters,
        "neg2_log_likelihood": assessment.neg2_log_likelihood,
        "aic": assessment.aic,
        "aicc": assessment.aicc,
        "bic": assessment.bic,
        "covariance_condition": assessment.covariance_condition,
        "eligible": assessment.eligible,
        "rejection_reasons": list(assessment.rejection_reasons),
        "residuals": [asdict(item) for item in assessment.residuals],
        "chi2": assessment.chi2,
        "chi2_dof": assessment.chi2_dof,
        "reduced_chi2": assessment.reduced_chi2,
        "chi2_p_value": assessment.chi2_p_value,
        "fit_status": assessment.fit_status,
        "matrix_fit_provenance": [
            {
                "matrix_id": item.matrix_id,
                "matrix_input_sha256": item.matrix_input_sha256,
                "assessment_input_sha256": item.assessment_input_sha256,
                "choice_id": item.choice_id,
                "fit_status": item.fit_status,
                "decision_status": item.decision_status,
                "objective_row_ids": [list(row) for row in item.objective_row_ids],
                "covariance_method": item.covariance_method,
                "covariance_source": item.covariance_source,
                "used_all_active_native_points": item.used_all_active_native_points,
                "center_covariance_axis_ids": [list(row) for row in item.center_covariance_axis_ids],
            }
            for item in assessment.matrix_fit_provenance
        ],
    }


def _variant_rows(item: BenchmarkObservationResult, first_index: int) -> tuple[list[JsonObject], int]:
    rows: list[JsonObject] = []
    numeric_index = first_index
    for region in item.region_results:
        for variant in region.variants:
            fit = variant.fit
            fit_payload: JsonObject | None = None
            if fit is not None:
                fit_payload = {
                    "parameter_order": list(fit.parameter_order),
                    "parameters": list(fit_parameter_values(fit)),
                    "components": [asdict(component) for component in fit.components],
                    "covariance_available": fit.covariance is not None,
                    "filepath": fit.filepath,
                    "region_id": fit.region_id,
                    "region_bounds_cm1": list(fit.region_bounds_cm1),
                    "model_family": fit.model_family,
                    "success": fit.success,
                    "error": fit.error,
                    "rmse": fit.rmse,
                    "r2_like": fit.r2_like,
                    "reduced_chi2": fit.reduced_chi2,
                    "neg2_log_likelihood": fit.neg2_log_likelihood,
                    "aic": fit.aic,
                    "aicc": fit.aicc,
                    "bic": fit.bic,
                    "background_method": fit.background_method,
                    "background_score": fit.background_score,
                    "likelihood": fit.likelihood,
                    "fit_strategy": fit.fit_strategy,
                    "global_fit_id": fit.global_fit_id,
                    "baseline_provenance": _thaw_staged_json(fit.baseline_provenance),
                    "global_shared_parameters": _thaw_staged_json(fit.global_shared_parameters),
                    "array_lengths": {
                        name: None if getattr(fit, name) is None else int(getattr(fit, name).size)
                        for name in ("x_roi", "y_roi", "fitted_y", "x_corrected", "y_corrected", "sigma", "fit_mask", "baseline")
                    },
                }
            rows.append({
                "variant_numeric_index": numeric_index,
                "variant_id": variant.variant_id,
                "role": variant.role,
                "baseline_method": variant.baseline_method,
                "noise_identity": variant.noise_identity,
                "configuration_sha256": variant.configuration_sha256,
                "model_family": variant.choice.family,
                "component_count": variant.choice.component_count,
                "fit_success": None if fit is None else fit.success,
                "fit": fit_payload,
                "parameter_order": [] if fit is None else list(fit.parameter_order),
                "parameters": [] if fit is None else list(fit_parameter_values(fit)),
                "baseline_provenance": None if fit is None else _thaw_staged_json(fit.baseline_provenance),
                "fit_covariance_available": fit is not None and fit.covariance is not None,
                "quantity_covariance_available": variant.quantities is not None and variant.quantities.derived_covariance is not None,
                "operational_status": variant.operational_validity.status,
                "operational_reasons": list(variant.operational_validity.reasons),
                "assessment": _assessment(variant.assessment),
                "component_validity": [asdict(component) for component in variant.components],
            })
            numeric_index += 1
    return rows, numeric_index


def _prediction_row(item: BenchmarkObservationResult, first_variant_index: int) -> tuple[JsonObject, int]:
    prediction = item.prediction
    components: list[JsonObject] = []
    if prediction is not None:
        for claim in prediction.components:
            quantity = prediction.quantities.components[claim.quantity_index]
            components.append({
                "component_id": claim.component_id,
                "quantity_index": claim.quantity_index,
                "supported_before_truth": claim.supported_before_truth,
                "values": [quantity.center_cm1, quantity.fwhm_cm1, quantity.height, quantity.area],
                "standard_errors": None if quantity.standard_errors is None else list(quantity.standard_errors),
            })
    variants, next_index = _variant_rows(item, first_variant_index)
    return ({
        "record_id": item.record_id,
        "identity": asdict(item.identity),
        "status": item.status,
        "reasons": list(item.reasons),
        "single_band_association": _association(item),
        "prediction_components": components,
        "prediction_joint_covariance_available": prediction is not None and prediction.quantities.derived_covariance is not None,
        "candidates": None if item.candidates is None else asdict(item.candidates),
        "recommendations": [asdict(region.recommendation) for region in item.region_results],
        "variants": variants,
    }, next_index)


def persist_prediction_evidence(result: PublicationBenchmarkResult, output_root: Path) -> JsonObject:
    """Atomically persist every observation and all auditable numerical state."""
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_root / "benchmark-predictions.jsonl"
    temporary = jsonl_path.with_name(f".{jsonl_path.name}.tmp")
    variant_index = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for item in result.observations:
            row, variant_index = _prediction_row(item, variant_index)
            plain_row = _staged_plain(row)
            assert isinstance(plain_row, dict)
            stream.write(json.dumps(json_safe(plain_row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(jsonl_path)
    numerics = numerical_projection(result)
    npz_path = output_root / "benchmark-predictions.npz"
    npz_temporary = npz_path.with_name(f".{npz_path.name}.tmp.npz")
    np.savez(npz_temporary, **{field.name: getattr(numerics, field.name) for field in fields(numerics)})
    npz_temporary.replace(npz_path)
    statuses: dict[str, int] = {}
    associations: dict[str, int] = {}
    for item in result.observations:
        statuses[item.status] = statuses.get(item.status, 0) + 1
        association = _association(item)
        associations[association] = associations.get(association, 0) + 1
    seal: JsonObject = {
        "schema": "sers-nir-publication-benchmark-predictions/v2",
        "record_count": result.record_count,
        "point_count": result.point_count,
        "prediction_count": len(result.predictions),
        "variant_count": variant_index,
        "npz_layout": {
            "quantity_order": ["center_cm1", "fwhm_cm1", "height", "area"],
            "prediction_axis": "JSONL observation order",
            "variant_axis": "JSONL variants[].variant_numeric_index",
            "matrix_encoding": "C-order flattened values with offsets and two-column shapes",
            "parameter_encoding": "values follow each JSONL variant parameter_order with ragged offsets",
        },
        "statuses": dict(sorted(statuses.items())),
        "single_band_association_rule": "Exactly one pre-truth supported component; multi-component fits are ambiguous and unsupported.",
        "single_band_association_statuses": dict(sorted(associations.items())),
        "jsonl": jsonl_path.name,
        "jsonl_sha256": file_sha256(jsonl_path),
        "npz": npz_path.name,
        "npz_sha256": file_sha256(npz_path),
    }
    write_json(output_root / "prediction-seal.json", seal)
    return seal
