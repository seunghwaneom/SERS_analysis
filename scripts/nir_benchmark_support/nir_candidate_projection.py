"""JSON projections for complete, unscored publication candidate evidence."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, assert_never

import numpy as np

from sers_core.nir_publication_identity import identity_projection
from sers_core.nir_publication_original import FitProjectionContext, _fit_projection
from sers_core.nir_publication_result import (
    PublicationFitVariant,
    PublicationRecordRegionResult,
)
from sers_core.nir_publication_types import JsonObject, JsonValue
from sers_core.pipeline import _thaw_staged_json
from sers_core.scenarios import _staged_plain
from sers_core.types import BaselineSpec


@dataclass(frozen=True, slots=True)
class ProjectionContext:
    schema: str
    root_relative_diagnostic_path: str
    diagnostic_sha256: str
    profile_sha256: str
    raw_references: Mapping[tuple[str, str], tuple[int, int]]


def json_safe(value: JsonValue) -> JsonValue:
    """Represent nonfinite unavailable metrics as JSON null without losing reasons."""
    match value:
        case None | bool() | int() | str():
            return value
        case float():
            return value if math.isfinite(value) else None
        case list():
            return [json_safe(item) for item in value]
        case dict():
            return {key: json_safe(item) for key, item in value.items()}
        case unreachable:
            assert_never(unreachable)


def baseline_projection(spec: BaselineSpec) -> JsonObject:
    parameters = _thaw_staged_json(spec.parameters)
    assert isinstance(parameters, dict)
    return {
        "method": spec.method,
        "parameters": parameters,
        "context_pad_cm1": spec.context_pad_cm1,
        "provider": spec.provider,
        "provider_version": spec.provider_version,
        "irregular_grid_policy": spec.irregular_grid_policy,
    }


def _quantities_projection(variant: PublicationFitVariant) -> JsonValue:
    quantities = variant.quantities
    if quantities is None:
        return None
    return {
        "component_parameter_order": ["center_cm1", "fwhm_cm1", "height", "area"],
        "components": [
            {
                "center_cm1": item.center_cm1,
                "fwhm_cm1": item.fwhm_cm1,
                "height": item.height,
                "area": item.area,
                "standard_errors": (
                    None if item.standard_errors is None else list(item.standard_errors)
                ),
            }
            for item in quantities.components
        ],
        "joint_derived_covariance": (
            None
            if quantities.derived_covariance is None
            else quantities.derived_covariance.tolist()
        ),
        "uncertainty_kind": quantities.uncertainty_kind,
        "uncertainty_unavailable_reason": quantities.uncertainty_unavailable_reason,
    }


def variant_projection(
    record_result: PublicationRecordRegionResult,
    variant: PublicationFitVariant,
    context: ProjectionContext,
) -> JsonObject:
    assessment = None if variant.assessment is None else _staged_plain(variant.assessment)
    fit_payload: JsonValue = None
    if variant.fit is not None:
        fit = variant.fit
        baseline = _thaw_staged_json(fit.baseline_provenance)
        assert isinstance(baseline, dict)
        assessment_payload = assessment if isinstance(assessment, dict) else {}
        sigma = fit.sigma if fit.sigma is not None else np.empty(0, dtype=np.float64)
        projected = _fit_projection(
            fit,
            FitProjectionContext(
                assessment=assessment_payload,
                sigma=sigma,
                record=record_result.record,
                baseline_provenance=baseline,
                profile_provenance={"profile_sha256": context.profile_sha256},
            ),
        )
        arrays = projected["arrays"]
        assert isinstance(arrays, dict)
        arrays.pop("raw_wavenumbers_cm1")
        arrays.pop("raw_intensities")
        record_index, fit_index = context.raw_references[
            (record_result.record_id, record_result.region.region_id)
        ]
        projected["raw_arrays_reference"] = {
            "artifact": context.root_relative_diagnostic_path,
            "artifact_sha256": context.diagnostic_sha256,
            "wavenumbers_json_pointer": (
                f"/records/items/{record_index}/fits/{fit_index}/arrays/raw_wavenumbers_cm1"
            ),
            "intensities_json_pointer": (
                f"/records/items/{record_index}/fits/{fit_index}/arrays/raw_intensities"
            ),
        }
        projected.update({
            "filepath": fit.filepath,
            "region_bounds_cm1": list(fit.region_bounds_cm1),
            "neg2_log_likelihood": fit.neg2_log_likelihood,
            "aic": fit.aic,
            "global_fit_id": fit.global_fit_id,
            "global_shared_parameters": _thaw_staged_json(fit.global_shared_parameters),
        })
        fit_payload = projected
    payload: JsonObject = {
        "schema": context.schema,
        "record_id": record_result.record_id,
        "cohort_id": record_result.cohort_id,
        "identity": identity_projection(record_result.identity),
        "region": _staged_plain(record_result.region),
        "candidates": _staged_plain(record_result.candidates),
        "recommendation": _staged_plain(record_result.recommendation),
        "variant_id": variant.variant_id,
        "role": variant.role,
        "baseline_method": variant.baseline_method,
        "noise_identity": variant.noise_identity,
        "configuration_sha256": variant.configuration_sha256,
        "model_choice": _staged_plain(variant.choice),
        "fit": fit_payload,
        "quantities": _quantities_projection(variant),
        "assessment": assessment,
        "operational_validity": _staged_plain(variant.operational_validity),
        "component_validity": _staged_plain(variant.components),
        "published_variant_id": record_result.published_variant_id,
    }
    safe = json_safe(payload)
    assert isinstance(safe, dict)
    return safe
