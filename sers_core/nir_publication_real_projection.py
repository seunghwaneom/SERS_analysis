"""Parse ORIGINAL diagnostics and candidate JSONL into comparison rows."""
from __future__ import annotations

import math
import numpy as np
from numpy.typing import NDArray

from .models import component_parameter_names
from .nir_publication_protocol_fields import PublicationProtocolError, array, mapping, required, text
from .nir_publication_real_types import (
    CandidateAlternative, CohortId, ComparatorIdentity, ModelIdentity,
    OriginalComparator, OriginalProjectionSource, PhysicalSpotId,
    RawArrayReference, RawResidualEvidence, RawSpectrum, RecordId, RegionId,
)
from .nir_publication_types import JsonObject, JsonValue
from .types import ModelFamily


def _integer(value: JsonValue, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PublicationProtocolError(f"{field} must be a nonnegative integer.")
    return value


def _boolean(value: JsonValue, field: str) -> bool:
    if not isinstance(value, bool):
        raise PublicationProtocolError(f"{field} must be boolean.")
    return value


def _float_array(value: JsonValue, field: str) -> NDArray[np.float64]:
    parsed: list[float] = []
    for index, item in enumerate(array(value, field)):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise PublicationProtocolError(f"{field}[{index}] must be finite numeric data.")
        parsed.append(float(item))
    result = np.asarray(parsed, dtype=np.float64)
    result.setflags(write=False)
    return result


def _bool_array(value: JsonValue, field: str) -> NDArray[np.bool_]:
    parsed = np.asarray([_boolean(item, field) for item in array(value, field)], dtype=np.bool_)
    parsed.setflags(write=False)
    return parsed


def _model_family(value: JsonValue, field: str) -> ModelFamily:
    family = text(value, field)
    if family not in ("pseudo_voigt", "asymmetric_pseudo_voigt"):
        raise PublicationProtocolError(f"{field} has unsupported model family {family!r}.")
    return family


def _choice(value: JsonValue, field: str, *, family_key: str) -> ModelIdentity:
    choice = mapping(value, field)
    family = _model_family(required(choice, family_key, field), f"{field}.{family_key}")
    count = _integer(required(choice, "component_count", field), f"{field}.component_count")
    if count == 0:
        raise PublicationProtocolError(f"{field}.component_count must be positive.")
    return ModelIdentity(family, count)


def _raw_reference(value: JsonValue) -> RawArrayReference:
    reference = mapping(value, "raw_arrays_reference")
    return RawArrayReference(
        text(required(reference, "artifact", "raw_arrays_reference"), "raw_arrays_reference.artifact"),
        text(required(reference, "artifact_sha256", "raw_arrays_reference"), "raw_arrays_reference.artifact_sha256"),
        text(required(reference, "wavenumbers_json_pointer", "raw_arrays_reference"), "raw_arrays_reference.wavenumbers_json_pointer"),
        text(required(reference, "intensities_json_pointer", "raw_arrays_reference"), "raw_arrays_reference.intensities_json_pointer"),
    )


def _raw_spectrum(fit: JsonObject) -> RawSpectrum:
    arrays = mapping(required(fit, "arrays", "fit"), "fit.arrays")
    axis = _float_array(required(arrays, "raw_wavenumbers_cm1", "fit.arrays"), "fit.arrays.raw_wavenumbers_cm1")
    intensities = _float_array(required(arrays, "raw_intensities", "fit.arrays"), "fit.arrays.raw_intensities")
    if axis.shape != intensities.shape or axis.size == 0 or np.unique(axis).size != axis.size:
        raise PublicationProtocolError("ORIGINAL raw arrays must be nonempty, aligned, and uniquely indexed.")
    return RawSpectrum(axis, intensities)


def _raw_observed(raw: RawSpectrum, roi_axis: NDArray[np.float64]) -> NDArray[np.float64]:
    indices: list[int] = []
    for coordinate in roi_axis:
        matches = np.flatnonzero(raw.axis == coordinate)
        if matches.size != 1:
            raise PublicationProtocolError("ROI axis is not an exact subset of the immutable ORIGINAL raw axis.")
        indices.append(int(matches[0]))
    observed = np.asarray(raw.intensities[indices], dtype=np.float64)
    observed.setflags(write=False)
    return observed


def _prediction(
    fit: JsonObject,
    raw: RawSpectrum,
    common: RawResidualEvidence | None,
) -> RawResidualEvidence:
    arrays = mapping(required(fit, "arrays", "fit"), "fit.arrays")
    roi_axis = _float_array(required(arrays, "roi_wavenumbers_cm1", "fit.arrays"), "fit.arrays.roi_wavenumbers_cm1")
    fitted = _float_array(required(arrays, "fitted_intensities", "fit.arrays"), "fit.arrays.fitted_intensities")
    context_axis = _float_array(required(arrays, "corrected_wavenumbers_cm1", "fit.arrays"), "fit.arrays.corrected_wavenumbers_cm1")
    baseline = _float_array(required(arrays, "baseline", "fit.arrays"), "fit.arrays.baseline")
    fit_mask = _bool_array(required(arrays, "fit_mask", "fit.arrays"), "fit.arrays.fit_mask")
    if context_axis.shape != baseline.shape or context_axis.shape != fit_mask.shape:
        raise PublicationProtocolError("Baseline context arrays and fit_mask are not aligned.")
    if fitted.shape != roi_axis.shape or not np.array_equal(context_axis[fit_mask], roi_axis):
        raise PublicationProtocolError("Fitted arrays do not align with the active ROI selected by fit_mask.")
    observed = _raw_observed(raw, roi_axis)
    if common is not None:
        if not np.array_equal(common.axis, roi_axis):
            raise PublicationProtocolError("Candidate ROI axis differs from the fixed ORIGINAL comparator axis.")
        observed = common.observed
    predicted = np.asarray(fitted + baseline[fit_mask], dtype=np.float64)
    predicted.setflags(write=False)
    return RawResidualEvidence(roi_axis, observed, predicted)


def _spot(identity: JsonObject) -> PhysicalSpotId:
    values = tuple(text(required(identity, key, "identity"), f"identity.{key}") for key in (
        "experiment", "condition", "molecule", "date", "physical_spot",
    ))
    return PhysicalSpotId("\x1f".join(values))


def original_comparator(
    record: JsonObject, fit: JsonObject, source: OriginalProjectionSource,
) -> OriginalComparator:
    """Parse one fixed ORIGINAL record-region fit without changing its identity."""
    record_id = RecordId(text(required(record, "path", "record"), "record.path"))
    cohort_id = CohortId(text(required(record, "cohort_id", "record"), "record.cohort_id"))
    region_id = RegionId(text(required(fit, "region_id", "fit"), "fit.region_id"))
    family = _model_family(required(fit, "model_family", "fit"), "fit.model_family")
    parameter_order = tuple(text(value, "fit.parameter_order") for value in array(required(fit, "parameter_order", "fit"), "fit.parameter_order"))
    assessment = mapping(required(fit, "assessment", "fit"), "fit.assessment")
    alternatives = tuple(_choice(value, "assessment.assessments", family_key="model_family") for value in array(required(assessment, "assessments", "assessment"), "assessment.assessments"))
    matching = tuple(choice for choice in alternatives if choice.family == family and component_parameter_names(choice.family, choice.component_count) == parameter_order)
    if len(matching) != 1:
        raise PublicationProtocolError("ORIGINAL fit does not expose one exact selected model identity.")
    succeeded = _boolean(required(fit, "success", "fit"), "fit.success")
    raw = _raw_spectrum(fit)
    sigma: NDArray[np.float64] | None = None
    residual: RawResidualEvidence | None = None
    if succeeded:
        arrays = mapping(required(fit, "arrays", "fit"), "fit.arrays")
        sigma = _float_array(required(arrays, "noise_sigma", "fit.arrays"), "fit.arrays.noise_sigma")
        residual = _prediction(fit, raw, None)
        if sigma.shape != residual.observed.shape:
            raise PublicationProtocolError("ORIGINAL sigma does not align with the active ROI.")
    identity = mapping(required(record, "identity", "record"), "record.identity")
    return OriginalComparator(
        ComparatorIdentity(record_id, cohort_id, region_id, matching[0]), _spot(identity),
        source.content_sha256, source.raw_arrays, raw, succeeded, sigma, residual, alternatives,
    )


def candidate_alternative(
    payload: JsonObject, original: OriginalComparator, *, residual_index: int,
) -> CandidateAlternative:
    """Parse one candidate-primary alternative against referenced ORIGINAL raw data."""
    if required(payload, "schema", "candidate") != "sers-nir-publication-candidate/v1" or required(payload, "baseline_method", "candidate") != "iarpls":
        raise PublicationProtocolError("Real comparison accepts only candidate-primary IarPLS rows.")
    model = _choice(required(payload, "model_choice", "candidate"), "candidate.model_choice", family_key="family")
    region = mapping(required(payload, "region", "candidate"), "candidate.region")
    identity = ComparatorIdentity(
        RecordId(text(required(payload, "record_id", "candidate"), "candidate.record_id")),
        CohortId(text(required(payload, "cohort_id", "candidate"), "candidate.cohort_id")),
        RegionId(text(required(region, "region_id", "candidate.region"), "candidate.region.region_id")), model,
    )
    if identity.region != original.identity.region or identity.record_id != original.identity.record_id:
        raise PublicationProtocolError("Candidate row does not belong to the supplied ORIGINAL record-region.")
    operational = mapping(required(payload, "operational_validity", "candidate"), "candidate.operational_validity")
    status = text(required(operational, "status", "operational_validity"), "operational_validity.status")
    if status not in ("fit_succeeded", "fit_failed", "not_attempted"):
        raise PublicationProtocolError(f"Candidate operational status is invalid: {status!r}.")
    succeeded = status == "fit_succeeded"
    fit_value = required(payload, "fit", "candidate")
    fit = None if fit_value is None else mapping(fit_value, "candidate.fit")
    if fit is not None and _raw_reference(required(fit, "raw_arrays_reference", "candidate.fit")) != original.raw_arrays:
        raise PublicationProtocolError("Candidate raw-array pointers do not reference the supplied ORIGINAL arrays.")
    if succeeded and fit is None:
        raise PublicationProtocolError("Successful candidate row is missing fit evidence.")
    assessment_value = required(payload, "assessment", "candidate")
    assessment = None if assessment_value is None else mapping(assessment_value, "candidate.assessment")
    hard_eligible = False if assessment is None else _boolean(required(assessment, "eligible", "assessment"), "assessment.eligible")
    unresolved: int | None = None
    if assessment is not None:
        residuals = array(required(assessment, "residuals", "assessment"), "assessment.residuals")
        if residual_index >= len(residuals):
            raise PublicationProtocolError("Candidate residual index exceeds the frozen cohort order.")
        residual = mapping(residuals[residual_index], "assessment.residual")
        unresolved = _integer(required(residual, "unresolved_peak_count", "residual"), "residual.unresolved_peak_count")
    statuses: list[str] = []
    for value in array(required(payload, "component_validity", "candidate"), "candidate.component_validity"):
        component = mapping(value, "component_validity")
        validity = mapping(required(component, "validity", "component_validity"), "component_validity.validity")
        statuses.append(text(required(validity, "status", "validity"), "validity.status"))
    if any(status not in ("supported", "withheld", "unavailable") for status in statuses):
        raise PublicationProtocolError("Candidate publication status is invalid.")
    common = original.residual if original.fit_succeeded else None
    return CandidateAlternative(identity, succeeded, hard_eligible, None if fit is None or not succeeded else _prediction(fit, original.raw_spectrum, common), unresolved, "supported" in statuses)
