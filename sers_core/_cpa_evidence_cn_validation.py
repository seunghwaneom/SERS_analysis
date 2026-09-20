"""Cross-field integrity checks for retained coupled CN evidence."""
from __future__ import annotations

from hashlib import sha256
import math
from typing import Final

import numpy as np

from ._cpa_evidence_schema import _fail
from .fitters import _voltage_matrix_input_digest
from .models import component_parameter_names
from .types import (
    FitResult, ModelChoice, RegionAnalysisResult, SelectedRegion, VoltageSetMatrix,
    canonical_json_bytes,
)

_OBJECTIVE_ROW_STATUSES: Final = frozenset({"included_global", "duplicate_replicate"})


def _matrix_identity_bytes(matrix: VoltageSetMatrix) -> bytes:
    return canonical_json_bytes({
        "schema": "sers-voltage-matrix/v1",
        "region_id": matrix.region_id,
        "region_bounds_hex": [
            float(np.float64(value)).hex() for value in matrix.region_bounds_cm1
        ],
        "canonical_parent": matrix.canonical_parent,
        "selected_candidate_ids": list(matrix.selected_candidate_ids),
        "rows": [{
            "spot_id": row.spot_id,
            "voltage_hex": row.voltage_hex,
            "record_id": row.record_id,
            "canonical_filepath": row.canonical_filepath,
            "row_status": row.row_status,
        } for row in matrix.rows],
    })


def _matrix_input_sha256(matrix: VoltageSetMatrix) -> str:
    """Return the existing fitter digest for a retained matrix's active content."""
    return _voltage_matrix_input_digest(
        _matrix_identity_bytes(matrix),
        matrix.x,
        matrix.y,
        matrix.sigma,
        matrix.active_mask,
    )


def _validate_matrix(
    matrix: VoltageSetMatrix,
    region: SelectedRegion,
    location: str,
) -> None:
    if (
        matrix.region_id != region.region_id
        or matrix.region_bounds_cm1 != region.bounds_cm1
        or matrix.selected_candidate_ids != region.candidate_ids
    ):
        _fail(location, "region identity, bounds, or selected candidates differ from the plan")
    canonical = _matrix_identity_bytes(matrix)
    expected_id = sha256(b"sers-voltage-matrix/v1\0" + canonical).hexdigest()
    if matrix.matrix_id != expected_id:
        _fail(f"{location}.matrix_id", "does not bind the retained scalar matrix identity")
    if matrix.matrix_input_sha256 is not None and (
        _matrix_input_sha256(matrix)
        != matrix.matrix_input_sha256
    ):
        _fail(
            f"{location}.matrix_input_sha256",
            "does not bind the retained active numerical matrix content",
        )


def _validate_fit(fit: FitResult, choice: ModelChoice, location: str) -> None:
    expected_order = component_parameter_names(choice.family, choice.component_count)
    if fit.model_family != choice.family or fit.parameter_order != expected_order:
        _fail(location, "model family or parameter order differs from the resolved decision")
    if not fit.success:
        return
    if fit.error is not None or len(fit.components) != choice.component_count:
        _fail(location, "successful fit must have its decided components and no error")
    covariance = fit.covariance
    if covariance is None or covariance.shape != (len(expected_order), len(expected_order)):
        _fail(f"{location}.covariance", "shape must match the complete parameter order")
    roi_values = (fit.x_roi, fit.y_roi, fit.fitted_y, fit.sigma)
    if any(value is None for value in roi_values):
        _fail(location, "successful fit requires ROI, fitted curve, and sigma arrays")
    roi = tuple(np.asarray(value) for value in roi_values if value is not None)
    if any(value.ndim != 1 for value in roi) or len({value.shape for value in roi}) != 1 or not roi[0].size:
        _fail(location, "successful fit ROI arrays must share one non-empty shape")
    full_values = (fit.x_corrected, fit.y_corrected, fit.fit_mask, fit.baseline)
    if any(value is None for value in full_values):
        _fail(location, "successful fit requires corrected, mask, and baseline arrays")
    full = tuple(np.asarray(value) for value in full_values if value is not None)
    if any(value.ndim != 1 for value in full) or len({value.shape for value in full}) != 1:
        _fail(location, "successful fit corrected arrays must share one-dimensional shape")
    mask = full[2]
    if mask.dtype != np.bool_ or np.count_nonzero(mask) != roi[0].size:
        _fail(f"{location}.fit_mask", "must select exactly the retained ROI points")
    if not np.array_equal(full[0][mask], roi[0]) or not np.array_equal(full[1][mask], roi[1]):
        _fail(location, "retained ROI arrays differ from the active corrected fit input")
    if np.any(roi[3] <= 0.0):
        _fail(f"{location}.sigma", "successful fit sigma must be strictly positive")
    for index, component in enumerate(fit.components):
        values = (
            component.height, component.center_cm1, component.sigma_cm1,
            component.eta, component.fwhm_cm1,
        )
        if not all(math.isfinite(value) for value in values) or (
            component.asymmetry is not None and not math.isfinite(component.asymmetry)
        ):
            _fail(f"{location}.components[{index}]", "successful fit parameters must be finite")


def _validate_matrix_fit_bindings(
    matrix: VoltageSetMatrix,
    fits: dict[str, FitResult],
    location: str,
) -> None:
    for row_index, row in enumerate(matrix.rows):
        fit = fits.get(row.record_id)
        if fit is None:
            _fail(location, "matrix row has no retained target fit")
        uses_global = matrix.status == "global_eligible" and row.row_status in _OBJECTIVE_ROW_STATUSES
        expected_strategy = "global_voltage_set" if uses_global else "individual"
        expected_global_id = matrix.matrix_id if uses_global else None
        if fit.fit_strategy != expected_strategy or fit.global_fit_id != expected_global_id:
            _fail(location, "fit strategy or global matrix identity differs from its retained row")
        if not fit.success:
            continue
        active = matrix.active_mask[row_index]
        for name, retained, fitted in (
            ("x", matrix.x[row_index, active], fit.x_roi),
            ("y", matrix.y[row_index, active], fit.y_roi),
            ("sigma", matrix.sigma[row_index, active], fit.sigma),
        ):
            if fitted is None or not np.array_equal(retained, fitted):
                _fail(f"{location}.{name}", "active matrix content differs from its successful fit")


def _validate_region_evidence(region: RegionAnalysisResult, location: str) -> None:
    """Validate retained fit, matrix, and provenance bindings without recomputation."""
    choice = region.final_decision.choice
    fits = {fit.filepath: fit for fit in region.fits}
    if len(fits) != len(region.fits):
        _fail(f"{location}.fits", "contains duplicate targets")
    for index, fit in enumerate(region.fits):
        _validate_fit(fit, choice, f"{location}.fits[{index}]")
    matrices = {matrix.matrix_id: matrix for matrix in region.voltage_matrices}
    if len(matrices) != len(region.voltage_matrices):
        _fail(f"{location}.voltage_matrices", "contains duplicate matrix identities")
    for index, matrix in enumerate(region.voltage_matrices):
        matrix_location = f"{location}.voltage_matrices[{index}]"
        _validate_matrix(matrix, region.region, matrix_location)
        _validate_matrix_fit_bindings(matrix, fits, matrix_location)
    provenance = {item.matrix_id: item for item in region.final_fit_provenance}
    eligible_ids = {matrix.matrix_id for matrix in region.voltage_matrices if matrix.status == "global_eligible"}
    if len(provenance) != len(region.final_fit_provenance) or set(provenance) != eligible_ids:
        _fail(f"{location}.final_fit_provenance", "must exactly cover eligible matrices")
    choice_id = f"{choice.family}_{choice.component_count}"
    for matrix_id, item in provenance.items():
        matrix = matrices[matrix_id]
        objective_rows = tuple(
            row.identity for row in matrix.rows if row.row_status in _OBJECTIVE_ROW_STATUSES
        )
        successful = all(fits[row[3]].success for row in objective_rows)
        expected_status = "fit_success" if successful else "fit_failed"
        if (
            item.matrix_input_sha256 != matrix.matrix_input_sha256
            or item.choice_id != choice_id
            or item.objective_row_ids != objective_rows
            or item.fit_status != expected_status
            or item.used_all_active_native_points != successful
            or (not successful and item.center_covariance is not None)
        ):
            _fail(
                f"{location}.final_fit_provenance",
                "does not match its matrix, resolved model, objective rows, or fit outcome",
            )
