"""Joint local covariance propagation for publication quantities."""

from __future__ import annotations

import numpy as np

from .nir_publication_geometry import ComponentProjection
from .nir_publication_quantity_types import UncertaintyUnavailableReason
from .types import FitResult


def propagate_covariance(
    fit_result: FitResult,
    projections: tuple[ComponentProjection, ...],
) -> tuple[
    np.ndarray | None,
    tuple[tuple[float, float, float, float], ...] | None,
    UncertaintyUnavailableReason | None,
]:
    """Propagate the full fitted covariance through the joint Jacobian."""
    parameter_order = fit_result.parameter_order
    parameter_count = len(parameter_order)
    if len(set(parameter_order)) != parameter_count:
        return None, None, "mismatched_parameter_order"

    positions = {name: index for index, name in enumerate(parameter_order)}
    joint_jacobian = np.zeros(
        (4 * len(projections), parameter_count),
        dtype=float,
    )
    for component_index, projection in enumerate(projections):
        required = tuple(
            f"component_{component_index}.{name}"
            for name in projection.parameter_names
        )
        if any(name not in positions for name in required):
            return None, None, "mismatched_parameter_order"
        rows = slice(4 * component_index, 4 * component_index + 4)
        for local_index, name in enumerate(required):
            joint_jacobian[rows, positions[name]] = projection.jacobian[
                :,
                local_index,
            ]

    if fit_result.covariance is None:
        return None, None, "missing_covariance"
    covariance = np.asarray(fit_result.covariance, dtype=float)
    if covariance.shape != (parameter_count, parameter_count):
        return None, None, "mismatched_covariance"
    if not np.all(np.isfinite(covariance)):
        return None, None, "nonfinite_covariance"
    if parameter_count == 0:
        return None, None, "mismatched_parameter_order"
    if np.linalg.matrix_rank(covariance) < parameter_count:
        return None, None, "rank_deficient_covariance"
    if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-12):
        return None, None, "invalid_covariance"
    eigenvalues = np.linalg.eigvalsh((covariance + covariance.T) / 2.0)
    spectral_scale = float(np.max(np.abs(eigenvalues)))
    tolerance = -np.finfo(float).eps * parameter_count * spectral_scale
    if np.any(eigenvalues < tolerance):
        return None, None, "invalid_covariance"

    derived = joint_jacobian @ covariance @ joint_jacobian.T
    errors = np.sqrt(np.maximum(np.diag(derived), 0.0))
    component_errors = tuple(
        (
            float(errors[start]),
            float(errors[start + 1]),
            float(errors[start + 2]),
            float(errors[start + 3]),
        )
        for start in range(0, len(errors), 4)
    )
    return derived, component_errors, None
