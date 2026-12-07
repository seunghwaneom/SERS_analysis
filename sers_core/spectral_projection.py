"""Small numerical seams shared by native-grid spectral fitters.

The projection routine intentionally has no knowledge of a peak model.  It
eliminates sign-free background coefficients and then solves NNLS only for
peak/profile columns. Keeping this operation here makes the variable-
projection math used by potential-response and CC fitters identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import qr as pivoted_qr
from scipy.optimize import nnls


@dataclass(frozen=True, slots=True)
class ProjectedNNLSResult:
    """Result of a sign-free-background, non-negative-peak projection.

    ``residual`` is in the original data row space and includes the fitted
    unrestricted background. ``projected_residual`` is the residual in the
    background-orthogonal contrast (and includes trailing curvature-penalty
    rows). The latter is the fast objective/gradient seam used by CC evaluation.
    """

    coefficients: np.ndarray
    residual: np.ndarray
    projected_columns: np.ndarray
    projected_response: np.ndarray
    background_coefficients: np.ndarray | None
    q_background: np.ndarray
    penalty_matrix: np.ndarray | None = None
    projected_residual: np.ndarray | None = None

    def __post_init__(self) -> None:
        # This is an inner-loop numerical value object.  Do not copy the arrays
        # here: callers needing an immutable public snapshot use the result
        # boundary's strict-JSON deep copy.
        for name in (
            "coefficients",
            "residual",
            "projected_columns",
            "projected_response",
            "q_background",
        ):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        if self.background_coefficients is not None:
            object.__setattr__(
                self,
                "background_coefficients",
                np.asarray(self.background_coefficients, dtype=float),
            )
        if self.penalty_matrix is not None:
            object.__setattr__(
                self, "penalty_matrix", np.asarray(self.penalty_matrix, dtype=float)
            )
        if self.projected_residual is None:
            object.__setattr__(self, "projected_residual", self.residual)
        else:
            object.__setattr__(
                self,
                "projected_residual",
                np.asarray(self.projected_residual, dtype=float),
            )


def _as_matrix(value: Any, name: str, rows: int | None = None) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional finite array")
    if rows is not None and matrix.shape[0] != rows:
        raise ValueError(f"{name} has {matrix.shape[0]} rows; expected {rows}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


@dataclass(frozen=True, slots=True)
class _PreparedBackground:
    response: np.ndarray
    background: np.ndarray
    augmented_background: np.ndarray
    augmented_response: np.ndarray
    q: np.ndarray
    projected_response: np.ndarray
    penalty_matrix: np.ndarray | None


def _background_q(background: np.ndarray) -> np.ndarray:
    if not background.shape[1]:
        return np.zeros((background.shape[0], 0), dtype=float)
    q, upper, _ = pivoted_qr(
        background, mode="economic", pivoting=True, check_finite=False
    )
    diagonal = np.abs(np.diag(upper))
    tolerance = (
        max(background.shape)
        * np.finfo(upper.dtype).eps
        * (diagonal[0] if diagonal.size else 0.0)
    )
    return q[:, : int(np.count_nonzero(diagonal > tolerance))]


def _prepare_background(
    response: np.ndarray,
    background: np.ndarray,
    penalty_matrix: np.ndarray | None,
    penalty: float,
) -> _PreparedBackground:
    """Prepare one admitted record's fixed, whitened projection problem."""
    if penalty_matrix is not None and penalty > 0.0:
        augmented_background = np.vstack(
            (background, np.sqrt(penalty) * penalty_matrix)
        )
        augmented_response = np.r_[response, np.zeros(penalty_matrix.shape[0])]
    else:
        augmented_background = background
        augmented_response = response
    q = _background_q(augmented_background)
    projected_response = augmented_response - q @ (q.T @ augmented_response)
    return _PreparedBackground(
        response, background, augmented_background, augmented_response,
        q, projected_response, penalty_matrix,
    )


def project_sign_free_background_nnls(
    columns: np.ndarray,
    response: np.ndarray,
    *,
    background: np.ndarray | None = None,
    q_background: np.ndarray | None = None,
    penalty_matrix: np.ndarray | None = None,
    penalty: float = 0.0,
    maxiter: int = 300,
    include_background_coefficients: bool = True,
    _prepared: _PreparedBackground | None = None,
) -> ProjectedNNLSResult:
    """Project an unrestricted background before a non-negative peak solve.

    ``columns`` are peak/profile columns and ``response`` is the observed
    vector. A supplied ``q_background`` is used verbatim; this is the seam
    used by :mod:`sers_core.cc_mechanism`, whose existing QR basis is part of
    its numerical contract. Otherwise the numerical column space of
    ``background`` is projected.

    With positive ``penalty``, ``penalty_matrix`` rows are appended to the
    background design as ``sqrt(penalty) * penalty_matrix`` and zero response
    rows. A supplied penalty matrix with ``penalty=0`` is intentionally valid
    and selects the unpenalized column-space contrast.
    """
    peak = _as_matrix(columns, "columns")
    y = np.asarray(response, dtype=float)
    if y.ndim != 1 or y.shape[0] != peak.shape[0] or not np.all(np.isfinite(y)):
        raise ValueError("response must be a finite vector matching columns rows")
    if type(maxiter) is not int or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if type(include_background_coefficients) is not bool:
        raise ValueError("include_background_coefficients must be a boolean")
    penalty_value = float(penalty)
    if not np.isfinite(penalty_value) or penalty_value < 0.0:
        raise ValueError("penalty must be a finite non-negative number")

    penalty_values: np.ndarray | None = None
    if penalty_matrix is not None:
        penalty_values = _as_matrix(penalty_matrix, "penalty_matrix")
        if background is None and q_background is None:
            raise ValueError("penalty_matrix requires a background design")
        if (
            background is not None
            and penalty_values.shape[1] != np.asarray(background).shape[1]
        ):
            raise ValueError("penalty_matrix columns must match background columns")
    elif penalty_value:
        raise ValueError("a nonzero penalty requires penalty_matrix")

    original_background: np.ndarray | None = None
    if _prepared is not None:
        original_background = _prepared.background
        augmented_background = _prepared.augmented_background
        augmented_y = _prepared.augmented_response
        q = _prepared.q
        extra_rows = len(augmented_y) - len(y)
        augmented_peak = (
            np.vstack((peak, np.zeros((extra_rows, peak.shape[1]), dtype=float)))
            if extra_rows else peak
        )
    elif q_background is not None:
        # The CC caller precomputes this QR basis once during admission.  Do
        # only a shape conversion here; repeatedly checking Q.T@Q is costly in
        # the existing objective inner loop and does not alter the projection.
        q = _as_matrix(q_background, "q_background", peak.shape[0])
        if penalty_value:
            raise ValueError(
                "q_background cannot be combined with a positive curvature penalty"
            )
        augmented_peak = peak
        augmented_y = y
        augmented_background = None
    else:
        if background is None:
            original_background = np.zeros((peak.shape[0], 0), dtype=float)
        else:
            original_background = _as_matrix(background, "background", peak.shape[0])
        if penalty_values is not None and penalty_value > 0.0:
            augmented_background = np.vstack(
                (
                    original_background,
                    np.sqrt(penalty_value) * penalty_values,
                )
            )
            augmented_peak = np.vstack(
                (
                    peak,
                    np.zeros((penalty_values.shape[0], peak.shape[1]), dtype=float),
                )
            )
            augmented_y = np.r_[y, np.zeros(penalty_values.shape[0], dtype=float)]
        else:
            # penalty=0 deliberately ignores supplied penalty rows, retaining
            # the exact unpenalized contrast and data residual contract.
            augmented_background = original_background
            augmented_peak = peak
            augmented_y = y
        q = _background_q(augmented_background)

    projected_columns = augmented_peak - q @ (q.T @ augmented_peak)
    projected_response = (
        _prepared.projected_response if _prepared is not None
        else augmented_y - q @ (q.T @ augmented_y)
    )
    coefficients, _ = nnls(projected_columns, projected_response, maxiter=maxiter)
    projected_residual = projected_response - projected_columns @ coefficients
    background_coefficients: np.ndarray | None = None
    if include_background_coefficients:
        if (
            q_background is None
            and augmented_background is not None
            and augmented_background.shape[1]
        ):
            rhs = augmented_y - augmented_peak @ coefficients
            background_coefficients, *_ = np.linalg.lstsq(
                augmented_background, rhs, rcond=None
            )
        if (
            q_background is None
            and original_background is not None
            and original_background.shape[1]
        ):
            assert background_coefficients is not None
            residual = (
                y - peak @ coefficients - original_background @ background_coefficients
            )
        elif q_background is None:
            residual = y - peak @ coefficients
        else:
            # No background design is available to reconstruct the original-space
            # residual; q's contrast is the mathematically defined CC residual.
            residual = projected_residual
    else:
        residual = (
            projected_residual[: len(y)] if q_background is None else projected_residual
        )
    return ProjectedNNLSResult(
        coefficients=coefficients,
        residual=residual,
        projected_columns=projected_columns,
        projected_response=projected_response,
        background_coefficients=background_coefficients,
        q_background=q,
        penalty_matrix=penalty_values,
        projected_residual=projected_residual,
    )


def _native_gaps(index: np.ndarray) -> np.ndarray:
    """Validate an acquisition-order integer axis and return absolute gaps."""
    values = np.asarray(index)
    if values.ndim != 1:
        raise ValueError("native_indices must be a vector")
    try:
        numeric = values.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("native_indices must contain finite integers") from exc
    if values.size < 2:
        if values.size == 1 and (
            not np.isfinite(numeric[0])
            or numeric[0] != np.floor(numeric[0])
            or numeric[0] < 0.0
        ):
            raise ValueError("native_indices must contain finite nonnegative integers")
        return np.empty(0, dtype=float)
    if (
        not np.all(np.isfinite(numeric))
        or not np.all(numeric == np.floor(numeric))
        or np.any(numeric < 0.0)
    ):
        raise ValueError("native_indices must contain finite nonnegative integers")
    differences = np.diff(numeric)
    if np.any(differences == 0.0) or not (
        np.all(differences > 0.0) or np.all(differences < 0.0)
    ):
        raise ValueError(
            "native_indices must be strictly monotone in acquisition order"
        )
    return np.abs(differences)


@dataclass(frozen=True, slots=True)
class _AR1Whitening:
    stationary_scale: float
    transition: np.ndarray
    transition_scale: np.ndarray

    @classmethod
    def from_gaps(cls, gaps: np.ndarray, rho: float, sigma: float) -> _AR1Whitening:
        rho, sigma = float(rho), float(sigma)
        if not np.isfinite(rho) or not -1.0 < rho < 1.0:
            raise ValueError("rho must lie strictly between -1 and 1")
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma must be positive")
        stationary_variance = sigma * sigma / (1.0 - rho * rho)
        transition_variance = (
            sigma * sigma * (1.0 - np.power(rho, 2.0 * gaps)) / (1.0 - rho * rho)
        )
        return cls(
            np.sqrt(stationary_variance), np.power(rho, gaps),
            np.sqrt(transition_variance),
        )

    def vector(self, values: np.ndarray) -> np.ndarray:
        result = np.empty_like(values, dtype=float)
        if values.size:
            result[0] = values[0] / self.stationary_scale
            result[1:] = (
                values[1:] - self.transition * values[:-1]
            ) / self.transition_scale
        return result

    def matrix(self, values: np.ndarray) -> np.ndarray:
        if not values.shape[1]:
            return np.zeros_like(values)
        return np.column_stack(
            [self.vector(values[:, i]) for i in range(values.shape[1])]
        )


def whiten_ar1(
    values: np.ndarray,
    native_indices: np.ndarray,
    *,
    rho: float,
    sigma: float,
) -> np.ndarray:
    """Whiten a native-index vector under a gapped stationary AR(1) model."""
    value = np.asarray(values, dtype=float)
    index = np.asarray(native_indices)
    if value.ndim != 1 or index.ndim != 1 or value.shape != index.shape:
        raise ValueError("values and native_indices must be matching vectors")
    if not np.all(np.isfinite(value)):
        raise ValueError("values must contain only finite numbers")
    rho = float(rho)
    sigma = float(sigma)
    if not np.isfinite(rho) or not -1.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between -1 and 1")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if value.size == 0:
        return value.copy()
    gaps = _native_gaps(index)
    result = np.empty_like(value, dtype=float)
    stationary_variance = sigma * sigma / (1.0 - rho * rho)
    result[0] = value[0] / np.sqrt(stationary_variance)
    transition_variance = (
        sigma * sigma * (1.0 - np.power(rho, 2.0 * gaps)) / (1.0 - rho * rho)
    )
    result[1:] = (value[1:] - np.power(rho, gaps) * value[:-1]) / np.sqrt(
        transition_variance
    )
    return result


def ar1_logdet(native_indices: np.ndarray, *, rho: float, sigma: float) -> float:
    """Return log(det(C)) for the stationary, gapped AR(1) covariance."""
    index = np.asarray(native_indices)
    if index.ndim != 1:
        raise ValueError("native_indices must be a vector")
    rho = float(rho)
    sigma = float(sigma)
    if not np.isfinite(rho) or not -1.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between -1 and 1")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if index.size == 0:
        return 0.0
    gaps = _native_gaps(index)
    denominator = 1.0 - rho * rho
    terms = [np.log(sigma * sigma / denominator)] * len(index)
    if len(index) > 1:
        transition_variance = (
            sigma * sigma * (1.0 - np.power(rho, 2.0 * gaps)) / denominator
        )
        terms[1:] = np.log(transition_variance).tolist()
    return float(np.sum(terms))


def whiten_matrix(
    matrix: np.ndarray,
    native_indices: np.ndarray,
    *,
    rho: float,
    sigma: float,
) -> np.ndarray:
    """Apply :func:`whiten_ar1` column-wise to a design matrix."""
    values = _as_matrix(matrix, "matrix")
    if values.shape[0] != len(native_indices):
        raise ValueError("matrix and native_indices row counts must match")
    if not values.shape[1]:
        return np.zeros_like(values)
    return np.column_stack(
        [
            whiten_ar1(values[:, i], native_indices, rho=rho, sigma=sigma)
            for i in range(values.shape[1])
        ]
    )


__all__ = [
    "ProjectedNNLSResult",
    "project_sign_free_background_nnls",
    "whiten_ar1",
    "whiten_matrix",
    "ar1_logdet",
]
