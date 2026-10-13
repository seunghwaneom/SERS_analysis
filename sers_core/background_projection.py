"""Per-record residual-background bases and weighted variable projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


BACKGROUND_MODES: tuple[str, ...] = ("none", "constant", "linear")
DEFAULT_RESIDUAL_BACKGROUND = "none"


class BackgroundDesignError(ValueError):
    """The requested weighted background design lacks numerical rank."""


@dataclass(frozen=True, slots=True)
class BackgroundBasis:
    mode: str
    x0: float
    half_width: float
    coefficient_count: int
    design: np.ndarray
    q_matrix: np.ndarray
    r_matrix: np.ndarray

    def __post_init__(self) -> None:
        for name in ("design", "q_matrix", "r_matrix"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)


def build_background_basis(
    x: np.ndarray,
    sigma: np.ndarray,
    bounds: tuple[float, float],
    mode: str,
) -> BackgroundBasis:
    """Build a fixed-coordinate basis and thin QR of its weighted design."""
    if mode not in BACKGROUND_MODES:
        raise ValueError(f"Unknown residual background mode: {mode!r}")
    x_values = np.asarray(x, dtype=float)
    sigma_values = np.asarray(sigma, dtype=float)
    if x_values.ndim != 1 or sigma_values.shape != x_values.shape:
        raise ValueError("x and sigma must be one-dimensional arrays of equal size")
    if not np.all(np.isfinite(x_values)):
        raise ValueError("x must contain only finite values")
    if not np.all(np.isfinite(sigma_values)) or np.any(sigma_values <= 0.0):
        raise ValueError("sigma must contain only finite, positive values")
    lower, upper = bounds
    x0 = float((lower + upper) / 2.0)
    half_width = float((upper - lower) / 2.0)
    if not np.isfinite(x0) or not np.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("bounds must be finite with positive half_width")

    coefficient_count = BACKGROUND_MODES.index(mode)
    if coefficient_count == 0:
        design = np.empty((x_values.size, 0), dtype=float)
        q_matrix = np.empty((x_values.size, 0), dtype=float)
        r_matrix = np.empty((0, 0), dtype=float)
    else:
        design = np.ones((x_values.size, coefficient_count), dtype=float)
        if coefficient_count == 2:
            design[:, 1] = (x_values - x0) / half_width
        weighted_design = design / sigma_values[:, None]
        if (
            x_values.size < coefficient_count
            or np.linalg.matrix_rank(weighted_design) < coefficient_count
        ):
            raise BackgroundDesignError(
                f"Weighted {mode} background design has rank below {coefficient_count}"
            )
        q_matrix, r_matrix = np.linalg.qr(weighted_design, mode="reduced")
    return BackgroundBasis(
        mode=mode,
        x0=x0,
        half_width=half_width,
        coefficient_count=coefficient_count,
        design=design,
        q_matrix=q_matrix,
        r_matrix=r_matrix,
    )


def project_residual(
    basis: BackgroundBasis, weighted_residual: np.ndarray
) -> np.ndarray:
    """Remove the weighted background space from a peak-only residual."""
    if basis.coefficient_count == 0:
        return weighted_residual.copy()
    return weighted_residual - basis.q_matrix @ (
        basis.q_matrix.T @ weighted_residual
    )


def project_jacobian(
    basis: BackgroundBasis, weighted_jacobian: np.ndarray
) -> np.ndarray:
    """Project a dense weighted peak Jacobian without forming a projector."""
    if basis.coefficient_count == 0:
        return weighted_jacobian.copy()
    return weighted_jacobian - basis.q_matrix @ (
        basis.q_matrix.T @ weighted_jacobian
    )


def background_coefficients(
    basis: BackgroundBasis, weighted_residual: np.ndarray
) -> np.ndarray:
    """Recover beta for a peak-only residual u = (f - y) / sigma."""
    if basis.coefficient_count == 0:
        return np.empty(0, dtype=float)
    return solve_triangular(
        basis.r_matrix, -(basis.q_matrix.T @ weighted_residual)
    )


def physical_coefficients(
    basis: BackgroundBasis, beta: np.ndarray
) -> tuple[float, float | None]:
    """Return the offset at x0 and the optional slope per inverse centimetre."""
    if basis.coefficient_count == 0:
        return 0.0, None
    b0 = float(beta[0])
    b1 = float(beta[1] / basis.half_width) if basis.coefficient_count == 2 else None
    return b0, b1


def background_prediction(basis: BackgroundBasis, beta: np.ndarray) -> np.ndarray:
    """Evaluate the unweighted background on the record's native grid."""
    return basis.design @ beta
