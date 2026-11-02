"""Shared covariance propagation arithmetic for numerical producers and replay."""
from math import fsum

import numpy as np


def covariance_bilinear(left, covariance, right) -> float:
    """Evaluate a.T @ C @ b with one compensated, zero-padding invariant sum.

    Keep the supplied coordinate order and covariance unchanged. Summing scalar
    terms avoids the layout-dependent BLAS reductions of full and member-only
    maps. Compensation reduces cancellation in the sum; it does not repair an
    invalid covariance or eliminate rounding in the individual products.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if left.ndim != 1 or right.ndim != 1 or covariance.shape != (left.size, right.size):
        raise ValueError("Covariance propagation maps must match the ordered covariance axes.")
    left_terms = [(int(index), float(left[index])) for index in np.flatnonzero(left)]
    right_terms = [(int(index), float(right[index])) for index in np.flatnonzero(right)]
    # Multiplying the weights first also preserves symmetry for symmetric C.
    return fsum(float(covariance[i, j]) * (a * b)
                for i, a in left_terms for j, b in right_terms)
