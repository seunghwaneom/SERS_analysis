from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from sers_core.background_projection import (
    BACKGROUND_MODES,
    DEFAULT_RESIDUAL_BACKGROUND,
    BackgroundBasis,
    BackgroundDesignError,
    background_coefficients,
    background_prediction,
    build_background_basis,
    physical_coefficients,
    project_jacobian,
    project_residual,
)


BOUNDS = (2200.0, 2251.2)
THETA = np.array([25.0, 2225.1, 2.8])
RTOL = 1e-8
ATOL = 1e-10


@pytest.fixture(params=("regular", "irregular"))
def native_record(request: pytest.FixtureRequest) -> tuple[np.ndarray, np.ndarray]:
    if request.param == "regular":
        x = np.linspace(*BOUNDS, 41)
    else:
        x = np.array(
            [
                2200.5, 2202.1, 2205.3, 2209.2, 2212.8, 2217.4,
                2220.2, 2222.7, 2224.1, 2225.9, 2227.0, 2229.8,
                2233.5, 2238.2, 2244.9, 2248.1, 2250.4,
            ]
        )
    sigma = 0.65 + 0.35 * (x - BOUNDS[0]) / (BOUNDS[1] - BOUNDS[0])
    return x, sigma


def _peak_and_jacobian(
    x: np.ndarray, theta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    height, center, width = theta
    delta = x - center
    profile = np.exp(-0.5 * (delta / width) ** 2)
    peak = height * profile
    jacobian = np.column_stack(
        [profile, peak * delta / width**2, peak * delta**2 / width**3]
    )
    return peak, jacobian


@pytest.mark.parametrize("mode", BACKGROUND_MODES)
def test_basis_coordinates_shapes_and_immutable_copies(native_record, mode):
    x, sigma = native_record
    basis = build_background_basis(x, sigma, BOUNDS, mode)
    q = BACKGROUND_MODES.index(mode)
    assert basis.mode == mode
    assert basis.coefficient_count == q
    assert basis.x0 == pytest.approx(2225.6, rel=RTOL, abs=ATOL)
    assert basis.half_width == pytest.approx(25.6, rel=RTOL, abs=ATOL)
    assert basis.design.shape == basis.q_matrix.shape == (x.size, q)
    assert basis.r_matrix.shape == (q, q)
    if q:
        np.testing.assert_array_equal(basis.design[:, 0], np.ones(x.size))
    if q == 2:
        np.testing.assert_allclose(
            basis.design[:, 1], (x - 2225.6) / 25.6, rtol=RTOL, atol=ATOL
        )
    np.testing.assert_allclose(
        basis.q_matrix @ basis.r_matrix,
        basis.design / sigma[:, None],
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        basis.q_matrix.T @ basis.q_matrix, np.eye(q), rtol=RTOL, atol=ATOL
    )
    detached = BackgroundBasis(
        mode, basis.x0, basis.half_width, q,
        basis.design, basis.q_matrix, basis.r_matrix,
    )
    for name in ("design", "q_matrix", "r_matrix"):
        original = getattr(basis, name)
        copied = getattr(detached, name)
        assert not original.flags.writeable
        assert not copied.flags.writeable
        assert not np.shares_memory(original, copied)
    with pytest.raises(FrozenInstanceError):
        setattr(basis, "mode", "constant")


@pytest.mark.parametrize("mode", ("constant", "linear"))
def test_qr_matches_lstsq_and_reconstructed_residual(native_record, mode):
    x, sigma = native_record
    basis = build_background_basis(x, sigma, BOUNDS, mode)
    peak, _ = _peak_and_jacobian(x, THETA)
    y = peak + 1.3 - 0.6 * (x - basis.x0) / basis.half_width
    y += 0.12 * np.sin(0.7 * (x - BOUNDS[0]))
    u = (peak - y) / sigma
    beta = background_coefficients(basis, u)
    independent_beta = np.linalg.lstsq(
        basis.design / sigma[:, None], -u, rcond=None
    )[0]
    np.testing.assert_allclose(beta, independent_beta, rtol=RTOL, atol=ATOL)
    residual = project_residual(basis, u)
    reconstructed = (peak + background_prediction(basis, beta) - y) / sigma
    np.testing.assert_allclose(residual, reconstructed, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        basis.q_matrix.T @ residual,
        np.zeros(basis.coefficient_count),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        residual @ residual, reconstructed @ reconstructed, rtol=RTOL, atol=ATOL
    )
    b0, b1 = physical_coefficients(basis, beta)
    assert b0 == pytest.approx(beta[0], rel=RTOL, abs=ATOL)
    if mode == "linear":
        assert b1 == pytest.approx(beta[1] / basis.half_width, rel=RTOL, abs=ATOL)
    else:
        assert b1 is None
    physical_prediction = b0 + (0.0 if b1 is None else b1) * (x - basis.x0)
    np.testing.assert_allclose(
        background_prediction(basis, beta), physical_prediction, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("mode", BACKGROUND_MODES)
@pytest.mark.parametrize("step", (1e-4, 1e-5))
def test_projected_jacobian_matches_central_differences(native_record, mode, step):
    x, sigma = native_record
    basis = build_background_basis(x, sigma, BOUNDS, mode)
    peak, jacobian = _peak_and_jacobian(x, THETA)
    y = peak + 1.3 - 0.6 * (x - basis.x0) / basis.half_width
    projected = project_jacobian(basis, jacobian / sigma[:, None])
    finite_difference = np.empty_like(projected)
    for column in range(THETA.size):
        offset = np.zeros_like(THETA)
        offset[column] = step
        plus, _ = _peak_and_jacobian(x, THETA + offset)
        minus, _ = _peak_and_jacobian(x, THETA - offset)
        finite_difference[:, column] = (
            project_residual(basis, (plus - y) / sigma)
            - project_residual(basis, (minus - y) / sigma)
        ) / (2.0 * step)
    relative_error = np.linalg.norm(projected - finite_difference) / np.linalg.norm(
        finite_difference
    )
    assert relative_error < 1e-5


@pytest.mark.parametrize("mode", ("constant", "linear"))
def test_background_shift_preserves_residual_and_shifts_beta(native_record, mode):
    x, sigma = native_record
    basis = build_background_basis(x, sigma, BOUNDS, mode)
    peak, _ = _peak_and_jacobian(x, THETA)
    y = peak + 0.2 * np.cos(x - basis.x0)
    shift = np.array([2.0, -1.7])[:basis.coefficient_count]
    u = (peak - y) / sigma
    shifted_u = (peak - (y + basis.design @ shift)) / sigma
    np.testing.assert_allclose(
        project_residual(basis, shifted_u),
        project_residual(basis, u),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        background_coefficients(basis, shifted_u) - background_coefficients(basis, u),
        shift,
        rtol=RTOL,
        atol=ATOL,
    )


def test_none_mode_is_identity_copy_with_zero_background(native_record):
    assert DEFAULT_RESIDUAL_BACKGROUND == "none"
    assert BACKGROUND_MODES == ("none", "constant", "linear")
    x, sigma = native_record
    basis = build_background_basis(x, sigma, BOUNDS, "none")
    peak, jacobian = _peak_and_jacobian(x, THETA)
    residual = (peak - np.cos(x)) / sigma
    weighted_jacobian = jacobian / sigma[:, None]
    projected_residual = project_residual(basis, residual)
    projected_jacobian = project_jacobian(basis, weighted_jacobian)
    np.testing.assert_array_equal(projected_residual, residual)
    np.testing.assert_array_equal(projected_jacobian, weighted_jacobian)
    assert not np.shares_memory(projected_residual, residual)
    assert not np.shares_memory(projected_jacobian, weighted_jacobian)
    beta = background_coefficients(basis, residual)
    assert beta.shape == (0,)
    assert physical_coefficients(basis, beta) == (0.0, None)
    np.testing.assert_array_equal(background_prediction(basis, beta), np.zeros(x.size))


@pytest.mark.parametrize("mode", BACKGROUND_MODES)
def test_exact_peak_recovers_zero_background(native_record, mode):
    x, sigma = native_record
    basis = build_background_basis(x, sigma, BOUNDS, mode)
    peak, _ = _peak_and_jacobian(x, THETA)
    u = (peak - peak) / sigma
    beta = background_coefficients(basis, u)
    np.testing.assert_array_equal(beta, np.zeros(basis.coefficient_count))
    np.testing.assert_array_equal(project_residual(basis, u), np.zeros(x.size))
    np.testing.assert_array_equal(background_prediction(basis, beta), np.zeros(x.size))


@pytest.mark.parametrize(
    "x", (np.full(8, 2225.6), np.array([2225.6]), np.empty(0))
)
def test_rank_deficient_linear_design_raises(x):
    with pytest.raises(BackgroundDesignError):
        build_background_basis(x, np.ones(x.size), BOUNDS, "linear")


def test_constant_design_allows_equal_native_coordinates():
    x = np.full(8, 2225.6)
    basis = build_background_basis(x, np.linspace(0.6, 1.2, x.size), BOUNDS, "constant")
    assert basis.coefficient_count == 1


@pytest.mark.parametrize("mode", BACKGROUND_MODES)
@pytest.mark.parametrize("invalid_sigma", (0.0, -1.0, np.nan, np.inf))
def test_invalid_sigma_is_rejected(mode, invalid_sigma):
    x = np.linspace(*BOUNDS, 8)
    sigma = np.ones(x.size)
    sigma[3] = invalid_sigma
    with pytest.raises(ValueError, match="sigma"):
        build_background_basis(x, sigma, BOUNDS, mode)


@pytest.mark.parametrize(
    "bounds",
    ((2200.0, 2200.0), (2251.2, 2200.0), (np.nan, 2251.2), (2200.0, np.inf)),
)
def test_invalid_bounds_are_rejected(bounds):
    with pytest.raises(ValueError, match="bounds"):
        build_background_basis(np.arange(3.0), np.ones(3), bounds, "none")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        build_background_basis(np.arange(3.0), np.ones(3), BOUNDS, "quadratic")


@pytest.mark.parametrize("invalid_x", (np.nan, np.inf))
def test_nonfinite_native_coordinates_are_rejected(invalid_x):
    with pytest.raises(ValueError, match="x"):
        build_background_basis(np.array([2200.0, invalid_x]), np.ones(2), BOUNDS, "linear")


@pytest.mark.parametrize(
    "x, sigma",
    ((np.ones((2, 2)), np.ones((2, 2))), (np.arange(3.0), np.ones(2))),
)
def test_mismatched_or_nondimensional_vectors_are_rejected(x, sigma):
    with pytest.raises(ValueError, match="one-dimensional"):
        build_background_basis(x, sigma, BOUNDS, "linear")
