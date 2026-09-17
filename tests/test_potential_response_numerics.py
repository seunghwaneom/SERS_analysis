"""Independent numerical checks; these do not establish scientific identification."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, lsq_linear, minimize_scalar

from sers_core.models import pseudo_voigt
from sers_core.spectral_projection import (
    ar1_logdet,
    project_sign_free_background_nnls,
    whiten_ar1,
    whiten_matrix,
)


@pytest.mark.parametrize("rho", [0.0, 0.65, -0.4])
@pytest.mark.parametrize("descending", [False, True])
def test_ar_whitening_gap_logdet_and_jacobian_match_dense_covariance(rho, descending):
    indices = np.array([1, 2, 5, 6, 11, 12, 18, 21])
    if descending:
        indices = indices[::-1]
    sigma = 2.3
    covariance = sigma**2 / (1 - rho**2) * rho ** np.abs(indices[:, None] - indices)
    cholesky = np.linalg.cholesky(covariance)
    y = np.sin(np.arange(len(indices))) + 0.4
    expected = solve_triangular(cholesky, y, lower=True)
    actual = whiten_ar1(y, indices, rho=rho, sigma=sigma)
    assert np.allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert ar1_logdet(indices, rho=rho, sigma=sigma) == pytest.approx(
        np.linalg.slogdet(covariance)[1], rel=1e-12
    )
    matrix = np.column_stack([y, y**2, np.ones_like(y)])
    assert np.allclose(
        whiten_matrix(matrix, indices, rho=rho, sigma=sigma),
        solve_triangular(cholesky, matrix, lower=True),
        atol=1e-12,
    )
    theta = np.array([0.2, -0.5, 0.9])
    step = 1e-5
    independent = np.column_stack(
        [
            (
                whiten_ar1(
                    matrix @ (theta + step * np.eye(3)[j]),
                    indices,
                    rho=rho,
                    sigma=sigma,
                )
                - whiten_ar1(
                    matrix @ (theta - step * np.eye(3)[j]),
                    indices,
                    rho=rho,
                    sigma=sigma,
                )
            )
            / (2 * step)
            for j in range(3)
        ]
    )
    assert np.allclose(
        independent, whiten_matrix(matrix, indices, rho=rho, sigma=sigma), atol=2e-10
    )


@pytest.mark.parametrize("indices", [[0, 1, 1], [0, 2, 1], [0, 1.5, 2.5]])
def test_whitening_rejects_invalid_native_pixel_order(indices):
    with pytest.raises(ValueError):
        whiten_ar1(np.ones(3), np.array(indices), rho=0.5, sigma=1)


@pytest.mark.parametrize("rho,sigma", [(1, 1), (-1, 1), (np.nan, 1), (0.2, 0)])
def test_whitening_rejects_invalid_noise_instead_of_fake_success(rho, sigma):
    with pytest.raises(ValueError):
        whiten_ar1(np.ones(3), np.arange(3), rho=rho, sigma=sigma)


@pytest.mark.parametrize("penalty", [0.0, 4.0])
def test_variable_projection_matches_independent_constrained_augmented_problem(penalty):
    x = np.linspace(-1, 1, 61)
    columns = np.column_stack(
        [np.exp(-(((x + 0.3) / 0.12) ** 2)), np.exp(-(((x - 0.4) / 0.2) ** 2))]
    )
    background = np.column_stack([np.ones_like(x), x, x**2])
    curvature = np.array([[0.0, 0.0, 2.0]])
    y = columns @ [2.0, 0.0] + background @ [-4.0, 1.2, 0.6] + 0.03 * np.cos(21 * x)
    result = project_sign_free_background_nnls(
        columns, y, background=background, penalty_matrix=curvature, penalty=penalty
    )
    augmented = np.vstack(
        [
            np.column_stack([columns, background]),
            np.column_stack([np.zeros((1, 2)), np.sqrt(penalty) * curvature]),
        ]
    )
    response = np.r_[y, 0]
    expected = lsq_linear(
        augmented,
        response,
        bounds=([0, 0, -np.inf, -np.inf, -np.inf], np.inf),
        tol=1e-12,
    )
    actual = np.r_[result.coefficients, result.background_coefficients]
    assert np.allclose(augmented @ actual, augmented @ expected.x, atol=1e-7)
    assert result.background_coefficients[0] < 0
    reconstructed = (
        background @ result.background_coefficients + columns @ result.coefficients
    )
    assert np.allclose(result.residual, y - reconstructed, atol=1e-10)
    assert np.dot(
        response - augmented @ actual, response - augmented @ actual
    ) == pytest.approx(
        np.dot(response - augmented @ expected.x, response - augmented @ expected.x),
        abs=1e-9,
    )


def test_variable_projection_ignores_null_background_columns():
    columns = np.array([[1.0], [0.0], [0.0]])
    response = np.array([1.0, 0.0, 0.0])
    background = np.zeros((3, 1))

    result = project_sign_free_background_nnls(
        columns,
        response,
        background=background,
    )

    assert result.q_background.shape == (3, 0)
    assert np.array_equal(result.projected_columns, columns)
    assert np.array_equal(result.projected_response, response)
    assert result.coefficients == pytest.approx([1.0])
    assert result.background_coefficients == pytest.approx([0.0])
    assert result.residual == pytest.approx(np.zeros(3))
    assert result.projected_residual == pytest.approx(np.zeros(3))


@pytest.mark.parametrize("eta", [0.0, 0.35, 1.0])
def test_existing_height_sigma_area_conversion_remains_unchanged(eta):
    height, sigma = 3.5, 7.3
    area = quad(
        lambda x: float(pseudo_voigt(np.array([x]), height, 0, sigma, eta)[0]),
        -np.inf,
        np.inf,
        epsabs=1e-9,
    )[0]
    expected = height * sigma * ((1 - eta) * np.sqrt(2 * np.pi) + eta * np.pi)
    assert area == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("asymmetry", [0.0, -0.35, 0.4])
def test_observed_profile_full_area_actual_apex_and_fwhm(eta, asymmetry):
    from sers_core.models import observed_pseudo_voigt_unit_area

    width = 18.0

    def profile(x):
        return float(
            observed_pseudo_voigt_unit_area(
                np.array([x]), 0, width, eta, asymmetry=asymmetry
            )[0]
        )

    area = (
        quad(profile, -np.inf, 0, epsabs=1e-10)[0]
        + quad(profile, 0, np.inf, epsabs=1e-10)[0]
    )
    assert area == pytest.approx(1.0, abs=1e-9)
    maximum = minimize_scalar(
        lambda x: -profile(x),
        bounds=(-30, 30),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert abs(maximum.x) < 1e-5
    assert profile(-1e-8) == pytest.approx(profile(1e-8), rel=1e-8)
    half = profile(maximum.x) / 2
    left = brentq(lambda x: profile(x) - half, -100, maximum.x)
    right = brentq(lambda x: profile(x) - half, maximum.x, 100)
    assert right - left == pytest.approx(width, abs=1e-6)
    finite_area = quad(profile, -10, 10)[0]
    assert 0 < finite_area < area  # no in-window renormalization
