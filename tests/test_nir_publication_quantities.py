from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

import sers_core.models as models
from sers_core.types import FitResult, PeakComponentFit


def _component(index: int, *, center: float, sigma: float, eta: float) -> PeakComponentFit:
    return PeakComponentFit(
        f"component-{index}", None, 7.0 + index, center, sigma, eta, None, -1.0, (),
    )


def _fit(
    components: tuple[PeakComponentFit, ...], covariance: np.ndarray | None,
    *, grid: np.ndarray | None = None,
) -> FitResult:
    order = tuple(
        f"component_{index}.{name}" for index in range(len(components))
        for name in ("height", "center_cm1", "sigma_cm1", "eta")
    )
    return FitResult(
        "fixture", "region", (90.0, 112.0), "pseudo_voigt", components,
        order, covariance, True, None, x_roi=grid,
    )


def _unit_areas(center: float, sigma: float, bounds: tuple[float, float]) -> tuple[float, float]:
    left, right = (bound - center for bound in bounds)
    gaussian = sigma * math.sqrt(math.pi / 2.0) * (
        math.erf(right / (math.sqrt(2.0) * sigma))
        - math.erf(left / (math.sqrt(2.0) * sigma))
    )
    lorentzian = sigma * (math.atan(right / sigma) - math.atan(left / sigma))
    return gaussian, lorentzian


def _gaussian_jacobian(component: PeakComponentFit, bounds: tuple[float, float]) -> np.ndarray:
    gaussian, lorentzian = _unit_areas(component.center_cm1, component.sigma_cm1, bounds)
    left, right = (bound - component.center_cm1 for bound in bounds)
    left_exp = math.exp(-0.5 * (left / component.sigma_cm1) ** 2)
    right_exp = math.exp(-0.5 * (right / component.sigma_cm1) ** 2)
    d_area_center = component.height * (left_exp - right_exp)
    d_area_sigma = component.height * (
        gaussian + left * left_exp - right * right_exp
    ) / component.sigma_cm1
    root = math.sqrt(2.0 * math.log(2.0))
    d_root_eta = (1.0 / (1.0 + root**2) - 0.5) / (0.5 * root)
    return np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 2.0 * root, 2.0 * component.sigma_cm1 * d_root_eta],
        [1.0, 0.0, 0.0, 0.0],
        [gaussian, d_area_center, d_area_sigma, component.height * (lorentzian - gaussian)],
    ])


@pytest.mark.parametrize("eta", [0.0, 0.35, 1.0])
def test_publication_components_use_continuous_area_and_numerical_fwhm(eta: float) -> None:
    # Given: independent continuous Gaussian/Lorentz mixture definitions.
    component = _component(0, center=101.5, sigma=2.3, eta=eta)
    bounds = (91.0, 111.0)
    gaussian, lorentzian = _unit_areas(component.center_cm1, component.sigma_cm1, bounds)
    root = brentq(
        lambda value: eta / (1.0 + value**2)
        + (1.0 - eta) * math.exp(-0.5 * value**2) - 0.5,
        0.0, 10.0,
    )
    # When: publication quantities are projected from a fit.
    published = models.publication_quantities(_fit((component,), None), bounds)
    record = published.components[0]
    # Then: fixed-support area and true half-maximum width are retained.
    assert (record.center_cm1, record.height) == (component.center_cm1, component.height)
    assert record.fwhm_cm1 == pytest.approx(2.0 * component.sigma_cm1 * root, rel=1e-12)
    assert record.fwhm_cm1 != pytest.approx(component.sigma_cm1)
    assert record.area == pytest.approx(
        component.height * ((1.0 - eta) * gaussian + eta * lorentzian), rel=1e-12,
    )


def test_publication_area_is_invariant_to_equivalent_sampling_grids() -> None:
    # Given: the same fit and support on two observation grids.
    component = _component(0, center=101.5, sigma=2.3, eta=0.4)
    bounds = (91.0, 111.0)
    coarse = _fit((component,), None, grid=np.linspace(*bounds, 21))
    dense = _fit((component,), None, grid=np.linspace(*bounds, 80))
    # When: both fits are projected.
    first = models.publication_quantities(coarse, bounds).components[0]
    second = models.publication_quantities(dense, bounds).components[0]
    # Then: sampling density cannot redefine the quantity.
    assert (first.area, first.fwhm_cm1) == (second.area, second.fwhm_cm1)


def test_joint_covariance_preserves_within_and_cross_component_terms() -> None:
    # Given: independent analytic derivatives and a non-diagonal joint covariance.
    bounds = (91.0, 111.0)
    components = (
        _component(0, center=99.5, sigma=1.8, eta=0.0),
        _component(1, center=104.0, sigma=2.6, eta=0.0),
    )
    factor = np.tril(np.arange(1.0, 65.0).reshape(8, 8) / 100.0)
    covariance = factor @ factor.T
    zeros = np.zeros((4, 4))
    jacobian = np.block([
        [_gaussian_jacobian(components[0], bounds), zeros],
        [zeros, _gaussian_jacobian(components[1], bounds)],
    ])
    expected = jacobian @ covariance @ jacobian.T
    diagonal_only = jacobian @ np.diag(np.diag(covariance)) @ jacobian.T
    # When: all derived component quantities are projected jointly.
    published = models.publication_quantities(_fit(components, covariance), bounds)
    # Then: cross terms survive, including uncertainty of summed component area.
    assert len(published.components) == 2
    assert published.uncertainty_kind == "conditional_local"
    assert published.uncertainty_unavailable_reason is None
    assert published.derived_covariance.shape == (8, 8)
    np.testing.assert_allclose(published.derived_covariance, expected, rtol=2e-10, atol=2e-10)
    for index, component in enumerate(published.components):
        start = 4 * index
        np.testing.assert_allclose(
            component.standard_errors, np.sqrt(np.diag(expected)[start:start + 4]), rtol=2e-10,
        )
    summed_area_variance = expected[3, 3] + expected[7, 7] + 2.0 * expected[3, 7]
    area_sum = np.array([0.0, 0.0, 0.0, 1.0] * 2)
    assert expected[3, 7] != pytest.approx(0.0)
    assert summed_area_variance == pytest.approx(area_sum @ published.derived_covariance @ area_sum)
    assert not np.allclose(published.derived_covariance, diagonal_only)


@pytest.mark.parametrize(("covariance", "reason"), [
    (None, "missing_covariance"),
    (np.ones((4, 4)), "rank_deficient_covariance"),
    (np.diag([-1e-14, 1e-12, 1e-12, 1e-12]), "invalid_covariance"),
])
def test_joint_uncertainty_is_explicitly_unavailable(covariance: np.ndarray | None, reason: str) -> None:
    # Given: missing or rank-deficient uncertainty evidence.
    component = _component(0, center=101.5, sigma=2.3, eta=0.0)
    # When: derived quantities are requested.
    published = models.publication_quantities(_fit((component,), covariance), (91.0, 111.0))
    # Then: missing uncertainty is never encoded as a zero error bar.
    assert published.derived_covariance is None
    assert published.uncertainty_kind == "unavailable"
    assert published.uncertainty_unavailable_reason == reason
    assert published.components[0].standard_errors is None


def test_empty_or_failed_fit_does_not_publish_local_uncertainty() -> None:
    # Given: an empty fit and a failed optimizer result.
    empty = _fit((), np.empty((0, 0)))
    component = _component(0, center=101.5, sigma=2.3, eta=0.0)
    failed = replace(_fit((component,), np.eye(4)), success=False, error="fixture failure")
    # When: their publication projections are requested.
    empty_result = models.publication_quantities(empty, (91.0, 111.0))
    failed_result = models.publication_quantities(failed, (91.0, 111.0))
    # Then: neither produces a misleading covariance or zero error bars.
    assert empty_result.components == ()
    assert empty_result.derived_covariance is None
    assert empty_result.uncertainty_unavailable_reason == "no_components"
    assert failed_result.derived_covariance is None
    assert failed_result.uncertainty_kind == "unavailable"
    assert failed_result.uncertainty_unavailable_reason == "fit_failed"


@pytest.mark.parametrize(("height", "sigma"), [(0.0, 2.3), (7.0, 0.0), (7.0, float("nan"))])
def test_invalid_component_parameters_are_rejected_without_root_search(height: float, sigma: float) -> None:
    # Given: parameters that cannot define a finite positive peak.
    component = replace(_component(0, center=101.5, sigma=2.3, eta=0.0), height=height, sigma_cm1=sigma)
    # When/Then: the boundary rejects them instead of looping or inventing a width.
    with pytest.raises(ValueError):
        models.publication_quantities(_fit((component,), None), (91.0, 111.0))
