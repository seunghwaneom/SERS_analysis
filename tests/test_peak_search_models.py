"""Physical parameter contracts for the exploratory peak-model registry."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from sers_core.models import (
    asymmetric_pseudo_voigt,
    gaussian,
    generalized_gaussian,
    lorentzian,
    pseudo_voigt,
    uniform_lorentzian,
)
from sers_core import peak_search_models as registry


@pytest.mark.parametrize("power", [2.0, 3.0, 8.0, 32.0])
def test_generalized_gaussian_has_exact_height_center_and_fwhm(power: float) -> None:
    center, height, fwhm = 2238.5, 12.0, 44.0
    x = center + np.array([-fwhm, -fwhm / 2, 0, fwhm / 2, fwhm])
    y = generalized_gaussian(x, height, center, fwhm, power)
    assert y[2] == pytest.approx(height)
    np.testing.assert_allclose(y[[1, 3]], height / 2, rtol=1e-13)
    np.testing.assert_allclose(y, y[::-1], rtol=1e-13)
    assert np.all(y[[0, 4]] < height / 2)


def test_generalized_gaussian_power_two_matches_gaussian() -> None:
    x = np.linspace(-60.0, 70.0, 1001)
    fwhm = 19.0
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    np.testing.assert_allclose(
        generalized_gaussian(x, 3.5, 4.0, fwhm, 2.0),
        gaussian(x, 3.5, 4.0, sigma),
        rtol=2e-13, atol=1e-15,
    )


@pytest.mark.parametrize("ratio", [0.0, 1e-9, 0.5, 4.0, 1000.0])
def test_uniform_lorentzian_has_exact_height_center_and_fwhm(ratio: float) -> None:
    center, height, fwhm = 2241.0, 7.0, 44.0
    x = center + np.array([-fwhm, -fwhm / 2, 0, fwhm / 2, fwhm])
    y = uniform_lorentzian(x, height, center, fwhm, ratio)
    assert y[2] == pytest.approx(height)
    np.testing.assert_allclose(y[[1, 3]], height / 2, rtol=1e-11)
    np.testing.assert_allclose(y, y[::-1], rtol=1e-13)
    assert np.all(y[[0, 4]] < height / 2)


def test_uniform_lorentzian_zero_distribution_width_is_lorentzian() -> None:
    x = np.linspace(-60.0, 70.0, 1001)
    np.testing.assert_allclose(
        uniform_lorentzian(x, 3.5, 4.0, 19.0, 0.0),
        lorentzian(x, 3.5, 4.0, 19.0 / 2),
        rtol=2e-13, atol=1e-15,
    )


def test_uniform_lorentzian_matches_independent_uniform_convolution() -> None:
    height, center, fwhm, ratio = 7.0, 2238.0, 12.0, 3.0
    gamma = fwhm / (2 * np.sqrt(1 + ratio**2))
    half_distribution = ratio * gamma
    offsets = np.array([-30.0, -12.0, -5.0, -1.0, 0.0, 2.0, 7.0, 20.0])

    def convolution(offset: float) -> float:
        integral, _ = quad(
            lambda shift: gamma**2 / ((offset - shift)**2 + gamma**2),
            -half_distribution, half_distribution,
            epsabs=1e-12, epsrel=1e-12,
        )
        return integral / (2 * half_distribution)

    apex = convolution(0.0)
    expected = height * np.array([convolution(offset) for offset in offsets]) / apex
    np.testing.assert_allclose(
        uniform_lorentzian(center + offsets, height, center, fwhm, ratio),
        expected, rtol=2e-12, atol=1e-13,
    )


@pytest.mark.parametrize(
    ("model", "shape"),
    [(generalized_gaussian, 16.0), (uniform_lorentzian, 1e6)],
)
def test_flat_top_models_keep_extreme_finite_tails_nonnegative(model, shape: float) -> None:
    x = np.array([-1e150, -1e6, 0.0, 1e6, 1e150])
    with np.errstate(over="ignore", under="ignore"):
        y = model(x, 2.0, 0.0, 10.0, shape)
    assert np.all(np.isfinite(y))
    assert np.all((y >= 0.0) & (y <= 2.0))
    np.testing.assert_allclose(y, y[::-1], rtol=1e-13)
    assert y[0] < 1e-20


@pytest.mark.parametrize(
    ("model", "shape"),
    [(generalized_gaussian, 4.0), (uniform_lorentzian, 2.0)],
)
@pytest.mark.parametrize(
    "change",
    [
        {"height": -1.0}, {"height": float("nan")},
        {"center": float("inf")}, {"fwhm": 0.0},
        {"fwhm": -2.0}, {"fwhm": float("inf")},
        {"shape": float("nan")}, {"shape": float("inf")},
        {"x": np.array([0.0, float("nan")])},
        {"x": np.array([0.0, float("inf")])},
    ],
)
def test_flat_top_models_reject_invalid_physical_parameters(model, shape, change) -> None:
    values = dict(x=np.array([-1.0, 0.0, 1.0]), height=2.0, center=0.0,
                  fwhm=10.0, shape=shape)
    values.update(change)
    with pytest.raises(ValueError):
        model(values["x"], values["height"], values["center"], values["fwhm"], values["shape"])


@pytest.mark.parametrize("power", [-1.0, 0.0, 1.99])
def test_generalized_gaussian_rejects_power_below_gaussian(power: float) -> None:
    with pytest.raises(ValueError):
        generalized_gaussian(np.array([0.0]), 1.0, 0.0, 4.0, power)


def test_uniform_lorentzian_rejects_negative_distribution_ratio() -> None:
    with pytest.raises(ValueError):
        uniform_lorentzian(np.array([0.0]), 1.0, 0.0, 4.0, -0.1)


@pytest.mark.parametrize(
    ("family", "shape"),
    [("pseudo_voigt", (0.35,)), ("asymmetric_pseudo_voigt", (0.35, 0.4))],
)
def test_registry_preserves_existing_profiles_with_physical_fwhm(family, shape) -> None:
    height, center, fwhm = 9.0, 2238.0, 17.0
    x = np.linspace(center - 80, center + 80, 1001)
    sigma = registry.sigma_from_fwhm(fwhm, *shape)
    expected = (
        pseudo_voigt(x, height, center, sigma, *shape)
        if family == "pseudo_voigt"
        else asymmetric_pseudo_voigt(x, height, center, sigma, *shape)
    )
    np.testing.assert_allclose(
        registry.evaluate(family, x, (height, center, fwhm, *shape)), expected,
        rtol=2e-13, atol=1e-14,
    )


@pytest.mark.parametrize("asymmetry", [-0.85, 0.85])
def test_asymmetric_registry_center_is_exact_model_maximum(asymmetry: float) -> None:
    center, height, fwhm = 2239.0, 9.0, 17.0
    x = center + np.linspace(-3 * fwhm, 3 * fwhm, 6001)
    center_index = x.size // 2
    assert x[center_index] == center
    y = registry.evaluate(
        "asymmetric_pseudo_voigt", x, (height, center, fwhm, 0.35, asymmetry),
    )
    assert y[center_index] == pytest.approx(height, rel=1e-14)
    assert np.argmax(y) == center_index
    assert np.all(np.delete(y, center_index) < height)


@pytest.mark.parametrize(
    ("family", "shape"),
    [
        ("pseudo_voigt", (0.35,)),
        ("asymmetric_pseudo_voigt", (0.35, -0.6)),
        ("generalized_gaussian", (6.0,)),
        ("uniform_lorentzian", (3.0,)),
    ],
)
def test_every_registered_family_uses_observed_fwhm_and_sums_components(family, shape) -> None:
    height, center, fwhm = 6.0, 2240.0, 11.0
    parameters = (height, center, fwhm, *shape)

    def half_height_root(delta: float) -> float:
        return registry.evaluate(family, np.array([center + delta]), parameters)[0] - height / 2

    left = brentq(half_height_root, -10 * fwhm, 0.0)
    right = brentq(half_height_root, 0.0, 10 * fwhm)
    assert right - left == pytest.approx(fwhm, rel=1e-10)
    x = np.linspace(center - 50, center + 50, 301)
    second = (3.0, center + 6, 7.0, *shape)
    np.testing.assert_allclose(
        registry.evaluate_components(family, x, (*parameters, *second)),
        registry.evaluate(family, x, parameters) + registry.evaluate(family, x, second),
        rtol=2e-13, atol=1e-14,
    )


def test_registry_parameter_names_record_distinct_physical_shapes() -> None:
    common = ("height", "center_cm1", "fwhm_cm1")
    assert set(registry.FAMILIES) == {
        "pseudo_voigt", "asymmetric_pseudo_voigt", "generalized_gaussian", "uniform_lorentzian",
    }
    for family, tail in (
        ("pseudo_voigt", ("eta",)),
        ("asymmetric_pseudo_voigt", ("eta", "asymmetry")),
        ("generalized_gaussian", ("power",)),
        ("uniform_lorentzian", ("ratio",)),
    ):
        assert registry.parameter_names(family) == common + tail
        assert "maximum" in registry.center_definition(family)


def test_registry_rejects_unknown_family_and_wrong_parameter_counts() -> None:
    x = np.array([-1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        registry.evaluate("unknown", x, (1.0, 0.0, 4.0, 0.5))
    for family in registry.FAMILIES:
        with pytest.raises(ValueError):
            registry.evaluate(family, x, (1.0, 0.0, 4.0))
        with pytest.raises(ValueError):
            registry.evaluate_components(family, x, (1.0, 0.0, 4.0))


@pytest.mark.parametrize("family", registry.FAMILIES)
def test_registry_shape_defaults_and_bounds_are_enforced(family: str) -> None:
    defaults = registry.shape_defaults(family)
    lower, upper = registry.shape_bounds(family)
    assert len(defaults) == len(lower) == len(upper) == len(registry.parameter_names(family)) - 3
    assert np.all(np.isfinite(defaults))
    assert np.all(np.asarray(defaults) >= lower)
    assert np.all(np.asarray(defaults) <= upper)
    x = np.array([-1.0, 0.0, 1.0])
    assert np.all(np.isfinite(registry.evaluate(family, x, (1.0, 0.0, 4.0, *defaults))))
    for index in range(len(defaults)):
        for outside in (lower[index] - 0.01, upper[index] + 0.01):
            shape = list(defaults)
            shape[index] = outside
            with pytest.raises(ValueError):
                registry.evaluate(family, x, (1.0, 0.0, 4.0, *shape))
