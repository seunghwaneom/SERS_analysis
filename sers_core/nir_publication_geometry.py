"""Continuous component geometry and its local derivatives.

Half-maximum crossing derivatives follow implicit differentiation of
``f(x, theta) - height / 2 = 0``. Areas and their derivatives use fixed
declared support rather than the observation grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq

from .models import _pseudo_voigt_value_and_jacobian
from .nir_publication_quantity_types import PublicationQuantityError
from .types import ModelFamily, PeakComponentFit

_MAX_BRACKET_EXPANSIONS: Final = 64


@dataclass(frozen=True, slots=True)
class ComponentProjection:
    values: tuple[float, float, float, float]
    jacobian: np.ndarray
    parameter_names: tuple[str, ...]


def _component_parameters(
    component: PeakComponentFit,
    family: ModelFamily,
) -> tuple[np.ndarray, tuple[str, ...]]:
    match family:
        case "pseudo_voigt":
            parameters = np.array(
                [
                    component.height,
                    component.center_cm1,
                    component.sigma_cm1,
                    component.eta,
                ],
                dtype=float,
            )
            names = ("height", "center_cm1", "sigma_cm1", "eta")
        case "asymmetric_pseudo_voigt":
            if component.asymmetry is None:
                raise PublicationQuantityError(
                    "invalid_component",
                    "An asymmetric pseudo-Voigt component requires asymmetry.",
                )
            parameters = np.array(
                [
                    component.height,
                    component.center_cm1,
                    component.sigma_cm1,
                    component.eta,
                    component.asymmetry,
                ],
                dtype=float,
            )
            names = (
                "height",
                "center_cm1",
                "sigma_cm1",
                "eta",
                "asymmetry",
            )
        case unreachable:
            assert_never(unreachable)

    if not np.all(np.isfinite(parameters)):
        raise PublicationQuantityError(
            "invalid_component",
            f"Component {component.component_id!r} contains a non-finite parameter.",
        )
    if component.height <= 0.0 or component.sigma_cm1 <= 0.0:
        raise PublicationQuantityError(
            "invalid_component",
            f"Component {component.component_id!r} requires positive height and sigma.",
        )
    return parameters, names


def _value_and_jacobian(
    x: float,
    parameters: np.ndarray,
    family: ModelFamily,
) -> tuple[float, np.ndarray]:
    value, jacobian = _pseudo_voigt_value_and_jacobian(
        np.asarray(x),
        parameters,
        family=family,
    )
    return float(value), np.asarray(jacobian, dtype=float)


def _half_maximum_crossing(
    parameters: np.ndarray,
    family: ModelFamily,
    direction: int,
) -> tuple[float, np.ndarray]:
    center = float(parameters[1])
    target = 0.5 * float(parameters[0])
    span = float(parameters[2])

    def residual(x: float) -> float:
        return _value_and_jacobian(x, parameters, family)[0] - target

    outer = center + direction * span
    for _ in range(_MAX_BRACKET_EXPANSIONS):
        outer_residual = residual(outer)
        if np.isfinite(outer_residual) and outer_residual <= 0.0:
            break
        span *= 2.0
        outer = center + direction * span
    else:
        raise PublicationQuantityError(
            "half_maximum_unavailable",
            "A half-maximum crossing could not be bounded.",
        )

    lower, upper = sorted((center, outer))
    crossing = brentq(residual, lower, upper, xtol=1e-13, rtol=1e-14)
    _, jacobian = _value_and_jacobian(crossing, parameters, family)
    center_derivative = float(jacobian[1])
    if not np.isfinite(center_derivative) or center_derivative == 0.0:
        raise PublicationQuantityError(
            "half_maximum_unavailable",
            "A half-maximum crossing has no finite implicit derivative.",
        )
    target_gradient = np.zeros_like(parameters)
    target_gradient[0] = 0.5
    return crossing, (jacobian - target_gradient) / center_derivative


def _symmetric_area_and_gradient(
    parameters: np.ndarray,
    bounds: tuple[float, float],
) -> tuple[float, np.ndarray]:
    height, center, sigma, raw_eta = parameters
    left, right = (bound - center for bound in bounds)
    left_gaussian = math.exp(-0.5 * (left / sigma) ** 2)
    right_gaussian = math.exp(-0.5 * (right / sigma) ** 2)
    gaussian = sigma * math.sqrt(math.pi / 2.0) * (
        math.erf(right / (math.sqrt(2.0) * sigma))
        - math.erf(left / (math.sqrt(2.0) * sigma))
    )
    gaussian_center = left_gaussian - right_gaussian
    gaussian_sigma = (
        gaussian
        + left * left_gaussian
        - right * right_gaussian
    ) / sigma

    left_lorentzian = sigma**2 / (left**2 + sigma**2)
    right_lorentzian = sigma**2 / (right**2 + sigma**2)
    lorentzian = sigma * (
        math.atan(right / sigma) - math.atan(left / sigma)
    )
    lorentzian_center = left_lorentzian - right_lorentzian
    lorentzian_sigma = (
        lorentzian / sigma
        + left * sigma / (left**2 + sigma**2)
        - right * sigma / (right**2 + sigma**2)
    )

    eta = float(np.clip(raw_eta, 0.0, 1.0))
    unit_area = (1.0 - eta) * gaussian + eta * lorentzian
    center_gradient = (
        (1.0 - eta) * gaussian_center + eta * lorentzian_center
    )
    sigma_gradient = (
        (1.0 - eta) * gaussian_sigma + eta * lorentzian_sigma
    )
    eta_active = 0.0 <= raw_eta <= 1.0
    return height * unit_area, np.array(
        [
            unit_area,
            height * center_gradient,
            height * sigma_gradient,
            height * (lorentzian - gaussian) * eta_active,
        ]
    )


def _asymmetric_area_and_gradient(
    parameters: np.ndarray,
    bounds: tuple[float, float],
) -> tuple[float, np.ndarray]:
    integrated, _error = quad_vec(
        lambda x: np.insert(
            (
                evaluation := _value_and_jacobian(
                    x,
                    parameters,
                    "asymmetric_pseudo_voigt",
                )
            )[1],
            0,
            evaluation[0],
        ),
        bounds[0],
        bounds[1],
        epsabs=1e-11,
        epsrel=1e-11,
    )
    return float(integrated[0]), np.asarray(integrated[1:], dtype=float)


def project_component(
    component: PeakComponentFit,
    family: ModelFamily,
    bounds: tuple[float, float],
) -> ComponentProjection:
    """Derive one component's values and Jacobian in publication order."""
    parameters, names = _component_parameters(component, family)
    left, left_gradient = _half_maximum_crossing(parameters, family, -1)
    right, right_gradient = _half_maximum_crossing(parameters, family, 1)

    match family:
        case "pseudo_voigt":
            area, area_gradient = _symmetric_area_and_gradient(
                parameters,
                bounds,
            )
        case "asymmetric_pseudo_voigt":
            area, area_gradient = _asymmetric_area_and_gradient(
                parameters,
                bounds,
            )
        case unreachable:
            assert_never(unreachable)

    jacobian = np.zeros((4, len(parameters)), dtype=float)
    jacobian[0, 1] = 1.0
    jacobian[1] = right_gradient - left_gradient
    jacobian[2, 0] = 1.0
    jacobian[3] = area_gradient
    return ComponentProjection(
        values=(
            component.center_cm1,
            right - left,
            component.height,
            area,
        ),
        jacobian=jacobian,
        parameter_names=names,
    )
