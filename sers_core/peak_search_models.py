"""Explicit model registry for exploratory native-grid peak comparisons.

The reviewed fitting contracts keep their existing ``ModelFamily`` and sigma
semantics. This registry instead uses height, model maximum and exact FWHM
for every exploratory family, with separately named shape parameters.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .models import (
    _pseudo_voigt_value_and_jacobian,
    asymmetric_pseudo_voigt,
    generalized_gaussian,
    pseudo_voigt,
    uniform_lorentzian,
)


FAMILIES = (
    "pseudo_voigt", "asymmetric_pseudo_voigt",
    "generalized_gaussian", "uniform_lorentzian",
)

_SHAPE_PARAMETERS = {
    "pseudo_voigt": ("eta",),
    "asymmetric_pseudo_voigt": ("eta", "asymmetry"),
    "generalized_gaussian": ("power",),
    "uniform_lorentzian": ("ratio",),
}
_SHAPE_DEFAULTS = {
    "pseudo_voigt": (0.5,),
    "asymmetric_pseudo_voigt": (0.5, 0.0),
    "generalized_gaussian": (4.0,),
    "uniform_lorentzian": (2.0,),
}
_SHAPE_BOUNDS = {
    "pseudo_voigt": ((0.0,), (1.0,)),
    "asymmetric_pseudo_voigt": ((0.0, -0.85), (1.0, 0.85)),
    "generalized_gaussian": ((2.0,), (8.0,)),
    "uniform_lorentzian": ((0.0,), (10.0,)),
}


def _validate_family(family: str) -> None:
    if family not in FAMILIES:
        raise ValueError(f"Unsupported exploratory peak family: {family!r}.")


def parameter_names(family: str) -> tuple[str, ...]:
    """Return one component's physical parameter order."""
    _validate_family(family)
    return ("height", "center_cm1", "fwhm_cm1", *_SHAPE_PARAMETERS[family])


def shape_defaults(family: str) -> tuple[float, ...]:
    _validate_family(family)
    return _SHAPE_DEFAULTS[family]


def shape_bounds(family: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return fixed exploratory shape bounds, separate from width policy."""
    _validate_family(family)
    return _SHAPE_BOUNDS[family]


def center_definition(family: str) -> str:
    """Identify the location parameter without implying a chemical identity."""
    _validate_family(family)
    return "component_model_maximum"


def _pseudo_voigt_fwhm_factor_and_derivatives(
    eta: float, asymmetry: float | None = None,
) -> tuple[float, float, float]:
    """Return unit-sigma FWHM factor and (dFactor/d_eta, dFactor/d_asymmetry)."""
    mixture = float(np.clip(eta, 0.0, 1.0))
    asym = 0.0 if asymmetry is None else float(np.clip(asymmetry, -0.95, 0.95))
    tiny = float(np.finfo(np.float64).eps)

    def half_height(distance: float) -> float:
        local_width = max(1.0 + asym * float(np.tanh(distance)), tiny)
        squared = local_width * local_width
        return (
            mixture * squared / (distance * distance + squared)
            + (1.0 - mixture) * float(np.exp(-(distance * distance) / (2.0 * squared)))
            - 0.5
        )

    left = float(brentq(half_height, -20.0, -tiny))
    right = float(brentq(half_height, tiny, 20.0))
    factor = float(right - left)

    def root_derivatives(distance: float) -> tuple[float, float]:
        tanh_d = float(np.tanh(distance))
        w = 1.0 + asym * tanh_d
        if w <= tiny:
            return 0.0, 0.0
        sech2_d = 1.0 - tanh_d * tanh_d
        u = distance / w
        u2 = u * u
        lor = 1.0 / (1.0 + u2)
        gau = float(np.exp(-0.5 * u2))
        s_prime_u = u * (-2.0 * mixture * lor * lor - (1.0 - mixture) * gau)
        du_dd = (w - distance * asym * sech2_d) / (w * w)
        dg_dd = s_prime_u * du_dd
        if dg_dd == 0.0 or not np.isfinite(dg_dd):
            return 0.0, 0.0
        dd_deta = -(lor - gau) / dg_dd
        denom_a = w - asym * distance * sech2_d
        dd_da = (distance * tanh_d / denom_a) if denom_a != 0.0 else 0.0
        return dd_deta, dd_da

    l_eta, l_a = root_derivatives(left)
    r_eta, r_a = root_derivatives(right)
    d_eta = (r_eta - l_eta) if 0.0 <= float(eta) <= 1.0 else 0.0
    d_asym = (
        (r_a - l_a)
        if asymmetry is not None and -0.95 <= float(asymmetry) <= 0.95
        else 0.0
    )
    return factor, float(d_eta), float(d_asym)


def _pseudo_voigt_fwhm_factor(eta: float, asymmetry: float | None) -> float:
    return _pseudo_voigt_fwhm_factor_and_derivatives(eta, asymmetry)[0]


def sigma_from_fwhm(
    fwhm: float, eta: float, asymmetry: float | None = None,
) -> float:
    """Convert exact pseudo-Voigt FWHM to its historical sigma parameter."""
    fwhm, eta = float(fwhm), float(eta)
    asymmetry = None if asymmetry is None else float(asymmetry)
    if not np.isfinite(fwhm) or fwhm <= 0.0:
        raise ValueError("FWHM must be finite and positive.")
    if not np.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be finite and lie in [0, 1].")
    if asymmetry is not None and (
        not np.isfinite(asymmetry) or not -0.95 <= asymmetry <= 0.95
    ):
        raise ValueError("asymmetry must be finite and lie in [-0.95, 0.95].")
    return fwhm / _pseudo_voigt_fwhm_factor(eta, asymmetry)


def _validated_component_inputs(
    family: str, x: np.ndarray, params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    names = parameter_names(family)
    values = np.asarray(params, dtype=float)
    coordinates = np.asarray(x, dtype=float)
    if values.ndim != 1 or values.size != len(names):
        raise ValueError(f"{family} requires {len(names)} component parameters.")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(coordinates)):
        raise ValueError("Peak coordinates and parameters must be finite.")
    height, _center, fwhm = map(float, values[:3])
    if height < 0.0 or fwhm <= 0.0:
        raise ValueError("Peak height must be nonnegative and FWHM must be positive.")
    lower, upper = shape_bounds(family)
    if np.any(values[3:] < lower) or np.any(values[3:] > upper):
        raise ValueError(f"{family} shape parameters are outside exploratory bounds.")
    return coordinates, values


def evaluate(family: str, x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Evaluate one component; invalid parameters are rejected, never clipped."""
    coordinates, values = _validated_component_inputs(family, x, params)
    height, center, fwhm = map(float, values[:3])
    if family == "generalized_gaussian":
        return generalized_gaussian(coordinates, height, center, fwhm, values[3])
    if family == "uniform_lorentzian":
        return uniform_lorentzian(coordinates, height, center, fwhm, values[3])
    asymmetry = float(values[4]) if family == "asymmetric_pseudo_voigt" else None
    sigma = sigma_from_fwhm(fwhm, float(values[3]), asymmetry)
    if asymmetry is not None:
        return asymmetric_pseudo_voigt(
            coordinates, height, center, sigma, float(values[3]), asymmetry,
        )
    return pseudo_voigt(coordinates, height, center, sigma, float(values[3]))


def evaluate_and_jacobian(
    family: str, x: np.ndarray, params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one component and its exact Jacobian wrt exploratory parameters."""
    coordinates, values = _validated_component_inputs(family, x, params)
    if family in ("generalized_gaussian", "uniform_lorentzian"):
        return _pseudo_voigt_value_and_jacobian(coordinates, values, family=family)
    height, center, fwhm, eta = map(float, values[:4])
    asymmetry = float(values[4]) if family == "asymmetric_pseudo_voigt" else None
    if asymmetry is not None and not -0.95 <= asymmetry <= 0.95:
        raise ValueError("asymmetry must be finite and lie in [-0.95, 0.95].")
    factor, d_factor_d_eta, d_factor_d_asym = _pseudo_voigt_fwhm_factor_and_derivatives(
        eta, asymmetry,
    )
    sigma = fwhm / factor
    sigma_params = (
        np.array([height, center, sigma, eta], dtype=float)
        if asymmetry is None
        else np.array([height, center, sigma, eta, asymmetry], dtype=float)
    )
    value, j_sigma = _pseudo_voigt_value_and_jacobian(
        coordinates, sigma_params, family=family,  # type: ignore[arg-type]
    )
    j_out = np.empty_like(j_sigma)
    j_out[..., :2] = j_sigma[..., :2]
    j_out[..., 2] = j_sigma[..., 2] / factor
    j_out[..., 3] = j_sigma[..., 3] + j_sigma[..., 2] * (-fwhm * d_factor_d_eta / (factor * factor))
    if asymmetry is not None:
        j_out[..., 4] = j_sigma[..., 4] + j_sigma[..., 2] * (
            -fwhm * d_factor_d_asym / (factor * factor)
        )
    return value, j_out


def evaluate_components(
    family: str, x: np.ndarray, flat_params: np.ndarray,
) -> np.ndarray:
    """Sum one or more same-family components in the registry parameter order."""
    size = len(parameter_names(family))
    parameters = np.asarray(flat_params, dtype=float)
    if parameters.ndim != 1 or parameters.size == 0 or parameters.size % size:
        raise ValueError("Composite parameters must contain complete component blocks.")
    result = np.zeros_like(np.asarray(x, dtype=float))
    for offset in range(0, parameters.size, size):
        result += evaluate(family, x, parameters[offset:offset + size])
    return result
