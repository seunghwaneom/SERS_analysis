from __future__ import annotations

from typing import TYPE_CHECKING, get_args

import numpy as np
from scipy.special import wofz
from .types import FitResult, ModelFamily, PeakComponentFit

if TYPE_CHECKING:
    from .nir_publication_quantity_types import PublicationQuantities


MODEL_FAMILIES: tuple[ModelFamily, ...] = get_args(ModelFamily)
FWHM_MODEL_FAMILIES = frozenset({"generalized_gaussian", "uniform_lorentzian"})
_COMPONENT_FIELDS = {
    "pseudo_voigt": ("height", "center_cm1", "sigma_cm1", "eta"),
    "asymmetric_pseudo_voigt": ("height", "center_cm1", "sigma_cm1", "eta", "asymmetry"),
    "generalized_gaussian": ("height", "center_cm1", "fwhm_cm1", "power"),
    "uniform_lorentzian": ("height", "center_cm1", "fwhm_cm1", "ratio"),
}
_SHAPE_DEFAULTS = {
    "pseudo_voigt": 0.5, "asymmetric_pseudo_voigt": 0.5,
    "generalized_gaussian": 4.0, "uniform_lorentzian": 2.0,
}
_SHAPE_BOUNDS = {
    "pseudo_voigt": (0.0, 1.0), "asymmetric_pseudo_voigt": (0.0, 1.0),
    "generalized_gaussian": (2.0, 8.0), "uniform_lorentzian": (0.0, 10.0),
}


def component_fields(family: ModelFamily) -> tuple[str, ...]:
    """Physical parameter names; new symmetric families use exact FWHM."""
    try:
        return _COMPONENT_FIELDS[family]
    except KeyError as exc:
        raise ValueError(f"Unsupported model family: {family!r}.") from exc


def shape_default(family: ModelFamily) -> float:
    return _SHAPE_DEFAULTS[family]


def shape_bounds(family: ModelFamily) -> tuple[float, float]:
    return _SHAPE_BOUNDS[family]


def component_parameters(component: PeakComponentFit, family: ModelFamily) -> np.ndarray:
    values = [getattr(component, name) for name in component_fields(family)]
    if any(value is None for value in values):
        raise ValueError(f"Missing {family} component parameter.")
    return np.asarray(values, dtype=float)


def evaluate_component(x: np.ndarray, component: PeakComponentFit, family: ModelFamily) -> np.ndarray:
    return composite_pseudo_voigt(
        x, component_parameters(component, family), family=family, component_count=1,
    )


def gaussian(x: np.ndarray, amp: float, cen: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-8)
    return amp * np.exp(-((x - cen) ** 2) / (2.0 * sigma**2))


def lorentzian(x: np.ndarray, amp: float, cen: float, gamma: float) -> np.ndarray:
    gamma = max(float(gamma), 1e-8)
    return amp * (gamma**2) / ((x - cen) ** 2 + gamma**2)


def voigt(x: np.ndarray, amp: float, cen: float, sigma: float, gamma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-8)
    gamma = max(float(gamma), 1e-8)
    z = ((x - cen) + 1j * gamma) / (sigma * np.sqrt(2.0))
    return amp * np.real(wofz(z)) / (sigma * np.sqrt(2.0 * np.pi))


def pseudo_voigt(x: np.ndarray, amp: float, cen: float, sigma: float, eta: float) -> np.ndarray:
    eta = float(np.clip(eta, 0.0, 1.0))
    return eta * lorentzian(x, amp, cen, sigma) + (1.0 - eta) * gaussian(x, amp, cen, sigma)


def _broad_profile_inputs(
    x: np.ndarray, height: float, center: float, fwhm: float, shape: float,
) -> tuple[np.ndarray, float, float, float, float]:
    """Validate the explicit height/FWHM contract of exploratory profiles."""
    values = np.asarray(x, dtype=float)
    height, center, fwhm, shape = map(float, (height, center, fwhm, shape))
    if not np.all(np.isfinite(values)) or not all(
        np.isfinite(value) for value in (height, center, fwhm, shape)
    ):
        raise ValueError("Peak coordinates and parameters must be finite.")
    if height < 0.0 or fwhm <= 0.0:
        raise ValueError("Peak height must be nonnegative and FWHM must be positive.")
    return values, height, center, fwhm, shape


def generalized_gaussian(
    x: np.ndarray, height: float, center: float, fwhm: float, power: float,
) -> np.ndarray:
    """Height-normalized generalized Gaussian with exact FWHM.

    ``power=2`` is a Gaussian; larger powers flatten the apex. ``center`` is
    the symmetric model maximum, not a fitted chemical-mode assignment.
    """
    values, height, center, fwhm, power = _broad_profile_inputs(
        x, height, center, fwhm, power,
    )
    if power < 2.0:
        raise ValueError("Generalized Gaussian power must be at least 2.")
    # Overflow in a remote tail correctly tends to zero intensity. It must
    # not become a non-finite model prediction or an optimizer warning.
    with np.errstate(over="ignore", under="ignore"):
        distance = np.abs(2.0 * (values - center) / fwhm)
        return height * np.exp(-np.log(2.0) * np.power(distance, power))


def uniform_lorentzian(
    x: np.ndarray, height: float, center: float, fwhm: float, ratio: float,
) -> np.ndarray:
    """Height-normalized uniform--Lorentzian convolution with exact FWHM.

    ``ratio`` is uniform half-width / Lorentzian HWHM. With half-width ``a``
    and HWHM ``g``, FWHM is ``2*sqrt(a*a + g*g)``. Ratio zero is exactly a
    Lorentzian. ``center`` is the symmetric model maximum; the infinite-
    support mean is undefined because the profile retains Lorentzian tails.
    """
    values, height, center, fwhm, ratio = _broad_profile_inputs(
        x, height, center, fwhm, ratio,
    )
    if ratio < 0.0:
        raise ValueError("Uniform--Lorentzian ratio must be nonnegative.")
    with np.errstate(over="ignore", under="ignore"):
        distance = 2.0 * (values - center) / fwhm
        if ratio == 0.0:
            return height / (1.0 + distance**2)
        hypotenuse = float(np.hypot(1.0, ratio))
        uniform_width = ratio / hypotenuse
        lorentzian_width = 1.0 / hypotenuse
        # atan2 is the positive arctangent difference on its correct branch;
        # subtracting two arctangents loses precision in the remote tails.
        angle = np.arctan2(
            2.0 * uniform_width * lorentzian_width,
            distance**2 + lorentzian_width**2 - uniform_width**2,
        )
        shape = angle / (2.0 * np.arctan(ratio))
        shape = np.where(values == center, 1.0, shape)
        return height * np.clip(shape, 0.0, 1.0)


def observed_pseudo_voigt_unit_area(
    x: np.ndarray,
    center_cm1: float,
    fwhm_cm1: float,
    eta: float,
    *,
    asymmetry: float = 0.0,
    fwhm_left_cm1: float | None = None,
    fwhm_right_cm1: float | None = None,
) -> np.ndarray:
    """Evaluate a unit-area observed pseudo-Voigt with common FWHM.

    This profile intentionally differs from :func:`pseudo_voigt`: its width
    is a common FWHM and its scale integrates to one on the full real axis.
    Optional split widths use the corresponding normalized half-profile on
    each side, so an asymmetric component still has unit full area.
    """
    x_values = np.asarray(x, dtype=float)
    center = float(center_cm1)
    fwhm = float(fwhm_cm1)
    eta_value = float(eta)
    if not np.isfinite(center) or not np.isfinite(fwhm) or fwhm <= 0.0:
        raise ValueError("center_cm1 must be finite and fwhm_cm1 must be positive")
    if not np.isfinite(eta_value) or not 0.0 <= eta_value <= 1.0:
        raise ValueError("eta must lie in [0, 1]")
    asym = float(asymmetry)
    if not np.isfinite(asym) or not -0.95 <= asym <= 0.95:
        raise ValueError("asymmetry must lie in [-0.95, 0.95]")
    left = fwhm if fwhm_left_cm1 is None else float(fwhm_left_cm1)
    right = fwhm if fwhm_right_cm1 is None else float(fwhm_right_cm1)
    if fwhm_left_cm1 is None and fwhm_right_cm1 is None and asym:
        left, right = fwhm * (1.0 - asym), fwhm * (1.0 + asym)
    if not np.isfinite(left) or not np.isfinite(right) or left <= 0.0 or right <= 0.0:
        raise ValueError("split FWHM values must be positive")
    if (fwhm_left_cm1 is not None or fwhm_right_cm1 is not None) and asym:
        raise ValueError("Specify either asymmetry or explicit split FWHM values, not both")

    delta = x_values - center

    def branch(width: float) -> np.ndarray:
        sigma = width / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        gamma = width / 2.0
        gaussian_unit = np.exp(-0.5 * (delta / sigma) ** 2) / (
            sigma * np.sqrt(2.0 * np.pi)
        )
        lorentzian_unit = gamma / (np.pi * (delta**2 + gamma**2))
        return (1.0 - eta_value) * gaussian_unit + eta_value * lorentzian_unit

    if left == right:
        return branch(left)
    left_values = branch(left)
    right_values = branch(right)
    # The left and right half-integrals are respectively ΓL/(ΓL+ΓR) and
    # ΓR/(ΓL+ΓR).  Multiplying each unit half-profile by 2Γside/sum makes the
    # apex continuous while preserving full area exactly. The resulting
    # observed FWHM is (ΓL+ΓR)/2.
    denominator = left + right
    left_scale = 2.0 * left / denominator
    right_scale = 2.0 * right / denominator
    return np.where(delta < 0.0, left_values * left_scale, right_values * right_scale)


def observed_unit_area_pseudo_voigt(
    x: np.ndarray,
    center_cm1: float,
    fwhm_cm1: float,
    eta: float,
    *,
    asymmetry: float = 0.0,
    fwhm_left_cm1: float | None = None,
    fwhm_right_cm1: float | None = None,
) -> np.ndarray:
    """Alias emphasizing the observed unit-area profile contract."""
    return observed_pseudo_voigt_unit_area(
        x,
        center_cm1,
        fwhm_cm1,
        eta,
        asymmetry=asymmetry,
        fwhm_left_cm1=fwhm_left_cm1,
        fwhm_right_cm1=fwhm_right_cm1,
    )


OBSERVED_PROFILE_ID = "observed_unit_area_common_fwhm_pseudo_voigt"


def asymmetric_pseudo_voigt(
    x: np.ndarray,
    amp: float,
    cen: float,
    sigma: float,
    eta: float,
    asymmetry: float,
) -> np.ndarray:
    """Pseudo-Voigt with a smooth left/right width asymmetry term.

    asymmetry > 0 broadens the right tail, asymmetry < 0 broadens the left tail.
    """
    eta = float(np.clip(eta, 0.0, 1.0))
    sigma = max(float(sigma), 1e-8)
    asym = float(np.clip(asymmetry, -0.95, 0.95))

    dx = np.asarray(x, dtype=float) - float(cen)
    transition = sigma
    local_sigma = sigma * (1.0 + asym * np.tanh(dx / transition))
    local_sigma = np.maximum(local_sigma, 1e-8)

    gaussian_part = amp * np.exp(-(dx**2) / (2.0 * local_sigma**2))
    lorentzian_part = amp * (local_sigma**2) / (dx**2 + local_sigma**2)
    return eta * lorentzian_part + (1.0 - eta) * gaussian_part


def _pseudo_voigt_value_and_jacobian(
    x: np.ndarray,
    parameters: np.ndarray,
    *,
    family: ModelFamily,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate broadcast component parameters and their exact first derivatives.

    ``parameters[..., :]`` follows the component parameter order. All leading
    dimensions broadcast with ``x``; the last returned dimension is parameter.
    At a clipping boundary the derivative is the interior, one-sided derivative,
    as required by the bounded optimizer. Outside a clipped interval it is zero.
    """
    if family in FWHM_MODEL_FAMILIES:
        return _fwhm_profile_value_and_jacobian(x, parameters, family=family)
    if family not in {"pseudo_voigt", "asymmetric_pseudo_voigt"}:
        raise ValueError(f"Unsupported model family: {family!r}.")
    values = np.asarray(parameters, dtype=float)
    size = 5 if family == "asymmetric_pseudo_voigt" else 4
    if values.shape[-1] != size:
        raise ValueError(f"{family} requires {size} component parameters.")
    height, center, raw_sigma, raw_eta = (values[..., index] for index in range(4))
    sigma = np.maximum(raw_sigma, 1e-8)
    eta = np.clip(raw_eta, 0.0, 1.0)
    dx = np.asarray(x, dtype=float) - center
    if size == 5:
        raw_asymmetry = values[..., 4]
        asymmetry = np.clip(raw_asymmetry, -0.95, 0.95)
        u = dx / sigma
        transition = np.tanh(u)
        transition_derivative = 1.0 - transition**2
        width_factor = 1.0 + asymmetry * transition
        raw_width = sigma * width_factor
        width = np.maximum(raw_width, 1e-8)
        width_active = raw_width >= 1e-8
        width_center = -asymmetry * transition_derivative * width_active
        width_sigma = (
            width_factor - asymmetry * u * transition_derivative
        ) * width_active * (raw_sigma >= 1e-8)
        width_asymmetry = (
            sigma * transition * width_active * (np.abs(raw_asymmetry) <= 0.95)
        )
    else:
        width = sigma
        width_center = 0.0
        width_sigma = raw_sigma >= 1e-8
    ratio = dx / width
    gaussian_part = np.exp(-0.5 * ratio**2)
    lorentzian_part = 1.0 / (1.0 + ratio**2)
    shape = eta * lorentzian_part + (1.0 - eta) * gaussian_part
    shape_derivative = (
        -2.0 * eta * ratio * lorentzian_part**2
        - (1.0 - eta) * ratio * gaussian_part
    )
    height_derivative = np.broadcast_to(shape, np.broadcast_shapes(shape.shape, height.shape))
    derivative_scale = height * shape_derivative / width
    derivatives = [
        height_derivative,
        derivative_scale * (-1.0 - ratio * width_center),
        -derivative_scale * ratio * width_sigma,
        height * (lorentzian_part - gaussian_part) * ((raw_eta >= 0.0) & (raw_eta <= 1.0)),
    ]
    if size == 5:
        derivatives.append(-derivative_scale * ratio * width_asymmetry)
    return height * shape, np.stack(np.broadcast_arrays(*derivatives), axis=-1)


def _fwhm_profile_value_and_jacobian(
    x: np.ndarray, parameters: np.ndarray, *, family: ModelFamily,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact first derivatives in height, center, FWHM and shape coordinates."""
    values = np.asarray(parameters, dtype=float)
    if values.shape[-1] != 4:
        raise ValueError(f"{family} requires four component parameters.")
    height, center, width, shape_parameter = (values[..., index] for index in range(4))
    distance = 2.0 * (np.asarray(x, dtype=float) - center) / width
    if family == "generalized_gaussian":
        absolute = np.abs(distance)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            exponent = np.log(2.0) * absolute**shape_parameter
            shape = np.exp(-exponent)
            weighted = np.nan_to_num(exponent * shape, nan=0.0)
            distance_derivative = np.divide(
                -shape_parameter * weighted, distance,
                out=np.zeros_like(weighted), where=distance != 0.0,
            )
            shape_derivative = np.where(absolute > 0.0, -weighted * np.log(absolute), 0.0)
            shape_derivative = np.nan_to_num(shape_derivative, nan=0.0)
    elif family == "uniform_lorentzian":
        ratio = shape_parameter
        squared = distance**2
        denominator = 1.0 + ratio**2
        numerator = 2.0 * ratio / denominator
        real = squared + (1.0 - ratio**2) / denominator
        angle = np.arctan2(numerator, real)
        normalization = 2.0 * np.arctan(ratio)
        small = ratio < 1e-4
        safe_normalization = np.where(small, 1.0, normalization)
        norm_squared = real**2 + numerator**2
        shape = angle / safe_normalization
        distance_derivative = -2.0 * distance * numerator / norm_squared / safe_normalization
        angle_derivative = (
            real * 2.0 * (1.0 - ratio**2) + numerator * 4.0 * ratio
        ) / denominator**2 / norm_squared
        shape_derivative = (
            angle_derivative * normalization - angle * 2.0 / denominator
        ) / safe_normalization**2
        # The even Taylor limit avoids cancellation of two O(ratio) terms.
        # The omitted term is O(ratio**4); the FWHM remains fixed.
        correction = (2.0 / 3.0) * squared * (1.0 - squared) / (1.0 + squared)**3
        correction_derivative = (
            (4.0 / 3.0) * distance * (1.0 - 4.0 * squared + squared**2)
            / (1.0 + squared)**4
        )
        shape = np.where(small, 1.0 / (1.0 + squared) + ratio**2 * correction, shape)
        distance_derivative = np.where(
            small, -2.0 * distance / (1.0 + squared)**2 + ratio**2 * correction_derivative,
            distance_derivative,
        )
        shape_derivative = np.where(small, 2.0 * ratio * correction, shape_derivative)
    else:
        raise ValueError(f"Unsupported FWHM model family: {family!r}.")
    derivatives = (
        shape, -2.0 * height * distance_derivative / width,
        -height * distance * distance_derivative / width, height * shape_derivative,
    )
    return height * shape, np.stack(np.broadcast_arrays(*derivatives), axis=-1)


def component_parameter_names(
    family: ModelFamily,
    component_count: int,
) -> tuple[str, ...]:
    fields = component_fields(family)
    if type(component_count) is not int or component_count < 1:
        raise ValueError("component_count must be a positive integer.")

    names: list[str] = []
    for index in range(component_count):
        prefix = f"component_{index}"
        names.extend(f"{prefix}.{name}" for name in fields)
    return tuple(names)


def composite_pseudo_voigt(
    x: np.ndarray,
    parameters: np.ndarray,
    *,
    family: ModelFamily,
    component_count: int,
) -> np.ndarray:
    names = component_parameter_names(family, component_count)
    values = np.asarray(parameters, dtype=float)
    if values.ndim != 1 or values.size != len(names):
        raise ValueError(
            f"{family} with {component_count} component(s) requires "
            f"{len(names)} parameters."
        )

    x_values = np.asarray(x, dtype=float)
    block_size = 5 if family == "asymmetric_pseudo_voigt" else 4
    result = np.zeros_like(x_values, dtype=float)
    for index in range(component_count):
        offset = index * block_size
        if family == "asymmetric_pseudo_voigt":
            result += asymmetric_pseudo_voigt(
                x_values,
                values[offset],
                values[offset + 1],
                values[offset + 2],
                values[offset + 3],
                values[offset + 4],
            )
        elif family == "generalized_gaussian":
            result += generalized_gaussian(x_values, *values[offset:offset + block_size])
        elif family == "uniform_lorentzian":
            result += uniform_lorentzian(x_values, *values[offset:offset + block_size])
        else:
            result += pseudo_voigt(
                x_values,
                values[offset],
                values[offset + 1],
                values[offset + 2],
                values[offset + 3],
            )
    return result


def publication_quantities(
    fit_result: FitResult,
    support_bounds: tuple[float, float],
) -> PublicationQuantities:
    """Return fixed-support publication quantities for a fitted model."""
    from .nir_publication_quantities import publication_quantities as project

    return project(fit_result, support_bounds)
