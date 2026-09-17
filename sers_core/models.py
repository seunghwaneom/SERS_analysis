from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.special import wofz
from .types import FitResult, ModelFamily

if TYPE_CHECKING:
    from .nir_publication_quantity_types import PublicationQuantities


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

    def branch(width: float) -> tuple[np.ndarray, float]:
        sigma = width / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        gamma = width / 2.0
        gaussian_unit = np.exp(-0.5 * (delta / sigma) ** 2) / (
            sigma * np.sqrt(2.0 * np.pi)
        )
        lorentzian_unit = gamma / (np.pi * (delta**2 + gamma**2))
        value = (1.0 - eta_value) * gaussian_unit + eta_value * lorentzian_unit
        apex = (1.0 - eta_value) / (sigma * np.sqrt(2.0 * np.pi)) + eta_value / (np.pi * gamma)
        return value, apex

    if left == right:
        return branch(left)[0]
    left_values, left_apex = branch(left)
    right_values, right_apex = branch(right)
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


def component_parameter_names(
    family: ModelFamily,
    component_count: int,
) -> tuple[str, ...]:
    if family not in {"pseudo_voigt", "asymmetric_pseudo_voigt"}:
        raise ValueError(f"Unsupported model family: {family!r}.")
    if type(component_count) is not int or component_count < 1:
        raise ValueError("component_count must be a positive integer.")

    names: list[str] = []
    for index in range(component_count):
        prefix = f"component_{index}"
        names.extend(
            (
                f"{prefix}.height",
                f"{prefix}.center_cm1",
                f"{prefix}.sigma_cm1",
                f"{prefix}.eta",
            )
        )
        if family == "asymmetric_pseudo_voigt":
            names.append(f"{prefix}.asymmetry")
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
