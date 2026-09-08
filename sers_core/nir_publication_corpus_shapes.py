"""Independent analytical truth, baseline, and noise definitions."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import voigt_profile

from .nir_publication_corpus_types import BaselineKind, Component, NoiseKind, PublicationCorpusError


_VOIGT_PEAK: Final = float(voigt_profile(0.0, 1.0, 1.0))
_VOIGT_HALF: Final = brentq(
    lambda value: float(voigt_profile(value, 1.0, 1.0))
    - _VOIGT_PEAK / 2.0,
    0.0,
    10.0,
)


@dataclass(frozen=True, slots=True)
class SpectrumSupport:
    center_cm1: float
    sampling_step_cm1: float
    half_span_cm1: float
    subpixel_offset_cm1: float

    def grid(self) -> NDArray[np.float64]:
        count = math.floor(self.half_span_cm1 / self.sampling_step_cm1)
        indices = np.arange(-count, count + 1, dtype=np.float64)
        return (
            self.center_cm1
            + self.subpixel_offset_cm1
            + indices * self.sampling_step_cm1
        )


@dataclass(frozen=True, slots=True)
class BaselineTruth:
    component: Component
    kind: BaselineKind
    half_span_cm1: float
    voltage_v: float = 0.0
    offset_coefficient: float = 0.0
    slope_coefficient: float = 0.0

    def values(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        z = (x - self.component.center_cm1) / self.half_span_cm1
        height = self.component.height
        match self.kind:
            case "linear":
                values = 20.0 + 0.5 * height * z
            case "quadratic":
                values = (
                    20.0
                    + 0.5 * height * z
                    + 0.35 * height * np.square(z)
                )
            case "exponential":
                values = 20.0 + height * np.expm1(0.7 * z)
            case "broad_hump":
                width = max(120.0, 6.0 * self.component.fwhm_cm1)
                values = 20.0 + 1.2 * height * np.exp(
                    -0.5
                    * np.square(
                        (
                            x
                            - self.component.center_cm1
                            - 2.0 * self.component.fwhm_cm1
                        )
                        / width
                    )
                )
            case unreachable:
                assert_never(unreachable)
        drift = self.voltage_v * (
            self.offset_coefficient + self.slope_coefficient * z
        )
        return np.asarray(values + drift, dtype=np.float64)

    def at(self, x: float) -> float:
        values = self.values(np.array([x], dtype=np.float64))
        return float(values[0])


@dataclass(frozen=True, slots=True)
class NoiseRequest:
    kind: NoiseKind
    noiseless: NDArray[np.float64]
    signal_at_primary: float


def component_curve(
    x: NDArray[np.float64],
    component: Component,
) -> NDArray[np.float64]:
    """Evaluate a height/FWHM-normalized component without fitter functions."""
    delta = x - component.center_cm1
    match component.shape:
        case "gaussian":
            unit = np.exp(
                -4.0
                * math.log(2.0)
                * np.square(delta / component.fwhm_cm1)
            )
        case "lorentzian":
            unit = 1.0 / (
                1.0 + 4.0 * np.square(delta / component.fwhm_cm1)
            )
        case "pearson_vii_m2":
            coefficient = 4.0 * (math.sqrt(2.0) - 1.0)
            unit = np.power(
                1.0
                + coefficient
                * np.square(delta / component.fwhm_cm1),
                -2.0,
            )
        case "exact_voigt":
            coordinate = delta * (2.0 * _VOIGT_HALF / component.fwhm_cm1)
            unit = voigt_profile(coordinate, 1.0, 1.0) / _VOIGT_PEAK
        case "split_exact_voigt":
            coordinate = np.where(
                delta < 0.0,
                delta * _VOIGT_HALF / (0.35 * component.fwhm_cm1),
                delta * _VOIGT_HALF / (0.65 * component.fwhm_cm1),
            )
            unit = voigt_profile(coordinate, 1.0, 1.0) / _VOIGT_PEAK
        case unreachable:
            assert_never(unreachable)
    return np.asarray(component.height * unit, dtype=np.float64)


def noise_curve(
    rng: np.random.Generator,
    request: NoiseRequest,
) -> NDArray[np.float64]:
    size = request.noiseless.size
    match request.kind:
        case "gaussian":
            values = rng.normal(0.0, 1.0, size)
        case "shot_plus_read":
            variance = (
                0.5
                + 0.5
                * np.maximum(request.noiseless, 0.0)
                / request.signal_at_primary
            )
            values = rng.normal(0.0, np.sqrt(variance), size)
        case "ar1_rho_0.4":
            innovation_scale = math.sqrt(1.0 - 0.4**2)
            innovations = rng.normal(0.0, innovation_scale, size)
            values = np.empty(size, dtype=np.float64)
            values[0] = rng.normal()
            for index in range(1, size):
                values[index] = (
                    0.4 * values[index - 1] + innovations[index]
                )
        case "sparse_outliers":
            values = rng.normal(0.0, 1.0, size)
            count = max(1, math.floor(0.005 * size))
            indices = rng.choice(size, count, replace=False)
            impulses = rng.choice(np.array([-8.0, 8.0]), count)
            values[indices] += impulses
        case unreachable:
            assert_never(unreachable)
    return np.asarray(values, dtype=np.float64)


def _voigt_unit(delta: float, component: Component) -> float:
    match component.shape:
        case "exact_voigt":
            coordinate = delta * (
                2.0 * _VOIGT_HALF / component.fwhm_cm1
            )
        case "split_exact_voigt":
            scale = 0.35 if delta < 0.0 else 0.65
            coordinate = (
                delta * _VOIGT_HALF / (scale * component.fwhm_cm1)
            )
        case "gaussian" | "lorentzian" | "pearson_vii_m2":
            raise PublicationCorpusError("A Voigt area requires a Voigt component.")
        case unreachable:
            assert_never(unreachable)
    return float(voigt_profile(coordinate, 1.0, 1.0) / _VOIGT_PEAK)


@lru_cache(maxsize=4096)
def continuous_area(
    component: Component,
    lower_cm1: float,
    upper_cm1: float,
) -> float:
    """Integrate a continuous component over the declared grid bounds."""
    left = lower_cm1 - component.center_cm1
    right = upper_cm1 - component.center_cm1
    width = component.fwhm_cm1
    match component.shape:
        case "gaussian":
            scale = width * math.sqrt(math.pi) / (
                4.0 * math.sqrt(math.log(2.0))
            )
            factor = 2.0 * math.sqrt(math.log(2.0)) / width
            unit_area = scale * (
                math.erf(factor * right) - math.erf(factor * left)
            )
        case "lorentzian":
            unit_area = width / 2.0 * (
                math.atan(2.0 * right / width)
                - math.atan(2.0 * left / width)
            )
        case "pearson_vii_m2":
            root = math.sqrt(4.0 * (math.sqrt(2.0) - 1.0))
            scale = width / root

            def primitive(delta: float) -> float:
                value = root * delta / width
                return scale * 0.5 * (
                    math.atan(value) + value / (1.0 + value**2)
                )

            unit_area = primitive(right) - primitive(left)
        case "exact_voigt" | "split_exact_voigt":
            unit_area = quad(
                lambda delta: _voigt_unit(delta, component),
                left,
                right,
                points=[0.0] if left < 0.0 < right else None,
                epsabs=1e-12,
                epsrel=1e-12,
            )[0]
        case unreachable:
            assert_never(unreachable)
    return component.height * unit_area
