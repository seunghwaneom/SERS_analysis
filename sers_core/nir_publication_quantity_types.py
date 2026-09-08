from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

PublicationErrorReason = Literal[
    "empty_fit",
    "half_maximum_unavailable",
    "invalid_component",
    "invalid_support_bounds",
    "unsuccessful_fit",
]
UncertaintyKind = Literal["conditional_local", "unavailable"]
UncertaintyUnavailableReason = Literal[
    "no_components",
    "fit_failed",
    "invalid_covariance",
    "mismatched_covariance",
    "mismatched_parameter_order",
    "missing_covariance",
    "nonfinite_covariance",
    "rank_deficient_covariance",
]


class PublicationQuantityError(ValueError):
    """A typed failure to derive publication quantities."""

    reason: PublicationErrorReason
    detail: str

    def __init__(self, reason: PublicationErrorReason, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class PublicationComponent:
    center_cm1: float
    fwhm_cm1: float
    height: float
    area: float
    standard_errors: tuple[float, float, float, float] | None


@dataclass(frozen=True, slots=True)
class PublicationQuantities:
    components: tuple[PublicationComponent, ...]
    derived_covariance: np.ndarray | None
    uncertainty_kind: UncertaintyKind
    uncertainty_unavailable_reason: UncertaintyUnavailableReason | None

    def __post_init__(self) -> None:
        if self.derived_covariance is None:
            return
        covariance = np.array(
            self.derived_covariance,
            dtype=float,
            order="C",
            copy=True,
        )
        covariance.flags.writeable = False
        object.__setattr__(self, "derived_covariance", covariance)
