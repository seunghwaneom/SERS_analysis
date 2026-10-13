"""Shared contract for the opt-in shared-shape relaxation sensitivity sidecar."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .background_sensitivity_types import RecordTrialResult

SHAPE_SENSITIVITY_SCHEMA = "sers-shape-sensitivity/v1"
SHAPE_SENSITIVITY_POLICY_VERSION = "shared-shape-relaxation-v1"

ShapeVariant = Literal["shared", "width_free", "asymmetry_free"]
ShapeTrialStatus = Literal["ok", "failed", "not_applicable"]


@dataclass(frozen=True, slots=True)
class ShapeSensitivitySpec:
    """Policy fixed before any result is seen; serialized verbatim."""

    variants: tuple[str, ...] = ("shared", "width_free", "asymmetry_free")
    component_counts: tuple[int, ...] = (1, 2)
    families: tuple[str, ...] = ("pseudo_voigt", "asymmetric_pseudo_voigt")
    delta_edges: tuple[float, float, float, float] = (-10.0, -2.0, 2.0, 10.0)
    delta_count_change_flag: float = 10.0
    center_change_cm1: float = 0.5
    height_relative_change: float = 0.25
    centroid_change_cm1: float = 0.5
    area_relative_change: float = 0.10
    minimum_signal_to_noise: float = 3.0
    nested_chi2_relative_tolerance: float = 1e-6
    minimum_starts: int = 4
    background_mode: str = "none"
    likelihood_interpretation: str = "conditional_on_frozen_preprocessing_and_noise"


@dataclass(frozen=True, slots=True)
class ShapeChoice:
    family: str
    component_count: int
    variant: str


@dataclass(frozen=True, slots=True)
class ComponentSlope:
    """OLS slope of one center-ordered component's center on voltage (cm-1/V)."""

    component_index: int
    slope_cm1_per_v: float | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ShapeTrial:
    """One (SPOT, family, K, variant) fit, including failures as rows."""

    region_id: str
    spot_id: str
    choice: ShapeChoice
    status: ShapeTrialStatus
    reason: str | None
    n_points: int
    k_total: int
    chi2: float | None
    neg2_log_likelihood: float | None
    repeat_convergence_confirmed: bool | None = None
    identity_ambiguous: bool = False
    winner_source: str | None = None
    records: tuple[RecordTrialResult, ...] = ()
    center_slopes: tuple[ComponentSlope, ...] = ()
    optimization: tuple[tuple[str, str], ...] = ()
