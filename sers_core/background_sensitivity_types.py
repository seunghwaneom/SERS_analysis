"""Shared contract for the opt-in residual background sensitivity sidecar."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BACKGROUND_SENSITIVITY_SCHEMA = "sers-background-sensitivity/v1"
BACKGROUND_SENSITIVITY_POLICY_VERSION = "residual-background-v1"

TrialStatus = Literal["ok", "failed", "invalid_background_design", "not_run"]


@dataclass(frozen=True, slots=True)
class SensitivitySpec:
    """Policy fixed before any result is seen; serialized verbatim."""

    background_modes: tuple[str, ...] = ("none", "constant", "linear")
    component_counts: tuple[int, ...] = (0, 1, 2)
    families: tuple[str, ...] = ("pseudo_voigt", "asymmetric_pseudo_voigt")
    delta_edges: tuple[float, float, float, float] = (-10.0, -2.0, 2.0, 10.0)
    delta_range_flag: float = 10.0
    center_change_cm1: float = 0.5
    height_relative_change: float = 0.25
    centroid_change_cm1: float = 0.5
    area_relative_change: float = 0.10
    minimum_signal_to_noise: float = 3.0
    coupling_scaled_condition: float = 1e6
    coupling_retained_sensitivity: float = 0.1
    background_z_rms: float = 1.0
    background_z_span: float = 2.0
    nested_chi2_relative_tolerance: float = 1e-6
    minimum_starts: int = 4
    likelihood_interpretation: str = "conditional_on_frozen_preprocessing_and_noise"


@dataclass(frozen=True, slots=True)
class SensitivityChoice:
    component_count: int
    family: str | None
    background_mode: str


@dataclass(frozen=True, slots=True)
class RecordTrialResult:
    """One record of one SPOT trial; component tuples are ordered by center."""

    record_id: str
    voltage: float | None
    noise_sigma: float
    n_points: int
    centers_cm1: tuple[float, ...] = ()
    heights: tuple[float, ...] = ()
    fwhm_cm1: tuple[float, ...] = ()
    background_b0: float | None = None
    background_b1_per_cm1: float | None = None
    background_z_offset: float | None = None
    background_z_span: float | None = None
    background_z_rms: float | None = None
    band_area: float | None = None
    band_centroid_cm1: float | None = None
    peak_max_over_sigma: float | None = None


@dataclass(frozen=True, slots=True)
class CouplingDiagnostics:
    rank_deficient: bool | None = None
    scaled_condition: float | None = None
    minimum_retained_sensitivity: float | None = None


@dataclass(frozen=True, slots=True)
class SpotTrial:
    """One (SPOT, model, background) fit, including failures as rows."""

    region_id: str
    spot_id: str
    choice: SensitivityChoice
    status: TrialStatus
    reason: str | None
    n_points: int
    k_peak_local: int
    k_peak_shared: int
    k_background: int
    chi2: float | None
    neg2_log_likelihood: float | None
    repeat_convergence_confirmed: bool | None = None
    identity_ambiguous: bool = False
    warning_codes: tuple[str, ...] = ()
    coupling: CouplingDiagnostics = field(default_factory=CouplingDiagnostics)
    records: tuple[RecordTrialResult, ...] = ()
    winner_source: str | None = None
    optimization: tuple[tuple[str, str], ...] = ()

    @property
    def k_total(self) -> int:
        return self.k_peak_local + self.k_peak_shared + self.k_background
