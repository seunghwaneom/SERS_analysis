"""Opt-in joint native-grid potential-response fitting.

The workflow deliberately lives apart from the existing CPA/window/calibration
pipeline.  It accepts groups prepared by ``potential_response_inputs`` and
fits only confirmed component identities on their native points.  Peak areas
are the only non-negative linear coefficients; backgrounds are unrestricted
and eliminated through the shared projected-NNLS seam.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from .models import OBSERVED_PROFILE_ID, observed_pseudo_voigt_unit_area
from .potential_response_types import (
    BandRole,
    PotentialResponseResult,
    PotentialResponseSettings,
    canonical_role,
)
from .spectral_projection import (
    _AR1Whitening,
    _native_gaps,
    _prepare_background,
    _PreparedBackground,
    ar1_logdet,
    project_sign_free_background_nnls,
    whiten_ar1,
)


class _BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class _Noise:
    rho: float
    sigma: float


@dataclass(slots=True)
class _Record:
    record_id: str
    voltage: float
    x: np.ndarray
    y: np.ndarray
    native_indices: np.ndarray
    metadata: dict[str, Any]
    timestamp: str | None


@dataclass(slots=True)
class _Candidate:
    objective: float
    vector: np.ndarray
    evidence: dict[str, Any]


def _safe(value: Any) -> Any:
    """Convert numerical objects to strict JSON values for local results."""
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_safe(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        result = float(value)
        return result if np.isfinite(result) else None
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"Unsupported result value: {type(value).__name__}")


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _cancel(cancel_check: Any) -> None:
    if cancel_check is not None:
        cancel_check()


def _normalise_group(
    group: Mapping[str, Any], settings: PotentialResponseSettings, cancel_check: Any
) -> tuple[str, dict[str, Any], list[_Record]]:
    if not isinstance(group, Mapping):
        raise TypeError("Each potential-response group must be a mapping")
    group_id = group.get("group_id")
    if not isinstance(group_id, str) or not group_id.strip():
        raise ValueError("Each group requires a non-empty group_id")
    identity = group.get("identity", {})
    if not isinstance(identity, Mapping):
        raise ValueError("group identity must be a mapping")
    records = group.get("records")
    if not isinstance(records, (list, tuple)) or not records:
        raise ValueError(f"{group_id}: records must be non-empty")
    normalised: list[_Record] = []
    seen: set[str] = set()
    for item in records:
        _cancel(cancel_check)
        record_id = _get(item, "record_id")
        if not isinstance(record_id, str) or not record_id.strip() or record_id in seen:
            raise ValueError(f"{group_id}: record IDs must be non-empty and unique")
        seen.add(record_id)
        voltage = _finite(_get(item, "voltage"), f"{record_id}.voltage")
        x = np.asarray(_get(item, "x"), dtype=float)
        y = np.asarray(_get(item, "y"), dtype=float)
        native = _get(item, "native_indices")
        if native is None:
            native = np.arange(len(x), dtype=int)
        native_indices = np.asarray(native)
        if (
            x.ndim != 1
            or y.ndim != 1
            or x.shape != y.shape
            or len(x) < settings.minimum_points
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(y))
            or not np.all(np.diff(x) > 0)
        ):
            raise ValueError(
                f"{record_id}: x and y must be finite matching ascending native arrays"
            )
        if native_indices.ndim != 1 or native_indices.shape != x.shape:
            raise ValueError(f"{record_id}: native_indices must match x")
        native_float = native_indices.astype(float)
        if (
            not np.all(np.isfinite(native_float))
            or np.any(native_float < 0)
            or not np.all(native_float == np.floor(native_float))
        ):
            raise ValueError(
                f"{record_id}: native_indices must contain finite integers"
            )
        native_differences = np.diff(native_float)
        if native_differences.size and (
            np.any(native_differences == 0.0)
            or not (
                np.all(native_differences > 0.0) or np.all(native_differences < 0.0)
            )
        ):
            raise ValueError(
                f"{record_id}: native_indices must be strictly monotone in acquisition order"
            )
        if np.any(x < settings.window_cm1[0]) or np.any(x > settings.window_cm1[1]):
            # Admission normally selects this exact range.  Refuse silently
            # dropping parent-provided samples because native-axis provenance
            # must remain explicit.
            raise ValueError(f"{record_id}: admitted x values exceed window_cm1")
        metadata = _get(item, "metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise ValueError(f"{record_id}: metadata must be a mapping")
        try:
            metadata = json.loads(json.dumps(dict(metadata), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{record_id}: metadata must be finite JSON") from exc
        timestamp = _get(item, "timestamp")
        if timestamp is not None and not isinstance(timestamp, str):
            raise ValueError(f"{record_id}: timestamp must be a string or None")
        normalised.append(
            _Record(
                record_id.strip(),
                voltage,
                x.copy(),
                y.copy(),
                native_indices.copy(),
                metadata,
                timestamp,
            )
        )
    return group_id.strip(), dict(identity), normalised


def _background_basis(
    settings: PotentialResponseSettings, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a normalized background and a quadrature-weighted B'' penalty."""
    lo, hi = settings.window_cm1
    midpoint = (lo + hi) / 2.0
    half_width = (hi - lo) / 2.0
    if settings.background in {"polynomial", "polynomial_cubic"}:
        values = np.asarray(x, dtype=float)
        z = (values - midpoint) / half_width
        basis = np.column_stack((np.ones_like(z), z, z * z, z * z * z))
        quadrature_grid = midpoint + half_width * np.asarray(
            (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
        )
        quadrature_weights = np.full(2, half_width, dtype=float)
        zg = (quadrature_grid - midpoint) / half_width
        derivatives = np.column_stack(
            (
                np.zeros(2, dtype=float),
                np.zeros(2, dtype=float),
                np.full(2, 2.0 / half_width**2),
                6.0 * zg / half_width**2,
            )
        )
        penalty = np.sqrt(quadrature_weights)[:, None] * derivatives
        if not np.all(np.isfinite(basis)) or not np.all(np.isfinite(penalty)):
            raise ValueError(
                "nonfinite polynomial background basis or curvature penalty"
            )
        return (
            basis,
            penalty,
            {
                "basis": "polynomial_cubic",
                "coordinate": "z=(x-midpoint_cm1)/half_width_cm1",
                "midpoint_cm1": midpoint,
                "half_width_cm1": half_width,
                "penalty_integral": "quadrature_sum weights * B''(x)^2",
                "penalty_quadrature_grid_cm1": quadrature_grid.tolist(),
                "penalty_quadrature_weights_cm1": quadrature_weights.tolist(),
                "differentiation_scaling": "second derivative with respect to cm^-1",
            },
        )
    interior = np.arange(lo + settings.knot_spacing_cm1, hi, settings.knot_spacing_cm1)
    knots = np.r_[[lo] * 4, interior, [hi] * 4]
    basis_count = len(knots) - 4
    values = np.asarray(x, dtype=float)
    basis_columns = []
    for index in range(basis_count):
        coefficient = np.zeros(basis_count, dtype=float)
        coefficient[index] = 1.0
        basis_columns.append(BSpline(knots, coefficient, 3, extrapolate=False)(values))
    basis = np.column_stack(basis_columns)
    breaks = np.unique(knots)
    quadrature_grid_parts: list[np.ndarray] = []
    quadrature_weight_parts: list[np.ndarray] = []
    for left, right in zip(breaks[:-1], breaks[1:]):
        half = (right - left) / 2.0
        middle = (right + left) / 2.0
        quadrature_grid_parts.append(
            middle + half * np.asarray((-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)))
        )
        quadrature_weight_parts.append(np.full(2, half, dtype=float))
    quadrature_grid = np.concatenate(quadrature_grid_parts)
    quadrature_weights = np.concatenate(quadrature_weight_parts)
    penalty_columns = []
    for index in range(basis_count):
        coefficient = np.zeros(basis_count, dtype=float)
        coefficient[index] = 1.0
        spline = BSpline(knots, coefficient, 3, extrapolate=False)
        penalty_columns.append(spline.derivative(2)(quadrature_grid))
    derivatives = np.column_stack(penalty_columns)
    penalty = np.sqrt(quadrature_weights)[:, None] * derivatives
    if not np.all(np.isfinite(basis)) or not np.all(np.isfinite(penalty)):
        raise ValueError(
            "nonfinite cubic B-spline background basis or curvature penalty"
        )
    return (
        basis,
        penalty,
        {
            "basis": "cubic_b_spline",
            "knots_cm1": knots.tolist(),
            "knot_spacing_cm1": settings.knot_spacing_cm1,
            "degree": 3,
            "penalty_integral": "quadrature_sum weights * B''(x)^2",
            "penalty_quadrature_grid_cm1": quadrature_grid.tolist(),
            "penalty_quadrature_weights_cm1": quadrature_weights.tolist(),
            "differentiation_scaling": "actual cm^-1 second derivative",
        },
    )


def _profile_for_role(
    x: np.ndarray,
    center: float,
    fwhm: float,
    role: BandRole,
    settings: PotentialResponseSettings,
    asymmetry: float,
    eta: float,
) -> np.ndarray:
    if role.width_mode.startswith("split"):
        return observed_pseudo_voigt_unit_area(
            x,
            center,
            fwhm,
            eta,
            asymmetry=asymmetry,
        )
    return observed_pseudo_voigt_unit_area(x, center, fwhm, eta)


class _ModelProblem:
    def __init__(
        self,
        model: str,
        records: list[_Record],
        settings: PotentialResponseSettings,
        reference: float,
        cancel_check: Any,
    ) -> None:
        self.model = model
        self.records = records
        self.s = settings
        self.reference = reference
        self.cancel_check = cancel_check
        self.u = np.asarray(
            [record.voltage - reference for record in records], dtype=float
        )
        self.roles = settings.bands
        self.role_ids = [role.role_id for role in self.roles]
        self.cc_indices = {
            role_id: self.role_ids.index(role_id)
            for role_id in ("CC_low", "CC_mid", "CC_high")
            if role_id in self.role_ids
        }
        self.has_cc = len(self.cc_indices) == 3
        self.parameters: list[tuple[str, float, float]] = []
        self.center_indexes: dict[int, tuple[int, int | None, int | None]] = {}
        self.center_free_indexes: dict[int, np.ndarray] = {}
        self.width_indexes: dict[int, tuple[int, int | None]] = {}
        self.asymmetry_indexes: dict[int, int | None] = {}
        self.eta_indexes: dict[int, int | None] = {}
        self._add_parameters()
        self.names = tuple(item[0] for item in self.parameters)
        self.bounds = np.asarray(
            [(item[1], item[2]) for item in self.parameters], dtype=float
        )
        self.span = np.maximum(self.bounds[:, 1] - self.bounds[:, 0], 1.0)
        self.background_info: dict[str, Any] | None = None
        self._basis_cache: dict[
            tuple[float, ...], tuple[np.ndarray, np.ndarray, dict[str, Any]]
        ] = {}
        self._native_gap_cache = [
            _native_gaps(record.native_indices) for record in records
        ]
        # One exact noise state per record bounds storage during rho profiling.
        # These are model-local invariants, never optimizer winners or starts.
        self._noise_cache: dict[
            int, tuple[tuple[str, str], _AR1Whitening, _PreparedBackground]
        ] = {}

    def _add(self, name: str, low: float, high: float) -> int:
        if not np.isfinite(low) or not np.isfinite(high) or low > high:
            raise ValueError(f"Invalid parameter bounds for {name}")
        self.parameters.append((name, float(low), float(high)))
        return len(self.parameters) - 1

    def _add_parameters(self) -> None:
        shared_pair_slope = high_slope = None
        if self.has_cc and self.model in {"S", "RS", "RS_W"}:
            shared_pair_slope = self._add(
                "m_A_slope_cm1_per_v", *self.s.slope_bounds_cm1_per_v
            )
            high_slope = self._add(
                "m_B_slope_cm1_per_v", *self.s.slope_bounds_cm1_per_v
            )
        unique_u, inverse = np.unique(self.u, return_inverse=True)
        for index, role in enumerate(self.roles):
            is_cc = role.role_id in self.cc_indices
            slope = q2 = None
            if not is_cc and role.center_mode == "free":
                free = [
                    self._add(
                        f"center_free_cm1:{role.candidate_id}:{u + self.reference:.17g}",
                        *role.bounds_cm1,
                    )
                    for u in unique_u
                ]
                self.center_free_indexes[index] = np.asarray(free, dtype=int)[inverse]
                ref = free[0]
            else:
                excursion = float(np.max(np.abs(self.u))) * max(
                    abs(v) for v in self.s.slope_bounds_cm1_per_v
                )
                if role.center_mode == "quadratic" and not is_cc:
                    excursion += float(np.max(self.u**2)) * max(
                        abs(v) for v in self.s.curvature_bounds_cm1_per_v2
                    )
                ref = self._add(
                    f"center_ref_cm1:{role.candidate_id}",
                    role.bounds_cm1[0] - excursion,
                    role.bounds_cm1[1] + excursion,
                )
                if is_cc and self.model != "E3":
                    slope = (
                        high_slope if role.role_id == "CC_high" else shared_pair_slope
                    )
                else:
                    slope = self._add(
                        f"slope_cm1_per_v:{role.candidate_id}",
                        *self.s.slope_bounds_cm1_per_v,
                    )
                    if role.center_mode == "quadratic" and not is_cc:
                        q2 = self._add(
                            f"curvature_q2_cm1_per_v2:{role.candidate_id}",
                            *self.s.curvature_bounds_cm1_per_v2,
                        )
            self.center_indexes[index] = (ref, slope, q2)
            width_ref = self._add(
                f"fwhm_ref_cm1:{role.candidate_id}", *self.s.fwhm_bounds_cm1
            )
            width_slope = None
            if (is_cc and self.model in {"R_W", "RS_W"}) or (
                not is_cc and role.width_mode in {"loglinear", "split_loglinear"}
            ):
                width_slope = self._add(
                    f"width_log_slope_per_v:{role.candidate_id}",
                    *self.s.width_slope_bounds_per_v,
                )
            self.width_indexes[index] = (width_ref, width_slope)
            self.asymmetry_indexes[index] = (
                self._add(f"asymmetry:{role.candidate_id}", *self.s.asymmetry_bounds)
                if self.s.fit_asymmetry and role.width_mode.startswith("split")
                else None
            )
            self.eta_indexes[index] = (
                self._add(f"eta:{role.candidate_id}", *self.s.eta_bounds)
                if self.s.fit_eta
                else None
            )
        self.p0_index = (
            self._add("p0", *self.s.q_bounds)
            if self.has_cc and self.model != "E3"
            else None
        )
        self.q0_index = (
            self._add("q0", *self.s.q_bounds)
            if self.has_cc and self.model != "E3"
            else None
        )
        self.beta_index = (
            self._add("beta_per_v", *self.s.slope_bounds_cm1_per_v)
            if self.has_cc and self.model in {"R", "RS", "R_W", "RS_W"}
            else None
        )

    def initial(self) -> np.ndarray:
        vector = np.asarray(
            [(lo + hi) / 2.0 for _, lo, hi in self.parameters], dtype=float
        )
        for index, role in enumerate(self.roles):
            ref, slope, q2 = self.center_indexes[index]
            vector[ref] = (role.bounds_cm1[0] + role.bounds_cm1[1]) / 2.0
            if slope is not None:
                vector[slope] = 0.0
            if q2 is not None:
                vector[q2] = 0.0
            width_ref, width_slope = self.width_indexes[index]
            vector[width_ref] = np.sqrt(np.prod(self.s.fwhm_bounds_cm1))
            if width_slope is not None:
                vector[width_slope] = 0.0
            asymmetry_index = self.asymmetry_indexes[index]
            if asymmetry_index is not None:
                vector[asymmetry_index] = self.s.asymmetry
            eta_index = self.eta_indexes[index]
            if eta_index is not None:
                vector[eta_index] = self.s.eta
        if self.p0_index is not None:
            vector[self.p0_index] = 0.0
        if self.q0_index is not None:
            vector[self.q0_index] = 0.0
        if self.beta_index is not None:
            vector[self.beta_index] = 0.0
        return np.clip(vector, self.bounds[:, 0], self.bounds[:, 1])

    def random_start(
        self, rng: np.random.Generator, index: int, warm: np.ndarray | None = None
    ) -> np.ndarray:
        if warm is not None:
            return np.asarray(warm, dtype=float).copy()
        vector = self.initial()
        if index:
            for role_index, role in enumerate(self.roles):
                center = rng.uniform(*role.bounds_cm1)
                vector[self.center_indexes[role_index][0]] = center
                if role_index in self.center_free_indexes:
                    vector[self.center_free_indexes[role_index]] = center
                vector[self.width_indexes[role_index][0]] = np.exp(
                    rng.uniform(*np.log(self.s.fwhm_bounds_cm1))
                )
                eta_index = self.eta_indexes[role_index]
                if eta_index is not None:
                    vector[eta_index] = rng.uniform(*self.s.eta_bounds)
            for parameter in (self.p0_index, self.q0_index):
                if parameter is not None:
                    vector[parameter] = rng.uniform(*self.s.q_bounds)
        return vector

    def centers_widths(
        self, vector: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        centers = np.empty((len(self.records), len(self.roles)), dtype=float)
        widths = np.empty_like(centers)
        asymmetries = np.empty_like(centers)
        for role_index, role in enumerate(self.roles):
            ref_index, slope_index, q2_index = self.center_indexes[role_index]
            center = np.full(len(self.records), vector[ref_index], dtype=float)
            if slope_index is not None:
                center += vector[slope_index] * self.u
            if q2_index is not None:
                center += vector[q2_index] * self.u * self.u
            free_indexes = self.center_free_indexes.get(role_index)
            if free_indexes is not None:
                center = vector[free_indexes].copy()
            width_index, width_slope_index = self.width_indexes[role_index]
            width = np.full(len(self.records), vector[width_index], dtype=float)
            if width_slope_index is not None:
                width *= np.exp(vector[width_slope_index] * self.u)
            asymmetry = np.zeros(len(self.records), dtype=float)
            if role.width_mode.startswith("split"):
                asymmetry[:] = self.s.asymmetry
                asymmetry_index = self.asymmetry_indexes[role_index]
                if asymmetry_index is not None:
                    asymmetry[:] = vector[asymmetry_index]
            centers[:, role_index] = center
            widths[:, role_index] = width
            asymmetries[:, role_index] = asymmetry
        return centers, widths, asymmetries

    def eta_values(self, vector: np.ndarray) -> np.ndarray:
        result = np.full((len(self.records), len(self.roles)), self.s.eta, dtype=float)
        for role_index in range(len(self.roles)):
            index = self.eta_indexes[role_index]
            if index is not None:
                result[:, role_index] = vector[index]
        return result

    def constraints(self, vector: np.ndarray) -> np.ndarray:
        centers, widths, _ = self.centers_widths(vector)
        values: list[float] = []
        for role_index, role in enumerate(self.roles):
            values.extend((centers[:, role_index] - role.bounds_cm1[0]).tolist())
            values.extend((role.bounds_cm1[1] - centers[:, role_index]).tolist())
            values.extend((widths[:, role_index] - self.s.fwhm_bounds_cm1[0]).tolist())
            values.extend((self.s.fwhm_bounds_cm1[1] - widths[:, role_index]).tolist())
        return np.asarray(values, dtype=float)

    def _basis(self, record: _Record) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        key = tuple(np.asarray(record.x, dtype=float).tolist())
        cached = self._basis_cache.get(key)
        if cached is None:
            cached = _background_basis(self.s, record.x)
            self._basis_cache[key] = cached
            if self.background_info is None:
                self.background_info = cached[2]
        return cached

    def _cc_weights(self, vector: np.ndarray, record_index: int) -> np.ndarray:
        if self.p0_index is None or self.q0_index is None:
            return np.ones(3, dtype=float)
        q_pair = float(expit(vector[self.q0_index]))
        beta = vector[self.beta_index] if self.beta_index is not None else 0.0
        p = float(expit(vector[self.p0_index] + beta * self.u[record_index]))
        return np.asarray((p * (1.0 - q_pair), p * q_pair, 1.0 - p), dtype=float)

    def evaluate(
        self, vector: np.ndarray, noise: _Noise, *, curves: bool = False
    ) -> dict[str, Any]:
        self._cancel()
        centers, widths, asymmetries = self.centers_widths(vector)
        etas = self.eta_values(vector)
        total_wrss = 0.0
        total_penalty = 0.0
        outputs: list[dict[str, Any]] = []
        for record_index, record in enumerate(self.records):
            self._cancel()
            profiles = np.column_stack(
                [
                    _profile_for_role(
                        record.x,
                        centers[record_index, role_index],
                        widths[record_index, role_index],
                        role,
                        self.s,
                        asymmetries[record_index, role_index],
                        etas[record_index, role_index],
                    )
                    for role_index, role in enumerate(self.roles)
                ]
            )
            background, penalty_matrix, basis_info = self._basis(record)
            noise_key = (float(noise.rho).hex(), float(noise.sigma).hex())
            cached = self._noise_cache.get(record_index)
            if cached is None or cached[0] != noise_key:
                whitening = _AR1Whitening.from_gaps(
                    self._native_gap_cache[record_index], noise.rho, noise.sigma
                )
                prepared = _prepare_background(
                    whitening.vector(record.y),
                    whitening.matrix(background),
                    penalty_matrix if self.s.baseline_penalty else None,
                    self.s.baseline_penalty,
                )
                self._noise_cache[record_index] = (noise_key, whitening, prepared)
            else:
                _, whitening, prepared = cached
            y_white = prepared.response
            profiles_white = whitening.matrix(profiles)
            background_white = prepared.background
            constrained_cc = self.has_cc and self.model != "E3"
            if constrained_cc:
                weights = self._cc_weights(vector, record_index)
                low = self.cc_indices["CC_low"]
                mid = self.cc_indices["CC_mid"]
                high = self.cc_indices["CC_high"]
                peak_columns = [
                    profiles_white[:, low] * weights[0]
                    + profiles_white[:, mid] * weights[1]
                    + profiles_white[:, high] * weights[2]
                ]
                other_indices = [
                    i for i in range(len(self.roles)) if i not in {low, mid, high}
                ]
                peak_columns.extend(profiles_white[:, i] for i in other_indices)
            else:
                weights = np.ones(3, dtype=float)
                other_indices = list(range(len(self.roles)))
                peak_columns = [profiles_white[:, i] for i in other_indices]
            peak_matrix = np.column_stack(peak_columns)
            projection = project_sign_free_background_nnls(
                peak_matrix,
                y_white,
                background=background_white,
                penalty_matrix=penalty_matrix if self.s.baseline_penalty else None,
                penalty=self.s.baseline_penalty,
                maxiter=300,
                include_background_coefficients=curves,
                _prepared=prepared,
            )
            full_residual = (
                projection.projected_response
                - projection.projected_columns @ projection.coefficients
            )
            data_residual = full_residual[: len(record.x)]
            penalty_residual = full_residual[len(record.x) :]
            wrss = float(data_residual @ data_residual)
            penalty_value = float(penalty_residual @ penalty_residual)
            total_wrss += wrss
            total_penalty += penalty_value
            area_values = np.zeros(len(self.roles), dtype=float)
            if constrained_cc:
                scale = float(projection.coefficients[0])
                low = self.cc_indices["CC_low"]
                mid = self.cc_indices["CC_mid"]
                high = self.cc_indices["CC_high"]
                area_values[[low, mid, high]] = scale * weights
                offset = 1
                for role_index in other_indices:
                    area_values[role_index] = projection.coefficients[offset]
                    offset += 1
            else:
                for coefficient_index, role_index in enumerate(other_indices):
                    area_values[role_index] = projection.coefficients[coefficient_index]
            if curves:
                baseline_coefficients = projection.background_coefficients
                if baseline_coefficients is None:
                    raise RuntimeError(
                        "sign-free background projection did not return coefficients"
                    )
                baseline = background @ baseline_coefficients
                components = profiles * area_values
                fitted = baseline + np.sum(components, axis=1)
                residual = record.y - fitted
                whitened_residual = whiten_ar1(
                    residual, record.native_indices, rho=noise.rho, sigma=noise.sigma
                )
                outputs.append(
                    {
                        "record_id": record.record_id,
                        "voltage": record.voltage,
                        "metadata": record.metadata,
                        "timestamp": record.timestamp,
                        "acquisition_order": record.metadata.get("acquisition_order"),
                        "x": record.x.copy(),
                        "y": record.y.copy(),
                        "native_indices": record.native_indices.copy(),
                        "baseline": baseline,
                        "components": components.T,
                        "fitted": fitted,
                        "residual": residual,
                        "whitened_residual": whitened_residual,
                        "penalty_residual": penalty_residual.copy(),
                        "centers_cm1": centers[record_index].copy(),
                        "fwhm_cm1": widths[record_index].copy(),
                        "areas": area_values,
                        "eta": etas[record_index].copy(),
                        "asymmetry": asymmetries[record_index].copy(),
                        "baseline_coefficients": baseline_coefficients,
                        "projection_coefficients": projection.coefficients.copy(),
                        "noise_sigma": np.full(len(record.x), noise.sigma),
                        "profile_id": OBSERVED_PROFILE_ID,
                        "basis_info": basis_info,
                    }
                )
        return {
            "objective": total_wrss + total_penalty,
            "wrss": total_wrss,
            "penalty": total_penalty,
            "records": outputs,
            "centers": centers,
            "widths": widths,
            "asymmetries": asymmetries,
        }

    def _cancel(self) -> None:
        _cancel(self.cancel_check)

    def _fixed(
        self, fixed_parameters: Mapping[str | int, Any] | None
    ) -> dict[int, float]:
        if fixed_parameters is None:
            return {}
        if not isinstance(fixed_parameters, Mapping):
            raise TypeError("fixed_parameters must be a mapping")
        result: dict[int, float] = {}
        for key, raw_value in fixed_parameters.items():
            if isinstance(key, (int, np.integer)) and not isinstance(
                key, (bool, np.bool_)
            ):
                index = int(key)
                if index < 0 or index >= len(self.names):
                    raise ValueError(f"Unknown fixed parameter index {key}")
            elif isinstance(key, str) and key in self.names:
                index = self.names.index(key)
            else:
                raise ValueError(f"Unknown fixed parameter {key!r}")
            value = _finite(raw_value, f"fixed parameter {key}")
            if value < self.bounds[index, 0] or value > self.bounds[index, 1]:
                raise ValueError(
                    f"Fixed parameter {key!r} lies outside declared bounds"
                )
            result[index] = value
        return result

    def solve(
        self, initial: np.ndarray, noise: _Noise, *, fixed_parameters=None, label=0
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        fixed = self._fixed(fixed_parameters)
        start = np.asarray(initial, dtype=float).copy()
        for index, value in fixed.items():
            start[index] = value
        free = np.array([i for i in range(len(start)) if i not in fixed], dtype=int)
        lower = self.bounds[:, 0]
        scale = self.bounds[:, 1] - lower

        def unpack(z):
            v = start.copy()
            v[free] = lower[free] + np.asarray(z) * scale[free]
            return v

        evaluations = 0
        best_vector = best_value = None

        def objective(z):
            nonlocal evaluations, best_vector, best_value
            self._cancel()
            if evaluations >= self.s.max_nfev:
                raise _BudgetExceeded("objective evaluation budget exhausted")
            evaluations += 1
            v = unpack(z)
            loss = float(self.evaluate(v, noise)["objective"])
            feasible = np.min(self.constraints(v), initial=np.inf) >= -1e-7
            if (
                feasible
                and np.isfinite(loss)
                and (best_value is None or loss < best_value)
            ):
                best_value, best_vector = loss, v.copy()
            return loss / sum(len(r.x) for r in self.records)

        success, status, message, iterations = False, None, "", 0
        try:
            z0 = (start[free] - lower[free]) / scale[free]
            if not len(free):
                objective(z0)
                success, message = (
                    best_vector is not None,
                    "all nonlinear parameters fixed",
                )
            else:
                result = minimize(
                    objective,
                    z0,
                    method="SLSQP",
                    bounds=[(0, 1)] * len(free),
                    constraints={
                        "type": "ineq",
                        "fun": lambda z: self.constraints(unpack(z)),
                    },
                    options={"maxiter": self.s.max_nfev, "ftol": 1e-10, "disp": False},
                )
                status, message, iterations = (
                    int(result.status),
                    str(result.message),
                    int(result.nit),
                )
                success = bool(result.success and best_vector is not None)
        except CancelledError:
            raise
        except (
            FloatingPointError,
            np.linalg.LinAlgError,
            RuntimeError,
            ValueError,
        ) as exc:
            message = f"{type(exc).__name__}: {exc}"
        evidence = {
            "start": label,
            "initial_vector": start,
            "final_vector": best_vector,
            "objective": best_value,
            "success": success,
            "optimizer_status": status,
            "optimizer_message": message,
            "nfev": evaluations,
            "iterations": iterations,
            "minimum_constraint": (
                float(np.min(self.constraints(best_vector)))
                if best_vector is not None
                else None
            ),
            "bound_flags": (
                self.bound_flags(best_vector, fixed) if best_vector is not None else []
            ),
            "fixed_parameters": {self.names[i]: v for i, v in fixed.items()},
            "jacobian_method": "SLSQP numerical finite differences on scaled nonlinear coordinates",
        }
        return evidence, best_vector

    def bound_flags(
        self, vector: np.ndarray, fixed: Mapping[int, float] | None = None
    ) -> list[str]:
        flags = []
        fixed = fixed or {}
        for index, name in enumerate(self.names):
            if index in fixed:
                continue
            if (
                min(
                    vector[index] - self.bounds[index, 0],
                    self.bounds[index, 1] - vector[index],
                )
                <= 1e-5 * self.span[index]
            ):
                flags.append(f"active_bound:{name}")
        if np.min(self.constraints(vector), initial=np.inf) <= 1e-6:
            flags.append("active_observed_constraint")
        return flags

    def parameter_map(self, vector: np.ndarray) -> dict[str, Any]:
        centers, widths, asymmetries = self.centers_widths(vector)
        etas = self.eta_values(vector)
        center_map: dict[str, Any] = {}
        width_map: dict[str, Any] = {}
        for role_index, role in enumerate(self.roles):
            ref_index, slope_index, q2_index = self.center_indexes[role_index]
            center_map[role.candidate_id] = {
                "role": role.role,
                "center_ref_cm1": (
                    None
                    if role_index in self.center_free_indexes
                    else float(vector[ref_index])
                ),
                "center_mode": role.center_mode,
                "free_centers_by_voltage": (
                    {
                        str(r.voltage): float(c)
                        for r, c in zip(self.records, centers[:, role_index])
                    }
                    if role_index in self.center_free_indexes
                    else None
                ),
                "slope_cm1_per_v": (
                    None
                    if role_index in self.center_free_indexes
                    else (
                        float(vector[slope_index]) if slope_index is not None else 0.0
                    )
                ),
                "curvature_q2_cm1_per_v2": (
                    float(vector[q2_index]) if q2_index is not None else 0.0
                ),
                "bounds_cm1": list(role.bounds_cm1),
                "free_center_cm1": (
                    centers[:, role_index].tolist()
                    if self.center_free_indexes.get(role_index) is not None
                    else None
                ),
            }
            width_index, width_slope_index = self.width_indexes[role_index]
            width_map[role.candidate_id] = {
                "fwhm_ref_cm1": float(vector[width_index]),
                "log_slope_per_v": (
                    float(vector[width_slope_index])
                    if width_slope_index is not None
                    else 0.0
                ),
                "width_mode": role.width_mode,
                "asymmetry": float(asymmetries[0, role_index]),
                "eta": float(etas[0, role_index]),
            }
        mapping: dict[str, Any] = {"centers": center_map, "widths": width_map}
        if self.has_cc and self.model != "E3":
            q0 = float(vector[self.q0_index]) if self.q0_index is not None else 0.0
            p0 = float(vector[self.p0_index]) if self.p0_index is not None else 0.0
            beta = (
                float(vector[self.beta_index]) if self.beta_index is not None else 0.0
            )
            mapping["cc"] = {
                "q0": q0,
                "q_pair": float(expit(q0)),
                "p0": p0,
                "beta_per_v": beta,
                "mA_slope_cm1_per_v": center_map[
                    self.roles[self.cc_indices["CC_low"]].candidate_id
                ]["slope_cm1_per_v"],
                "mB_slope_cm1_per_v": center_map[
                    self.roles[self.cc_indices["CC_high"]].candidate_id
                ]["slope_cm1_per_v"],
            }
        return mapping


def _estimate_noise(
    records: list[_Record],
    curves: list[dict[str, Any]],
    current: _Noise,
    settings: PotentialResponseSettings,
) -> _Noise:
    """Estimate sigma/rho from curves (compatibility helper).

    The production FGLS loop calls :func:`_profile_noise`, which refits the
    projected linear coefficients for every rho. This helper is retained for
    callers that already have a fixed residual and uses the exact stationary
    gapped likelihood rather than residual ratios.
    """
    residuals = [np.asarray(item.get("residual", []), dtype=float) for item in curves]
    if (
        len(residuals) != len(records)
        or not residuals
        or not all(residual.size for residual in residuals)
    ):
        raise ValueError("noise estimation requires one nonempty residual per record")
    if any(not np.all(np.isfinite(residual)) for residual in residuals):
        raise ValueError("noise estimation requires finite residuals")
    n = sum(residual.size for residual in residuals)

    def objective(rho: float) -> tuple[float, float]:
        squared = 0.0
        for record, residual in zip(records, residuals):
            whitened = whiten_ar1(residual, record.native_indices, rho=rho, sigma=1.0)
            squared += float(whitened @ whitened)
        variance = squared / n
        if not np.isfinite(variance) or variance <= 0.0:
            return np.inf, np.nan
        logdet = sum(
            ar1_logdet(record.native_indices, rho=rho, sigma=1.0) for record in records
        )
        return float(n * np.log(variance) + logdet), float(np.sqrt(variance))

    if settings.noise_model == "white":
        value, sigma = objective(0.0)
        if not np.isfinite(value) or not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("noise innovation variance is zero or nonfinite")
        return _Noise(0.0, sigma)
    optimum = minimize_scalar(
        lambda rho: objective(float(rho))[0],
        bounds=(-0.98, 0.98),
        method="bounded",
        options={"xatol": 1e-7},
    )
    value, sigma = objective(float(optimum.x))
    if (
        not optimum.success
        or not np.isfinite(value)
        or not np.isfinite(sigma)
        or sigma <= 0.0
    ):
        raise ValueError("AR likelihood noise optimization failed")
    return _Noise(float(optimum.x), sigma)


def _residual_vectors(problem, vector, noise):
    rows = problem.evaluate(vector, noise, curves=True)["records"]
    data = np.concatenate([row["whitened_residual"] for row in rows])
    penalty = np.concatenate([row["penalty_residual"] for row in rows])
    return data, np.r_[data, penalty]


def _profile_noise(
    problem: _ModelProblem,
    vector: np.ndarray,
    current: _Noise,
    settings: PotentialResponseSettings,
) -> tuple[_Noise, dict[str, Any]]:
    """Profile exact white/AR1 Gaussian noise for one nonlinear vector.

    Every AR rho trial re-evaluates the variable-projection objective, so the
    profiled likelihood is not based on invalid residual ratio heuristics.
    The projected background is penalized in physical units, so the fit must
    use the active FGLS sigma.  Its whitened RSS is converted back to physical
    RSS before profiling sigma; zero/nonfinite variance is an explicit
    failure.
    """
    n = sum(len(record.x) for record in problem.records)
    if n <= 0:
        raise ValueError("noise estimation requires observations")
    active_sigma = float(current.sigma)
    if not np.isfinite(active_sigma) or active_sigma <= 0.0:
        raise ValueError("noise sigma must be positive and finite for profiling")

    def at_rho(rho: float) -> tuple[float, dict[str, Any]]:
        state = _Noise(float(rho), active_sigma)
        try:
            evaluation = problem.evaluate(vector, state, curves=False)
        except (
            FloatingPointError,
            np.linalg.LinAlgError,
            RuntimeError,
            ValueError,
        ) as exc:
            return np.inf, {
                "rho": float(rho),
                "error": str(exc),
                "wrss_active_sigma": None,
            }
        wrss_active_sigma = float(evaluation.get("wrss", np.nan))
        if not np.isfinite(wrss_active_sigma) or wrss_active_sigma <= 0.0:
            return np.inf, {
                "rho": float(rho),
                "wrss_active_sigma": wrss_active_sigma,
            }
        physical_wrss = float(active_sigma * active_sigma * wrss_active_sigma)
        if not np.isfinite(physical_wrss) or physical_wrss <= 0.0:
            return np.inf, {
                "rho": float(rho),
                "wrss_active_sigma": wrss_active_sigma,
                "wrss_physical": physical_wrss,
            }
        logdet = float(
            sum(
                ar1_logdet(record.native_indices, rho=float(rho), sigma=1.0)
                for record in problem.records
            )
        )
        objective = float(n * np.log(physical_wrss / n) + logdet)
        return objective, {
            "rho": float(rho),
            "wrss_active_sigma": wrss_active_sigma,
            "wrss_physical": physical_wrss,
            "active_sigma": active_sigma,
            "logdet_unit_sigma": logdet,
            "profile_objective": objective,
        }

    if settings.noise_model == "white":
        value, details = at_rho(0.0)
        wrss_active_sigma = details.get("wrss_active_sigma")
        if (
            not np.isfinite(value)
            or not isinstance(wrss_active_sigma, (int, float))
            or not np.isfinite(wrss_active_sigma)
            or wrss_active_sigma <= 0.0
        ):
            raise ValueError("noise sigma is zero or nonfinite under white profile")
        physical_wrss = details.get("wrss_physical")
        if (
            not isinstance(physical_wrss, (int, float))
            or not np.isfinite(physical_wrss)
            or physical_wrss <= 0.0
        ):
            raise ValueError("noise sigma is zero or nonfinite under white profile")
        sigma = float(np.sqrt(physical_wrss / n))
        details.update(
            {"method": "profiled_white_exact_active_sigma_likelihood", "sigma": sigma}
        )
        return _Noise(0.0, sigma), details

    evaluations: list[dict[str, Any]] = []

    def objective(rho: float) -> float:
        value, details = at_rho(float(rho))
        evaluations.append(details)
        return value

    lower, upper = -0.98, 0.98
    lower_value = objective(lower)
    upper_value = objective(upper)
    try:
        optimum = minimize_scalar(
            objective,
            bounds=(lower, upper),
            method="bounded",
            options={
                "xatol": max(1e-7, settings.noise_tolerance / 10.0),
                "maxiter": max(20, settings.max_nfev // 10),
            },
        )
    except (FloatingPointError, np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
        raise ValueError(f"AR likelihood noise optimization failed: {exc}") from exc
    candidates = [(lower_value, lower), (upper_value, upper)]
    if np.isfinite(optimum.fun):
        candidates.append((float(optimum.fun), float(optimum.x)))
    finite = [(value, rho) for value, rho in candidates if np.isfinite(value)]
    if not finite:
        raise ValueError("noise sigma is zero or nonfinite under AR1 profile")
    profile_value, rho = min(finite, key=lambda item: item[0])
    _, details = at_rho(rho)
    physical_wrss = details.get("wrss_physical")
    if (
        not isinstance(physical_wrss, (int, float))
        or not np.isfinite(physical_wrss)
        or physical_wrss <= 0.0
    ):
        raise ValueError("noise sigma is zero or nonfinite under AR1 profile")
    sigma = float(np.sqrt(physical_wrss / n))
    details.update(
        {
            "method": "profiled_ar1_exact_gapped_stationary_likelihood",
            "rho": float(rho),
            "sigma": sigma,
            "profile_objective": profile_value,
            "rho_bounds": [lower, upper],
            "optimizer_status": int(optimum.status),
            "optimizer_message": str(optimum.message),
            "evaluations": evaluations,
        }
    )
    return _Noise(float(rho), sigma), details


def _covariance(problem, vector, noise, fixed_parameters):
    fixed = problem._fixed(fixed_parameters)
    if problem.bound_flags(vector, fixed):
        return None, {"status": "unavailable", "reason": "active_nonlinear_constraint"}
    rows = problem.evaluate(vector, noise, curves=True)["records"]
    if any(np.any(np.asarray(row["areas"]) <= 0) for row in rows):
        return None, {
            "status": "unavailable",
            "reason": "active_nonnegative_area_constraint",
        }
    free = [i for i in range(len(vector)) if i not in fixed]
    if not free:
        return None, {"status": "unavailable", "reason": "all_parameters_fixed"}
    data, augmented = _residual_vectors(problem, vector, noise)
    jd, ja = np.empty((len(data), len(free))), np.empty((len(augmented), len(free)))
    for column, index in enumerate(free):
        step = max(problem.span[index] * 1e-6, 1e-7)
        plus, minus = vector.copy(), vector.copy()
        plus[index] += step
        minus[index] -= step
        if (
            min(np.min(problem.constraints(plus)), np.min(problem.constraints(minus)))
            < 0
        ):
            return None, {
                "status": "unavailable",
                "reason": "finite_difference_constraint_guard",
            }
        dp, ap = _residual_vectors(problem, plus, noise)
        dm, am = _residual_vectors(problem, minus, noise)
        jd[:, column], ja[:, column] = (dp - dm) / (2 * step), (ap - am) / (2 * step)
    information = ja.T @ ja
    rank = int(np.linalg.matrix_rank(information))
    condition = float(np.linalg.cond(information))
    if rank != len(free) or not np.isfinite(condition) or condition > 1e14:
        return None, {
            "status": "unavailable",
            "reason": "rank_deficient_or_ill_conditioned",
            "rank": rank,
            "columns": len(free),
            "condition": condition,
        }
    inverse = np.linalg.inv(information)
    covariance = inverse @ (jd.T @ jd) @ inverse
    result = [[None for _ in vector] for _ in vector]
    for j, a in enumerate(free):
        for k, b in enumerate(free):
            result[a][b] = float(covariance[j, k])
    return result, {
        "status": "available",
        "rank": rank,
        "condition": condition,
        "scope": "local_model_conditional_penalized_sandwich_fixed_plugin_noise",
        "calibrated": False,
        "method": "central finite differences of whitened data and curvature residuals",
        "noise_uncertainty_included": False,
        "fixed_parameter_indices": sorted(fixed),
    }


def independent_jacobian_check(
    group: Mapping[str, Any],
    settings: PotentialResponseSettings,
    model: str,
    vector: Sequence[float],
    *,
    noise: tuple[float, float] = (0.0, 1.0),
    cancel_check: Any = None,
) -> dict[str, Any]:
    """Independent forward-vs-central numerical Jacobian check seam."""
    _, _, records = _normalise_group(group, settings, cancel_check)
    reference = (
        settings.u0
        if settings.u0 is not None
        else float(np.mean([item.voltage for item in records]))
    )
    problem = _ModelProblem(model, records, settings, reference, cancel_check)
    values = np.asarray(vector, dtype=float)
    if values.shape != (len(problem.names),):
        raise ValueError("vector does not match model parameter count")
    current_noise = _Noise(*noise)
    base = problem.evaluate(values, current_noise, curves=True)
    base_residual = np.concatenate(
        [item["whitened_residual"] for item in base["records"]]
    )
    errors = []
    for index in range(len(values)):
        step = max(problem.span[index] * 1e-5, 1e-6)
        plus = values.copy()
        minus = values.copy()
        plus[index] = min(problem.bounds[index, 1], values[index] + step)
        minus[index] = max(problem.bounds[index, 0], values[index] - step)
        plus_residual = np.concatenate(
            [
                item["whitened_residual"]
                for item in problem.evaluate(plus, current_noise, curves=True)[
                    "records"
                ]
            ]
        )
        minus_residual = np.concatenate(
            [
                item["whitened_residual"]
                for item in problem.evaluate(minus, current_noise, curves=True)[
                    "records"
                ]
            ]
        )
        central = (plus_residual - minus_residual) / (plus[index] - minus[index])
        forward = (plus_residual - base_residual) / (plus[index] - values[index])
        errors.append(float(np.max(np.abs(central - forward), initial=0.0)))
    return {
        "method": "independent central-vs-forward finite difference",
        "max_absolute_difference": max(errors, default=0.0),
        "parameter_errors": errors,
    }


def evaluate_parameter_trajectory(
    problem: _ModelProblem,
    vector: Sequence[float],
    voltages: Sequence[float],
) -> dict[str, Any]:
    """Evaluate fitted center/width/area-response trajectories on voltages.

    This seam is purely algebraic: it does not refit data and reports no
    mechanism or winner. The supplied voltages should be the measured values
    used by ``problem``; repeated values naturally share parameters.
    """
    if not isinstance(problem, _ModelProblem):
        raise TypeError("problem must be a _ModelProblem")
    values = np.asarray(vector, dtype=float)
    if values.shape != (len(problem.names),) or not np.all(np.isfinite(values)):
        raise ValueError("vector does not match finite model parameters")
    voltage_values = np.asarray(voltages, dtype=float)
    if voltage_values.ndim != 1 or not np.all(np.isfinite(voltage_values)):
        raise ValueError("voltages must be a finite vector")
    clone = copy(problem)
    clone.center_free_indexes = problem.center_free_indexes.copy()
    clone.u = voltage_values - problem.reference
    clone.records = [
        _Record(
            str(index),
            float(voltage),
            np.empty(0),
            np.empty(0),
            np.empty(0, dtype=int),
            {},
            None,
        )
        for index, voltage in enumerate(voltage_values)
    ]
    # Free-center parameters are defined only at measured potential values;
    # remap repeated/reordered requests to their original parameter indices and
    # refuse extrapolation rather than inventing a trajectory.
    original_voltages = np.asarray(
        [record.voltage for record in problem.records], dtype=float
    )
    for role_index, original_indices in problem.center_free_indexes.items():
        mapped: list[int] = []
        for voltage in voltage_values:
            matches = np.flatnonzero(original_voltages == voltage)
            if not matches.size:
                raise ValueError("free-center trajectory requires measured voltages")
            mapped.append(int(original_indices[int(matches[0])]))
        clone.center_free_indexes[role_index] = np.asarray(mapped, dtype=int)
    centers, widths, asymmetries = clone.centers_widths(values)
    etas = clone.eta_values(values)
    weights = (
        np.vstack(
            [clone._cc_weights(values, index) for index in range(len(voltage_values))]
        )
        if clone.has_cc and clone.model != "E3"
        else np.ones((len(voltage_values), 3), dtype=float)
    )
    return {
        "model_id": problem.model,
        "reference_voltage": float(problem.reference),
        "voltage": voltage_values.tolist(),
        "u": clone.u.tolist(),
        "centers_cm1": centers.tolist(),
        "fwhm_cm1": widths.tolist(),
        "eta": etas.tolist(),
        "asymmetry": asymmetries.tolist(),
        "cc_weights": weights.tolist(),
        "parameter_names": list(problem.names),
    }


def check_parameter_jacobian(
    group: Mapping[str, Any],
    settings: PotentialResponseSettings,
    model: str,
    vector: Sequence[float],
    *,
    noise: tuple[float, float] = (0.0, 1.0),
    cancel_check: Any = None,
) -> dict[str, Any]:
    """Independent finite-difference Jacobian check for a fitted model."""
    return independent_jacobian_check(
        group,
        settings,
        model,
        vector,
        noise=noise,
        cancel_check=cancel_check,
    )


def _fit_model(
    model: str,
    records: list[_Record],
    settings: PotentialResponseSettings,
    reference: float,
    cancel_check: Any,
    fixed_parameters: Mapping[str | int, Any] | None,
) -> dict[str, Any]:
    """Fit one model with deterministic starts and a final common noise state."""
    problem = _ModelProblem(model, records, settings, reference, cancel_check)
    sequence = np.random.SeedSequence(settings.seed).spawn(len(settings.models))
    rng = np.random.default_rng(sequence[settings.models.index(model)])
    start_vectors = [
        problem.random_start(rng, index) for index in range(settings.starts)
    ]
    current_vectors = [vector.copy() for vector in start_vectors]
    # Initial sigma is a unit scale; every start is subsequently solved again
    # under the profiled final sigma, so no start objective is cross-noise mixed.
    noise = _Noise(0.0, 1.0)
    attempts: list[dict[str, Any]] = []
    continuations: list[dict[str, Any]] = []
    noise_history: list[dict[str, Any]] = []
    current_candidates: list[_Candidate] = []
    noise_converged = False
    optimizer_converged = False
    noise_failure: str | None = None
    final_pass_done = False
    final_candidates: list[_Candidate] = []
    final_noise_details: dict[str, Any] | None = None

    def solve_all(
        vectors: list[np.ndarray],
        state: _Noise,
        iteration: int,
        *,
        final_pass: bool = False,
    ) -> tuple[list[np.ndarray], list[_Candidate]]:
        next_vectors: list[np.ndarray] = []
        candidates: list[_Candidate] = []
        for start_index, start in enumerate(vectors):
            _cancel(cancel_check)
            label: str | int = (
                start_index
                if iteration == 0 and not final_pass
                else f"continuation_{iteration}:{start_index}"
            )
            evidence, vector = problem.solve(
                start,
                state,
                fixed_parameters=fixed_parameters,
                label=label,
            )
            evidence["noise_iteration"] = iteration
            evidence["noise_rho"] = state.rho
            evidence["noise_sigma"] = state.sigma
            if final_pass:
                evidence["final_noise_pass"] = True
            if iteration == 0 and not final_pass:
                attempts.append(evidence)
            else:
                continuations.append(evidence)
            next_vectors.append(start.copy() if vector is None else vector.copy())
            objective_value = evidence.get("objective")
            if (
                vector is not None
                and isinstance(objective_value, (int, float))
                and np.isfinite(objective_value)
            ):
                candidates.append(
                    _Candidate(float(objective_value), vector.copy(), evidence)
                )
        candidates.sort(key=lambda candidate: candidate.objective)
        return next_vectors, candidates

    for noise_iteration in range(settings.noise_max_iterations):
        _cancel(cancel_check)
        current_vectors, current_candidates = solve_all(
            current_vectors,
            noise,
            noise_iteration,
        )
        if not current_candidates:
            noise_failure = "no_finite_start_solution"
            break
        winner_now = current_candidates[0]
        try:
            updated_noise, details = _profile_noise(
                problem, winner_now.vector, noise, settings
            )
        except (
            FloatingPointError,
            np.linalg.LinAlgError,
            RuntimeError,
            ValueError,
        ) as exc:
            noise_failure = str(exc)
            break
        delta = max(
            abs(updated_noise.rho - noise.rho),
            abs(updated_noise.sigma - noise.sigma) / max(noise.sigma, 1e-12),
        )
        noise_history.append(
            {
                "iteration": noise_iteration,
                "rho": noise.rho,
                "sigma": noise.sigma,
                "updated_rho": updated_noise.rho,
                "updated_sigma": updated_noise.sigma,
                "delta": delta,
                "profile": details,
            }
        )
        final_noise_details = details
        noise = updated_noise
        if delta <= settings.noise_tolerance:
            noise_converged = True
            # Always perform a fresh all-start solve under the final state,
            # including white-noise sigma changes and baseline penalties.
            current_vectors, final_candidates = solve_all(
                current_vectors,
                noise,
                noise_iteration + 1,
                final_pass=True,
            )
            final_pass_done = True
            break
    if not final_pass_done and noise_failure is None and current_candidates:
        # Max-iteration exhaustion still gets a common-noise final pass; it is
        # retained as not_converged rather than being reported as successful.
        current_vectors, final_candidates = solve_all(
            current_vectors,
            noise,
            settings.noise_max_iterations,
            final_pass=True,
        )
        final_pass_done = True
    if not final_candidates:
        failed_flags = ["no_finite_solution"]
        if noise_failure:
            failed_flags.append("noise_failure")
        result = {
            "model_id": model,
            "status": "failed",
            "flags": failed_flags,
            "parameters": {},
            "parameter_names": list(problem.names),
            "vector": None,
            "covariance": None,
            "covariance_diagnostics": {
                "status": "unavailable",
                "reason": "no_solution",
            },
            "starts": attempts,
            "continuations": continuations,
            "near_best": [],
            "records": [],
            "n_points": int(sum(len(item.x) for item in records)),
            "noise": {
                "model": settings.noise_model,
                "rho": noise.rho,
                "sigma": noise.sigma,
                "status": "failed",
                "converged": False,
                "history": noise_history,
                "failure": noise_failure,
            },
            "optimizer": {
                "status": "failed",
                "converged": False,
                "jacobian_method": "scipy SLSQP numerical finite differences in scaled unit-box coordinates",
            },
        }
        return _safe(result)

    final_candidates.sort(key=lambda candidate: candidate.objective)
    winner = final_candidates[0]
    winner_vector = winner.vector
    winner_evidence = winner.evidence
    optimizer_converged = bool(winner_evidence.get("success"))
    # Profile the selected final-pass winner.  If that state is not yet
    # consistent, refit every start under the updated noise and repeat a
    # bounded number of rounds.  The returned vector is always the one used
    # for the noise-state certificate below.
    consistency_deltas: list[float] = []
    for consistency_round in range(3):
        checked_noise, final_noise_details = _profile_noise(
            problem, winner_vector, noise, settings
        )
        final_delta = max(
            abs(checked_noise.rho - noise.rho),
            abs(checked_noise.sigma - noise.sigma) / max(noise.sigma, 1e-12),
        )
        consistency_deltas.append(final_delta)
        noise_history.append(
            {
                "iteration": f"final_consistency_check_{consistency_round}",
                "rho": noise.rho,
                "sigma": noise.sigma,
                "updated_rho": checked_noise.rho,
                "updated_sigma": checked_noise.sigma,
                "delta": final_delta,
                "profile": final_noise_details,
            }
        )
        if (
            final_delta <= settings.noise_tolerance
            or consistency_round == 2
        ):
            break
        noise = checked_noise
        current_vectors, checked_candidates = solve_all(
            current_vectors,
            noise,
            settings.noise_max_iterations + 1 + consistency_round,
            final_pass=True,
        )
        if not checked_candidates:
            raise RuntimeError("final noise-state refit produced no finite start")
        final_candidates = checked_candidates
        final_candidates.sort(key=lambda candidate: candidate.objective)
        winner = final_candidates[0]
        winner_vector = winner.vector
        winner_evidence = winner.evidence
    noise_converged = bool(
        noise_converged
        and consistency_deltas
        and consistency_deltas[-1] <= settings.noise_tolerance
    )
    optimizer_converged = bool(winner_evidence.get("success"))
    evaluation = problem.evaluate(winner_vector, noise, curves=True)
    objective = float(evaluation["objective"])
    flags = list(problem.bound_flags(winner_vector, problem._fixed(fixed_parameters)))
    if any(not bool(item.get("success")) for item in attempts):
        flags.append("failed_starts")
    if any(not bool(item.evidence.get("success")) for item in final_candidates):
        flags.append("failed_final_noise_starts")
    if not optimizer_converged:
        flags.append("optimizer_not_converged")
    if not noise_converged:
        flags.append("noise_not_converged")
    if noise_failure:
        flags.append("noise_failure")
    best_objective = winner.objective
    near_best = [
        candidate.evidence
        for candidate in final_candidates
        if candidate.objective - best_objective <= max(1e-9, abs(best_objective) * 1e-6)
    ]
    if (
        sum(
            candidate.objective - best_objective
            <= max(1e-6, abs(best_objective) * 1e-4)
            for candidate in final_candidates
        )
        < 2
    ):
        flags.append("multistart_basin_unverified")
    if abs(noise.rho) >= 0.9799:
        flags.append("noise_rho_boundary")
    if len(near_best) > 1:
        locations = np.stack(
            [
                problem.centers_widths(np.asarray(item["final_vector"]))[0]
                for item in near_best
            ]
        )
        if np.max(np.ptp(locations, axis=0)) > 1.0:
            flags.append("component_correspondence_unstable")
    if optimizer_converged and noise_converged:
        covariance, covariance_diagnostics = _covariance(
            problem, winner_vector, noise, fixed_parameters
        )
    else:
        covariance, covariance_diagnostics = None, {
            "status": "unavailable",
            "reason": "optimizer_or_noise_not_converged",
        }
    if covariance is None:
        flags.append("covariance_unavailable")
    n_points = int(sum(len(item.x) for item in records))
    n_linear = len(settings.bands) + problem._basis(records[0])[0].shape[1]
    if problem.has_cc and model != "E3":
        n_linear -= 2
    n_noise_parameters = 2 if settings.noise_model == "ar1" else 1
    n_parameters = (
        len(problem.names)
        - len(problem._fixed(fixed_parameters))
        + len(records) * n_linear
        + n_noise_parameters
    )
    logdet = float(
        sum(
            ar1_logdet(record.native_indices, rho=noise.rho, sigma=noise.sigma)
            for record in records
        )
    )
    neg2_log_likelihood = (
        objective
        - float(evaluation["penalty"])
        + logdet
        + n_points * np.log(2.0 * np.pi)
    )
    aicc = (
        None
        if n_points <= n_parameters + 1
        else neg2_log_likelihood
        + 2 * n_parameters
        + 2 * n_parameters * (n_parameters + 1) / (n_points - n_parameters - 1)
    )
    bic = neg2_log_likelihood + n_parameters * np.log(max(n_points, 1))
    status = "converged" if not flags else "qualified"
    result = {
        "model_id": model,
        "status": status,
        "flags": sorted(set(flags)),
        "found_solution": True,
        "parameters": {
            name: float(value) for name, value in zip(problem.names, winner_vector)
        },
        "parameter_names": list(problem.names),
        "vector": winner_vector.copy(),
        "covariance": covariance,
        "covariance_diagnostics": covariance_diagnostics,
        "parameter_map": problem.parameter_map(winner_vector),
        "starts": attempts,
        "continuations": continuations,
        "near_best": near_best,
        "final_start_solutions": [
            {"objective": c.objective, "vector": c.vector, "evidence": c.evidence}
            for c in final_candidates
        ],
        "execution_status": "completed",
        "interpretation_scope": "conditional",
        "identity_status": "unresolved",
        "information_criterion_scope": "nominal parameter count, penalized fit; not a scientific winner rule",
        "bounds": dict(zip(problem.names, problem.bounds)),
        "records": evaluation["records"],
        "n_points": n_points,
        "n_parameters": n_parameters,
        "wrss": evaluation["wrss"],
        "penalty": evaluation["penalty"],
        "objective": objective,
        "logdet": logdet,
        "neg2_log_likelihood": float(neg2_log_likelihood),
        "aicc": None if aicc is None else float(aicc),
        "bic": float(bic),
        "noise": {
            "model": settings.noise_model,
            "rho": noise.rho,
            "sigma": noise.sigma,
            "status": "converged" if noise_converged else "not_converged",
            "converged": noise_converged,
            "history": noise_history,
            "final_profile": final_noise_details,
            "stationary_first_variance": noise.sigma
            * noise.sigma
            / (1.0 - noise.rho * noise.rho),
        },
        "optimizer": {
            "status": "converged" if optimizer_converged else "not_converged",
            "converged": optimizer_converged,
            "jacobian_method": "scipy SLSQP numerical finite differences in scaled unit-box coordinates",
            "starts_requested": settings.starts,
            "starts_evaluated": len(attempts),
            "final_noise_starts": len(final_candidates),
            "continuations": len(continuations),
            "total_nfev": sum(item["nfev"] for item in attempts + continuations),
        },
        "background": {
            **(problem.background_info or {}),
            "method": settings.background,
            "curvature_penalty": settings.baseline_penalty,
        },
        "profile_id": OBSERVED_PROFILE_ID,
    }
    if model == "E3":
        result["width_freedom_comparison"] = {
            "reference_model": "RS_W",
            "matched": False,
            "unmatched_width_freedom": "E3 uses constant CC widths and independent record areas; RS_W permits potential-dependent CC width response.",
        }
    elif model == "RS_W":
        result["width_freedom_comparison"] = {
            "reference_model": "E3",
            "matched": False,
            "unmatched_width_freedom": "RS_W shares CC area redistribution and permits CC width response; E3 has independent record areas and constant CC widths.",
        }
    return _safe(result)


def _failed_model_output(
    model_id: str, reason: str, *, attempted: bool
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "status": "failed" if attempted else "not_attempted",
        "flags": ["model_exception" if attempted else "group_admission_failed"],
        "error": reason,
        "parameters": {},
        "parameter_names": [],
        "vector": None,
        "covariance": None,
        "covariance_diagnostics": {"status": "unavailable", "reason": reason},
        "optimizer": {
            "status": "failed" if attempted else "not_attempted",
            "converged": False,
        },
        "noise": {"status": "not_estimated", "converged": False},
        "starts": [],
        "continuations": [],
        "records": [],
    }


def fit_group(
    group: Mapping[str, Any],
    settings: PotentialResponseSettings,
    cancel_check: Any = None,
    fixed_parameters: Mapping[str | int, Any] | None = None,
) -> dict[str, Any]:
    """Fit every requested response model for one admitted group."""
    if not isinstance(settings, PotentialResponseSettings):
        raise TypeError("settings must be PotentialResponseSettings")
    _cancel(cancel_check)
    group_id, identity, records = _normalise_group(group, settings, cancel_check)
    # U0 (the trajectory coordinate origin) is controlled only by u0.  A
    # reference_record_id is retained as a diagnostics/registration identity;
    # it must never silently replace the declared numerical origin.
    voltages = np.unique([record.voltage for record in records])
    if len(voltages) < 2:
        raise ValueError(
            "potential-response slopes require at least two distinct applied potentials"
        )
    if (
        any(role.center_mode == "quadratic" for role in settings.bands)
        and len(voltages) < 3
    ):
        raise ValueError(
            "quadratic center requires at least three distinct applied potentials"
        )
    reference = settings.u0 if settings.u0 is not None else float(np.mean(voltages))
    reference_record_voltage = None
    if settings.reference_record_id is not None:
        for record in records:
            if record.record_id == settings.reference_record_id:
                reference_record_voltage = record.voltage
                break
    models: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    for model in settings.models:
        _cancel(cancel_check)
        try:
            models[model] = _fit_model(
                model, records, settings, reference, cancel_check, fixed_parameters
            )
            if not models[model].get("records"):
                failures.append(
                    {
                        "model_id": model,
                        "error": models[model].get("error", "no_finite_model_solution"),
                    }
                )
        except CancelledError:
            raise
        except Exception as exc:
            models[model] = _failed_model_output(
                model, f"{type(exc).__name__}: {exc}", attempted=True
            )
            failures.append(
                {"model_id": model, "error": f"{type(exc).__name__}: {exc}"}
            )
    return _safe(
        {
            "group_id": group_id,
            "identity": identity,
            "reference_voltage": reference,
            "u0": reference,
            "reference_voltage_scope": "parameter_origin_U0_not_plot_reference_Uref",
            "expected_record_ids": group.get(
                "expected_record_ids", [r.record_id for r in records]
            ),
            "exclusions": group.get("exclusions", []),
            "reference_record_id": settings.reference_record_id,
            "reference_record_voltage": reference_record_voltage,
            "record_ids": [record.record_id for record in records],
            "voltages": [record.voltage for record in records],
            "records": [
                {
                    "record_id": record.record_id,
                    "voltage": record.voltage,
                    "x": record.x.copy(),
                    "y": record.y.copy(),
                    "native_indices": record.native_indices.copy(),
                    "metadata": record.metadata,
                    "timestamp": record.timestamp,
                }
                for record in records
            ],
            "models": models,
            "failures": failures,
            # A group was admitted and every requested model has an explicit
            # status even when all numerical fits fail; admission completeness is
            # distinct from model success.
            "status": (
                "complete"
                if all(m.get("records") for m in models.values())
                else (
                    "partial"
                    if any(m.get("records") for m in models.values())
                    else "failed"
                )
            ),
            "n_expected": len(settings.models),
            "n_used": sum(bool(m.get("records")) for m in models.values()),
        }
    )


def _file_hash(path: Path) -> str | None:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def run_potential_response(
    records: Sequence[Any],
    settings: PotentialResponseSettings,
    cancel_check: Any = None,
) -> PotentialResponseResult:
    """Admit records, fit each group, and publish one detached result snapshot."""
    if not isinstance(settings, PotentialResponseSettings):
        raise TypeError("settings must be PotentialResponseSettings")
    _cancel(cancel_check)
    from .potential_response_inputs import admit_records

    groups, audit = admit_records(records, settings, cancel_check)
    _cancel(cancel_check)
    fitted_groups: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    # Preserve every source/window exclusion at the result top level; model
    # failures are separate from admission exclusions.
    exclusions: list[dict[str, Any]] = (
        list(audit.get("exclusions", [])) if isinstance(audit, Mapping) else []
    )
    for group in groups:
        _cancel(cancel_check)
        group_id = _get(group, "group_id", "unknown")
        try:
            fitted = fit_group(group, settings, cancel_check)
            fitted_groups.append(fitted)
            failures.extend(
                {"group_id": group_id, **item} for item in fitted.get("failures", [])
            )
            if fitted["status"] == "failed" and not fitted.get("failures"):
                failures.append({"group_id": group_id, "error": "all_models_failed"})
        except CancelledError:
            raise
        except Exception as exc:
            error = {"group_id": group_id, "error": f"{type(exc).__name__}: {exc}"}
            failures.append(error)
            fitted_groups.append(
                {
                    "group_id": group_id,
                    "identity": group.get("identity", {}),
                    "models": {
                        name: _failed_model_output(
                            name, error["error"], attempted=False
                        )
                        for name in settings.models
                    },
                    "records": group.get("records", []),
                    "status": "failed",
                    "record_ids": group.get("expected_record_ids", []),
                    "failures": [error],
                    "n_expected": len(settings.models),
                    "n_used": 0,
                }
            )
    try:
        input_module = __import__(
            "sers_core.potential_response_inputs", fromlist=["admit_records"]
        )
        input_path = Path(getattr(input_module, "__file__", ""))
    except (ImportError, TypeError):
        input_path = Path()
    code_files = {
        "potential_response.py": _file_hash(Path(__file__)),
        "potential_response_types.py": _file_hash(
            Path(__file__).with_name("potential_response_types.py")
        ),
        "spectral_projection.py": _file_hash(
            Path(__file__).with_name("spectral_projection.py")
        ),
        "models.py": _file_hash(Path(__file__).with_name("models.py")),
        "cc_mechanism.py": _file_hash(Path(__file__).with_name("cc_mechanism.py")),
        "potential_response_observables.py": _file_hash(
            Path(__file__).with_name("potential_response_observables.py")
        ),
    }
    if input_path:
        code_files["potential_response_inputs.py"] = _file_hash(input_path)
    payload: dict[str, Any] = {
        "schema_version": "sers-potential-response/v1",
        "status": (
            "complete"
            if fitted_groups and not failures and not exclusions
            else (
                "partial"
                if any(g.get("n_used", 0) for g in fitted_groups)
                else "fit_failed"
            )
        ),
        "execution_status": (
            "completed" if any(g.get("n_used", 0) for g in fitted_groups) else "failed"
        ),
        "currentness": "current",
        "interpretation_scope": "conditional",
        "calibration_status": "observed_profile_uncalibrated",
        "n_expected": len(groups),
        "n_used": sum(g.get("n_used", 0) > 0 for g in fitted_groups),
        "input_sha256": audit["input_sha256"],
        "settings": settings.to_dict(),
        "settings_sha256": settings.settings_hash,
        "input_audit": audit,
        "audit": audit,
        "groups": fitted_groups,
        "failures": failures,
        "exclusions": exclusions,
        "code_hashes": code_files,
        "provenance": {
            "settings_sha256": settings.settings_hash,
            "input_sha256": _get(audit, "input_sha256"),
            "code_file_sha256": code_files,
            "profile_id": OBSERVED_PROFILE_ID,
        },
    }
    _cancel(cancel_check)
    # Derived observables are a required part of a published result.  Import
    # locally to keep the solver importable without triggering the reporting
    # dependency, but do not silently omit enrichment when it is unavailable.
    from .potential_response_observables import enrich_result

    enriched = enrich_result(payload, settings)
    if enriched is not None:
        payload = enriched
    _cancel(cancel_check)
    return PotentialResponseResult(payload)


__all__ = [
    "fit_group",
    "run_potential_response",
    "independent_jacobian_check",
    "check_parameter_jacobian",
    "evaluate_parameter_trajectory",
]
