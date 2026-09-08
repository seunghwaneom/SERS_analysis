from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from typing import Callable

import numpy as np
from scipy.stats import chi2

from .publication_estimands import SlopeEstimator


def _digest(payload: dict) -> str:
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _vector(values, name: str, size: int | None = None) -> tuple[float, ...]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.all(np.isfinite(array)) or (size is not None and len(array) != size):
        raise ValueError(f"{name} must be a finite vector in record order.")
    return tuple(float(value) for value in array)


@dataclass(frozen=True, slots=True)
class TrendInput:
    record_ids: tuple[str, ...]
    potentials_v: tuple[float, ...]
    centers_cm1: tuple[float, ...]
    covariance_cm2: tuple[tuple[float, ...], ...] | None
    center_definition: str
    mask: tuple[bool, ...] = ()
    covariance_source: str | None = None

    def __post_init__(self) -> None:
        ids = tuple(self.record_ids)
        if not ids or any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("Unique nonempty record_ids are required.")
        object.__setattr__(self, "record_ids", ids)
        for name in ("potentials_v", "centers_cm1"):
            object.__setattr__(self, name, _vector(getattr(self, name), name, len(ids)))
        if not isinstance(self.center_definition, str) or not self.center_definition:
            raise ValueError("An explicit center_definition is required.")
        mask = tuple(self.mask) if len(self.mask) else (True,) * len(ids)
        if len(mask) != len(ids) or any(type(value) is not bool for value in mask):
            raise ValueError("mask must contain a boolean for every record.")
        object.__setattr__(self, "mask", mask)
        if self.covariance_source is not None and (not isinstance(self.covariance_source, str) or not self.covariance_source):
            raise ValueError("covariance_source must be a nonempty source or unknown.")
        if self.covariance_cm2 is None and self.covariance_source is not None:
            raise ValueError("Absent covariance cannot claim a source.")
        if self.covariance_cm2 is not None:
            covariance = np.asarray(self.covariance_cm2, dtype=float)
            if covariance.shape != (len(ids), len(ids)) or not np.all(np.isfinite(covariance)):
                raise ValueError("covariance_cm2 must be finite and match the ordered records.")
            if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0):
                raise ValueError("covariance_cm2 must be symmetric.")
            object.__setattr__(self, "covariance_cm2", tuple(tuple(float(v) for v in row) for row in covariance))

    @property
    def active_indices(self) -> np.ndarray:
        return np.flatnonzero(self.mask)

    def subset(self, record_ids: tuple[str, ...]) -> TrendInput:
        indices = [self.record_ids.index(record) for record in record_ids]
        covariance = None if self.covariance_cm2 is None else np.asarray(self.covariance_cm2)[np.ix_(indices, indices)]
        return TrendInput(record_ids, tuple(self.potentials_v[i] for i in indices),
                          tuple(self.centers_cm1[i] for i in indices), covariance, self.center_definition,
                          tuple(self.mask[i] for i in indices), self.covariance_source)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def input_id(self) -> str:
        return _digest({"schema": "sers-trend-input/v1", **self.to_dict()})

    @property
    def covariance_id(self) -> str | None:
        return None if self.covariance_cm2 is None else _digest({
            "schema": "sers-ordered-center-covariance/v1", "record_ids": self.record_ids,
            "values": self.covariance_cm2, "units": "cm^-2", "source": self.covariance_source,
        })


@dataclass(frozen=True, slots=True)
class TrendProjection:
    estimator_kind: str
    slope_cm1_v: float | None = None
    standard_error_cm1_v: float | None = None
    linear_map: tuple[float, ...] = ()
    predicted_centers_cm1: tuple[float | None, ...] = ()
    residuals_cm1: tuple[float | None, ...] = ()
    residual_q: float | None = None
    residual_df: int | None = None
    residual_p_value: float | None = None
    rmse_cm1: float | None = None
    unavailable_reason: str | None = None
    uncertainty_unavailable_reason: str | None = None
    uncertainty_kind: str = "none"
    quantity_kind: str = "design_projection"
    target_id: str | None = None
    estimator_id: str | None = None
    conditioning: tuple[str, ...] = ()
    reduced_chi_square: float | None = None
    center_input_id: str | None = None
    covariance_id: str | None = None
    covariance_source: str | None = None
    projection_id: str | None = None
    estimate_id: str | None = None
    identity_unavailable_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class QuadraticDiagnostic:
    curvature_cm1_v2: float | None = None
    local_derivative_cm1_v: float | None = None
    reference_potential_v: float | None = None
    residual_q: float | None = None
    residual_df: int | None = None
    rmse_cm1: float | None = None
    improvement_q: float | None = None
    improvement_p_value: float | None = None
    unavailable_reason: str | None = None
    derivative_unavailable_reason: str | None = None
    derivative_quantity_kind: str = "local_derivative"
    curvature_quantity_kind: str = "quadratic_coefficient"
    saturated: bool = False
    interpretation: str = "conditional_quadratic_challenger"


@dataclass(frozen=True, slots=True)
class LovoDiagnostic:
    scope: str
    removed_potential_v: float
    removed_record_ids: tuple[str, ...]
    retained_record_ids: tuple[str, ...]
    projection: TrendProjection | None
    delta_slope_cm1_v: float | None
    unavailable_reason: str | None = None
    baseline_projection_id: str | None = None


@dataclass(frozen=True, slots=True)
class DriftSensitivity:
    perfectly_confounded: bool
    sweep_rate_v_s: float | None
    drift_rate_cm1_s: float | None
    projected_drift_cm1_v: float | None
    confounded_bias_cm1_v: float | None
    unavailable_reason: str | None = None


@dataclass(frozen=True, slots=True)
class TrendDiagnostics:
    series: TrendInput
    native: TrendProjection
    fixed_target: TrendProjection | None
    quadratic: QuadraticDiagnostic
    conditional_lovo: tuple[LovoDiagnostic, ...]
    full_pipeline_lovo: tuple[LovoDiagnostic, ...]
    linear_trend_adequacy: str
    potential_effect_attribution: str
    adequacy_alpha: float | None
    calibration_slope_shift_cm1_v: float | None
    drift_sensitivity: DriftSensitivity | None
    full_pipeline_lovo_unavailable_reason: str | None
    schema: str = "sers-trend-diagnostics/v1"

    def to_dict(self) -> dict:
        return asdict(self)


def _whitening(data: TrendInput) -> tuple[np.ndarray | None, str | None]:
    if data.covariance_cm2 is None:
        return None, "center_covariance_unavailable"
    covariance = np.asarray(data.covariance_cm2)[np.ix_(data.active_indices, data.active_indices)]
    try:
        scale = float(np.max(np.abs(covariance)))
        if not scale > 0 or np.linalg.cond(covariance / scale) > 1e12:
            return None, "center_covariance_singular_or_ill_conditioned"
        factor = np.linalg.cholesky(covariance / scale)
        return np.linalg.solve(factor, np.eye(len(factor))) / np.sqrt(scale), None
    except np.linalg.LinAlgError:
        return None, "center_covariance_not_positive_definite"


def _fit(data: TrendInput, degree: int = 1):
    indices = data.active_indices
    u = np.asarray(data.potentials_v)[indices]
    c = np.asarray(data.centers_cm1)[indices]
    if len(np.unique(u)) < 3:
        return None, "product_policy_requires_three_distinct_potentials"
    offsets = u - u[0]
    span = float(np.max(np.abs(offsets)))
    normalized = offsets / span
    origin = float(np.mean(normalized))
    x = np.column_stack([(normalized-origin)**power for power in range(degree+1)])
    whitening, uncertainty_reason = _whitening(data)
    fit_whitening = np.eye(len(u)) if whitening is None else whitening / np.max(np.abs(whitening))
    try:
        fit_map, _, rank, _ = np.linalg.lstsq(fit_whitening @ x, fit_whitening, rcond=None)
    except np.linalg.LinAlgError:
        return None, "trend_solver_failed"
    if rank != degree+1:
        return None, "weighted_trend_design_rank_deficient"
    centered = c - c[0]
    coefficients = fit_map @ centered
    residual = centered - x @ coefficients
    q = None if whitening is None else float(np.sum((whitening @ residual)**2))
    return dict(indices=indices, u=u, c=c, span=span, origin=origin, fit_map=fit_map,
                coefficients=coefficients, residual=residual, q=q,
                rmse=float(np.sqrt(np.mean(residual**2))), uncertainty_reason=uncertainty_reason), None


def _projection(data: TrendInput) -> TrendProjection:
    fit, reason = _fit(data)
    if fit is None:
        return _bind_projection(data, TrendProjection("none", unavailable_reason=reason, uncertainty_unavailable_reason=reason))
    slope_map = np.zeros(len(data.record_ids))
    slope_map[fit["indices"]] = fit["fit_map"][1] / fit["span"]
    slope = float(fit["coefficients"][1] / fit["span"])
    se = None
    if fit["uncertainty_reason"] is None:
        variance = float(slope_map @ np.asarray(data.covariance_cm2) @ slope_map)
        se = float(np.sqrt(max(variance, 0.0)))
    predicted, residuals = [None] * len(data.record_ids), [None] * len(data.record_ids)
    for i, residual in zip(fit["indices"], fit["residual"], strict=True):
        predicted[i], residuals[i] = float(data.centers_cm1[i] - residual), float(residual)
    df = len(fit["indices"]) - 2
    return _bind_projection(data, TrendProjection("native_weight_gls" if se is not None else "descriptive_ols", slope, se,
                           tuple(float(v) for v in slope_map), tuple(predicted), tuple(residuals),
                           fit["q"], df, None if fit["q"] is None else float(chi2.sf(fit["q"], df)),
                           fit["rmse"], uncertainty_unavailable_reason=fit["uncertainty_reason"],
                           uncertainty_kind="conditional_fit_covariance" if se is not None else "none",
                           conditioning=("fixed fitted centers and chosen spectral model", "plug-in fitted center covariance", "Gaussian center-error approximation for Q", "no calibration or analysis-selection uncertainty") if se is not None else (),
                           reduced_chi_square=None if fit["q"] is None else fit["q"] / df))


def _bind_projection(data: TrendInput, result: TrendProjection) -> TrendProjection:
    result = replace(result, center_input_id=data.input_id, covariance_id=data.covariance_id,
                     covariance_source=data.covariance_source,
                     identity_unavailable_reason="full_raw_and_run_estimate_identity_not_supplied" if result.target_id is not None
                     else "typed_scientific_target_and_estimate_identity_not_supplied")
    return replace(result, projection_id=_digest({"schema": "sers-trend-projection/v1", **result.to_dict()}))


def _fixed_projection(data: TrendInput, estimator: SlopeEstimator) -> TrendProjection:
    design = estimator.target.design
    if (estimator.kind != "fixed_target_projection" or design.record_ids != data.record_ids
            or design.potentials_v != data.potentials_v or design.mask != data.mask
            or estimator.target.center_definition != data.center_definition):
        raise ValueError("Fixed projection requires the same ordered records, potentials, mask and center definition.")
    if len(set(np.asarray(data.potentials_v)[data.active_indices])) < 3:
        return _bind_projection(data, TrendProjection("fixed_target_projection", unavailable_reason="product_policy_requires_three_distinct_potentials",
                               uncertainty_unavailable_reason="product_policy_requires_three_distinct_potentials",
                               target_id=estimator.target.target_id, estimator_id=estimator.estimator_id))
    linear_map = np.asarray(estimator.fixed_projection_map())
    centers = np.asarray(data.centers_cm1)
    slope = float(linear_map @ (centers - centers[data.active_indices[0]]))
    _, uncertainty_reason = _whitening(data)
    se = None if uncertainty_reason else float(np.sqrt(max(float(linear_map @ np.asarray(data.covariance_cm2) @ linear_map), 0.0)))
    return _bind_projection(data, TrendProjection("fixed_target_projection", slope, se, tuple(float(v) for v in linear_map),
                           uncertainty_unavailable_reason=uncertainty_reason,
                           uncertainty_kind="conditional_fit_covariance" if se is not None else "none",
                           target_id=estimator.target.target_id, estimator_id=estimator.estimator_id,
                           conditioning=("predeclared fixed projection weights", "plug-in fitted center covariance", "no calibration or analysis-selection uncertainty") if se is not None else ()))


def _quadratic(data: TrendInput, linear: TrendProjection, reference: float | None) -> QuadraticDiagnostic:
    fit, reason = _fit(data, 2)
    if fit is None:
        return QuadraticDiagnostic(reference_potential_v=reference, unavailable_reason=reason,
                                   derivative_unavailable_reason=reason)
    coefficients, span = fit["coefficients"], fit["span"]
    curvature = float(coefficients[2] / span / span)
    derivative = None
    if reference is not None:
        normalized_reference = (reference-fit["u"][0])/span - fit["origin"]
        derivative = float((coefficients[1] + 2*coefficients[2]*normalized_reference)/span)
    improvement = None if fit["q"] is None or linear.residual_q is None else max(0.0, linear.residual_q-fit["q"])
    return QuadraticDiagnostic(curvature, derivative, reference, fit["q"], len(fit["indices"])-3,
                               fit["rmse"], improvement,
                               None if improvement is None else float(chi2.sf(improvement, 1)),
                               derivative_unavailable_reason="reference_potential_unknown" if reference is None else None,
                               saturated=len(fit["indices"]) == 3,
                               interpretation="saturated_quadratic_screening_only" if len(fit["indices"]) == 3 else "conditional_quadratic_challenger")


def _lovo(data: TrendInput, baseline: TrendProjection, refit: Callable[[tuple[str, ...]], TrendInput] | None):
    conditional, full = [], []
    active = tuple(data.record_ids[i] for i in data.active_indices)
    for potential in sorted({data.potentials_v[i] for i in data.active_indices}):
        removed = tuple(data.record_ids[i] for i in data.active_indices if data.potentials_v[i] == potential)
        retained = tuple(record for record in active if record not in removed)
        remaining = data.subset(retained) if retained else None
        projection = _projection(remaining) if remaining is not None else TrendProjection("none", unavailable_reason="no_remaining_records")
        delta = None if projection.slope_cm1_v is None or baseline.slope_cm1_v is None else projection.slope_cm1_v-baseline.slope_cm1_v
        conditional.append(LovoDiagnostic("conditional_centers", potential, removed, retained, projection, delta, projection.unavailable_reason, baseline.projection_id))
        if refit is None:
            continue
        try:
            if remaining is None:
                raise ValueError("No remaining records for refit.")
            refitted = refit(retained)
            if not isinstance(refitted, TrendInput):
                raise TypeError("refit must return TrendInput.")
            if refitted.record_ids != retained:
                raise ValueError("Refit record order must equal retained record order.")
            if (refitted.potentials_v != remaining.potentials_v or refitted.mask != remaining.mask
                    or refitted.center_definition != data.center_definition):
                raise ValueError("Refit must preserve retained potentials, mask and center definition.")
            projection = _projection(refitted)
            delta = None if projection.slope_cm1_v is None or baseline.slope_cm1_v is None else projection.slope_cm1_v-baseline.slope_cm1_v
            full.append(LovoDiagnostic("full_pipeline_refit", potential, removed, retained, projection, delta, projection.unavailable_reason, baseline.projection_id))
        except (InterruptedError, CancelledError):
            raise
        except Exception as exc:
            full.append(LovoDiagnostic("full_pipeline_refit", potential, removed, retained, None, None,
                                       f"refit_failed: {type(exc).__name__}: {exc}", baseline.projection_id))
    return tuple(conditional), tuple(full)


def _drift(data: TrendInput, projection: TrendProjection, times, gamma: float | None) -> DriftSensitivity:
    times = np.asarray(_vector(times, "acquisition_times_s", len(data.record_ids)))
    t, u = times[data.active_indices], np.asarray(data.potentials_v)[data.active_indices]
    if len(t) < 2 or np.max(t) == np.min(t):
        return DriftSensitivity(False, None, gamma, None, None, "acquisition_time_span_unavailable")
    t_offsets, u_offsets = t-t[0], u-u[0]
    scale = float(np.max(np.abs(t_offsets)))
    x = np.column_stack((np.ones(len(t)), t_offsets/scale))
    coefficients, _, rank, _ = np.linalg.lstsq(x, u_offsets, rcond=None)
    speed = float(coefficients[1]/scale)
    residual = u_offsets-x@coefficients
    tolerance = 1e-10*max(float(np.ptp(u)), np.finfo(float).tiny)
    confounded = bool(rank == 2 and speed != 0 and np.max(np.abs(residual)) <= tolerance)
    projected = None if gamma is None or not projection.linear_map else float(np.asarray(projection.linear_map) @ (gamma*(times-times[0])))
    return DriftSensitivity(confounded, speed, gamma, projected, gamma/speed if confounded and gamma is not None else None)


def project_trend(series: TrendInput, *, fixed_estimator: SlopeEstimator | None = None) -> TrendProjection:
    if not isinstance(series, TrendInput):
        raise TypeError("series must be TrendInput.")
    return _projection(series) if fixed_estimator is None else _fixed_projection(series, fixed_estimator)


def diagnose_trend(
    series: TrendInput, *, reference_potential_v: float | None = None,
    adequacy_alpha: float | None = None, fixed_estimator: SlopeEstimator | None = None,
    refit: Callable[[tuple[str, ...]], TrendInput] | None = None,
    calibration_shift_cm1: tuple[float, ...] | None = None,
    acquisition_times_s: tuple[float, ...] | None = None,
    drift_rate_cm1_s: float | None = None,
) -> TrendDiagnostics:
    if not isinstance(series, TrendInput):
        raise TypeError("series must be TrendInput.")
    for name, value in (("reference_potential_v", reference_potential_v), ("drift_rate_cm1_s", drift_rate_cm1_s)):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{name} must be finite or unknown.")
    if adequacy_alpha is not None and not (0 < adequacy_alpha < 1):
        raise ValueError("adequacy_alpha must lie strictly between zero and one.")
    if drift_rate_cm1_s is not None and acquisition_times_s is None:
        raise ValueError("A drift rate requires actual acquisition times.")
    native = _projection(series)
    fixed = None if fixed_estimator is None else _fixed_projection(series, fixed_estimator)
    quadratic = _quadratic(series, native, reference_potential_v)
    conditional, full = _lovo(series, native, refit)
    adequacy = "not_assessed"
    if adequacy_alpha is not None:
        adequacy = "unsupported" if native.residual_p_value is None else ("inadequate" if native.residual_p_value < adequacy_alpha else "adequate")
    calibration = None
    if calibration_shift_cm1 is not None:
        shifts = np.asarray(_vector(calibration_shift_cm1, "calibration_shift_cm1", len(series.record_ids)))
        if native.linear_map:
            calibration = float(np.asarray(native.linear_map) @ (shifts-shifts[0]))
    drift = None if acquisition_times_s is None else _drift(series, native, acquisition_times_s, drift_rate_cm1_s)
    return TrendDiagnostics(series, native, fixed, quadratic, conditional, full, adequacy,
                            "unsupported" if drift is not None and drift.perfectly_confounded else "unresolved",
                            adequacy_alpha, calibration, drift,
                            "actual_spectral_refit_callable_not_supplied" if refit is None else None)


@dataclass(frozen=True, slots=True)
class ProjectionSensitivity:
    reference_variant_id: str
    comparison_variant_id: str
    record_ids: tuple[str, ...]
    potentials_v: tuple[float, ...]
    mask: tuple[bool, ...]
    center_definition: str
    reference_linear_map: tuple[float, ...]
    comparison_linear_map: tuple[float, ...]
    delta_slope: float
    center_at_reference_weights: float
    weight_at_comparison_centers: float
    center_at_comparison_weights: float
    weight_at_reference_centers: float
    cross_term: float
    comparison_slope_at_reference_weights: float
    reference_projection_id: str
    comparison_projection_id: str
    interpretation: str = "algebraic_sensitivity_not_causal_attribution"
    reference_weight_kind: str = "observed_reference_not_predeclared_target"
    decomposition_order: tuple[str, str] = ("center_then_weight", "weight_then_center")

    def to_dict(self) -> dict:
        return asdict(self)


def decompose_projection_change(reference: TrendInput, comparison: TrendInput, *,
                                reference_variant_id: str, comparison_variant_id: str) -> ProjectionSensitivity:
    if any(getattr(reference, name) != getattr(comparison, name) for name in ("record_ids", "potentials_v", "mask", "center_definition")):
        raise ValueError("Sensitivity decomposition requires the same record order, potentials, mask and center definition.")
    if not reference_variant_id or not comparison_variant_id:
        raise ValueError("Both variant identifiers are required.")
    p0, p1 = _projection(reference), _projection(comparison)
    if p0.estimator_kind != "native_weight_gls" or p1.estimator_kind != "native_weight_gls":
        raise ValueError("Native weight decomposition requires available eligible covariance for both variants.")
    l0, l1 = np.asarray(p0.linear_map), np.asarray(p1.linear_map)
    c0, c1 = np.asarray(reference.centers_cm1), np.asarray(comparison.centers_cm1)
    dc, dl = c1-c0, l1-l0
    anchor = c0[reference.active_indices[0]]
    return ProjectionSensitivity(reference_variant_id, comparison_variant_id, reference.record_ids,
                                  reference.potentials_v, reference.mask, reference.center_definition,
                                  p0.linear_map, p1.linear_map, float(p1.slope_cm1_v-p0.slope_cm1_v),
                                  float(l0@dc), float(dl@(c1-anchor)), float(l1@dc), float(dl@(c0-anchor)),
                                  float(dl@dc), float(l0@(c1-anchor)), p0.projection_id, p1.projection_id)
