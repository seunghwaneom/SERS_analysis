"""Descriptive observables and diagnostics for the observed-profile fitter.

All quantities in this module are conditional on the admitted spectra, the
selected candidate roles, and the fitted observed profile.  They are not
mechanism-identification or causal estimates.  Native samples are never
resampled as observations: registration only interpolates inside the overlap
of the two measured axes and records that interpolation explicitly.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import itertools
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, lsq_linear, minimize_scalar
from scipy.special import ndtr
from scipy.stats import t as student_t

from .potential_response_types import canonical_role

_CC_ROLES = frozenset(("CC_low", "CC_mid", "CC_high"))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        result = float(value)
        return result if np.isfinite(result) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _array(value: Any, *, name: str, ndim: int | None = None) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _window(window: Sequence[float] | None, x: np.ndarray) -> tuple[float, float]:
    if window is None:
        return float(np.min(x)), float(np.max(x))
    if (
        len(window) != 2
        or not np.isfinite(window).all()
        or not float(window[0]) < float(window[1])
    ):
        raise ValueError("window must contain two increasing finite values")
    return float(window[0]), float(window[1])


def _sorted_unique(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    x_values = _array(x, name="x", ndim=1)
    y_values = _array(y, name="y", ndim=1)
    if x_values.shape != y_values.shape:
        raise ValueError("x and y must have equal shape")
    order = np.argsort(x_values, kind="stable")
    x_values, y_values = x_values[order], y_values[order]
    if np.any(np.diff(x_values) <= 0.0):
        raise ValueError("duplicate_or_nonincreasing_native_coordinates")
    return x_values, y_values


def finite_window_observable(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    window: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Return a finite-window integral and centroid without a Lorentz moment.

    Window endpoints are linearly interpolated only when both lie inside the
    measured native range.  A requested endpoint outside that range is
    unavailable rather than extrapolated; duplicate native coordinates are
    rejected rather than silently deduplicated.
    """
    try:
        x_raw = _array(x, name="x", ndim=1)
        y_raw = _array(y, name="y", ndim=1)
    except (TypeError, ValueError) as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "integral": None,
            "centroid_cm1": None,
            "n_points": 0,
        }
    if x_raw.shape != y_raw.shape or x_raw.size == 0:
        return {
            "status": "unavailable",
            "reason": "no_native_points" if x_raw.size == 0 else "x_y_shape_mismatch",
            "integral": None,
            "centroid_cm1": None,
            "n_points": 0,
        }
    order = np.argsort(x_raw, kind="stable")
    x_values, y_values = x_raw[order], y_raw[order]
    if np.any(np.diff(x_values) <= 0.0):
        return {
            "status": "unavailable",
            "reason": "duplicate_or_nonincreasing_native_coordinates",
            "integral": None,
            "centroid_cm1": None,
            "n_points": 0,
        }
    try:
        low, high = _window(window, x_values)
    except (TypeError, ValueError) as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "integral": None,
            "centroid_cm1": None,
            "n_points": 0,
        }
    if low < x_values[0] or high > x_values[-1]:
        return {
            "status": "unavailable",
            "reason": "window_endpoint_outside_measured_native_range",
            "window_cm1": [low, high],
            "integral": None,
            "centroid_cm1": None,
            "n_points": 0,
            "extrapolation": "none",
        }
    mask = (x_values >= low) & (x_values <= high)
    selected_x, selected_y = x_values[mask], y_values[mask]
    # Add measured-range interior endpoints by interpolation, without creating
    # observations outside the native range.
    if selected_x.size and selected_x[0] > low:
        selected_y = np.r_[np.interp(low, x_values, y_values), selected_y]
        selected_x = np.r_[low, selected_x]
    elif selected_x.size == 0 or selected_x[0] != low:
        selected_x = np.r_[low, selected_x]
        selected_y = np.r_[np.interp(low, x_values, y_values), selected_y]
    if selected_x.size and selected_x[-1] < high:
        selected_y = np.r_[selected_y, np.interp(high, x_values, y_values)]
        selected_x = np.r_[selected_x, high]
    elif selected_x.size == 0 or selected_x[-1] != high:
        selected_x = np.r_[selected_x, high]
        selected_y = np.r_[selected_y, np.interp(high, x_values, y_values)]
    if selected_x.size < 2:
        return {
            "status": "unavailable",
            "reason": "fewer_than_two_native_points_in_window",
            "window_cm1": [low, high],
            "integral": None,
            "centroid_cm1": None,
            "n_points": int(selected_x.size),
        }
    integral = _trapz(selected_y, selected_x)
    numerator = _trapz(selected_x * selected_y, selected_x)
    result: dict[str, Any] = {
        "status": "available" if np.isfinite(integral) else "unavailable",
        "window_cm1": [low, high],
        "integral": integral if np.isfinite(integral) else None,
        "centroid_cm1": None,
        "n_points": int(selected_x.size),
        "integration": "trapezoid_on_native_points_with_interior_endpoint_interpolation",
        "moment": "finite_window_only",
        "extrapolation": "none",
    }
    if integral > 0.0 and np.isfinite(numerator):
        result["centroid_cm1"] = numerator / integral
    elif integral <= 0.0:
        result["centroid_status"] = "unavailable_nonpositive_integral"
    return result


def _crossing(
    left_x: float, left_y: float, right_x: float, right_y: float, level: float
) -> float | None:
    denominator = right_y - left_y
    if denominator == 0.0:
        return float((left_x + right_x) / 2.0) if left_y == level else None
    value = left_x + (level - left_y) * (right_x - left_x) / denominator
    return (
        float(value)
        if left_x <= value <= right_x or right_x <= value <= left_x
        else None
    )


def continuous_envelope_metrics(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    evaluator: Callable[[Any], Any] | None = None,
    landmarks: Sequence[float] = (),
) -> dict[str, Any]:
    """Global maximum and connected-lobe FWHM of a derived continuous curve.

    Analytic fitted-profile evaluation is preferred. The standalone sampled
    interface is explicitly a PCHIP-derived curve, never an analytic fit claim.
    No evaluation points are added to the likelihood or its sample count.
    """
    try:
        xx, yy = _sorted_unique(x, y)
        if xx.size < 3:
            raise ValueError("fewer_than_three_points")
        analytic = evaluator is not None
        function = (
            evaluator if analytic else PchipInterpolator(xx, yy, extrapolate=False)
        )
        nodes = np.unique(
            np.r_[
                xx,
                np.linspace(xx[0], xx[-1], 2049),
                [v for v in landmarks if xx[0] <= v <= xx[-1]],
            ]
        )
        values = np.asarray(function(nodes), dtype=float)
        if (
            values.shape != nodes.shape
            or not np.isfinite(values).all()
            or np.max(values) <= 0
        ):
            raise ValueError("nonpositive_or_invalid_curve")
        maxima = []
        for i in range(1, len(nodes) - 1):
            if (
                values[i] >= values[i - 1]
                and values[i] >= values[i + 1]
                and (values[i] > values[i - 1] or values[i] > values[i + 1])
            ):
                fitted = minimize_scalar(
                    lambda z: -float(function(z)),
                    bounds=(nodes[i - 1], nodes[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-9},
                )
                if fitted.success:
                    maxima.append((float(fitted.x), -float(fitted.fun)))
        candidates = [
            *maxima,
            (float(nodes[0]), float(values[0])),
            (float(nodes[-1]), float(values[-1])),
        ]
        apex, height = max(candidates, key=lambda v: v[1])
        half = height / 2
        crossing_nodes = np.unique(np.r_[nodes, apex])
        crossing_values = np.asarray(function(crossing_nodes)) - half
        crossings = []
        for left, right, yl, yr in zip(
            crossing_nodes[:-1],
            crossing_nodes[1:],
            crossing_values[:-1],
            crossing_values[1:],
        ):
            if yl == 0:
                crossings.append(float(left))
            elif yl * yr < 0:
                crossings.append(
                    float(brentq(lambda z: float(function(z)) - half, left, right))
                )
        lefts, rights = [v for v in crossings if v < apex], [
            v for v in crossings if v > apex
        ]
        width = min(rights) - max(lefts) if lefts and rights else None
        boundary = abs(apex - xx[0]) < 1e-6 or abs(apex - xx[-1]) < 1e-6
        near_best = [v for v in maxima if height - v[1] <= max(1e-12, height * 1e-6)]
        return {
            "status": (
                "qualified_boundary_apex"
                if boundary
                else (
                    "qualified_near_equal_maxima" if len(near_best) > 1 else "available"
                )
            ),
            "apex_cm1": apex,
            "apex_value": height,
            "half_height": half,
            "fwhm_cm1": width,
            "fwhm_status": (
                "available"
                if width is not None
                else "unavailable_crossing_outside_window"
            ),
            "fwhm_definition": "connected_half_height_lobe_containing_global_apex",
            "local_maxima": [{"location_cm1": a, "height": h} for a, h in maxima],
            "n_points": len(xx),
            "derived_evaluation_points": len(nodes),
            "interpolation": (
                "analytic_fitted_observed_profile_sum"
                if analytic
                else "derived_pchip_not_an_analytic_profile"
            ),
            "extrapolation": "none",
            "additional_fitting_observations": 0,
        }
    except (ValueError, TypeError, FloatingPointError) as error:
        return {
            "status": "unavailable",
            "reason": str(error),
            "apex_cm1": None,
            "fwhm_cm1": None,
        }


def _fit_positive_affine(
    template: np.ndarray, target: np.ndarray, coordinate: np.ndarray
) -> tuple[float, float, float, float]:
    design = np.column_stack(
        (template, np.ones(len(coordinate)), coordinate - np.mean(coordinate))
    )
    if len(coordinate) < 4 or np.linalg.matrix_rank(design) != 3:
        return math.nan, math.nan, math.nan, math.inf
    solution = lsq_linear(
        design, target, bounds=([0.0, -np.inf, -np.inf], [np.inf] * 3), lsmr_tol="auto"
    )
    if not solution.success or solution.x[0] <= 1e-12:
        return math.nan, math.nan, math.nan, math.inf
    return *map(float, solution.x), float(np.sum((target - design @ solution.x) ** 2))


def register_shift(
    reference_x,
    reference_y,
    target_x,
    target_y,
    *,
    shift_bounds_cm1=(-25.0, 25.0),
    grid_size=81,
    reference_evaluator: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Fit target(x) = a*reference(x-delta)+b0+b1*x on one fixed native mask."""
    unavailable = {
        "status": "unavailable",
        "shift_cm1": None,
        "positive_shift_convention": "target_higher_wavenumber",
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
    }
    try:
        rx, ry = _sorted_unique(reference_x, reference_y)
        tx, ty = _sorted_unique(target_x, target_y)
        bounds = tuple(map(float, shift_bounds_cm1))
        if (
            len(bounds) != 2
            or not np.isfinite(bounds).all()
            or bounds[0] > bounds[1]
            or len(rx) < 3
        ):
            raise ValueError("invalid_registration_domain")
        # This mask is independent of delta, so dropping points cannot improve RSS.
        mask = (tx >= rx[0] + bounds[1]) & (tx <= rx[-1] + bounds[0])
        xx, yy = tx[mask], ty[mask]
        if len(xx) < 4:
            raise ValueError("insufficient_fixed_target_native_overlap")

        def evaluate(delta):
            template = (
                np.asarray(reference_evaluator(xx - delta))
                if reference_evaluator
                else np.interp(xx - delta, rx, ry)
            )
            return _fit_positive_affine(template, yy, xx)

        grid = (
            np.linspace(*bounds, max(5, int(grid_size)))
            if bounds[0] != bounds[1]
            else np.array([bounds[0]])
        )
        losses = [evaluate(d)[-1] for d in grid]
        candidates = [
            (float(v), float(loss))
            for v, loss in zip(grid, losses)
            if np.isfinite(loss)
        ]
        for i in range(1, len(grid) - 1):
            if (
                np.isfinite(losses[i])
                and losses[i] <= losses[i - 1]
                and losses[i] <= losses[i + 1]
            ):
                fit = minimize_scalar(
                    lambda d: evaluate(d)[-1],
                    bounds=(grid[i - 1], grid[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-8},
                )
                if fit.success and np.isfinite(fit.fun):
                    candidates.append((float(fit.x), float(fit.fun)))
        if not candidates:
            raise ValueError("flat_or_nonidentifiable_template")
        delta, loss = min(candidates, key=lambda item: item[1])
        scale, intercept, slope, _ = evaluate(delta)
        boundary = (
            bounds[0] != bounds[1]
            and min(abs(delta - bounds[0]), abs(delta - bounds[1])) < 1e-4
        )
        near = [
            (d, l)
            for d, l in candidates
            if abs(d - delta) > 0.25 and l - loss <= max(1e-10, abs(loss) * 1e-3)
        ]
        return {
            "status": (
                "qualified_boundary"
                if boundary
                else "qualified_multiple_minima" if near else "available"
            ),
            "shift_cm1": delta,
            "scale": scale,
            "background_intercept": intercept,
            "background_slope": slope,
            "loss": loss,
            "n_points": len(xx),
            "target_native_indices": np.flatnonzero(mask).tolist(),
            "mask_fixed_across_shifts": True,
            "positive_shift_convention": "target_higher_wavenumber",
            "interpolation": (
                "analytic_reference_model_only"
                if reference_evaluator
                else "linear_reference_only_no_new_observations"
            ),
            "extrapolation": "none",
            "common_native_range_cm1": [float(xx[0]), float(xx[-1])],
            "reference_range_cm1": [float(rx[0]), float(rx[-1])],
            "target_range_cm1": [float(tx[0]), float(tx[-1])],
            "competing_minima": [{"shift_cm1": d, "loss": l} for d, l in near],
            "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
        }
    except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as error:
        return {**unavailable, "reason": str(error)}


def _profile_evaluator(
    record: Mapping[str, Any], indexes: Sequence[int], settings: Any
):
    from .models import observed_pseudo_voigt_unit_area

    centers = np.asarray(record["centers_cm1"], dtype=float)
    widths = np.asarray(record["fwhm_cm1"], dtype=float)
    areas = np.asarray(record["areas"], dtype=float)
    etas = np.asarray(record.get("eta", [settings.eta] * len(areas)), dtype=float)
    asym = np.asarray(
        record.get("asymmetry", [settings.asymmetry] * len(areas)), dtype=float
    )

    def evaluate(x):
        xx = np.asarray(x, dtype=float)
        total = np.zeros_like(xx)
        for i in indexes:
            total += areas[i] * observed_pseudo_voigt_unit_area(
                xx, centers[i], widths[i], etas[i], asymmetry=asym[i]
            )
        return total

    landmarks = [
        float(centers[i] + widths[i] * v)
        for i in indexes
        for v in np.linspace(-3, 3, 49)
    ]
    return evaluate, landmarks


def _finite_profile_moments(record, indexes, settings, low, high):
    """Exact finite interval area/first moment; no full-axis Lorentz moment."""
    integral, moment = 0.0, 0.0
    for i in indexes:
        center, width, area = (
            record["centers_cm1"][i],
            record["fwhm_cm1"][i],
            record["areas"][i],
        )
        eta = record.get("eta", [settings.eta] * len(record["areas"]))[i]
        asym = record.get("asymmetry", [settings.asymmetry] * len(record["areas"]))[i]
        left, right = width * (1 - asym), width * (1 + asym)
        for a, b, w in (
            (low, min(high, center), left),
            (max(low, center), high, right),
        ):
            if a >= b:
                continue
            sigma = w / (2 * np.sqrt(2 * np.log(2)))
            gamma = w / 2
            za, zb = (a - center) / sigma, (b - center) / sigma
            gaussian = float(ndtr(zb) - ndtr(za))
            gaussian_m = center * gaussian + sigma * (
                np.exp(-za * za / 2) - np.exp(-zb * zb / 2)
            ) / np.sqrt(2 * np.pi)
            lorentz = (
                np.arctan((b - center) / gamma) - np.arctan((a - center) / gamma)
            ) / np.pi
            lorentz_m = center * lorentz + gamma / (2 * np.pi) * np.log(
                ((b - center) ** 2 + gamma * gamma)
                / ((a - center) ** 2 + gamma * gamma)
            )
            scale = area * 2 * w / (left + right)
            integral += scale * ((1 - eta) * gaussian + eta * lorentz)
            moment += scale * ((1 - eta) * gaussian_m + eta * lorentz_m)
    return float(integral), float(moment)


def _analytic_observables(
    record: Mapping[str, Any],
    indexes: Sequence[int],
    settings: Any,
    window: Sequence[float],
):
    x = np.asarray(record["x"], dtype=float)
    low, high = map(float, window)
    if not indexes or not len(x) or low < x.min() or high > x.max():
        return {"status": "unavailable", "reason": "window_not_covered_or_no_roles"}
    function, landmarks = _profile_evaluator(record, indexes, settings)
    integral, moment = _finite_profile_moments(record, indexes, settings, low, high)
    # Dense points evaluate a model, not additional observations.
    nodes = np.unique(np.r_[low, x[(x > low) & (x < high)], high])
    envelope = continuous_envelope_metrics(
        nodes, function(nodes), evaluator=function, landmarks=landmarks
    )
    return {
        "status": "available",
        "finite_window": {
            "status": (
                "available" if integral > 0 else "unavailable_nonpositive_integral"
            ),
            "integral": integral if integral > 0 else None,
            "centroid_cm1": moment / integral if integral > 0 else None,
            "window_cm1": [low, high],
            "integration": "exact_observed_profile_antiderivatives_on_fixed_finite_window",
            "n_points": int(np.sum((x >= low) & (x <= high))),
            "additional_fitting_observations": 0,
        },
        "continuous_envelope": envelope,
        "curve_definition": "analytic_sum_of_fitted_observed_profiles",
    }


def _component_matrix(value: Any, n_points: int, n_roles: int) -> np.ndarray:
    components = np.asarray(value, dtype=float)
    if components.ndim == 1:
        if n_roles != 1 or components.size != n_points:
            raise ValueError("component array shape does not match x")
        return components.reshape(1, n_points)
    if components.shape == (n_roles, n_points):
        return components
    if components.shape == (n_points, n_roles):
        return components.T
    raise ValueError("component array shape does not match fitted roles")


def _role_ids(settings: Any) -> list[str]:
    values = []
    for item in getattr(settings, "bands", ()):
        raw = item.get("role") if isinstance(item, Mapping) else getattr(item, "role")
        values.append(canonical_role(raw))
    return values


def _candidate_ids(settings: Any) -> list[str]:
    values = []
    for item in getattr(settings, "bands", ()):
        raw = (
            item.get("candidate_id")
            if isinstance(item, Mapping)
            else getattr(item, "candidate_id")
        )
        values.append(str(raw))
    return values


def _record_observables(
    record: Mapping[str, Any], settings: Any, model: Mapping[str, Any]
) -> dict[str, Any]:
    x = np.asarray(record.get("x", []), dtype=float)
    y = np.asarray(record.get("y", []), dtype=float)
    roles = _role_ids(settings)
    candidates = _candidate_ids(settings)
    try:
        matrix = _component_matrix(record.get("components", []), x.size, len(roles))
    except ValueError as exc:
        return {
            "record_id": record.get("record_id"),
            "status": "unavailable",
            "reason": str(exc),
            "components": {},
        }
    centers = np.asarray(
        record.get("centers_cm1", [math.nan] * len(roles)), dtype=float
    ).reshape(-1)
    widths = np.asarray(
        record.get("fwhm_cm1", [math.nan] * len(roles)), dtype=float
    ).reshape(-1)
    areas = np.asarray(
        record.get("areas", [math.nan] * len(roles)), dtype=float
    ).reshape(-1)
    eta = np.asarray(
        record.get("eta", [getattr(settings, "eta", 0.5)] * len(roles)), dtype=float
    ).reshape(-1)
    asymmetry = np.asarray(
        record.get("asymmetry", [getattr(settings, "asymmetry", 0.0)] * len(roles)),
        dtype=float,
    ).reshape(-1)
    observables: dict[str, Any] = {}
    for index, role_id in enumerate(roles):
        metrics = _analytic_observables(record, [index], settings, settings.window_cm1)
        finite = metrics.get("finite_window", {"status": "unavailable"})
        envelope = metrics.get("continuous_envelope", {"status": "unavailable"})
        area = (
            float(areas[index])
            if index < areas.size and np.isfinite(areas[index])
            else None
        )
        center = (
            float(centers[index])
            if index < centers.size and np.isfinite(centers[index])
            else None
        )
        width = (
            float(widths[index])
            if index < widths.size and np.isfinite(widths[index])
            else None
        )
        detection = record.get("detection", {}).get(role_id, {})
        detected = (
            detection.get("status") == "detected"
            and bool(detection.get("method"))
            and area is not None
            and area > 0
        )
        observables[role_id] = {
            "role": role_id,
            "candidate_id": candidates[index] if index < len(candidates) else role_id,
            "location_cm1": center,
            "center_cm1": center,
            "full_axis_area": area if area is not None and area > 0 else None,
            "area": area if area is not None and area > 0 else None,
            "fit_area": area,
            "area_status": (
                "detected_positive"
                if detected
                else (
                    "unassessed"
                    if area is not None and area > 0
                    else "nonpositive_fit_not_detection"
                )
            ),
            "detection_evidence": detection
            or {
                "status": "unassessed",
                "reason": "positive_fitted_area_is_not_detection",
            },
            "separation_status": detection.get("separation_status", "unresolved"),
            "observed_fwhm_cm1": envelope.get("fwhm_cm1"),
            "fwhm_cm1": envelope.get("fwhm_cm1"),
            "observed_fwhm_status": envelope.get("fwhm_status", "unavailable"),
            "observed_apex_cm1": envelope.get("apex_cm1"),
            "observed_apex_value": envelope.get("apex_value"),
            "finite_window": finite,
            "continuous_envelope": envelope,
            "eta": (
                float(eta[index])
                if index < eta.size and np.isfinite(eta[index])
                else None
            ),
            "asymmetry": (
                float(asymmetry[index])
                if index < asymmetry.size and np.isfinite(asymmetry[index])
                else None
            ),
        }
    return {
        "record_id": record.get("record_id"),
        "voltage": record.get("voltage"),
        "timestamp": record.get("timestamp"),
        "status": "available",
        "components": observables,
        "total_envelope": _envelope_for_roles(record, roles, settings, cc_only=False),
        "cc_envelope": _envelope_for_roles(record, roles, settings, cc_only=True),
        "signal_range_cm1": [float(np.min(x)), float(np.max(x))] if x.size else None,
        "native_points": int(x.size),
        "input_observations": "native_points_only",
        "mechanism_identification": "not_estimated",
    }


def _envelope_for_roles(record, roles, settings, *, cc_only):
    chosen = (
        [i for i, role in enumerate(roles) if role in _CC_ROLES]
        if cc_only
        else list(range(len(roles)))
    )
    result = _analytic_observables(
        record,
        chosen,
        settings,
        settings.cc_window_cm1 if cc_only else settings.window_cm1,
    )
    return {**result, "roles": [roles[i] for i in chosen]}


def _parameter_map(model: Mapping[str, Any]) -> Mapping[str, Any]:
    mapping = model.get("parameter_map", {})
    return mapping if isinstance(mapping, Mapping) else {}


def _trajectory(model, records, settings, record_obs, group=None):
    roles, candidates = _role_ids(settings), _candidate_ids(settings)
    volts = np.asarray([r["voltage"] for r in records], dtype=float)
    reference_index = _reference_index(records, settings.reference_record_id)
    reference = float(volts[reference_index]) if reference_index is not None else None
    u0 = (group or {}).get("u0", settings.u0)
    if u0 is None:
        raise ValueError("fitted group must record its actual parameter origin u0")
    u = volts - float(u0)
    mapping = _parameter_map(model)
    fitted_centers, fitted_areas, fitted_widths = {}, {}, {}
    free, linear, quadratic, slopes, modes = {}, {}, {}, {}, {}
    differences, relative_areas, relative_widths = {}, {}, {}
    for role, candidate in zip(roles, candidates):
        items = [r.get("components", {}).get(role, {}) for r in record_obs]
        centers = [r.get("location_cm1") for r in items]
        areas = [r.get("full_axis_area") for r in items]
        widths = [r.get("observed_fwhm_cm1") for r in items]
        fitted_centers[role], fitted_areas[role], fitted_widths[role] = (
            centers,
            areas,
            widths,
        )
        cp = mapping.get("centers", {}).get(candidate, {})
        wp = mapping.get("widths", {}).get(candidate, {})
        mode = cp.get(
            "center_mode",
            next(b.center_mode for b in settings.bands if b.candidate_id == candidate),
        )
        modes[role] = mode
        if mode == "free":
            free[role] = centers
        elif cp.get("center_ref_cm1") is not None:
            prediction = (
                cp["center_ref_cm1"]
                + float(cp.get("slope_cm1_per_v", 0)) * u
                + float(cp.get("curvature_q2_cm1_per_v2", 0)) * u * u
            ).tolist()
            (quadratic if mode == "quadratic" else linear)[role] = prediction
        slopes[role] = {
            "center_slope_cm1_per_v": cp.get("slope_cm1_per_v"),
            "center_curvature_cm1_per_v2": cp.get("curvature_q2_cm1_per_v2"),
            "width_log_slope_per_v": wp.get("log_slope_per_v"),
            "center_mode": mode,
            "linearity_evidence": "not_established_by_imposed_prediction",
        }
        if reference_index is not None:
            c0, a0, w0 = (
                centers[reference_index],
                areas[reference_index],
                widths[reference_index],
            )
            differences[role] = [
                v - c0 if v is not None and c0 is not None else None for v in centers
            ]
            relative_areas[role] = [
                v / a0 if v is not None and a0 is not None and a0 > 0 else None
                for v in areas
            ]
            relative_widths[role] = [
                v / w0 if v is not None and w0 is not None and w0 > 0 else None
                for v in widths
            ]
    return {
        "status": "available" if records else "unavailable",
        "reference_voltage": reference,
        "u_ref_is_measured_record": reference_index is not None,
        "u_ref_record_id": (
            records[reference_index]["record_id"]
            if reference_index is not None
            else None
        ),
        "u0": float(u0),
        "voltage": volts.tolist(),
        "u_relative_to_reference": (
            (volts - reference).tolist() if reference is not None else None
        ),
        "u_relative_to_u0": u.tolist(),
        "center_modes": modes,
        "fitted_trajectories": {
            "centers_cm1": fitted_centers,
            "areas": fitted_areas,
            "observed_fwhm_cm1": fitted_widths,
        },
        "free_trajectories": {"centers_cm1": free},
        "imposed_linear_predictions": {"centers_cm1": linear},
        "imposed_quadratic_predictions": {"centers_cm1": quadratic},
        "parameter_slopes": slopes,
        "center_delta_from_reference_cm1": differences,
        "conditional_area_relative_to_reference": relative_areas,
        "width_relative_to_reference": relative_widths,
        "reference_uncertainty": "not_propagated_except_same_replicate_bootstrap",
        "separation": "Free per-voltage centers are distinct from constrained fitted centers; imposed curves are not linearity evidence.",
    }


def positive_area_ratios(record_obs, settings):
    output = {}
    roles = _role_ids(settings)
    pairs = list(itertools.permutations(roles, 2))
    if "band_2176" in roles:
        pairs.append(("band_2176", "CC_total"))
    for numerator, denominator in pairs:
        series = []
        for row in record_obs:
            values = row.get("components", {})
            a, b = values.get(numerator, {}), values.get(denominator, {})
            if denominator == "CC_total":
                cc = [values.get(role, {}) for role in _CC_ROLES]
                areas = [component.get("full_axis_area") for component in cc]
                complete = all(
                    isinstance(area, (int, float))
                    and math.isfinite(area)
                    and area >= 0
                    for area in areas
                )
                b = {
                    "full_axis_area": math.fsum(areas) if complete else None,
                    "area_status": (
                        "detected_positive"
                        if all(c.get("area_status") == "detected_positive" for c in cc)
                        else "uncertain"
                    ),
                    "separation_status": (
                        "resolved"
                        if all(c.get("separation_status") == "resolved" for c in cc)
                        else "unresolved"
                    ),
                }
            top, bottom = a.get("full_axis_area"), b.get("full_axis_area")
            positive = (
                isinstance(top, (int, float))
                and isinstance(bottom, (int, float))
                and math.isfinite(top)
                and math.isfinite(bottom)
                and top > 0
                and bottom > 0
            )
            detected = (
                a.get("area_status") == b.get("area_status") == "detected_positive"
            )
            # Independent component separability must not be inferred from positivity.
            separated = (
                a.get("separation_status") == b.get("separation_status") == "resolved"
            )
            valid = positive and detected and separated
            ratio = float(top / bottom) if valid else None
            if ratio is not None and (not math.isfinite(ratio) or ratio <= 0):
                valid, ratio = False, None
            series.append(
                {
                    "record_id": row.get("record_id"),
                    "voltage": row.get("voltage"),
                    "value": ratio,
                    "log_ratio": math.log(ratio) if ratio is not None else None,
                    "status": (
                        "available"
                        if valid
                        else "unavailable_requires_detected_positive_separated_areas"
                    ),
                    "log_status": (
                        "available"
                        if valid
                        else "unavailable_requires_detected_positive_separated_areas"
                    ),
                }
            )
        output[f"{numerator}/{denominator}"] = {
            "numerator": numerator,
            "denominator": denominator,
            "series": series,
            "epsilon": "none",
        }
    return output


def common_voltage_range(
    records: Sequence[Mapping[str, Any]],
    *,
    metal_field: str = "metal",
) -> dict[str, Any]:
    """Report Au/Ag coverage and exact shared measured potentials.

    The interval overlap is descriptive coverage metadata.  It is distinct
    from the finite set of potentials actually measured by both metals; no
    values are inferred between native measured potentials.
    """
    by_metal: dict[str, list[float]] = {}
    unknown = []
    for row in records:
        identity = (
            row.get("identity", {})
            if isinstance(row.get("identity", {}), Mapping)
            else {}
        )
        metal = str(row.get(metal_field, identity.get(metal_field, "unknown")))
        voltage = row.get("voltage")
        if (
            metal.casefold() in {"", "unknown", "none", "unavailable"}
            or isinstance(voltage, (bool, np.bool_))
            or not isinstance(voltage, (int, float, np.integer, np.floating))
            or not np.isfinite(float(voltage))
        ):
            unknown.append(
                {
                    "record_id": row.get("record_id"),
                    "reason": "unknown_metal_or_voltage",
                }
            )
            continue
        canonical_metal = {"au": "Au", "ag": "Ag"}.get(metal.casefold(), metal)
        by_metal.setdefault(canonical_metal, []).append(float(voltage))
    full = {
        metal: [float(min(values)), float(max(values))]
        for metal, values in by_metal.items()
        if values
    }
    au_values = by_metal.get("Au", [])
    ag_values = by_metal.get("Ag", [])
    if not au_values or not ag_values:
        overlap = None
        overlap_status = "unavailable_missing_known_au_and_ag"
    else:
        low = max(min(au_values), min(ag_values))
        high = min(max(au_values), max(ag_values))
        overlap = [float(low), float(high)] if low <= high else None
        overlap_status = (
            "available" if overlap is not None else "unavailable_no_overlap"
        )
    shared = (
        sorted(set(au_values).intersection(ag_values))
        if au_values and ag_values
        else []
    )
    actual_range = [float(shared[0]), float(shared[-1])] if shared else None
    if not au_values or not ag_values:
        status = "unavailable_missing_known_au_and_ag"
    elif overlap is None:
        status = "unavailable_no_overlap"
    elif not shared:
        status = "unavailable_no_shared_measured_voltage"
    else:
        status = "available"
    return {
        "status": status,
        "full_ranges": full,
        "overlap_status": overlap_status,
        "overlap_au_ag_range": overlap,
        "actual_common_au_ag_voltages": [float(value) for value in shared],
        "actual_common_au_ag_range": actual_range,
        "unknown_records": unknown,
        "endpoint_extrapolation": "not_estimated",
    }


def comparable_ratio_series(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    condition_fields: Sequence[str] = ("electrode_id", "cohort"),
) -> dict[str, Any]:
    """Compare ratios only when acquisition conditions and positive detections match."""
    left_identity = (
        left.get("identity", {})
        if isinstance(left.get("identity", {}), Mapping)
        else {}
    )
    right_identity = (
        right.get("identity", {})
        if isinstance(right.get("identity", {}), Mapping)
        else {}
    )
    unknown = []
    for field in condition_fields:
        a, b = left_identity.get(field), right_identity.get(field)
        if a in (None, "", "unknown", "unavailable") or b in (
            None,
            "",
            "unknown",
            "unavailable",
        ):
            unknown.append(field)
        elif str(a) != str(b):
            return {
                "status": "not_comparable_condition_mismatch",
                "condition_field": field,
                "series": [],
            }
    if unknown:
        return {
            "status": "unavailable_unknown_condition",
            "unknown_fields": unknown,
            "series": [],
        }
    left_series = left.get("series", [])
    right_series = right.get("series", [])

    def rows_by_voltage(series):
        grouped = {}
        for row in series:
            if not isinstance(row, Mapping):
                continue
            voltage = row.get("voltage")
            if (
                isinstance(voltage, (bool, np.bool_))
                or not isinstance(voltage, (int, float, np.integer, np.floating))
                or not np.isfinite(float(voltage))
            ):
                continue
            grouped.setdefault(float(voltage), []).append(row)
        return grouped

    left_by_voltage = rows_by_voltage(left_series)
    right_by_voltage = rows_by_voltage(right_series)
    duplicate_voltages = {
        voltage
        for voltage in set(left_by_voltage).intersection(right_by_voltage)
        if len(left_by_voltage[voltage]) != 1 or len(right_by_voltage[voltage]) != 1
    }
    output = []
    for row in left_series:
        if not isinstance(row, Mapping):
            output.append(
                {
                    "voltage": None,
                    "value": None,
                    "log_ratio": None,
                    "status": "unavailable_noncomparable_or_undetected",
                    "log_status": "unavailable_requires_positive_detected_areas",
                }
            )
            continue
        voltage = row.get("voltage")
        voltage_key = (
            float(voltage)
            if (
                not isinstance(voltage, (bool, np.bool_))
                and isinstance(voltage, (int, float, np.integer, np.floating))
                and np.isfinite(float(voltage))
            )
            else None
        )
        counterpart_rows = (
            right_by_voltage.get(voltage_key, []) if voltage_key is not None else []
        )
        counterpart = counterpart_rows[0] if len(counterpart_rows) == 1 else None
        left_value = row.get("value")
        right_value = (
            counterpart.get("value") if isinstance(counterpart, Mapping) else None
        )
        if voltage_key in duplicate_voltages:
            output.append(
                {
                    "voltage": voltage,
                    "value": None,
                    "log_ratio": None,
                    "status": "unavailable_ambiguous_duplicate_voltage",
                    "log_status": "unavailable_ambiguous_duplicate_voltage",
                    "reason": "explicit_aggregation_required",
                }
            )
        elif (
            counterpart is None
            or row.get("status") != "available"
            or counterpart.get("status") != "available"
            or not isinstance(left_value, (int, float, np.integer, np.floating))
            or not isinstance(right_value, (int, float, np.integer, np.floating))
            or float(left_value) <= 0.0
            or float(right_value) <= 0.0
        ):
            output.append(
                {
                    "voltage": voltage,
                    "value": None,
                    "log_ratio": None,
                    "status": "unavailable_noncomparable_or_undetected",
                    "log_status": "unavailable_requires_positive_detected_areas",
                }
            )
        else:
            ratio = float(left_value) / float(right_value)
            output.append(
                {
                    "voltage": voltage,
                    "value": ratio,
                    "log_ratio": float(math.log(ratio)),
                    "status": "available",
                    "log_status": "available",
                }
            )
    return {
        "status": (
            "unavailable_ambiguous_duplicate_voltage"
            if duplicate_voltages
            else "available"
        ),
        "condition_fields": list(condition_fields),
        "series": output,
        "positive_detection_only": True,
        "ambiguous_voltages": sorted(duplicate_voltages),
    }


def _reference_index(
    records: Sequence[Mapping[str, Any]], reference_record_id: str | None = None
) -> int | None:
    if not records:
        return None
    if reference_record_id is not None:
        for index, record in enumerate(records):
            if record.get("record_id") == reference_record_id:
                return index
        return None
    voltages = np.asarray(
        [float(record.get("voltage")) for record in records], dtype=float
    )
    median = float(np.median(voltages))
    return int(np.argmin(np.abs(voltages - median)))


def registration_series(records, *, reference_record_id=None, settings=None):
    index = _reference_index(records, reference_record_id)
    if index is None:
        return {
            "status": "unavailable",
            "reason": "reference_record_not_found",
            "series": [],
        }
    reference = records[index]
    cc = (
        [i for i, r in enumerate(_role_ids(settings)) if r in _CC_ROLES]
        if settings is not None
        else []
    )
    if settings is not None and not cc:
        return {"status": "unavailable", "reason": "no_CC_roles", "series": []}
    rx = np.asarray(reference["x"], dtype=float)
    reference_function = _profile_evaluator(reference, cc, settings)[0] if cc else None
    ry = reference_function(rx) if reference_function else np.asarray(reference["y"])
    rows = []
    for i, target in enumerate(records):
        tx = np.asarray(target["x"], dtype=float)
        if cc:
            low, high = settings.cc_window_cm1
            tx = tx[(tx >= low) & (tx <= high)]
            ty = _profile_evaluator(target, cc, settings)[0](tx)
        else:
            ty = np.asarray(target["y"])
        estimate = register_shift(
            rx, ry, tx, ty, reference_evaluator=reference_function
        )
        if i == index and estimate.get("shift_cm1") is not None:
            estimate.update(
                status="reference",
                shift_cm1=0.0,
                scale=1.0,
                loss=0.0,
                reference_difference_is_identity=True,
            )
        rows.append(
            {"record_id": target["record_id"], "voltage": target["voltage"], **estimate}
        )
    return {
        "status": (
            "available"
            if any(r.get("shift_cm1") is not None for r in rows)
            else "unavailable"
        ),
        "reference_record_id": reference["record_id"],
        "reference_voltage": reference["voltage"],
        "reference_selection": (
            "explicit_id"
            if reference_record_id
            else "measured_record_nearest_median_voltage"
        ),
        "reference_is_measured_record": True,
        "series": rows,
        "curve_definition": (
            "fitted_CC_envelope_on_target_native_window" if cc else "raw_signal"
        ),
        "positive_shift_convention": "target_higher_wavenumber",
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
    }


def shapley_average(
    coalition_values: Mapping[Any, float] | Callable[[frozenset[str]], float],
    features: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Average marginal contributions over all feature permutations.

    ``coalition_values`` may map frozensets (or iterable keys) to scalar
    values, or be a callable.  The conservation residual is reported rather
    than silently forcing a sum.
    """
    names = tuple(features or ("center", "proportion", "width"))
    if callable(coalition_values):
        evaluator = coalition_values
    else:
        mapping = coalition_values

        def evaluator(coalition: frozenset[str]) -> float:
            if coalition in mapping:
                return float(mapping[coalition])
            for key, value in mapping.items():
                try:
                    if isinstance(key, str):
                        token = key.strip()
                        key_set = (
                            frozenset()
                            if token in {"", "base", "()"}
                            else frozenset(
                                part.strip()
                                for part in token.replace(",", "|").split("|")
                                if part.strip()
                            )
                        )
                    else:
                        key_set = frozenset(key)
                    if key_set == coalition:
                        return float(value)
                except TypeError:
                    continue
            raise KeyError(f"missing coalition {sorted(coalition)}")

    contributions = {name: [] for name in names}
    for permutation in itertools.permutations(names):
        previous = frozenset()
        previous_value = float(evaluator(previous))
        for name in permutation:
            current = frozenset(set(previous) | {name})
            current_value = float(evaluator(current))
            contributions[name].append(current_value - previous_value)
            previous, previous_value = current, current_value
    values = {
        name: float(np.mean(parts)) if parts else 0.0
        for name, parts in contributions.items()
    }
    base = float(evaluator(frozenset()))
    total = float(evaluator(frozenset(names)))
    return {
        "features": list(names),
        "values": values,
        "base_value": base,
        "full_value": total,
        "sum_of_effects": float(sum(values.values())),
        "conservation_residual": float((base + sum(values.values())) - total),
        "conservation": bool(
            np.isclose(base + sum(values.values()), total, rtol=1e-10, atol=1e-10)
        ),
        "permutations": math.factorial(len(names)),
    }


def counterfactual_diagnostics(records, settings, model):
    """Enable target C/P/W features relative to one measured reference.

    These eight fitted-model recompositions are descriptive, not interventions.
    Shapley signs are full target minus the reference, separately per record.
    """
    reference_index = _reference_index(records, settings.reference_record_id)
    cc = [i for i, r in enumerate(_role_ids(settings)) if r in _CC_ROLES]
    if reference_index is None or not cc:
        return {"status": "unavailable", "reason": "no_reference_or_CC_roles"}
    reference = records[reference_index]
    features = ("center", "relative_proportion", "width")
    ra = np.asarray(reference["areas"], dtype=float)
    if np.sum(ra[cc]) <= 0:
        return {"status": "unavailable", "reason": "nonpositive_reference_CC_area"}
    ref_metrics = _analytic_observables(reference, cc, settings, settings.cc_window_cm1)
    ref_integral = ref_metrics.get("finite_window", {}).get("integral")
    base_record = dict(reference)
    base_record["areas"] = ra.copy()
    base_record["areas"][cc] /= np.sum(ra[cc])
    ref_function, _ = _profile_evaluator(base_record, cc, settings)
    rx = np.asarray(reference["x"], dtype=float)
    reference_y = ref_function(rx)
    output, normalized = [], []
    for target in records:
        ta = np.asarray(target["areas"], dtype=float)
        if np.sum(ta[cc]) <= 0:
            output.append(
                {
                    "record_id": target["record_id"],
                    "voltage": target["voltage"],
                    "status": "unavailable",
                    "reason": "nonpositive_target_CC_area",
                }
            )
            continue
        x = np.asarray(target["x"], dtype=float)
        low, high = settings.cc_window_cm1
        target_native = x[(x >= low) & (x <= high)]
        coalitions = {}
        displayed = {}
        full_target_registration = None
        for count in range(4):
            for subset in itertools.combinations(features, count):
                chosen = frozenset(subset)
                current = dict(target)
                current["centers_cm1"] = (
                    target["centers_cm1"]
                    if "center" in chosen
                    else reference["centers_cm1"]
                )
                for name in ("fwhm_cm1", "eta", "asymmetry"):
                    current[name] = (
                        target[name] if "width" in chosen else reference[name]
                    )
                areas = (ta if "relative_proportion" in chosen else ra).copy()
                areas[cc] /= np.sum(areas[cc])
                current["areas"] = areas
                metrics = _analytic_observables(
                    current, cc, settings, settings.cc_window_cm1
                )
                function, _ = _profile_evaluator(current, cc, settings)
                registration = register_shift(
                    rx,
                    reference_y,
                    target_native,
                    function(target_native),
                    reference_evaluator=ref_function,
                    grid_size=41,
                )
                if chosen == frozenset(features):
                    full_target_registration = registration
                values = {
                    "apex_cm1": metrics.get("continuous_envelope", {}).get("apex_cm1"),
                    "centroid_cm1": metrics.get("finite_window", {}).get(
                        "centroid_cm1"
                    ),
                    "registration_shift_cm1": registration.get("shift_cm1"),
                }
                coalitions[chosen] = values
                displayed["+".join(subset) or "reference"] = {
                    "target_features": list(subset),
                    **values,
                    "registration_status": registration["status"],
                }
        shapley = {}
        for name in ("apex_cm1", "centroid_cm1", "registration_shift_cm1"):
            values = {k: v[name] for k, v in coalitions.items()}
            if all(v is not None and np.isfinite(v) for v in values.values()):
                shapley[name] = {
                    "status": "available",
                    **shapley_average(values, features),
                }
            else:
                shapley[name] = {
                    "status": "unavailable",
                    "reason": "coalition_metric_unavailable",
                }
        output.append(
            {
                "record_id": target["record_id"],
                "voltage": target["voltage"],
                "status": "available",
                "coalitions": displayed,
                "shapley": shapley,
            }
        )
        target_function, _ = _profile_evaluator(target, cc, settings)
        normalized.append(
            {
                "record_id": target["record_id"],
                "voltage": target["voltage"],
                "x": target_native.tolist(),
                "curve": (
                    (target_function(target_native) / ref_integral).tolist()
                    if ref_integral
                    else None
                ),
                "status": "available" if ref_integral else "unavailable",
                # Registration is computed on the same fitted CC-only
                # counterfactual curve represented by ``curve``.  A common
                # positive normalization changes scale only, not the
                # descriptive rigid shift, so retain this recorded result
                # rather than falling back to whole-spectrum registration.
                "registration": (
                    full_target_registration
                    if isinstance(full_target_registration, Mapping)
                    else {
                        "status": "unavailable",
                        "shift_cm1": None,
                        "reason": "counterfactual_registration_unavailable",
                    }
                ),
                "curve_scope": "normalized_fitted_CC_envelope_counterfactual",
            }
        )
    return {
        "status": "available",
        "reference_record_id": reference["record_id"],
        "reference_voltage": reference["voltage"],
        "features": list(features),
        "records": output,
        "feature_convention": "coalition_present_selects_target; absent_selects_reference",
        "sign": "full_target_minus_reference",
        "normalized_cc_envelope": normalized,
        "reference_cc_integral": ref_integral,
        "normalization": "all_actual_CC_curves_divided_by_the_same_reference_finite_window_area",
        "causal_label": "not_causal; descriptive_fitted_profile_recomposition_only",
    }


def _regression(x: np.ndarray, y: np.ndarray, design: np.ndarray) -> dict[str, Any]:
    if (
        x.size < design.shape[1]
        or not np.isfinite(design).all()
        or not np.isfinite(y).all()
    ):
        return {
            "status": "unavailable",
            "reason": "insufficient_or_nonfinite_design",
            "loss": None,
        }
    rank = int(np.linalg.matrix_rank(design))
    condition = float(np.linalg.cond(design)) if rank else math.inf
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coefficients
    return {
        "status": (
            "available" if rank == design.shape[1] else "qualified_rank_deficient"
        ),
        "coefficients": coefficients.tolist(),
        "loss": float(np.sum(residual * residual)),
        "n": int(x.size),
        "rank": rank,
        "condition_number": condition,
        "potential_associated_label": (
            "potential_associated_collinearity"
            if condition > 1e8 or rank < design.shape[1]
            else "not_flagged"
        ),
    }


def _ridge_regression(
    y: np.ndarray, design: np.ndarray, penalty: float = 1e-6
) -> dict[str, Any]:
    if y.size < 1 or design.ndim != 2 or design.shape[0] != y.size:
        return {"status": "unavailable", "reason": "empty_design"}
    penalty_matrix = np.eye(design.shape[1], dtype=float)
    penalty_matrix[0, 0] = 0.0  # do not penalize the intercept
    lhs = design.T @ design + float(penalty) * penalty_matrix
    rhs = design.T @ y
    try:
        coefficients = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return {"status": "unavailable", "reason": "singular_ridge_system"}
    residual = y - design @ coefficients
    return {
        "status": "available",
        "lambda": float(penalty),
        "coefficients": coefficients.tolist(),
        "loss": float(np.sum(residual * residual)),
        "label": "ridge_collinearity_diagnostic_not_primary_estimate",
    }


def timestamp_diagnostics(
    records: Sequence[Mapping[str, Any]],
    record_obs: Sequence[Mapping[str, Any]],
    settings: Any,
) -> dict[str, Any]:
    timestamps: list[float] = []
    for record in records:
        value = record.get("timestamp")
        if value is None:
            return {
                "status": "unavailable",
                "reason": "timestamp_missing; no_time_fabrication_from_ordering",
                "timestamp_source": "actual_record_timestamp_only",
                "no_ordering_time_substitution": True,
            }
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            timestamps.append(parsed.timestamp())
        except (TypeError, ValueError, OverflowError):
            return {
                "status": "unavailable",
                "reason": "timestamp_unparseable; no_time_fabrication_from_ordering",
                "timestamp_source": "actual_record_timestamp_only",
                "no_ordering_time_substitution": True,
            }
    if len(timestamps) < 2:
        return {
            "status": "unavailable",
            "reason": "fewer_than_two_actual_timestamps",
            "timestamp_source": "actual_record_timestamp_only",
            "no_ordering_time_substitution": True,
        }
    voltage = np.asarray([float(item.get("voltage")) for item in records], dtype=float)
    time = np.asarray(timestamps, dtype=float)
    time = time - time.mean()
    area_values = []
    for row in record_obs:
        cc = row.get("cc_envelope", {}).get("finite_window", {}).get("integral")
        area_values.append(np.nan if cc is None else float(cc))
    y = np.asarray(area_values, dtype=float)
    mask = np.isfinite(y) & np.isfinite(voltage) & np.isfinite(time)
    u = voltage[mask] - float(np.mean(voltage[mask]))
    t = time[mask]
    response = y[mask]
    design_u = np.column_stack((np.ones(u.size), u))
    design_t = np.column_stack((np.ones(t.size), t))
    design_ut = np.column_stack((np.ones(u.size), u, t))
    regressions = {
        "U_only": _regression(u, response, design_u),
        "t_only": _regression(t, response, design_t),
        "U_plus_t": _regression(u, response, design_ut),
    }
    regressions["U_plus_t"]["ridge_diagnostic"] = _ridge_regression(response, design_ut)
    if u.size >= 2 and np.std(u) > 0.0 and np.std(t) > 0.0:
        correlation = float(np.corrcoef(u, t)[0, 1])
    else:
        correlation = None
    return {
        "status": "available" if mask.sum() >= 2 else "unavailable",
        "timestamp_source": "actual_record_timestamp_only",
        "n_actual_timestamps": len(timestamps),
        "u_t_correlation": correlation,
        "design_condition": {"voltage_centered": True, "time_centered_seconds": True},
        "design": {
            "voltage_centered": True,
            "time_centered_seconds": True,
            "U_t_correlation": correlation,
        },
        "regressions": regressions,
        "losses_are_distinct": True,
        "no_ordering_time_substitution": True,
    }


def derive_model_observables(
    group: Mapping[str, Any], model_id: str, model: Mapping[str, Any], settings: Any
) -> dict[str, Any]:
    records = model.get("records", []) if isinstance(model, Mapping) else []
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        records = []
    source_records = group.get("records", []) if isinstance(group, Mapping) else []
    source_by_id = {
        str(row.get("record_id")): row
        for row in source_records
        if isinstance(row, Mapping) and row.get("record_id") is not None
    }
    # The numerical engine intentionally keeps fitted curves compact.  Carry
    # only source timestamp/metadata identity into the diagnostics view; never
    # infer time from record ordering.
    diagnostic_records = []
    for row in records:
        if not isinstance(row, Mapping):
            continue
        source = source_by_id.get(str(row.get("record_id")), {})
        diagnostic_records.append(
            {
                **row,
                "timestamp": row.get("timestamp", source.get("timestamp")),
                "metadata": row.get("metadata", source.get("metadata", {})),
            }
        )
    records = diagnostic_records
    record_observations = [
        _record_observables(record, settings, model) for record in records
    ]
    trajectories = (
        _trajectory(model, records, settings, record_observations, group)
        if records
        else {"status": "unavailable", "reason": "no_records"}
    )
    return {
        "status": "available" if records else "unavailable",
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "model_id": model_id,
        "records": record_observations,
        "components": {
            role: [
                row.get("components", {}).get(role, {}) for row in record_observations
            ]
            for role in _role_ids(settings)
        },
        "trajectories": trajectories,
        "ratios": positive_area_ratios(record_observations, settings),
        "registration": registration_series(
            records,
            reference_record_id=getattr(settings, "reference_record_id", None),
            settings=settings,
        ),
        "counterfactuals": counterfactual_diagnostics(records, settings, model),
        "timestamp_diagnostics": timestamp_diagnostics(
            records, record_observations, settings
        ),
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
    }


def _spot_key(identity: Mapping[str, Any]) -> str:
    return str(identity.get("source_spot_id", identity.get("spot_label", "unknown")))


def _usable_spot_identifier(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    token = value.strip()
    return token if token and token.casefold() != "unknown" else None


def summarize_spot_observations(
    observations: Sequence[Mapping[str, Any]],
    *,
    value_key: str = "value",
    expected_spot_ids: Sequence[str] | None = None,
    scope_fields: Sequence[str] = ("metal", "electrode_id", "cohort"),
    approved_band: bool = False,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Combine spots with equal weights and retain missing-ID reasons."""
    expected = (
        [str(item) for item in expected_spot_ids]
        if expected_spot_ids is not None
        else []
    )
    if len(expected) != len(set(expected)) or any(
        _usable_spot_identifier(item) is None for item in expected
    ):
        raise ValueError("expected_spot_ids must be explicit, nonempty, and unique")
    unidentified = []
    used: dict[str, list[float]] = {}
    rows_by_spot: dict[str, Mapping[str, Any]] = {}
    for row in observations:
        spot = _usable_spot_identifier(row.get("spot_id")) or _usable_spot_identifier(
            row.get("source_spot_id")
        )
        if spot is None:
            unidentified.append(
                {
                    "group_id": row.get("group_id"),
                    "reason": "physical_or_source_spot_identity_unavailable",
                }
            )
            continue
        if expected_spot_ids is not None and spot not in expected:
            raise ValueError("observed SPOT is outside the declared denominator")
        value = row.get(value_key)
        rows_by_spot[spot] = row
        if (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(float(value))
        ):
            used.setdefault(spot, []).append(float(value))
    if expected_spot_ids is None:
        expected = sorted(rows_by_spot)
    missing = []
    for spot in expected:
        if spot not in used:
            source = rows_by_spot.get(spot, {})
            missing.append(
                {
                    "spot_id": spot,
                    "reason": source.get("reason", "not_observed_or_unavailable"),
                }
            )
    values = [float(np.mean(parts)) for parts in used.values() if parts]
    n_used = len(values)
    arithmetic_mean = float(np.mean(values)) if values else None
    sd = float(np.std(values, ddof=1)) if n_used >= 2 else None
    sem = float(sd / np.sqrt(n_used)) if sd is not None else None
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    if sem is not None:
        critical = float(student_t.ppf((1.0 + confidence_level) / 2.0, n_used - 1))
        t_ci = {
            "status": "available",
            "confidence_level": confidence_level,
            "lower": arithmetic_mean - critical * sem,
            "upper": arithmetic_mean + critical * sem,
            "df": n_used - 1,
        }
    else:
        t_ci = {
            "status": "unavailable_single_or_missing_spot_variance",
            "confidence_level": confidence_level,
            "lower": None,
            "upper": None,
            "df": max(n_used - 1, 0),
        }
    # Approved-band REML is intentionally restricted to rows carrying a
    # declared within-spot variance.  Without that variance, treating the
    # across-spot SD as a within-spot error would invent a random effect.
    within_variances = []
    spot_means = []
    for spot, parts in used.items():
        source = rows_by_spot.get(spot, {})
        within_sd = source.get("within_sd")
        within_n = source.get("within_n", 1)
        if (
            not isinstance(within_sd, (bool, np.bool_))
            and isinstance(within_sd, (int, float, np.integer, np.floating))
            and np.isfinite(within_sd)
            and float(within_sd) > 0.0
            and isinstance(within_n, (int, np.integer))
            and not isinstance(within_n, (bool, np.bool_))
            and within_n > 0
        ):
            within_variances.append(float(within_sd) ** 2 / float(within_n))
            spot_means.append(float(np.mean(parts)))
    reml = {
        "status": "not_estimated_without_approved_band_random_effect_context",
        "tau": None,
        "mean": None,
        "variance": None,
    }
    if approved_band and len(spot_means) >= 2 and len(spot_means) == n_used:
        yi = np.asarray(spot_means, dtype=float)
        vi = np.asarray(within_variances, dtype=float)

        def restricted_objective(tau2: float) -> float:
            total = vi + float(tau2)
            weights = 1.0 / total
            weighted_mean = float(np.sum(weights * yi) / np.sum(weights))
            return float(
                0.5
                * (
                    np.log(total).sum()
                    + np.log(np.sum(weights))
                    + np.sum(weights * (yi - weighted_mean) ** 2)
                )
            )

        upper = max(30.0, float(np.var(yi, ddof=1) * 100.0), float(np.max(vi) * 100.0))
        optimum = minimize_scalar(
            restricted_objective,
            bounds=(0.0, upper),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if not optimum.success or not np.isfinite(optimum.fun):
            raise RuntimeError("REML optimization failed; no tau fallback is permitted")
        tau2 = 0.0 if restricted_objective(0.0) <= optimum.fun else float(optimum.x)
        weights = 1.0 / (vi + tau2)
        reml_mean = float(np.sum(weights * yi) / np.sum(weights))
        reml_sem = float(1.0 / np.sqrt(np.sum(weights)))
        reml = {
            "status": "available",
            "method": "restricted_gaussian_likelihood_random_intercept",
            "tau": float(np.sqrt(tau2)),
            "tau2": float(tau2),
            "mean": reml_mean,
            "variance": reml_sem**2,
            "n": len(yi),
            "objective": float(restricted_objective(tau2)),
        }
    elif approved_band:
        reml["status"] = "unavailable_missing_within_spot_variances"
    within_spot_summary = {
        spot: {
            "mean": float(np.mean(parts)),
            "n_sweep_values": len(parts),
            "status": "available",
        }
        for spot, parts in used.items()
        if parts
    }
    result: dict[str, Any] = {
        "status": (
            "partial"
            if values and unidentified
            else "available" if values else "unavailable"
        ),
        "scope": "within_source_spot_sweep_summary_then_equal_spot_weights",
        "within_source_spot_sweep": within_spot_summary,
        "n_expected": None if unidentified else len(expected),
        "n_expected_known": len(expected),
        "n_unidentified_rows": len(unidentified),
        "unidentified_rows": unidentified,
        "denominator_status": (
            "unknown_missing_spot_identity"
            if unidentified
            else "declared_identified_spots"
        ),
        "n_used": n_used,
        "missing": missing,
        "missing_ids_reasons": missing,
        "equal_spot_weights": True,
        "mean": arithmetic_mean,
        "arithmetic_mean": arithmetic_mean,
        "sd_ddof1": sd,
        "sem": sem,
        "single_spot_status": "unavailable_sd_sem" if n_used == 1 else None,
        "scope_fields": list(scope_fields),
        "calibrated_coverage": False,
        "replication_caveat": "Descriptive source-SPOT summaries; physical independence must be established by acquisition metadata.",
        "approved_band_only": bool(approved_band),
        "reml": reml,
        "reml_mean": reml.get("mean"),
        "reml_variance": reml.get("variance"),
        "tau": reml.get("tau"),
        "t_ci": t_ci,
    }
    return result


def _counterfactual_rigid_shift_slope(
    counterfactuals: Mapping[str, Any],
) -> dict[str, Any]:
    """Estimate a descriptive slope from recorded normalized CC shifts.

    The source rows are produced by :func:`counterfactual_diagnostics` and
    therefore contain only the fitted CC-envelope counterfactual registration.
    This helper intentionally does not inspect the raw whole-spectrum
    registration series.  The result is a point estimate: registration
    covariance is not propagated by the observed-profile diagnostics.
    """
    unavailable = {
        "status": "unavailable",
        "slope_cm1_per_v": None,
        "intercept_cm1": None,
        "n": 0,
        "n_actual_voltages": 0,
        "units": "cm^-1/V",
        "scope": (
            "descriptive_OLS_on_recorded_normalized_CC_envelope_counterfactual_"
            "registration"
        ),
        "reference_covariance_status": (
            "not_propagated_point_estimate_only_unless_bootstrap"
        ),
    }
    rows = (
        counterfactuals.get("normalized_cc_envelope", [])
        if isinstance(counterfactuals, Mapping)
        else []
    )
    points: list[tuple[float, float]] = []
    for row in rows if isinstance(rows, Sequence) else ():
        if not isinstance(row, Mapping):
            continue
        if str(row.get("status", "")).startswith("unavailable"):
            continue
        registration = row.get("registration")
        registration = (
            registration if isinstance(registration, Mapping) else row
        )
        if registration.get("status") not in {"available", "reference"}:
            continue
        try:
            voltage = float(row.get("voltage"))
            shift = float(registration.get("shift_cm1"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(voltage) and np.isfinite(shift):
            points.append((voltage, shift))
    if len(points) < 2:
        return {
            **unavailable,
            "reason": "fewer_than_two_actual_voltages",
        }
    x = np.asarray([point[0] for point in points], dtype=float)
    y = np.asarray([point[1] for point in points], dtype=float)
    unique_voltages = np.unique(x)
    if unique_voltages.size < 2:
        return {
            **unavailable,
            "reason": "fewer_than_two_distinct_actual_voltages",
            "n": int(x.size),
            "n_actual_voltages": int(unique_voltages.size),
        }
    centered = x - float(np.mean(x))
    denominator = float(np.dot(centered, centered))
    if denominator <= 0.0 or not np.isfinite(denominator):
        return {
            **unavailable,
            "reason": "nonvarying_actual_voltage",
            "n": int(x.size),
            "n_actual_voltages": int(unique_voltages.size),
        }
    slope = float(np.dot(centered, y - float(np.mean(y))) / denominator)
    intercept = float(np.mean(y) - slope * np.mean(x))
    residual = y - (intercept + slope * x)
    return {
        "status": "available",
        "slope_cm1_per_v": slope,
        "intercept_cm1": intercept,
        "loss_cm2": float(np.dot(residual, residual)),
        "n": int(x.size),
        "n_actual_voltages": int(unique_voltages.size),
        "units": "cm^-1/V",
        "scope": (
            "descriptive_OLS_on_recorded_normalized_CC_envelope_counterfactual_"
            "registration"
        ),
        "reference_covariance_status": (
            "not_propagated_point_estimate_only_unless_bootstrap"
        ),
    }


def spot_summaries(groups, *, model_ids=None, roles=None):
    """Keep model, role, potential and acquisition strata separate.

    A group/sweep contributes once at each potential; sweeps then contribute
    equally within an actual SPOT. Never average a voltage trajectory into an
    undifferentiated spectral measurement.
    """
    fields = ("metal", "compound", "cohort", "electrode_id", "batch_id")
    scoped = {}
    for group in groups:
        identity = group.get("identity", {})
        scope = tuple(str(identity.get(f, "unknown")) for f in fields)
        scoped.setdefault(scope, []).append(group)
    output = {}
    for scope, selected in scoped.items():

        def spot_id(group):
            identity = group.get("identity", {})
            return (
                _usable_spot_identifier(identity.get("physical_spot_id"))
                or _usable_spot_identifier(identity.get("source_spot_id"))
                or _usable_spot_identifier(group.get("source_spot_id"))
            )

        def counterfactual_reference_voltage(group, model_id):
            value = (
                group.get("models", {})
                .get(model_id, {})
                .get("observables", {})
                .get("counterfactuals", {})
                .get("reference_voltage")
            )
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                return None
            reference = float(value)
            return reference if np.isfinite(reference) else None

        expected = sorted(
            {identifier for g in selected if (identifier := spot_id(g)) is not None}
        )
        models = (
            list(model_ids)
            if model_ids is not None
            else sorted({name for g in selected for name in g.get("models", {})})
        )
        role_names = (
            list(roles)
            if roles is not None
            else sorted(
                {
                    canonical_role(v["role"])
                    for g in selected
                    for m in g.get("models", {}).values()
                    for v in m.get("parameter_map", {}).get("centers", {}).values()
                }
            )
        )
        potentials = sorted(
            {
                float(r["voltage"])
                for g in selected
                for r in g.get("records", [])
                if r.get("voltage") is not None
            }
        )
        for model_id in models:
            metrics = [
                ("center_slope_cm1_per_v", role, None, None)
                for role in role_names
            ]
            metrics.append(
                (
                    "cc_envelope_rigid_shift_slope_cm1_per_v",
                    "CC_envelope",
                    None,
                    None,
                )
            )
            metrics += [
                (quantity, role, voltage, None)
                for voltage in potentials
                for role in role_names
                for quantity in ("center_cm1", "full_axis_area", "observed_fwhm_cm1")
            ]
            metrics += [
                (quantity, "CC_envelope", voltage, None)
                for voltage in potentials
                for quantity in ("apex_cm1", "centroid_cm1")
            ]
            reference_voltages = sorted(
                {
                    reference
                    for group in selected
                    if (
                        reference := counterfactual_reference_voltage(group, model_id)
                    )
                    is not None
                }
            )
            if any(
                counterfactual_reference_voltage(group, model_id) is None
                for group in selected
            ):
                reference_voltages.append(None)
            metrics += [
                (
                    "registration_shift_cm1",
                    "CC_envelope",
                    voltage,
                    reference_voltage,
                )
                for voltage in potentials
                for reference_voltage in reference_voltages
            ]
            for quantity, role, voltage, reference_voltage in metrics:
                metric_groups = selected
                metric_expected = expected
                if quantity == "registration_shift_cm1":
                    metric_groups = [
                        group
                        for group in selected
                        if counterfactual_reference_voltage(group, model_id)
                        == reference_voltage
                    ]
                    metric_expected = sorted(
                        {
                            identifier
                            for group in metric_groups
                            if (identifier := spot_id(group)) is not None
                        }
                    )
                rows = []
                for group in metric_groups:
                    model = group.get("models", {}).get(model_id, {})
                    identified_spot = spot_id(group)
                    eligible = (
                        identified_spot is not None
                        and model.get("optimizer", {}).get("converged") is True
                        and model.get("noise", {}).get("converged") is True
                    )
                    values = []
                    observations = model.get("observables", {})
                    if eligible:
                        if quantity == "center_slope_cm1_per_v":
                            values = [
                                v.get("slope_cm1_per_v")
                                for v in model.get("parameter_map", {})
                                .get("centers", {})
                                .values()
                                if canonical_role(v.get("role", "")) == role
                            ]
                        elif quantity == "cc_envelope_rigid_shift_slope_cm1_per_v":
                            slope = _counterfactual_rigid_shift_slope(
                                observations.get("counterfactuals", {})
                            )
                            if slope.get("status") == "available":
                                values = [slope.get("slope_cm1_per_v")]
                        elif quantity == "registration_shift_cm1":
                            if reference_voltage is not None:
                                values = [
                                    r.get("registration", {}).get("shift_cm1")
                                    for r in observations.get(
                                        "counterfactuals", {}
                                    ).get("normalized_cc_envelope", [])
                                    if r.get("voltage") == voltage
                                    and r.get("registration", {}).get("status")
                                    in {"available", "reference"}
                                ]
                        else:
                            for row in observations.get("records", []):
                                if row.get("voltage") != voltage:
                                    continue
                                if role == "CC_envelope":
                                    envelope = row.get("cc_envelope", {})
                                    value = envelope.get(
                                        (
                                            "finite_window"
                                            if quantity == "centroid_cm1"
                                            else "continuous_envelope"
                                        ),
                                        {},
                                    ).get(quantity)
                                else:
                                    value = (
                                        row.get("components", {})
                                        .get(role, {})
                                        .get(quantity)
                                    )
                                values.append(value)
                    finite = [
                        float(v)
                        for v in values
                        if isinstance(v, (int, float)) and np.isfinite(v)
                    ]
                    row = {
                        "spot_id": identified_spot,
                        "sweep_id": group.get("identity", {}).get(
                            "sweep_id", "unknown"
                        ),
                        "group_id": group["group_id"],
                        "value": float(np.mean(finite)) if finite else None,
                        "reason": (
                            "conditional_observed_profile"
                            if finite
                            else (
                                "physical_or_source_spot_identity_unavailable"
                                if identified_spot is None
                                else (
                                    "model_not_numerically_converged"
                                    if not eligible
                                    else (
                                        "counterfactual_reference_voltage_unavailable"
                                        if quantity == "registration_shift_cm1"
                                        and reference_voltage is None
                                        else (
                                            "cc_envelope_rigid_shift_slope_unavailable"
                                            if quantity
                                            == "cc_envelope_rigid_shift_slope_cm1_per_v"
                                            else "quantity_or_potential_missing"
                                        )
                                    )
                                )
                            )
                        ),
                        "source_spot_id": group.get("identity", {}).get(
                            "source_spot_id"
                        ),
                        "model_flags": model.get("flags", []),
                    }
                    if quantity == "registration_shift_cm1":
                        row["reference_voltage"] = reference_voltage
                    rows.append(row)
                summary = summarize_spot_observations(
                    rows,
                    expected_spot_ids=metric_expected,
                    scope_fields=(
                        (*fields, "reference_voltage")
                        if quantity == "registration_shift_cm1"
                        else fields
                    ),
                    approved_band=False,
                )
                key_parts = (*scope, model_id, quantity, role, str(voltage))
                if quantity == "registration_shift_cm1":
                    key_parts = (*key_parts, f"reference_voltage={reference_voltage}")
                key = "|".join(key_parts)
                output[key] = {
                    **summary,
                    "identity": dict(zip(fields, scope)),
                    "model_id": model_id,
                    "quantity": quantity,
                    "role": role,
                    "voltage": voltage,
                    **(
                        {"reference_voltage": reference_voltage}
                        if quantity == "registration_shift_cm1"
                        else {}
                    ),
                    "rows": rows,
                    "units": {
                        "center_slope_cm1_per_v": "cm^-1/V",
                        "cc_envelope_rigid_shift_slope_cm1_per_v": "cm^-1/V",
                        "center_cm1": "cm^-1",
                        "full_axis_area": "counts*cm^-1",
                        "observed_fwhm_cm1": "cm^-1",
                        "apex_cm1": "cm^-1",
                        "centroid_cm1": "cm^-1",
                        "registration_shift_cm1": "cm^-1",
                    }.get(quantity),
                    "quantity_scope": (
                        "descriptive_OLS_on_recorded_normalized_CC_envelope_"
                        "counterfactual_registration_point_estimate_only"
                        if quantity == "cc_envelope_rigid_shift_slope_cm1_per_v"
                        else (
                            "conditional_observed_profile_stratified_by_measured_"
                            "reference_voltage_not_mechanism_or_detection"
                            if quantity == "registration_shift_cm1"
                            else "conditional_observed_profile_not_mechanism_or_detection"
                        )
                    ),
                    "reference_covariance_status": (
                        "not_propagated_point_estimate_only_unless_bootstrap"
                        if quantity
                        in {"cc_envelope_rigid_shift_slope_cm1_per_v", "registration_shift_cm1"}
                        else None
                    ),
                }
    return output


def enrich_result(payload: Mapping[str, Any], settings: Any) -> dict[str, Any]:
    """Add all derived descriptive diagnostics to a solver payload."""
    result = deepcopy(dict(payload))
    groups = result.get("groups", [])
    if not isinstance(groups, list):
        groups = []
    derived_groups = []
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        group_copy = deepcopy(dict(group))
        models = group_copy.get("models", {})
        if isinstance(models, Mapping):
            enriched_models = {}
            for model_id, model in models.items():
                model_copy = (
                    deepcopy(dict(model))
                    if isinstance(model, Mapping)
                    else {"status": "unavailable"}
                )
                diagnostics = derive_model_observables(
                    group_copy, str(model_id), model_copy, settings
                )
                model_copy["observables"] = diagnostics
                enriched_models[str(model_id)] = model_copy
            group_copy["models"] = enriched_models
        derived_groups.append(group_copy)
    result["groups"] = derived_groups
    configured_model_ids = [
        str(model_id) for model_id in getattr(settings, "models", ())
    ]
    recorded_model_ids = [
        str(model_id)
        for group in derived_groups
        for model_id in (
            group.get("models", {}).keys()
            if isinstance(group.get("models", {}), Mapping)
            else ()
        )
    ]
    model_ids = tuple(dict.fromkeys((*configured_model_ids, *recorded_model_ids)))
    range_records: list[dict[str, Any]] = []
    seen_range_ids: set[str] = set()
    for group in derived_groups:
        identity = (
            group.get("identity", {})
            if isinstance(group.get("identity", {}), Mapping)
            else {}
        )
        source_records = group.get("records", [])
        if not isinstance(source_records, Sequence) or isinstance(
            source_records, (str, bytes)
        ):
            source_records = []
        for source_record in source_records:
            if not isinstance(source_record, Mapping):
                continue
            record_id = str(source_record.get("record_id", ""))
            if record_id in seen_range_ids:
                continue
            seen_range_ids.add(record_id)
            range_records.append(
                {
                    "record_id": record_id,
                    "voltage": source_record.get("voltage"),
                    "identity": identity,
                }
            )
    result["diagnostics"] = {
        "scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "voltage_scope": common_voltage_range(range_records),
        "ratio_comparison_policy": "only_comparable_conditions_and_positive_detected_areas; unknowns_unavailable",
        "groups": [
            {
                "group_id": group.get("group_id"),
                "models": {
                    model_id: model.get("observables", {})
                    for model_id, model in (
                        group.get("models", {}).items()
                        if isinstance(group.get("models", {}), Mapping)
                        else ()
                    )
                },
            }
            for group in derived_groups
        ],
        "spot_summaries": spot_summaries(
            derived_groups, model_ids=model_ids, roles=_role_ids(settings)
        ),
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
        "causal_status": "not_estimated",
    }
    return _json_safe(result)


__all__ = [
    "finite_window_observable",
    "continuous_envelope_metrics",
    "register_shift",
    "registration_series",
    "positive_area_ratios",
    "common_voltage_range",
    "comparable_ratio_series",
    "shapley_average",
    "counterfactual_diagnostics",
    "timestamp_diagnostics",
    "derive_model_observables",
    "summarize_spot_observations",
    "spot_summaries",
    "enrich_result",
]
