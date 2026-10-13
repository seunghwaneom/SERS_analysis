"""Native-grid band descriptors under the frozen 2026-10-13 protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .background_sensitivity import SensitivityInputs


WINDOWS = {"W_full": (2200.0, 2251.2), "W_inner": (2210.0, 2241.0)}
BACKGROUNDS = ("B_none", "B_endpoint")
OBSERVABLES = ("A", "C", "C_half", "P")
Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Observable:
    value: float | None
    se: float | None
    reason: str | None = None
    se_reason: str | None = None


def _samples(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.broadcast_to(np.asarray(noise_sigma, dtype=float), x.shape)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Native x and y must be matching one-dimensional arrays.")
    if not all(np.all(np.isfinite(values)) for values in (x, y, sigma)):
        raise ValueError("Native samples and noise sigma must be finite.")
    if np.any(np.diff(x) <= 0) or np.any(sigma < 0):
        raise ValueError("Native x must ascend strictly and noise sigma must be nonnegative.")
    return x, y, sigma


def _weights(x: np.ndarray) -> np.ndarray:
    """Trapezoid coefficients, including the actual native endpoint spacing."""
    weights = np.zeros(x.size)
    intervals = np.diff(x) / 2.0
    weights[:-1] += intervals
    weights[1:] += intervals
    return weights


def _noise_gradient(
    gradient: np.ndarray, noise_transform: np.ndarray | None,
) -> np.ndarray:
    return gradient if noise_transform is None else noise_transform.T @ gradient


def _measurement(
    value: float, gradient: np.ndarray, sigma: np.ndarray,
    noise_transform: np.ndarray | None,
) -> Observable:
    se = float(np.linalg.norm(_noise_gradient(gradient, noise_transform) * sigma))
    if not np.isfinite(value) or not np.isfinite(se):
        return Observable(None, None, "non_finite_propagation")
    return Observable(float(value), se)


def band_area(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    *, noise_transform: np.ndarray | None = None,
) -> Observable:
    """Native trapezoid area and its independent-input-noise standard error."""
    x, y, sigma = _samples(x, y, noise_sigma)
    if x.size < 2:
        return Observable(None, None, "fewer_than_two_native_points")
    weights = _weights(x)
    return _measurement(float(weights @ y), weights, sigma, noise_transform)


def _centroid(
    x: np.ndarray, y: np.ndarray, sigma: np.ndarray, indices: np.ndarray,
    noise_transform: np.ndarray | None,
) -> Observable:
    if indices.size < 2:
        return Observable(None, None, "fewer_than_two_native_points")
    weights = _weights(x[indices])
    area = float(weights @ y[indices])
    if area <= 0:
        return Observable(None, None, "non_positive_area")
    # Center the numerator to avoid cancellation on wavenumbers near 2200.
    origin = float(x[indices[0]])
    relative = x[indices] - origin
    offset = float((weights * relative) @ y[indices] / area)
    gradient = np.zeros(x.size)
    gradient[indices] = weights * (relative - offset) / area
    return _measurement(origin + offset, gradient, sigma, noise_transform)


def centroid(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    *, noise_transform: np.ndarray | None = None,
) -> Observable:
    """Trapezoid centroid with delta-method uncertainty for numerator/area."""
    x, y, sigma = _samples(x, y, noise_sigma)
    return _centroid(x, y, sigma, np.arange(x.size), noise_transform)


def half_height_centroid(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    *, noise_transform: np.ndarray | None = None,
) -> Observable:
    """Centroid of the contiguous half-height run; membership is held fixed."""
    x, y, sigma = _samples(x, y, noise_sigma)
    if x.size == 0:
        return Observable(None, None, "no_native_points")
    maximum = int(np.argmax(y))
    if y[maximum] <= 0:
        return Observable(None, None, "non_positive_maximum")
    half = 0.5 * y[maximum]
    first = last = maximum
    while first > 0 and y[first - 1] >= half:
        first -= 1
    while last + 1 < x.size and y[last + 1] >= half:
        last += 1
    return _centroid(x, y, sigma, np.arange(first, last + 1), noise_transform)


def parabola_peak(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    *, noise_transform: np.ndarray | None = None,
) -> Observable:
    """Vertex of an unweighted least-squares parabola on five native points."""
    x, y, sigma = _samples(x, y, noise_sigma)
    if x.size < 5:
        return Observable(None, None, "fewer_than_five_native_points")
    maximum = int(np.argmax(y))
    if maximum < 2 or maximum + 2 >= x.size:
        return Observable(None, None, "maximum_near_window_edge")
    indices = np.arange(maximum - 2, maximum + 3)
    origin = x[maximum]
    local_x = x[indices] - origin
    design = np.column_stack((local_x**2, local_x, np.ones(5)))
    coefficient_map, _, rank, _ = np.linalg.lstsq(design, np.eye(5), rcond=None)
    if rank != 3:
        return Observable(None, None, "rank_deficient_parabola")
    a, b, _ = coefficient_map @ y[indices]
    if a >= 0:
        return Observable(None, None, "non_negative_curvature")
    vertex = float(origin - b / (2.0 * a))
    if not x[indices[0]] <= vertex <= x[indices[-1]]:
        return Observable(None, None, "vertex_outside_five_point_span")
    # Cov(beta) = L R diag(sigma**2) R.T L.T; R is the optional
    # endpoint-subtraction map. Do not estimate noise from parabola residuals.
    coefficient_gradient = np.asarray([b / (2.0 * a**2), -1.0 / (2.0 * a), 0.0])
    gradient = np.zeros(x.size)
    gradient[indices] = coefficient_gradient @ coefficient_map
    return _measurement(vertex, gradient, sigma, noise_transform)


def endpoint_background(
    x: np.ndarray, y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the line through the first/last five means and return its map."""
    if x.size < 5:
        raise ValueError("endpoint_requires_five_native_points")
    left = np.zeros(x.size)
    right = np.zeros(x.size)
    left[:5] = right[-5:] = 0.2
    left_x, right_x = float(left @ x), float(right @ x)
    if right_x <= left_x:
        raise ValueError("endpoint_means_have_no_span")
    fraction = (x - left_x) / (right_x - left_x)
    transform = np.eye(x.size) - np.outer(1.0 - fraction, left) - np.outer(fraction, right)
    return transform @ y, transform


def evaluate_record(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    fit_mask: np.ndarray | None = None,
) -> list[Row]:
    """Evaluate the fixed window/background grid using only masked native data."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.broadcast_to(np.asarray(noise_sigma, dtype=float), x.shape)
    mask = np.ones(x.shape, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if mask.shape != x.shape or y.shape != x.shape:
        raise ValueError("Fit mask and native arrays must have matching shapes.")
    rows = []
    functions = (band_area, centroid, half_height_centroid, parabola_peak)
    for window, (lower, upper) in WINDOWS.items():
        selected = mask & (x >= lower) & (x <= upper)
        xx, yy, ss = _samples(x[selected], y[selected], sigma[selected])
        for background in BACKGROUNDS:
            values, transform = yy, None
            background_reason = None
            if background == "B_endpoint":
                try:
                    values, transform = endpoint_background(xx, yy)
                except ValueError as exc:
                    background_reason = str(exc)
            row: Row = {
                "window": window, "background": background,
                "window_lower_cm1": lower, "window_upper_cm1": upper,
                "n_points": int(xx.size),
            }
            for name, function in zip(OBSERVABLES, functions, strict=True):
                result = (
                    Observable(None, None, background_reason)
                    if background_reason else function(xx, values, ss, noise_transform=transform)
                )
                row.update({
                    name: result.value, f"{name}_se": result.se,
                    f"{name}_reason": result.reason, f"{name}_se_reason": result.se_reason,
                })
            rows.append(row)
    return rows


def evaluate_records(context: SensitivityInputs) -> list[Row]:
    """Use loader-rebuilt intensities and its recorded SPOT/potential identities."""
    identities = {
        row.record_id: (row.spot_id, row.voltage)
        for matrix in context.matrices for row in matrix.rows
    }
    rows = []
    for record_id, x, y, sigma, mask in zip(
        context.inputs.record_ids, context.inputs.x_values,
        context.inputs.corrected_y_values, context.inputs.sigma_values,
        context.inputs.fit_masks, strict=True,
    ):
        if record_id not in identities:
            raise ValueError(f"Loader matrix has no SPOT/potential identity for {record_id!r}.")
        spot, voltage = identities[record_id]
        potential = float(voltage) if np.isfinite(voltage) else None
        for values in evaluate_record(x, y, sigma, mask):
            rows.append({
                "region_id": context.region.region_id, "spot_id": spot,
                "record_id": record_id, "potential_v": potential,
                "potential_reason": None if potential is not None else "non_finite_potential",
                **values,
            })
    return sorted(rows, key=lambda row: (
        row["spot_id"], row["potential_v"] is None,
        row["potential_v"] if row["potential_v"] is not None else 0.0,
        row["record_id"], row["window"], row["background"],
    ))


def linear_slope(
    potentials: np.ndarray, values: np.ndarray,
    standard_errors: np.ndarray | None = None,
) -> Observable:
    """Slope with intercept: known-noise WLS SE or residual-based OLS SE."""
    potentials, values = np.asarray(potentials, dtype=float), np.asarray(values, dtype=float)
    if potentials.shape != values.shape or potentials.ndim != 1:
        raise ValueError("Slope inputs must be matching vectors.")
    if not np.all(np.isfinite(potentials)) or not np.all(np.isfinite(values)):
        return Observable(None, None, "non_finite_slope_inputs")
    if potentials.size < 2:
        return Observable(None, None, "fewer_than_two_records")
    scale = 1.0
    if standard_errors is None:
        weights = np.ones(potentials.size)
    else:
        errors = np.asarray(standard_errors, dtype=float)
        if errors.shape != potentials.shape:
            raise ValueError("Standard errors must match the slope vectors.")
        if np.any(~np.isfinite(errors)) or np.any(errors <= 0):
            return Observable(None, None, "non_positive_or_non_finite_standard_error")
        scale = float(np.min(errors))
        weights = (scale / errors)**2
    dx = potentials - float(weights @ potentials / weights.sum())
    dy = values - float(weights @ values / weights.sum())
    information = float(weights @ (dx**2))
    if information <= 0:
        return Observable(None, None, "no_potential_span")
    slope = float((weights * dx) @ dy / information)
    if standard_errors is not None:
        se = scale / np.sqrt(information)
    elif potentials.size == 2:
        return Observable(slope, None, se_reason="no_residual_degrees_of_freedom")
    else:
        residual = dy - slope * dx
        se = np.sqrt(float(residual @ residual) / (potentials.size - 2) / information)
    if not np.isfinite(slope) or not np.isfinite(se):
        return Observable(None, None, "non_finite_slope_propagation")
    return Observable(slope, float(se))


def slope_rows(records: Sequence[Mapping[str, Any]]) -> list[Row]:
    """Descriptive WLS and OLS slopes for every SPOT/window/background/observable."""
    rows = []
    groups = sorted({(row["region_id"], row["spot_id"]) for row in records})
    for region, spot in groups:
        for window in WINDOWS:
            for background in BACKGROUNDS:
                members = [
                    row for row in records
                    if (row["region_id"], row["spot_id"], row["window"], row["background"])
                    == (region, spot, window, background)
                ]
                for name in OBSERVABLES:
                    eligible = [
                        row for row in members
                        if row["potential_v"] is not None and row[name] is not None
                    ]
                    weighted = [
                        row for row in eligible
                        if row[f"{name}_se"] is not None and row[f"{name}_se"] > 0
                    ]
                    ols = linear_slope(
                        np.asarray([row["potential_v"] for row in eligible]),
                        np.asarray([row[name] for row in eligible]),
                    )
                    wls = linear_slope(
                        np.asarray([row["potential_v"] for row in weighted]),
                        np.asarray([row[name] for row in weighted]),
                        np.asarray([row[f"{name}_se"] for row in weighted]),
                    )
                    rows.append({
                        "region_id": region, "spot_id": spot, "window": window,
                        "background": background, "observable": name,
                        "units": "native intensity * cm-1 / V" if name == "A" else "cm-1 / V",
                        "n_records": len(members), "n_ols": len(eligible), "n_wls": len(weighted),
                        "ols_slope": ols.value, "ols_se": ols.se,
                        "ols_reason": ols.reason, "ols_se_reason": ols.se_reason,
                        "weighted_slope": wls.value, "weighted_se": wls.se,
                        "weighted_reason": wls.reason, "weighted_se_reason": wls.se_reason,
                        "ols_excluded_record_ids": [
                            row["record_id"] for row in members if row not in eligible
                        ],
                        "wls_excluded_record_ids": [
                            row["record_id"] for row in members if row not in weighted
                        ],
                        "wls_weight_policy": "1/SE^2; only finite positive SE",
                    })
    return rows


def comparison_rows(
    slopes: Sequence[Mapping[str, Any]], shape_sidecar: Mapping[str, Any],
) -> list[Row]:
    """Place C/P beside K=1 shape-center slopes, explicitly different quantities."""
    shape = {
        (row["region_id"], row["spot_id"], row["family"], row["variant"]): row
        for row in shape_sidecar["slopes"]
        if row["component_count"] == 1 and row["component_index"] == 0
    }
    indexed = {
        (row["region_id"], row["spot_id"], row["window"], row["background"], row["observable"]): row
        for row in slopes
    }
    rows = []
    for region, spot in sorted({(row["region_id"], row["spot_id"]) for row in slopes}):
        for window in WINDOWS:
            for background in BACKGROUNDS:
                for family, variant in (
                    ("pseudo_voigt", "width_free"),
                    ("asymmetric_pseudo_voigt", "width_free"),
                    ("asymmetric_pseudo_voigt", "asymmetry_free"),
                ):
                    source = shape.get((region, spot, family, variant))
                    row: Row = {
                        "region_id": region, "spot_id": spot, "window": window,
                        "background": background, "family": family, "component_count": 1,
                        "variant": variant, "comparison_label": "different quantity",
                        "units": "cm-1 / V",
                    }
                    for name in ("C", "P"):
                        descriptor = indexed[(region, spot, window, background, name)]
                        for field in ("weighted_slope", "weighted_se", "weighted_reason",
                                      "ols_slope", "ols_se", "ols_reason"):
                            row[f"{name}_{field}"] = descriptor[field]
                    for name in ("shared", "variant"):
                        value = source.get(f"{name}_slope_cm1_per_v") if source else None
                        if value is not None and not np.isfinite(value):
                            value = None
                        row[f"shape_{name}_center_slope_cm1_per_v"] = value
                        row[f"shape_{name}_reason"] = (
                            source.get("reason") if source and value is not None
                            else (source.get("reason") or "missing_center_slope")
                            if source else "missing_shape_sidecar_row"
                        )
                    rows.append(row)
    return rows
