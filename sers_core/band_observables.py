"""Native-grid band descriptors under the frozen 2026-10-13 protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np

from .background_sensitivity import SensitivityInputs


WINDOWS = {"W_full": (2200.0, 2251.2), "W_inner": (2210.0, 2241.0)}
BACKGROUNDS = ("B_none", "B_endpoint")
OBSERVABLES = ("A", "C", "C_half", "P")
FRACTIONS = {"C_f_0_25": 0.25, "C_f_0_50": 0.50, "C_f_0_75": 0.75}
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


def signed_second_moment(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    *, noise_transform: np.ndarray | None = None,
) -> Observable:
    """Signed second central moment; conditional native-noise delta-method SE."""
    x, y, sigma = _samples(x, y, noise_sigma)
    area = band_area(x, y, sigma, noise_transform=noise_transform)
    if area.value is None:
        return Observable(None, None, area.reason)
    center = _centroid_v2(x, y, sigma, np.arange(x.size), noise_transform)
    if center.value is None:
        return Observable(None, None, center.reason)
    weights = _weights(x)
    squared = (x - center.value)**2
    value = float((weights * squared) @ y / area.value)
    gradient = weights * (squared - value) / area.value
    return _measurement(value, gradient, sigma, noise_transform)


def core_area_ratio(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
) -> Observable:
    """Inner/full signed area ratio with covariance from shared native points."""
    x, y, sigma = _samples(x, y, noise_sigma)
    full = (x >= WINDOWS["W_full"][0]) & (x <= WINDOWS["W_full"][1])
    inner = (x >= WINDOWS["W_inner"][0]) & (x <= WINDOWS["W_inner"][1])
    full_area = band_area(x[full], y[full], sigma[full])
    inner_area = band_area(x[inner], y[inner], sigma[inner])
    if full_area.value is None or inner_area.value is None:
        return Observable(None, None, full_area.reason or inner_area.reason)
    if full_area.value <= 0:
        return Observable(None, None, "non_positive_area")
    full_weights, inner_weights = np.zeros(x.size), np.zeros(x.size)
    full_weights[full], inner_weights[inner] = _weights(x[full]), _weights(x[inner])
    value = inner_area.value / full_area.value
    # Var(R) includes -2*A_inner*Cov(A_inner, A_full)/A_full**3:
    # both area gradients are embedded in the same independent native-noise basis.
    gradient = (inner_weights - value * full_weights) / full_area.value
    return _measurement(value, gradient, sigma, None)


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
    *, protocol_version: str = "v1", native_indices: np.ndarray | None = None,
    acquisition_grid: np.ndarray | None = None,
) -> list[Row]:
    """Evaluate the fixed window/background grid using only masked native data."""
    if protocol_version == "v2.1":
        return _evaluate_record_v2_1(
            x, y, noise_sigma, fit_mask, native_indices, acquisition_grid,
        )
    if protocol_version == "v2":
        return _evaluate_record_v2(
            x, y, noise_sigma, fit_mask, native_indices, acquisition_grid,
        )
    if protocol_version != "v1":
        raise ValueError("Protocol version must be v1, v2 or v2.1.")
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


def evaluate_records(
    context: SensitivityInputs, *, protocol_version: str = "v1",
) -> list[Row]:
    """Use loader-rebuilt intensities and its recorded SPOT/potential identities."""
    identities = {
        row.record_id: (row.spot_id, row.voltage, row.row_status)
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
        spot, voltage, status = identities[record_id]
        applied = status != "individual_only_non_applied"
        potential = float(voltage) if applied and np.isfinite(voltage) else None
        options: Row = {}
        if protocol_version in ("v2", "v2.1"):
            source = getattr(context, "records_by_id", {}).get(record_id)
            if source is not None:
                grid = np.sort(np.asarray(source.wavenumbers, dtype=float))
                options = {"acquisition_grid": grid, "native_indices": np.searchsorted(grid, x)}
        for values in evaluate_record(x, y, sigma, mask, protocol_version=protocol_version, **options):
            rows.append({
                "region_id": context.region.region_id, "spot_id": spot,
                "record_id": record_id, "potential_v": potential,
                "potential_reason": (
                    "non_applied_potential" if not applied else
                    None if potential is not None else "non_finite_potential"
                ),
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


def slope_rows(
    records: Sequence[Mapping[str, Any]], *, protocol_version: str = "v1",
) -> list[Row]:
    """Descriptive WLS and OLS slopes for every SPOT/window/background/observable."""
    if protocol_version in ("v2", "v2.1"):
        return _slope_rows_v2(records, protocol_version=protocol_version)
    if protocol_version != "v1":
        raise ValueError("Protocol version must be v1, v2 or v2.1.")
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


def _centroid_v2(
    x: np.ndarray, y: np.ndarray, sigma: np.ndarray, indices: np.ndarray,
    noise_transform: np.ndarray | None,
) -> Observable:
    if indices.size < 2:
        return Observable(None, None, "fewer_than_two_native_points")
    weights = _weights(x[indices])
    area = float(weights @ y[indices])
    if not np.isfinite(area):
        return Observable(None, None, "non_finite_propagation")
    if area <= 0:
        return Observable(None, None, "non_positive_area")
    origin = float(x[indices[0]])
    value = origin + float((weights * (x[indices] - origin)) @ y[indices] / area)
    gradient = np.zeros(x.size)
    gradient[indices] = weights * (x[indices] - value) / area
    return _measurement(value, gradient, sigma, noise_transform)


def _native_indices(x: np.ndarray, indices: np.ndarray | None) -> np.ndarray:
    native = np.arange(x.size) if indices is None else np.asarray(indices)
    if (
        native.shape != x.shape or not np.issubdtype(native.dtype, np.integer)
        or np.any(native < 0) or np.any(np.diff(native) <= 0)
    ):
        raise ValueError("Native indices must be matching strictly ascending nonnegative integers.")
    return native


def _fraction_selection(
    x: np.ndarray, y: np.ndarray, native: np.ndarray, fraction: float,
) -> tuple[np.ndarray, Row]:
    diagnostics: Row = {
        "fraction": fraction, "first_native_index": None, "last_native_index": None,
        "first_x_cm1": None, "last_x_cm1": None, "n_points": 0,
        "maximum_x_cm1": None, "maximum_native_index": None,
        "maximum_tie_count": 0, "maximum_tied": False,
        "boundary_contact": False, "left_boundary_contact": False,
        "right_boundary_contact": False, "reason": None,
    }
    if not x.size:
        diagnostics["reason"] = "no_native_points"
        return np.asarray([], dtype=int), diagnostics
    maximum = int(np.argmax(y))
    ties = int(np.count_nonzero(y == y[maximum]))
    diagnostics.update({
        "maximum_x_cm1": float(x[maximum]), "maximum_native_index": int(native[maximum]),
        "maximum_tie_count": ties, "maximum_tied": ties > 1,
    })
    if y[maximum] <= 0:
        diagnostics["reason"] = "non_positive_maximum"
        return np.asarray([], dtype=int), diagnostics
    threshold = fraction * y[maximum]
    first = last = maximum
    while (
        first > 0 and native[first] == native[first - 1] + 1
        and y[first - 1] >= threshold
    ):
        first -= 1
    while (
        last + 1 < x.size and native[last + 1] == native[last] + 1
        and y[last + 1] >= threshold
    ):
        last += 1
    indices = np.arange(first, last + 1)
    diagnostics.update({
        "first_native_index": int(native[first]), "last_native_index": int(native[last]),
        "first_x_cm1": float(x[first]), "last_x_cm1": float(x[last]),
        "n_points": int(indices.size), "boundary_contact": first == 0 or last == x.size - 1,
        "left_boundary_contact": first == 0, "right_boundary_contact": last == x.size - 1,
        "reason": "fewer_than_two_native_points" if indices.size < 2 else None,
    })
    return indices, diagnostics


def fraction_centroid(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray, fraction: float,
    *, native_indices: np.ndarray | None = None,
    noise_transform: np.ndarray | None = None,
) -> Observable:
    """V2 signed centroid of the maximum's contiguous native fraction run."""
    if fraction not in FRACTIONS.values():
        raise ValueError("The frozen fractions are 0.25, 0.50 and 0.75.")
    x, y, sigma = _samples(x, y, noise_sigma)
    native = _native_indices(x, native_indices)
    indices, diagnostics = _fraction_selection(x, y, native, fraction)
    if diagnostics["reason"]:
        return Observable(None, None, diagnostics["reason"])
    return _centroid_v2(x, y, sigma, indices, noise_transform)


def _evaluate_record_v2(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    fit_mask: np.ndarray | None, native_indices: np.ndarray | None,
    acquisition_grid: np.ndarray | None,
) -> list[Row]:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Native x and y must be matching one-dimensional arrays.")
    if np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError("Native coordinates must be finite and strictly ascending.")
    native = _native_indices(x, native_indices)
    sigma = np.broadcast_to(np.asarray(noise_sigma, dtype=float), x.shape)
    mask = np.ones(x.shape, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if mask.shape != x.shape:
        raise ValueError("Fit mask and native arrays must have matching shapes.")
    grid = x if acquisition_grid is None else np.asarray(acquisition_grid, dtype=float)
    if grid.ndim != 1 or np.any(~np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError("The acquisition grid must be finite and strictly ascending.")
    support_bound = acquisition_grid is not None and native_indices is not None
    if support_bound and (
        np.any(native >= grid.size) or not np.array_equal(grid[native], x)
    ):
        raise ValueError("Native indices must bind samples to the declared acquisition grid.")
    bindings = {
        "acquisition_grid_sha256": (
            sha256(np.asarray(grid, dtype="<f8").tobytes()).hexdigest()
            if acquisition_grid is not None else None
        ),
        "native_indices_sha256": (
            sha256(np.asarray(native, dtype="<i8").tobytes()).hexdigest()
            if native_indices is not None else None
        ),
        "active_mask_sha256": sha256(np.asarray(mask, dtype="u1").tobytes()).hexdigest(),
    }
    rows = []
    for window, (lower, upper) in WINDOWS.items():
        nominal = (x >= lower) & (x <= upper)
        selected = nominal & mask & np.isfinite(y)
        xx, yy, ss, nn = x[selected], y[selected], sigma[selected], native[selected]
        observed = native[nominal]
        expected = (
            np.flatnonzero((grid >= lower) & (grid <= upper))
            if support_bound else observed
        )
        missing_indices = np.setdiff1d(expected, observed)
        missing = int(missing_indices.size)
        if not support_bound:
            missing = int(np.sum(np.maximum(np.diff(observed) - 1, 0)))
        covered = bool(grid.size and grid[0] <= lower and grid[-1] >= upper)
        masked = int(np.count_nonzero(nominal & ~mask))
        absent_intensity = int(np.count_nonzero(nominal & mask & ~np.isfinite(y)))
        complete = support_bound and covered and not (missing or masked or absent_intensity)
        support_reason = (
            "acquisition_grid_unbound" if not support_bound else
            None if complete else "incomplete_window_support"
        )
        if complete:
            xx, yy, ss = _samples(xx, yy, ss)
        for background in BACKGROUNDS:
            values, transform = yy, None
            reason = support_reason
            anchors_left: list[int] = []
            anchors_right: list[int] = []
            if background == "B_endpoint" and complete:
                anchors_left, anchors_right = nn[:5].tolist(), nn[-5:].tolist()
                try:
                    values, transform = endpoint_background(xx, yy)
                except ValueError as exc:
                    reason = str(exc)
            row: Row = {
                "protocol_version": "v2", "window": window, "background": background,
                "window_lower_cm1": lower, "window_upper_cm1": upper,
                "sampled_lower_cm1": float(xx[0]) if xx.size else None,
                "sampled_upper_cm1": float(xx[-1]) if xx.size else None,
                "n_points": int(xx.size), "n_expected_points": int(expected.size) + missing
                if not support_bound else int(expected.size),
                "n_masked_points": masked, "n_missing_points": missing + absent_intensity,
                "acquisition_covers_window": covered, "complete_window_support": complete,
                "support_status": "unknown" if not support_bound else
                "complete" if complete else "incomplete",
                "support_reason": support_reason, "native_indices": nn.tolist(),
                "expected_native_indices": expected.tolist(), "fit_mask": mask[nominal].tolist(),
                **bindings,
                "masked_indices": native[nominal & ~mask].tolist(),
                "missing_indices": np.union1d(
                    missing_indices, native[nominal & mask & ~np.isfinite(y)],
                ).tolist(),
                "endpoint_left_native_indices": anchors_left,
                "endpoint_right_native_indices": anchors_right,
                "endpoint_anchor_overlap": bool(set(anchors_left) & set(anchors_right)),
                "endpoint_line_cm1_intensity": (
                    [[float(xx[:5].mean()), float(yy[:5].mean())],
                     [float(xx[-5:].mean()), float(yy[-5:].mean())]]
                    if background == "B_endpoint" and reason is None else None
                ),
                "native_x_cm1": xx.tolist(), "native_corrected_intensity": (
                    yy.tolist() if np.all(np.isfinite(yy)) else []
                ),
            }
            results = {
                name: Observable(None, None, reason) for name in OBSERVABLES
            } if reason else {
                "A": band_area(xx, values, ss, noise_transform=transform),
                "C": _centroid_v2(xx, values, ss, np.arange(xx.size), transform),
                "C_half": fraction_centroid(
                    xx, values, ss, 0.5, native_indices=nn, noise_transform=transform,
                ),
                "P": parabola_peak(xx, values, ss, noise_transform=transform),
            }
            fractions = {"C_half": 0.5, **(FRACTIONS if window == "W_full" else {})}
            for name, fraction in fractions.items():
                indices, diagnostics = _fraction_selection(xx, values, nn, fraction) if not reason else (
                    np.asarray([], dtype=int), _fraction_selection(
                        np.asarray([]), np.asarray([]), np.asarray([], dtype=int), fraction,
                    )[1],
                )
                if reason:
                    diagnostics["reason"] = reason
                result = results["C_half"] if fraction == 0.5 else (
                    Observable(None, None, reason or diagnostics["reason"])
                    if reason or diagnostics["reason"] else
                    _centroid_v2(xx, values, ss, indices, transform)
                )
                results[name] = result
                diagnostics["reason"] = result.reason
                for key, value in diagnostics.items():
                    row[f"{name}_{key}"] = value
            for name, result in results.items():
                outside = result.value is not None and name.startswith("C") and not (
                    lower <= result.value <= upper
                )
                row.update({
                    name: result.value, f"{name}_se": result.se,
                    f"{name}_reason": result.reason, f"{name}_se_reason": result.se_reason,
                    f"{name}_flag": "centroid_outside_window" if outside else None,
                })
            rows.append(row)
    return rows


def _evaluate_record_v2_1(
    x: np.ndarray, y: np.ndarray, noise_sigma: float | np.ndarray,
    fit_mask: np.ndarray | None, native_indices: np.ndarray | None,
    acquisition_grid: np.ndarray | None,
) -> list[Row]:
    rows = _evaluate_record_v2(x, y, noise_sigma, fit_mask, native_indices, acquisition_grid)
    x = np.asarray(x, dtype=float)
    sigma = np.broadcast_to(np.asarray(noise_sigma, dtype=float), x.shape)
    native = _native_indices(x, native_indices)
    for row in rows:
        row["protocol_version"] = "v2.1"
        if row["window"] != "W_full":
            continue
        selected = np.isin(native, row["native_indices"])
        xx, yy, ss = x[selected], np.asarray(row["native_corrected_intensity"]), sigma[selected]
        reason = row["A_reason"] or row["C_reason"]
        if reason:
            moment = Observable(None, None, reason)
        else:
            values, transform = (
                endpoint_background(xx, yy) if row["background"] == "B_endpoint" else (yy, None)
            )
            moment = signed_second_moment(xx, values, ss, noise_transform=transform)
        row.update({
            "M2_signed": moment.value, "M2_signed_se": moment.se,
            "M2_signed_reason": moment.reason, "M2_signed_se_reason": moment.se_reason,
            "negative_M2_flag": moment.value is not None and moment.value < 0,
        })
        if row["background"] == "B_none":
            inner = next(
                member for member in rows
                if member["window"] == "W_inner" and member["background"] == "B_none"
            )
            reason = row["A_reason"] or inner["A_reason"]
            ratio = (
                Observable(None, None, reason) if reason else core_area_ratio(xx, yy, ss)
            )
            row.update({
                "R_core": ratio.value, "R_core_se": ratio.se,
                "R_core_reason": ratio.reason, "R_core_se_reason": ratio.se_reason,
                "ratio_outside_unit_interval_flag": ratio.value is not None and not (
                    0 <= ratio.value <= 1
                ),
            })
    return rows


def supplementary_observables(window: str, background: str) -> tuple[str, ...]:
    """The v2.1 supplementary reporting grid, never a primary fallback."""
    if window != "W_full":
        return ()
    return ("M2_signed", "R_core") if background == "B_none" else ("M2_signed",)


def _eligible_reason(row: Mapping[str, Any], name: str, *, weighted: bool = False) -> str | None:
    if row["potential_v"] is None or not np.isfinite(row["potential_v"]):
        return "non_finite_potential"
    if row.get(name) is None:
        return row.get(f"{name}_reason") or "unavailable_observable"
    if not np.isfinite(row[name]):
        return "non_finite_observable"
    if weighted and (
        row.get(f"{name}_se") is None or not np.isfinite(row[f"{name}_se"])
        or row[f"{name}_se"] <= 0
    ):
        return row.get(f"{name}_se_reason") or "non_positive_or_non_finite_standard_error"
    return None


def _slope_details(
    members: Sequence[Mapping[str, Any]], name: str, *, weighted: bool = False,
) -> Row:
    eligible = [row for row in members if _eligible_reason(row, name, weighted=weighted) is None]
    potential = np.asarray([row["potential_v"] for row in eligible], dtype=float)
    values = np.asarray([row[name] for row in eligible], dtype=float)
    errors = np.asarray([row[f"{name}_se"] for row in eligible], dtype=float) if weighted else None
    result = linear_slope(potential, values, errors)
    intercept = None
    if result.value is not None:
        weights = (float(np.min(errors)) / errors)**2 if errors is not None else np.ones(values.size)
        intercept = float(weights @ (values - result.value * potential) / weights.sum())
    return {
        "slope": result.value, "se": result.se, "reason": result.reason,
        "se_reason": result.se_reason, "intercept": intercept,
        "n": len(eligible), "record_ids": [row["record_id"] for row in eligible],
        "excluded_record_ids": [row["record_id"] for row in members if row not in eligible],
        "exclusions": [
            {"record_id": row["record_id"], "reason": _eligible_reason(row, name, weighted=weighted)}
            for row in members if row not in eligible
        ],
        "potential_min_v": float(potential.min()) if potential.size else None,
        "potential_max_v": float(potential.max()) if potential.size else None,
        "residuals": [
            {"record_id": row["record_id"], "potential_v": row["potential_v"],
             "value": row[name], "residual": (
                 float(row[name] - intercept - result.value * row["potential_v"])
                 if intercept is not None and result.value is not None else None
             )}
            for row in eligible
        ],
    }


def _slope_rows_v2(
    records: Sequence[Mapping[str, Any]], *, protocol_version: str = "v2",
) -> list[Row]:
    rows = []
    for region, spot in sorted({(row["region_id"], row["spot_id"]) for row in records}):
        for window in WINDOWS:
            for background in BACKGROUNDS:
                members = [
                    row for row in records
                    if (row["region_id"], row["spot_id"], row["window"], row["background"])
                    == (region, spot, window, background)
                ]
                for name in (
                    *OBSERVABLES, *(FRACTIONS if window == "W_full" else ()),
                    *(supplementary_observables(window, background)
                      if protocol_version == "v2.1" else ()),
                ):
                    ols, wls = _slope_details(members, name), _slope_details(members, name, weighted=True)
                    row: Row = {
                        "region_id": region, "spot_id": spot, "window": window,
                        "background": background, "observable": name,
                        "units": (
                            "native intensity * cm-1 / V" if name == "A" else
                            "(cm-1)^2 / V" if name == "M2_signed" else
                            "1 / V" if name == "R_core" else "cm-1 / V"
                        ),
                        "default_summary": "OLS with intercept",
                        "sensitivity_summary": "WLS with intercept; conditional on supplied SE model",
                        "summary_order": ["OLS", "WLS"], "record_set": "all_eligible",
                        "n_records": len(members), "n_ols": ols["n"], "n_wls": wls["n"],
                        "wls_weight_policy": "1/SE^2; only finite positive SE",
                        "alias_of": "C_half" if name == "C_f_0_50" else None,
                    }
                    for prefix, details in (("ols", ols), ("weighted", wls)):
                        for field, value in details.items():
                            if field not in ("n", "excluded_record_ids"):
                                row[f"{prefix}_{field}"] = value
                    row["ols_excluded_record_ids"] = ols["excluded_record_ids"]
                    row["wls_excluded_record_ids"] = wls["excluded_record_ids"]
                    rows.append(row)
    return rows


def common_record_comparison_rows(
    records: Sequence[Mapping[str, Any]], *, protocol_version: str = "v2",
) -> list[Row]:
    """Compare C definitions by OLS on their shared eligible records, without difference SEs."""
    rows = []
    for region, spot in sorted({(row["region_id"], row["spot_id"]) for row in records}):
        primary = {
            row["record_id"]: row for row in records
            if (row["region_id"], row["spot_id"], row["window"], row["background"])
            == (region, spot, "W_full", "B_none")
        }
        for window in WINDOWS:
            for background in BACKGROUNDS:
                members = [
                    row for row in records
                    if (row["region_id"], row["spot_id"], row["window"], row["background"])
                    == (region, spot, window, background)
                ]
                for name in (
                    "C", "C_half", *(FRACTIONS if window == "W_full" else ()),
                    *(supplementary_observables(window, background)
                      if protocol_version == "v2.1" else ()),
                ):
                    if (window, background, name) == ("W_full", "B_none", "C"):
                        continue
                    common = [
                        row for row in members if row["record_id"] in primary
                        and _eligible_reason(row, name) is None
                        and _eligible_reason(primary[row["record_id"]], "C") is None
                    ]
                    source = [primary[row["record_id"]] for row in common]
                    left, right = _slope_details(source, "C"), _slope_details(common, name)
                    dimensionally_compatible = name not in ("M2_signed", "R_core")
                    row: Row = {
                        "region_id": region, "spot_id": spot, "window": window,
                        "background": background, "observable": name,
                        "reference_window": "W_full", "reference_background": "B_none",
                        "reference_observable": "C", "record_set": "common_eligible",
                        "method": "OLS with intercept", "n_common": len(common),
                        "record_ids": right["record_ids"],
                        "excluded_record_ids": [
                            row["record_id"] for row in members if row not in common
                        ],
                        "exclusions": [
                            {"record_id": row["record_id"],
                             "descriptor_reason": _eligible_reason(row, name),
                             "reference_reason": (
                                 _eligible_reason(primary[row["record_id"]], "C")
                                 if row["record_id"] in primary else "missing_reference_record"
                             )}
                            for row in members if row not in common
                        ],
                        "reference_ols": left, "descriptor_ols": right,
                        "slope_difference": (
                            right["slope"] - left["slope"]
                            if dimensionally_compatible and right["slope"] is not None
                            and left["slope"] is not None else None
                        ),
                        "difference_se": None,
                        "difference_se_reason": "joint_uncertainty_not_modelled",
                        "record_differences": [
                            {"record_id": row["record_id"], "potential_v": row["potential_v"],
                             "reference_C": primary[row["record_id"]]["C"], "descriptor": row[name],
                             "difference": (
                                 row[name] - primary[row["record_id"]]["C"]
                                 if dimensionally_compatible else None
                             )}
                            for row in common
                        ],
                    }
                    if not dimensionally_compatible:
                        row.update({
                            "reference_units": "cm-1",
                            "descriptor_units": "(cm-1)^2" if name == "M2_signed" else "dimensionless",
                            "difference_reason": "dimensionally_incompatible_descriptors",
                        })
                    rows.append(row)
    return rows


def peak_failure_rows(records: Sequence[Mapping[str, Any]]) -> list[Row]:
    """P failures counted separately for each region/window/background condition."""
    rows = []
    for region, window, background in sorted({
        (row["region_id"], row["window"], row["background"]) for row in records
    }):
        members = [
            row for row in records
            if (row["region_id"], row["window"], row["background"]) == (region, window, background)
        ]
        failed = [row for row in members if row["P"] is None]
        reasons = sorted({row["P_reason"] or "unavailable_peak" for row in failed})
        rows.append({
            "region_id": region, "window": window, "background": background,
            "failure_numerator": len(failed), "failure_denominator": len(members),
            "failures_by_reason": {
                reason: sum((row["P_reason"] or "unavailable_peak") == reason for row in failed)
                for reason in reasons
            },
            "failed_record_ids": [row["record_id"] for row in failed],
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
