"""Bounded exploratory peak search, separate from production model decisions.

All candidates use identical native observations, supplied noise and per-record
linear residual backgrounds.  Detected candidate IDs are association evidence,
never identities manufactured for the additional fitted components.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from typing import TYPE_CHECKING, Callable, Literal

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.signal import find_peaks, peak_widths, savgol_filter

from . import peak_search_models as registry

if TYPE_CHECKING:
    from .fitters import RegionModelInput
    from .types import AcquisitionProfile, SelectedRegion


POLICY_VERSION = "adaptive-peak-search/v1"


@dataclass(frozen=True, slots=True)
class AdaptivePeakSearchConfig:
    minimum_fwhm_cm1: float = 0.5
    maximum_fwhm_cm1: float = 80.0
    max_components: int = 3
    fit_attempts: int = 4
    max_nfev: int = 1200
    random_seed: int = 0
    bootstrap_samples: int = 0
    bootstrap_block_length: int = 8
    residual_sigma_threshold: float = 3.0
    shape_policy: Literal["shared", "independent"] = "shared"
    compare_independent_shape: bool = True
    compare_background_modes: bool = False

    def __post_init__(self) -> None:
        for name in ("minimum_fwhm_cm1", "maximum_fwhm_cm1", "residual_sigma_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.minimum_fwhm_cm1 >= self.maximum_fwhm_cm1:
            raise ValueError("Fitting FWHM bounds must be increasing.")
        for name, lower, upper in (
            ("max_components", 1, 6), ("fit_attempts", 1, 32),
            ("max_nfev", 1, 100_000), ("bootstrap_samples", 0, 200),
            ("bootstrap_block_length", 1, 100_000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in {lower}..{upper}.")
        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError("random_seed must be a nonnegative integer.")
        if self.shape_policy not in ("shared", "independent"):
            raise ValueError("Unknown shape policy.")
        if type(self.compare_independent_shape) is not bool:
            raise TypeError("compare_independent_shape must be boolean.")
        if type(self.compare_background_modes) is not bool:
            raise TypeError("compare_background_modes must be boolean.")


@dataclass(frozen=True, slots=True)
class AdaptivePeakSearchResult:
    """Immutable serialized evidence; each view is a detached JSON value."""

    _json: str

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> AdaptivePeakSearchResult:
        validate_adaptive_peak_search_payload(payload)
        return cls(_canonical(payload))

    def to_dict(self) -> dict[str, object]:
        return json.loads(self._json)

    @property
    def input_sha256(self) -> str:
        return str(self.to_dict()["input_sha256"])

    @property
    def evidence_sha256(self) -> str:
        return str(self.to_dict()["evidence_sha256"])


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_exploratory_quantification(value: object, *, model: bool) -> None:
    """An integrity hash cannot authorize stronger permissions on replay."""
    if not isinstance(value, dict):
        raise ValueError("Exploratory quantification must be a mapping.")
    required = {"center" if model else "status": "exploratory_only",
                "slope": "withheld"}
    for name, expected in required.items():
        if value.get(name) != expected:
            raise ValueError(f"Exploratory quantification {name} must remain {expected}.")
    if value.get("final_promotion") is not False:
        raise ValueError("Exploratory quantification cannot authorize final promotion.")
    # Early v1 evidence did not include center_status. Missing descriptive
    # suitability grants no permission; present fields must use the same lane.
    for name in ("status", "center"):
        if name in value and value[name] != "exploratory_only":
            raise ValueError(f"Exploratory quantification {name} is invalid.")
    if "center_status" in value and value["center_status"] not in ("withheld", "conditional_descriptive"):
        raise ValueError("Exploratory quantification center_status is invalid.")


def validate_adaptive_peak_search_payload(payload: dict[str, object]) -> None:
    """Validate the finite evidence envelope without rerunning any fit."""
    if not isinstance(payload, dict) or payload.get("schema") != POLICY_VERSION:
        raise ValueError("Unknown adaptive peak search evidence schema.")
    body = dict(payload)
    claimed = body.pop("evidence_sha256", None)
    if claimed != sha256(_canonical(body).encode()).hexdigest():
        raise ValueError("Adaptive peak search evidence digest mismatch.")
    models = payload.get("models")
    records = payload.get("record_ids")
    if not isinstance(models, list) or not isinstance(records, list) or not records:
        raise ValueError("Adaptive peak search evidence lacks models or records.")
    ids = [model.get("choice_id") for model in models if isinstance(model, dict)]
    if len(ids) != len(models) or len(set(ids)) != len(ids) or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("Adaptive peak search choice IDs must be unique.")
    if payload.get("best_choice_id") not in [None, *ids]:
        raise ValueError("Adaptive peak search winner must belong to its comparison pool.")
    _validate_exploratory_quantification(payload.get("quantification"), model=False)
    for model in models:
        _validate_exploratory_quantification(model.get("quantification"), model=True)


def _check(cancel_check: Callable[[], None] | None) -> None:
    if cancel_check is not None:
        cancel_check()


def _center_quantification(model: dict) -> dict:
    """Keep descriptive suitability separate from the likelihood ranking."""
    blocking_warnings = {
        "fit_failed", "optimization_budget_exhausted", "latent_component",
        "component_identity_ambiguous", "possible_saturation", "covariance_unavailable",
        "ill_conditioned_covariance", "width_at_bound", "center_at_bound",
        "component_order_inconsistent",
    }
    reasons = blocking_warnings.intersection(model["warning_codes"])
    if not model["fit_success"]:
        reasons.add("fit_not_converged")
    return {"center": "exploratory_only",
            "center_status": "withheld" if reasons else "conditional_descriptive",
            "reason_codes": sorted(reasons), "slope": "withheld", "final_promotion": False,
            "interpretation": "Conditional model center only; no chemical identity, calibrated uncertainty or cross-voltage permission."}


def _native_rows(inputs: RegionModelInput, region: SelectedRegion) -> tuple[tuple[np.ndarray, ...], ...]:
    collections = (inputs.record_ids, inputs.filepaths, inputs.x_values,
                   inputs.corrected_y_values, inputs.sigma_values, inputs.fit_masks)
    if not inputs.record_ids or len({len(items) for items in collections}) != 1:
        raise ValueError("Exploratory inputs require matching nonempty native rows.")
    if len(set(inputs.record_ids)) != len(inputs.record_ids):
        raise ValueError("Duplicate exploratory record IDs are not allowed.")
    if inputs.likelihood != "estimated_noise_gaussian":
        raise ValueError("Exploratory search requires the supplied Gaussian noise likelihood.")
    low, high = region.bounds_cm1
    if not np.isfinite((low, high)).all() or low >= high:
        raise ValueError("Region bounds must be finite and increasing.")
    rows = []
    for x_value, y_value, sigma_value, mask_value in zip(*collections[2:], strict=True):
        x, y, sigma = (np.asarray(value, dtype=float) for value in (x_value, y_value, sigma_value))
        mask = np.asarray(mask_value)
        if x.ndim != 1 or x.shape != y.shape or x.shape != sigma.shape or x.shape != mask.shape:
            raise ValueError("Native arrays and fit masks must have identical 1-D shapes.")
        if mask.dtype != np.bool_:
            raise ValueError("Native fit masks must be boolean.")
        selected = tuple(np.array(value[mask], copy=True) for value in (x, y, sigma))
        xx, yy, ss = selected
        if xx.size < 8 or not all(np.isfinite(value).all() for value in selected):
            raise ValueError("At least eight finite masked native observations are required.")
        if np.any(np.diff(xx) <= 0) or np.any(ss <= 0) or xx[0] < low or xx[-1] > high:
            raise ValueError("Native coordinates, noise or region membership are invalid.")
        for value in selected:
            value.setflags(write=False)
        rows.append(selected)
    return tuple(rows)


def _content_digest(rows: tuple[tuple[np.ndarray, ...], ...], candidates: tuple,
                    region: SelectedRegion, profile: AcquisitionProfile,
                    config: AdaptivePeakSearchConfig, *, numerical_seed: bool = False) -> str:
    digest = sha256()
    policy = asdict(config)
    if numerical_seed:
        # This optional sidecar never changes the primary fitting problem.
        # Omitting its newly added flag preserves the original v1 RNG stream.
        policy.pop("compare_background_modes")
    digest.update(_canonical({"policy": POLICY_VERSION, "bounds": region.bounds_cm1,
                             "config": policy,
                             "discovery_policy": asdict(profile.discovery),
                             "candidates": [(c.center_cm1, c.width_cm1, c.prominence,
                                             c.support_fraction, sorted(c.flags)) for c in candidates]}).encode())
    for row in rows:
        for value in row:
            array = np.asarray(value, dtype="<f8")
            digest.update(str(array.size).encode() + b"\0" + array.tobytes())
    return digest.hexdigest()


def _smooth(values: np.ndarray) -> np.ndarray:
    window = min(11, values.size if values.size % 2 else values.size - 1)
    return savgol_filter(values, window, 3, mode="interp") if window >= 5 else values.copy()


def _morphology(rows: tuple[tuple[np.ndarray, ...], ...], candidates: tuple,
                baseline: dict | None, profile: AcquisitionProfile,
                config: AdaptivePeakSearchConfig) -> dict:
    flags = {flag for candidate in candidates for flag in candidate.flags}
    broad = "broad_unresolved" in flags
    plateau = "flat_top" in flags or "plateau" in flags
    saturated = bool(flags & {"possible_saturation", "saturated", "saturation"})
    residual_seeds: list[float] = []
    curvature_seeds: list[float] = []
    row_evidence = []
    for row_index, (x, y, sigma) in enumerate(rows):
        smooth = _smooth(y)
        peak = int(np.argmax(smooth))
        floor = float(min(np.median(smooth[:3]), np.median(smooth[-3:])))
        height = float(smooth[peak] - floor)
        ratio = None
        if height > config.residual_sigma_threshold * float(np.median(sigma)) and 0 < peak < x.size - 1:
            widths = peak_widths(smooth, [peak], rel_height=0.5)
            half_left, half_right = (float(np.interp(value[0], np.arange(x.size), x)) for value in widths[2:])
            measured_width = half_right - half_left
            if profile.discovery.maximum_width_cm1 is not None and measured_width > profile.discovery.maximum_width_cm1:
                broad = True
            near_top = smooth >= floor + 0.95 * height
            left = right = peak
            while left > 0 and near_top[left - 1]:
                left -= 1
            while right < x.size - 1 and near_top[right + 1]:
                right += 1
            ratio = float((x[right] - x[left]) / measured_width) if measured_width > 0 else None
            plateau |= ratio is not None and ratio >= 0.45
        # Rounded closeness also labels a smooth super-Gaussian apex as clipped.
        # Only repeated identical acquired values add this conservative warning.
        exact_top = y == np.max(y)
        saturated |= any(np.all(exact_top[index:index + 3]) for index in range(max(0, y.size - 2))) and height > 0
        # Native derivatives are used only for seed discovery, never as fit observations.
        curvature = -np.gradient(np.gradient(smooth, x), x)
        curvature_peaks, _ = find_peaks(curvature, prominence=max(float(np.max(curvature)), 0.0) * 0.10)
        curvature_seeds.extend(float(x[i]) for i in curvature_peaks if smooth[i] > floor + 0.1 * max(height, 0.0))
        maxima = []
        residual_max = None
        if baseline is not None and baseline["fit_success"]:
            residual = _smooth((y - np.asarray(baseline["rows"][row_index]["prediction"])) / sigma)
            residual_max = float(np.max(np.abs(residual)))
            indices, _ = find_peaks(residual, height=config.residual_sigma_threshold, width=2)
            maxima = [float(x[index]) for index in indices]
            residual_seeds.extend(maxima)
        row_evidence.append({"record_index": row_index, "top_width_over_fwhm": ratio,
                             "smoothed_residual_max_sigma": residual_max,
                             "positive_residual_lobes_cm1": maxima})
    shoulder = "suspected_overlap" in flags
    if candidates:
        shoulder |= any(all(abs(center - candidate.center_cm1) >= profile.discovery.minimum_separation_cm1
                            for candidate in candidates) for center in curvature_seeds)
    structured = bool(residual_seeds)
    return {"broad_unresolved": bool(broad), "flat_top": bool(plateau),
            "possible_saturation": bool(saturated), "unresolved_shoulder": bool(shoulder),
            "structured_residual": structured, "residual_seed_centers_cm1": sorted(set(residual_seeds)),
            "curvature_seed_centers_cm1": sorted(set(curvature_seeds)), "rows": row_evidence,
            "interpretation": "Candidate-generation evidence, not a physical assignment."}


def _seed_centers(rows: tuple[tuple[np.ndarray, ...], ...], candidates: tuple,
                  count: int, morphology: dict, bounds: tuple[float, float]) -> tuple[float, ...]:
    ranked = sorted(candidates, key=lambda c: (-c.prominence, c.center_cm1))
    centers = [float(candidate.center_cm1) for candidate in ranked[:count]]
    minimum_gap = max((bounds[1] - bounds[0]) / 200.0, 1e-6)
    for center in (*morphology.get("residual_seed_centers_cm1", ()),
                   *morphology.get("curvature_seed_centers_cm1", ())):
        if len(centers) >= count:
            break
        if bounds[0] < center < bounds[1] and all(abs(center - other) > minimum_gap for other in centers):
            centers.append(float(center))
    if not centers:
        x, y, _ = rows[0]
        centers.append(float(x[np.argmax(y)]))
    # This fallback initializes an already-triggered comparison; it does not trigger one.
    for center in np.linspace(bounds[0], bounds[1], count + 2)[1:-1]:
        if len(centers) >= count:
            break
        if all(abs(float(center) - other) > minimum_gap for other in centers):
            centers.append(float(center))
    while len(centers) < count:
        centers.append(float(bounds[0] + (len(centers) + 0.5) * (bounds[1] - bounds[0]) / count))
    return tuple(sorted(centers[:count]))


def _fit_choice(rows: tuple[tuple[np.ndarray, ...], ...], candidates: tuple,
                region: SelectedRegion, config: AdaptivePeakSearchConfig,
                family: str, count: int, shape_policy: str, morphology: dict,
                content_seed: str, cancel_check: Callable[[], None] | None, *,
                background_mode: Literal["none", "constant", "linear"] = "linear") -> dict:
    if background_mode not in ("none", "constant", "linear"):
        raise ValueError("Unknown residual-background mode.")
    choice_id = f"{family}_{count}_{shape_policy}"
    record_count = len(rows)
    n_shape = 1 + len(registry.shape_defaults(family))
    n_background = {"none": 0, "constant": 1, "linear": 2}[background_mode]
    local_size = 2 * count + n_background
    shape_offset = record_count * local_size
    shape_groups = 1 if shape_policy == "shared" else record_count
    n_parameters = shape_offset + shape_groups * count * n_shape
    n_points = sum(row[0].size for row in rows)
    low, high = region.bounds_cm1
    span = high - low
    center_origin = (low + high) / 2
    centers = _seed_centers(rows, candidates, count, morphology, region.bounds_cm1)
    initial, lower, upper = [], [], []
    for x, y, sigma in rows:
        floor = float(np.median(np.r_[y[:3], y[-3:]]))
        height = max(float(np.ptp(y)), float(np.median(sigma)))
        for center in centers:
            initial.extend((max(float(np.interp(center, x, y)) - floor, height / count / 4), center))
            lower.extend((0.0, low))
            upper.extend((max(height * 100, 1.0), high))
        initial.extend((floor, 0.0)[:n_background])
        lower.extend((-np.inf, -np.inf)[:n_background])
        upper.extend((np.inf, np.inf)[:n_background])
    widths = [float(c.width_cm1) for c in candidates if c.width_cm1 is not None and np.isfinite(c.width_cm1) and c.width_cm1 > 0]
    width = np.median(widths) if widths else span / (4 * count)
    width = float(np.clip(width, config.minimum_fwhm_cm1 * 1.1, config.maximum_fwhm_cm1 * 0.9))
    for _ in range(shape_groups * count):
        initial.extend((width, *registry.shape_defaults(family)))
        extras_low, extras_high = registry.shape_bounds(family)
        lower.extend((config.minimum_fwhm_cm1, *extras_low))
        upper.extend((config.maximum_fwhm_cm1, *extras_high))
    initial, lower, upper = (np.asarray(value, dtype=float) for value in (initial, lower, upper))

    def predictions(parameters: np.ndarray) -> tuple[list[np.ndarray], list[list[list[float]]]]:
        values, all_params = [], []
        for index, (x, _, _) in enumerate(rows):
            base = index * local_size
            shape_base = shape_offset + (0 if shape_policy == "shared" else index * count * n_shape)
            component_params = [
                [float(parameters[base + 2 * component]), float(parameters[base + 2 * component + 1]),
                 *parameters[shape_base + component * n_shape:shape_base + (component + 1) * n_shape].tolist()]
                for component in range(count)
            ]
            prediction = sum((registry.evaluate(family, x, params) for params in component_params), np.zeros_like(x))
            if background_mode == "linear":
                prediction += parameters[base + 2 * count] + parameters[base + 2 * count + 1] * (x - center_origin) / span
            elif background_mode == "constant":
                prediction += parameters[base + 2 * count]
            values.append(prediction)
            all_params.append(component_params)
        return values, all_params

    def residual(parameters: np.ndarray) -> np.ndarray:
        _check(cancel_check)
        values, _ = predictions(parameters)
        return np.concatenate([(prediction - y) / sigma for prediction, (_, y, sigma) in zip(values, rows, strict=True)])

    def residual_jacobian(parameters: np.ndarray) -> np.ndarray:
        _check(cancel_check)
        blocks: list[np.ndarray] = []
        for index, (x, _, sigma) in enumerate(rows):
            base = index * local_size
            shape_base = shape_offset + (0 if shape_policy == "shared" else index * count * n_shape)
            row_jac = np.zeros((x.size, n_parameters), dtype=float)
            for component in range(count):
                comp_params = np.concatenate((
                    parameters[base + 2 * component : base + 2 * component + 2],
                    parameters[shape_base + component * n_shape : shape_base + (component + 1) * n_shape],
                ))
                _, comp_jac = registry.evaluate_and_jacobian(family, x, comp_params)
                row_jac[:, base + 2 * component] += comp_jac[:, 0] / sigma
                row_jac[:, base + 2 * component + 1] += comp_jac[:, 1] / sigma
                row_jac[:, shape_base + component * n_shape : shape_base + (component + 1) * n_shape] += (
                    comp_jac[:, 2:] / sigma[:, None]
                )
            if background_mode == "linear":
                row_jac[:, base + 2 * count] += 1.0 / sigma
                row_jac[:, base + 2 * count + 1] += ((x - center_origin) / span) / sigma
            elif background_mode == "constant":
                row_jac[:, base + 2 * count] += 1.0 / sigma
            blocks.append(row_jac)
        return np.vstack(blocks)

    seed = int.from_bytes(sha256(f"{content_seed}/{choice_id}/{config.random_seed}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    best = None
    attempts = []
    for attempt in range(config.fit_attempts):
        _check(cancel_check)
        start = initial.copy()
        if attempt:
            for index in range(record_count):
                for component in range(count):
                    offset = index * local_size + 2 * component
                    start[offset] *= np.exp(rng.normal(0, 0.25))
                    start[offset + 1] += rng.normal(0, max(width * 0.3, span * 0.01))
            for index in range(shape_offset, start.size, n_shape):
                start[index] *= np.exp(rng.normal(0, 0.35))
        start = np.clip(start, lower + 1e-9, upper - 1e-9)
        try:
            fitted = least_squares(residual, start, jac=residual_jacobian, bounds=(lower, upper),
                                   max_nfev=config.max_nfev, x_scale="jac",
                                   ftol=1e-9, xtol=1e-9, gtol=1e-9)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            attempts.append({"attempt": attempt, "success": False, "error": type(error).__name__})
            continue
        finite = bool(np.isfinite(fitted.x).all() and np.isfinite(fitted.fun).all())
        chi2 = float(fitted.fun @ fitted.fun) if finite else None
        attempts.append({"attempt": attempt, "success": bool(fitted.success and finite),
                         "chi2": chi2, "nfev": int(fitted.nfev),
                         "centers_cm1": [sorted(float(fitted.x[index * local_size + 2 * component + 1])
                                                  for component in range(count))
                                         for index in range(record_count)] if finite else []})
        if finite and (best is None or (bool(fitted.success), -chi2) >
                       (bool(best.success), -float(best.fun @ best.fun))):
            best = fitted
    result = {"choice_id": choice_id, "family": family, "component_count": count,
              "shape_policy": shape_policy, "n_points": n_points, "n_parameters": n_parameters,
              "background_mode": background_mode,
              "origin": "exploratory", "center_definition": registry.center_definition(family),
              "seed_centers_cm1": list(centers), "attempts": attempts,
              "latent_component_count": max(0, count - len(candidates)),
              "fit_success": best is not None and bool(best.success),
              "aic": None, "aicc": None, "bic": None, "delta_aicc": None,
              "chi2": None, "rows": [], "warning_codes": [],
              "initialization_stability": {
                  "requested_attempts": config.fit_attempts, "successful_attempts": 0,
                  "center_spans_cm1_by_record": None, "maximum_center_span_cm1": None,
                  "interpretation": "No converged start; center dispersion is unavailable.",
              },
              "quantification": {"center": "exploratory_only", "slope": "withheld", "final_promotion": False}}
    if best is None:
        result["warning_codes"] = ["fit_failed"]
        result["quantification"] = _center_quantification(result)
        return result
    prediction_values, parameter_values = predictions(best.x)
    chi2 = float(best.fun @ best.fun)
    neg2log = chi2 + sum(float(np.sum(np.log(2 * np.pi * sigma ** 2))) for _, _, sigma in rows)
    aic = neg2log + 2 * n_parameters
    result.update(chi2=chi2, aic=aic, aicc=(aic + 2 * n_parameters * (n_parameters + 1) / (n_points - n_parameters - 1)
                                         if n_points > n_parameters + 1 else None),
                  bic=neg2log + n_parameters * np.log(n_points))
    warnings = []
    if not best.success:
        warnings.append("optimization_budget_exhausted")
    if count > len(candidates):
        warnings.extend(("latent_component", "component_identity_ambiguous"))
    if morphology.get("possible_saturation"):
        warnings.append("possible_saturation")
    col_norms = np.linalg.norm(best.jac, axis=0)
    covariance = None
    rank = 0
    if (
        col_norms.size == n_parameters
        and np.all(np.isfinite(col_norms))
        and np.all(col_norms > 0.0)
    ):
        scaled_jac = best.jac / col_norms[None, :]
        _, singular_values, right_vectors = np.linalg.svd(scaled_jac, full_matrices=False)
        rank = int(np.count_nonzero(singular_values > (singular_values[0] * 1e-10 if singular_values.size else 0)))
        if rank == n_parameters:
            scaled_covariance = (right_vectors.T / singular_values ** 2) @ right_vectors
            covariance = scaled_covariance / np.outer(col_norms, col_norms)
            if not np.isfinite(covariance).all():
                covariance = None
                warnings.append("covariance_unavailable")
        else:
            warnings.append("ill_conditioned_covariance")
    else:
        warnings.append("ill_conditioned_covariance")
    fitted_rows = []
    orders = []
    for index, ((x, y, sigma), prediction, params) in enumerate(zip(rows, prediction_values, parameter_values, strict=True)):
        order = np.argsort([item[1] for item in params])
        orders.append(order.tolist())
        params = [params[i] for i in order]
        associations: list[str | None] = [None] * count
        if candidates:
            distances = np.abs(np.asarray([p[1] for p in params])[:, None] - np.asarray([c.center_cm1 for c in candidates])[None, :])
            component_indices, candidate_indices = linear_sum_assignment(distances)
            for component, candidate in zip(component_indices, candidate_indices, strict=True):
                associations[int(component)] = candidates[int(candidate)].candidate_id
        ses = []
        for component in order:
            parameter_index = index * local_size + 2 * int(component) + 1
            variance = None if covariance is None else float(covariance[parameter_index, parameter_index])
            ses.append(float(np.sqrt(variance)) if variance is not None and np.isfinite(variance) and variance >= 0 else None)
        for values in params:
            if (values[2] - config.minimum_fwhm_cm1 <= max(1e-6, config.minimum_fwhm_cm1 * 0.01)
                    or config.maximum_fwhm_cm1 - values[2] <= max(1e-6, config.maximum_fwhm_cm1 * 0.01)):
                warnings.append("width_at_bound")
            if min(values[1] - low, high - values[1]) <= span * 0.001:
                warnings.append("center_at_bound")
        fitted_rows.append({"record_index": index, "x_cm1": x.tolist(), "observed_y": y.tolist(),
                            "prediction": prediction.tolist(),
                            "centers_cm1": [p[1] for p in params], "parameters": params,
                            "center_standard_errors_cm1": ses, "candidate_associations": associations,
                            "component_origins": ["latent_component" if item is None else "candidate_association" for item in associations],
                            "background_coefficients": best.x[index * local_size + 2 * count:index * local_size + 2 * count + n_background].tolist(),
                            "standardized_residual": ((y - prediction) / sigma).tolist()})
    if any(order != orders[0] for order in orders[1:]):
        warnings.append("component_order_inconsistent")
    result["rows"] = fitted_rows
    result["warning_codes"] = sorted(set(warnings))
    result["covariance_rank"] = rank
    result["covariance_method"] = "local_supplied_noise_linearization" if covariance is not None else "unavailable"
    converged_centers = np.asarray([attempt["centers_cm1"] for attempt in attempts if attempt["success"]])
    center_spans = np.ptp(converged_centers, axis=0) if len(converged_centers) >= 2 else None
    result["initialization_stability"] = {
        "requested_attempts": config.fit_attempts, "successful_attempts": int(len(converged_centers)),
        "center_spans_cm1_by_record": center_spans.tolist() if center_spans is not None else None,
        "maximum_center_span_cm1": float(np.max(center_spans)) if center_spans is not None else None,
        "interpretation": "Sorted component slots across converged starts; no chemical identity or calibrated coverage.",
    }
    result["quantification"] = _center_quantification(result)
    return result


def run_adaptive_peak_search(
    inputs: RegionModelInput, region: SelectedRegion, profile: AcquisitionProfile,
    config: AdaptivePeakSearchConfig | None = None, *,
    cancel_check: Callable[[], None] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> AdaptivePeakSearchResult:
    """Fit a fixed-budget exploratory pool without changing any production plan."""
    config = config or AdaptivePeakSearchConfig()
    _check(cancel_check)
    rows = _native_rows(inputs, region)
    by_id = {candidate.candidate_id: candidate for candidate in inputs.selected_candidates}
    if len(by_id) != len(inputs.selected_candidates) or any(key not in by_id for key in region.candidate_ids):
        raise ValueError("Selected candidate IDs must reference unique supplied candidates.")
    candidates = tuple(sorted((by_id[key] for key in region.candidate_ids), key=lambda c: (c.center_cm1, -c.prominence)))
    if any(not region.bounds_cm1[0] <= candidate.center_cm1 <= region.bounds_cm1[1] for candidate in candidates):
        raise ValueError("Selected candidate centers must lie inside the region.")
    if config.bootstrap_samples:
        has_mask_gaps = any(np.any(np.diff(np.flatnonzero(mask)) != 1) for mask in inputs.fit_masks)
        has_grid_gaps = any(float(np.max(np.diff(x))) / float(np.min(np.diff(x))) >
                            profile.discovery.maximum_spacing_ratio for x, _, _ in rows)
        if has_mask_gaps or has_grid_gaps:
            raise ValueError("Moving-block bootstrap requires contiguous native samples without grid gaps.")
    content_digest = _content_digest(rows, candidates, region, profile, config)
    numerical_seed_digest = _content_digest(rows, candidates, region, profile, config, numerical_seed=True)
    models = []
    morphology = _morphology(rows, candidates, None, profile, config)
    base_maximum = min(config.max_components, max(1, len(candidates)))
    base_choices = [(family, count, config.shape_policy) for count in range(1, base_maximum + 1)
                    for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")]
    for family, count, shape_policy in base_choices:
        models.append(_fit_choice(rows, candidates, region, config, family, count, shape_policy,
                                  morphology, numerical_seed_digest, cancel_check))
    finite_baselines = [model for model in models if model["fit_success"] and model["aicc"] is not None]
    baseline = min(finite_baselines, key=lambda model: (model["aicc"], model["n_parameters"], model["choice_id"])) if finite_baselines else None
    morphology = _morphology(rows, candidates, baseline, profile, config)
    expansion = morphology["structured_residual"] or morphology["unresolved_shoulder"]
    maximum = min(config.max_components, max(1, len(candidates) + int(expansion)))
    choices = [(family, count, config.shape_policy) for count in range(base_maximum + 1, maximum + 1)
               for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")]
    if morphology["flat_top"] or morphology["broad_unresolved"] or morphology["structured_residual"]:
        choices.extend((family, 1, config.shape_policy) for family in ("generalized_gaussian", "uniform_lorentzian"))
    if config.compare_independent_shape and config.shape_policy == "shared" and len(rows) > 1:
        choices.extend((family, count, "independent") for family, count, _ in
                       [*base_choices, *choices.copy()])
    model_count = len(models) + len(choices)
    background_fit_count = 2 * model_count if config.compare_background_modes else 0
    total = model_count + background_fit_count + config.bootstrap_samples
    if progress_callback is not None:
        progress_callback(len(models), total)
    for family, count, shape_policy in choices:
        models.append(_fit_choice(rows, candidates, region, config, family, count, shape_policy,
                                  morphology, numerical_seed_digest, cancel_check))
        if progress_callback is not None:
            progress_callback(len(models), total)
    for model in models:
        if morphology["possible_saturation"] and "possible_saturation" not in model["warning_codes"]:
            model["warning_codes"].append("possible_saturation")
        model["quantification"] = _center_quantification(model)
    ranked = sorted((model for model in models if model["fit_success"] and model["aicc"] is not None),
                    key=lambda model: (model["aicc"], model["n_parameters"], model["choice_id"]))
    for model in models:
        if ranked and model["fit_success"] and model["aicc"] is not None:
            model["delta_aicc"] = float(model["aicc"] - ranked[0]["aicc"])
    background_sensitivity = {
        "status": "not_computed", "reference_mode": "linear",
        "interpretation": "Optional residual-background sensitivity; no preprocessing-baseline comparison or calibrated robustness claim.",
    }
    if config.compare_background_modes:
        from .adaptive_peak_background_sensitivity import summarize_background_sensitivity

        alternatives = {}
        completed_background_fits = 0
        for mode in ("none", "constant"):
            mode_models = []
            for model in models:
                _check(cancel_check)
                mode_models.append(_fit_choice(
                    rows, candidates, region, config, model["family"], model["component_count"],
                    model["shape_policy"], morphology, numerical_seed_digest, cancel_check,
                    background_mode=mode,
                ))
                completed_background_fits += 1
                if progress_callback is not None:
                    progress_callback(model_count + completed_background_fits, total)
            alternatives[mode] = mode_models
        background_sensitivity = summarize_background_sensitivity(models, alternatives)
    stability: dict = {"status": "not_computed", "requested_samples": config.bootstrap_samples,
                       "interpretation": "Empirical resampling stability; not calibrated confidence or coverage."}
    if config.bootstrap_samples and ranked:
        from .adaptive_peak_stability import bootstrap_model_stability

        reference = ranked[0]
        bootstrap_config = replace(config, bootstrap_samples=0)

        def fit_sample(values: tuple[np.ndarray, ...]) -> list[dict]:
            sample_rows = tuple((x, value, sigma) for (x, _, sigma), value in zip(rows, values, strict=True))
            fitted = [_fit_choice(sample_rows, candidates, region, bootstrap_config, model["family"],
                                  model["component_count"], model["shape_policy"], morphology,
                                  numerical_seed_digest, cancel_check) for model in models]
            return [{"choice_id": model["choice_id"], "aicc": model["aicc"],
                     "n_parameters": model["n_parameters"],
                     "success": model["fit_success"], "centers": [row["centers_cm1"] for row in model["rows"]]}
                    for model in fitted]

        stability = bootstrap_model_stability(
            tuple(np.asarray(row["prediction"]) for row in reference["rows"]),
            tuple(np.asarray(row["standardized_residual"]) for row in reference["rows"]),
            tuple(row[2] for row in rows), [model["choice_id"] for model in models], fit_sample,
            requested_samples=config.bootstrap_samples, block_length=config.bootstrap_block_length,
            random_seed=int(numerical_seed_digest[:16], 16) ^ config.random_seed,
            cancel_check=cancel_check,
            progress_callback=(lambda completed, _requested: progress_callback(model_count + background_fit_count + completed, total))
            if progress_callback is not None else None,
        )
        stability["reference_choice_id"] = reference["choice_id"]
        stability["candidate_pool"] = "Fixed original exploratory pool; selection conditional on this pool."
    elif config.bootstrap_samples:
        stability["status"] = "unavailable_no_fitted_reference"
        if progress_callback is not None:
            progress_callback(total, total)
    suitability = {"choice_id": ranked[0]["choice_id"] if ranked else None,
                   "center_status": ranked[0]["quantification"]["center_status"] if ranked else "withheld",
                   "reason_codes": ranked[0]["quantification"]["reason_codes"] if ranked else ["no_eligible_model"],
                   "interpretation": "Suitability is separate from AICc rank; a winning fit may remain unsuitable for descriptive centers."}
    payload = {"schema": POLICY_VERSION, "region_id": region.region_id,
               "input_sha256": content_digest, "policy": asdict(config),
               "numerical_seed_sha256": numerical_seed_digest,
               "record_ids": list(inputs.record_ids), "detected_candidate_ids": list(region.candidate_ids),
               "discovery_maximum_width_cm1": profile.discovery.maximum_width_cm1,
               "native_point_counts": [row[0].size for row in rows],
               "likelihood": "supplied_sigma_gaussian", "background": "per_record_linear_shared_policy",
               "morphology": morphology, "models": models,
               "ranking": [model["choice_id"] for model in ranked],
               "best_choice_id": ranked[0]["choice_id"] if ranked else None,
               "stability": stability, "background_sensitivity": background_sensitivity, "suitability": suitability,
               "quantification": {"status": "exploratory_only", "final_promotion": False,
                   "center_status": suitability["center_status"], "reason_codes": suitability["reason_codes"],
                   "slope": "withheld", "reason": "Component identity across voltages is not established by model ranking."},
               "search": {"maximum_compared_components": maximum, "count_expansion_triggered": bool(expansion),
                          "truncated_by_component_cap": max(1, len(candidates) + int(expansion)) > config.max_components,
                          "count_expansion_steps": 1, "detected_count": len(candidates),
                          "seed_policy": "detected_then_residual_then_curvature_then_bounded_initialization",
                          "numerical_seed_policy": "Legacy scientific policy excludes diagnostic-only compare_background_modes; full policy remains bound in input_sha256.",
                          "shape_control": "same_native_observations_and_noise"}}
    payload["evidence_sha256"] = sha256(_canonical(payload).encode()).hexdigest()
    _check(cancel_check)
    return AdaptivePeakSearchResult.from_dict(payload)
