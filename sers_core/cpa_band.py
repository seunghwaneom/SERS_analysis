from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import OptimizeResult, least_squares, linear_sum_assignment

from .fitters import _component_fwhm_cm1, standardized_residual_diagnostics
from .models import _pseudo_voigt_value_and_jacobian
from .preprocess import first_difference_mad_sigma
from .types import CancelCheck, ModelChoice, SpectralRecord


CPA_BAND_MODELS = (
    ModelChoice("pseudo_voigt", 1),
    ModelChoice("asymmetric_pseudo_voigt", 1),
    ModelChoice("pseudo_voigt", 2),
    ModelChoice("asymmetric_pseudo_voigt", 2),
    ModelChoice("pseudo_voigt", 3),
)


@dataclass(frozen=True, slots=True)
class CPABandSettings:
    bounds_cm1: tuple[float, float] = (1930.0, 2100.0)
    maximum_fwhm_cm1: float = 80.0
    starts: int = 6
    asymmetric_starts: int = 10
    max_nfev: int = 650
    random_seed: int = 1337
    check_sensitivity: bool = True
    center_drift_limit_cm1: float = 2.0
    max_optimization_rounds: int = 3

    def __post_init__(self) -> None:
        lo, hi = self.bounds_cm1
        if not np.isfinite([lo, hi]).all() or not 1900 <= lo < 1950 < 2050 < hi <= 2120:
            raise ValueError("CPA bounds must contain 1950–2050 within 1900–2120 cm⁻¹.")
        for name in ("starts", "asymmetric_starts", "max_nfev"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"{name} must be an integer of at least two.")
        if type(self.max_optimization_rounds) is not int or not 1 <= self.max_optimization_rounds <= 10:
            raise ValueError("max_optimization_rounds must be an integer from one to ten.")
        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError("random_seed must be a nonnegative integer.")
        if not np.isfinite(self.maximum_fwhm_cm1) or self.maximum_fwhm_cm1 <= 5:
            raise ValueError("maximum_fwhm_cm1 must be finite and greater than five.")
        if not np.isfinite(self.center_drift_limit_cm1) or self.center_drift_limit_cm1 <= 0:
            raise ValueError("center_drift_limit_cm1 must be finite and positive.")


@dataclass(slots=True)
class BandModelFit:
    choice: ModelChoice
    bounds_cm1: tuple[float, float]
    baseline_degree: int
    success: bool
    flags: tuple[str, ...]
    n_points: int
    n_parameters: int
    successful_starts: int
    near_best_starts: int
    rmse_counts: float
    aicc: float
    bic: float
    residual_lag1: float | None
    noise_sigma_counts: float
    jacobian_condition: float
    centers_cm1: tuple[float, ...]
    fwhm_cm1: tuple[float, ...]
    heights_counts: tuple[float, ...]
    center_standard_errors_cm1: tuple[float | None, ...]
    center_start_spans_cm1: tuple[float, ...]
    component_areas: tuple[float, ...]
    band_area: float
    band_centroid_cm1: float | None
    parameters: np.ndarray = field(repr=False)
    baseline_coefficients: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    raw_y: np.ndarray = field(repr=False)
    baseline: np.ndarray = field(repr=False)
    components: np.ndarray = field(repr=False)
    fitted_y: np.ndarray = field(repr=False)
    component_labels: tuple[str, ...] = ()
    component_identity_status: str = "not_assessed"
    component_identity_note: str = ""
    optimization_rounds: int = 1
    optimization_termination: str = "not_recorded"

    fwhm_standard_errors_cm1: tuple[float | None, ...] = ()
    component_area_standard_errors: tuple[float | None, ...] = ()
    assignment_rms_cm1: float | None = None
    assignment_runner_up_rms_cm1: float | None = None
    @property
    def key(self) -> str:
        return f"{self.choice.family}/{self.choice.component_count}"

    @property
    def eligible(self) -> bool:
        return self.success and not self.flags


@dataclass(slots=True)
class CPABandResult:
    filepath: str
    metal: str
    spot: str
    voltage: float
    settings: CPABandSettings
    input_sha256: str
    fits: tuple[BandModelFit, ...]
    sensitivity_fits: tuple[BandModelFit, ...]
    center_drifts_cm1: dict[str, tuple[float, ...]]
    status: str
    preferred_model: str | None
    notes: tuple[str, ...]
    voltage_label: str = ""
    is_voltage_applied: bool = True
    preferred_component_count: int | None = None


def voltage_independent_models(maximum_components: int) -> tuple[ModelChoice, ...]:
    if type(maximum_components) is not int or maximum_components < 1:
        raise ValueError("The selected component pool must be a positive integer.")
    return tuple(
        ModelChoice(family, count)
        for count in range(1, maximum_components + 1)
        for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
    )


def native_band_input_sha256(x: np.ndarray, y: np.ndarray) -> str:
    digest = sha256()
    digest.update(np.asarray(x, dtype="<f8").tobytes())
    digest.update(np.asarray(y, dtype="<f8").tobytes())
    return digest.hexdigest()


def supports_voltage_independent_bounds(bounds_cm1: tuple[float, float]) -> bool:
    lo, hi = bounds_cm1
    return bool(np.isfinite([lo, hi]).all() and 1900 <= lo < 1950 < 2050 < hi <= 2120)

def _check_cancel(cancel_check: CancelCheck | None) -> None:
    if cancel_check is not None:
        cancel_check()


def _record_identity(record: SpectralRecord, *, require_cpa: bool = True) -> tuple[str, str]:
    parts = Path(record.filepath).parts
    compound = str(record.metadata.get("sam_compound", record.metadata.get("compound", "")))
    if require_cpa and compound.casefold() not in {"cpa", "cpa sam"} and not any(p.casefold() == "cpa" for p in parts):
        raise ValueError("CPA band comparison requires a CPA dataset.")
    if require_cpa and not np.isfinite(record.voltage):
        raise ValueError("CPA spectra require a finite voltage value; OCV is identified by metadata.")
    metal = str(record.metadata.get("metal_group_path", record.metadata.get("metal_group", "")))
    if not metal:
        metal = next((p for p in parts if p.casefold() in {"au", "ag"}), "unknown")
    return metal, record.spot_folder or Path(record.filepath).parent.name


def _raw_arrays(record: SpectralRecord, settings: CPABandSettings) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(record.wavenumbers, dtype=float)
    y = np.asarray(record.intensities, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or x.size < 60:
        raise ValueError("Band fitting requires at least 60 paired native measurement points.")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.all(np.diff(x) > 0):
        raise ValueError("Native band input must be finite with strictly increasing wavenumbers.")
    lo, hi = settings.bounds_cm1
    if x[0] > lo or x[-1] < hi or np.count_nonzero((x >= lo) & (x <= hi)) < 60:
        raise ValueError("The native spectrum must cover the complete band fit window with at least 60 points.")
    if not np.any((x >= 1950.0) & (x <= 2050.0)):
        raise ValueError("The native spectrum has no measurements in the allowed band-center range.")
    return x, y


def _fit_model(
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    choice: ModelChoice,
    settings: CPABandSettings,
    *,
    bounds: tuple[float, float] | None = None,
    degree: int = 1,
    sensitivity: bool = False,
    cancel_check: CancelCheck | None = None,
) -> BandModelFit:
    bounds = bounds or settings.bounds_cm1
    mask = (raw_x >= bounds[0]) & (raw_x <= bounds[1])
    x, raw = raw_x[mask], raw_y[mask]
    basis = np.column_stack([((x - 2010.0) / 100.0) ** i for i in range(degree + 1)])
    q, _ = np.linalg.qr(basis, mode="reduced")
    # This subtraction is only an invertible numerical centering. Background
    # coefficients are solved again for EVERY trial peak vector, on ALL points.
    edge = (x <= 1950) | (x >= 2080)
    initial_base = np.linalg.lstsq(basis[edge], raw[edge], rcond=None)[0]
    line = basis @ initial_base
    noise = first_difference_mad_sigma(raw)
    scale = max(float(np.ptp(raw - line)), noise, 1e-12)
    y = (raw - line) / scale
    block = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
    count = choice.component_count
    lower = np.tile([0.0, 1950.0, 2.5, 0.0] + ([-0.8] if block == 5 else []), count)
    upper = np.tile([3.0, 2050.0, 45.0, 1.0] + ([0.8] if block == 5 else []), count)
    center_mask = (x >= lower[1]) & (x <= upper[1])
    center_x = x[center_mask]
    center_weights = np.maximum(y[center_mask] - np.min(y[center_mask]), 0.0)
    if float(center_weights.sum()) > 0:
        cumulative = np.cumsum(center_weights)
        center_quantiles = (np.arange(count, dtype=float) + 0.5) / count
        centers = np.interp(center_quantiles * cumulative[-1], cumulative, center_x)
    else:
        centers = np.linspace(lower[1], upper[1], count + 2)[1:-1]
    seed_width = min(50.0, (upper[1] - lower[1]) / max(count, 1))
    rng = np.random.default_rng(settings.random_seed + count + degree)

    def evaluate(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _pseudo_voigt_value_and_jacobian(
            x[None, :], vector.reshape(count, block)[:, None, :], family=choice.family
        )

    def residual(vector: np.ndarray) -> np.ndarray:
        _check_cancel(cancel_check)
        components, _ = evaluate(vector)
        difference = components.sum(axis=0) - y
        return difference - q @ (q.T @ difference)

    def jacobian(vector: np.ndarray) -> np.ndarray:
        _, derivative = evaluate(vector)
        jac = derivative.transpose(1, 0, 2).reshape(x.size, count * block)
        return jac - q @ (q.T @ jac)

    def optimize(initial: np.ndarray, evaluation_budget: int) -> OptimizeResult:
        _check_cancel(cancel_check)
        return least_squares(
            residual, initial, jac=jacobian, bounds=(lower, upper), x_scale="jac",
            max_nfev=evaluation_budget, ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )

    starts = settings.asymmetric_starts if block == 5 and count > 1 else settings.starts
    if sensitivity:
        starts = max(2, min(starts, settings.starts))
    n = x.size
    parameter_count = count * block + degree + 1
    k = parameter_count + 1  # Include the common fitted Gaussian variance.
    attempts: list[OptimizeResult] = []
    for optimization_round in range(1, settings.max_optimization_rounds + 1):
        _check_cancel(cancel_check)
        evaluation_budget = settings.max_nfev * optimization_round
        # Retain one result per independent seed. A budget-exhausted continuation
        # replaces that seed's result; it is not another stability observation.
        for index, attempt in enumerate(attempts):
            _check_cancel(cancel_check)
            if attempt.status != 0 or not (
                np.isfinite(attempt.x).all() and np.isfinite(attempt.fun).all()
            ):
                continue
            continued = optimize(attempt.x, evaluation_budget)
            if (
                np.isfinite(continued.x).all()
                and np.isfinite(continued.fun).all()
                and float(continued.fun @ continued.fun) <= float(attempt.fun @ attempt.fun)
            ):
                attempts[index] = continued
        # Keep the original first-round seeds and RNG stream, then extend it
        # deterministically with independent starts on each subsequent round.
        for index in range((optimization_round - 1) * starts, optimization_round * starts):
            _check_cancel(cancel_check)
            seed = []
            if index == 0:
                start_centers = centers
            elif index % 2:
                start_centers = np.sort(rng.uniform(lower[1], upper[1], count))
            else:
                start_centers = np.sort(np.clip(
                    centers + rng.normal(0.0, seed_width / 3, count), lower[1], upper[1]
                ))
            for center in start_centers:
                eta = float(rng.uniform(0.15, 0.85)) if index else 0.5
                asym = float(rng.uniform(-0.4, 0.1)) if index else -0.2
                sigma = seed_width / _component_fwhm_cm1(1.0, eta, asym if block == 5 else None)
                seed.extend([1.0 / count, center,
                             sigma * (rng.uniform(0.7, 1.3) if index else 1), eta])
                if block == 5:
                    seed.append(asym)
            initial = np.clip(seed, lower + 1e-8, upper - 1e-8)
            attempts.append(optimize(initial, evaluation_budget))
        converged = [a for a in attempts if a.success and np.isfinite(a.fun).all()]
        # Select on numerical fit alone, before applying the unchanged gates.
        # A worse eligible basin must never hide the strongest flagged solution.
        best = min(converged or attempts, key=lambda a: float(a.fun @ a.fun))
        parts, derivative = evaluate(best.x)
        base_scaled = np.linalg.lstsq(basis, y - parts.sum(axis=0), rcond=None)[0]
        base_coefficients = initial_base + base_scaled * scale
        baseline = basis @ base_coefficients
        parameters = best.x.reshape(count, block).copy()
        order = np.argsort(parameters[:, 1])
        parameters, parts = parameters[order], parts[order] * scale
        parameters[:, 0] *= scale
        fitted = baseline + parts.sum(axis=0)
        residual_counts = raw - fitted
        sse = float(residual_counts @ residual_counts)
        variance = max(sse / n, np.finfo(float).tiny)
        likelihood = n * (np.log(2 * np.pi * variance) + 1)
        aicc = likelihood + 2 * k + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf
        bic = likelihood + k * np.log(n)
        diagnostic = standardized_residual_diagnostics(raw, fitted, np.full(n, noise))
        full_jac = np.column_stack((basis, derivative.transpose(1, 0, 2).reshape(n, count * block)))
        norms = np.maximum(np.linalg.norm(full_jac, axis=0), 1e-30)
        normalized_jac = full_jac / norms
        condition = float(np.linalg.cond(normalized_jac)) if n >= parameter_count else np.inf
        standard_errors: list[float | None] = [None] * count
        width_errors: list[float | None] = [None] * count
        area_errors: list[float | None] = [None] * count
        if np.isfinite(condition) and condition < 1e8 and n > parameter_count:
            _, singular, vt = np.linalg.svd(full_jac, full_matrices=False)
            if np.all(singular > np.finfo(float).eps * max(full_jac.shape) * singular[0]):
                covariance = (vt.T / singular**2) @ vt * (sse / scale**2 / (n - parameter_count))
                standard_errors = [float(np.sqrt(max(covariance[degree + 1 + i * block + 1,
                                                                           degree + 1 + i * block + 1], 0)))
                                   for i in order]
                for sorted_index, original_index in enumerate(order):
                    offset = degree + 1 + original_index * block
                    component_covariance = covariance[offset:offset + block, offset:offset + block]
                    area_gradient = np.trapezoid(derivative[original_index], x, axis=0) * scale
                    area_errors[sorted_index] = float(np.sqrt(max(
                        area_gradient @ component_covariance @ area_gradient, 0.0
                    )))
                    p = best.x.reshape(count, block)[original_index]
                    width_gradient = np.zeros(block)
                    for parameter_index in range(2, block):
                        step = np.cbrt(np.finfo(float).eps) * max(abs(p[parameter_index]), 1.0)
                        plus, minus = p.copy(), p.copy()
                        plus[parameter_index] += step
                        minus[parameter_index] -= step
                        if parameter_index == 3:
                            plus[3] = min(plus[3], 1.0)
                            minus[3] = max(minus[3], 0.0)
                        width_gradient[parameter_index] = (
                            _component_fwhm_cm1(plus[2], plus[3], plus[4] if block == 5 else None)
                            - _component_fwhm_cm1(minus[2], minus[3], minus[4] if block == 5 else None)
                        ) / (plus[parameter_index] - minus[parameter_index])
                    width_errors[sorted_index] = float(np.sqrt(max(
                        width_gradient @ component_covariance @ width_gradient, 0.0
                    )))
        best_scaled_sse = float(best.fun @ best.fun)
        close = [a for a in converged if float(a.fun @ a.fun) <= best_scaled_sse * np.exp(2 / n) + 1e-20]
        start_centers = np.array([np.sort(a.x.reshape(count, block)[:, 1]) for a in close])
        spans = np.ptp(start_centers, axis=0) if len(close) else np.full(count, np.inf)
        fwhm = tuple(_component_fwhm_cm1(p[2], p[3], p[4] if block == 5 else None) for p in parameters)
        flags = []
        if n <= k + 1:
            flags.append("insufficient_points_for_aicc")
        if not best.success:
            flags.append("optimizer_not_converged")
        if len(close) < 2 or np.any(spans > settings.center_drift_limit_cm1):
            flags.append("multiple_start_instability")
        if condition >= 1e8 or any(v is None for v in standard_errors):
            flags.append("covariance_unavailable_or_ill_conditioned")
        if any(w > settings.maximum_fwhm_cm1 or w < 0.5 for w in fwhm):
            flags.append("component_width_outside_limits")
        if np.any(parameters[:, 0] < 1.5 * noise):
            flags.append("component_below_noise")
        if np.any(np.diff(parameters[:, 1]) < 5.0):
            flags.append("components_not_separated")
        # Pure Gaussian/Lorentzian endpoints are valid model shapes. Center, height,
        # width and asymmetry boundaries can instead make the decomposition unstable.
        active = best.active_mask.reshape(count, block)
        if np.any(np.delete(active, 3, axis=1)):
            flags.append("parameter_at_bound")
        flags.extend(diagnostic.flags)
        if best.success and not flags:
            break
    areas = tuple(float(np.trapezoid(component, x)) for component in parts)
    area = float(sum(areas))
    centroid = float(np.trapezoid(x * parts.sum(axis=0), x) / area) if area > 0 else None
    return BandModelFit(
        choice, bounds, degree, bool(best.success), tuple(flags), n, k,
        len(converged), len(close), float(np.sqrt(sse / n)), float(aicc), float(bic),
        diagnostic.lag1_autocorrelation, float(noise), condition,
        tuple(float(v) for v in parameters[:, 1]), fwhm,
        tuple(float(v) for v in parameters[:, 0]), tuple(standard_errors),
        tuple(float(v) for v in spans), areas, area, centroid,
        parameters, base_coefficients, x, raw, baseline, parts, fitted,
        optimization_rounds=optimization_round,
        optimization_termination="eligible" if best.success and not flags else "round_limit",
        fwhm_standard_errors_cm1=tuple(width_errors),
        component_area_standard_errors=tuple(area_errors),
    )


def compare_cpa_band(
    record: SpectralRecord,
    settings: CPABandSettings | None = None,
    *,
    cancel_check: CancelCheck | None = None,
) -> CPABandResult:
    return _compare_band(
        record, settings or CPABandSettings(), CPA_BAND_MODELS,
        require_cpa=True, cancel_check=cancel_check,
    )


def compare_voltage_independent_band(
    record: SpectralRecord,
    settings: CPABandSettings,
    maximum_components: int,
    *,
    cancel_check: CancelCheck | None = None,
) -> CPABandResult:
    return _compare_band(
        record, settings, voltage_independent_models(maximum_components),
        require_cpa=False, cancel_check=cancel_check,
    )


def _compare_band(
    record: SpectralRecord,
    settings: CPABandSettings,
    models: tuple[ModelChoice, ...],
    *,
    require_cpa: bool,
    cancel_check: CancelCheck | None = None,
) -> CPABandResult:
    _check_cancel(cancel_check)
    metal, spot = _record_identity(record, require_cpa=require_cpa)
    raw_x, raw_y = _raw_arrays(record, settings)
    fits = tuple(_fit_model(raw_x, raw_y, choice, settings, cancel_check=cancel_check)
                 for choice in models)
    sensitivity_fits = []
    drifts = {}
    if settings.check_sensitivity:
        narrow = (max(settings.bounds_cm1[0], 1940.0), min(settings.bounds_cm1[1], 2090.0))
        for choice, primary in zip(models, fits, strict=True):
            variations = [_fit_model(raw_x, raw_y, choice, settings, bounds=bounds, degree=degree,
                                     sensitivity=True, cancel_check=cancel_check)
                          for bounds, degree in ((narrow, 1), (settings.bounds_cm1, 2))]
            sensitivity_fits.extend(variations)
            if all(f.success for f in variations):
                centers = np.asarray([primary.centers_cm1, *(f.centers_cm1 for f in variations)])
                drifts[primary.key] = tuple(float(v) for v in np.ptp(centers, axis=0))
    eligible = [fit for fit in fits if fit.eligible]
    preferred = None
    preferred_count = None
    status = "review_required"
    notes = []
    if eligible:
        counts = sorted({fit.choice.component_count for fit in eligible})
        best_aicc = {
            count: min(
                (fit for fit in eligible if fit.choice.component_count == count),
                key=lambda fit: fit.aicc,
            )
            for count in counts
        }
        best_bic = {
            count: min(
                (fit for fit in eligible if fit.choice.component_count == count),
                key=lambda fit: fit.bic,
            )
            for count in counts
        }
        aicc_count = min(counts, key=lambda count: best_aicc[count].aicc)
        bic_count = min(counts, key=lambda count: best_bic[count].bic)
        count_clear = aicc_count == bic_count and all(
            best_aicc[count].aicc - best_aicc[aicc_count].aicc >= 2.0
            and best_bic[count].bic - best_bic[bic_count].bic >= 2.0
            for count in counts
            if count != aicc_count
        )
        count_aicc_fit = best_aicc[aicc_count]
        count_bic_fit = best_bic[bic_count]
        excluded_better = any(
            fit.success
            and not fit.eligible
            and (fit.aicc < count_aicc_fit.aicc or fit.bic < count_bic_fit.bic)
            for fit in fits
        )
        if excluded_better:
            notes.append(
                "A model with quality flags scores better; inspect its instability before choosing components."
            )
        elif not count_clear:
            status = "ambiguous"
            notes.append(
                "AICc and BIC do not clearly support one component count; retain the effective envelope interpretation."
            )
        elif not settings.check_sensitivity:
            notes.append("Background/window sensitivity was not checked.")
        else:
            selected = {best_aicc[aicc_count].key, best_bic[bic_count].key}
            missing_drift = any(key not in drifts for key in selected)
            excessive_drift = any(
                max(drifts[key]) > settings.center_drift_limit_cm1
                for key in selected
                if key in drifts
            )
            sensitivity_flagged = any(
                fit.key in selected and (not fit.success or bool(fit.flags))
                for fit in sensitivity_fits
            )
            if missing_drift:
                notes.append("Background/window sensitivity fits did not all converge.")
            elif excessive_drift:
                notes.append("Component centers change with the background or fit window.")
            elif sensitivity_flagged:
                notes.append("The count-leading model has quality flags in sensitivity checks.")
            else:
                preferred_count = aicc_count
                same_count_fits = [
                    fit for fit in eligible if fit.choice.component_count == aicc_count
                ]
                shape_close = any(
                    fit.key != best_aicc[aicc_count].key
                    and (
                        fit.aicc - best_aicc[aicc_count].aicc < 2.0
                        or fit.bic - best_bic[bic_count].bic < 2.0
                    )
                    for fit in same_count_fits
                )
                if (
                    best_aicc[aicc_count].key == best_bic[bic_count].key
                    and not shape_close
                ):
                    status, preferred = "preferred", best_aicc[aicc_count].key
                else:
                    status = "preferred_count"
                    notes.append(
                        "The component count is supported, but symmetric versus asymmetric shape is unresolved."
                    )
    elif not any(fit.success for fit in fits):
        status = "failed"
        notes.append("No component model converged.")
    else:
        notes.append("All component models require review of residuals or parameter stability.")
    notes.append(
        "The one-component center is an effective envelope center; multi-component centers are empirical normal-mode candidates only when identifiable."
    )
    notes.append(
        "Component curves do not establish adsorption-site assignments, chemical identities, or Stark slopes."
    )
    notes.append(
        "Center standard errors are local, conditional errors; background drift is reported separately."
    )
    digest = native_band_input_sha256(raw_x, raw_y)
    applied = bool(record.metadata.get("is_voltage_applied", True))
    voltage_label = str(record.metadata.get("voltage_label", f"{record.voltage:g} V" if applied else "OCV"))
    return CPABandResult(
        record.filepath, metal, spot, float(record.voltage), settings, digest,
        fits, tuple(sensitivity_fits), drifts, status, preferred, tuple(notes),
        voltage_label, applied, preferred_count,
    )



def _fit_is_identifiable(result: CPABandResult, fit: BandModelFit) -> bool:
    if not fit.eligible or not result.settings.check_sensitivity:
        return False
    drift = result.center_drifts_cm1.get(fit.key)
    sensitivity = [item for item in result.sensitivity_fits if item.key == fit.key]
    return (
        drift is not None
        and len(drift) == fit.choice.component_count
        and max(drift, default=np.inf) <= result.settings.center_drift_limit_cm1
        and bool(sensitivity)
        and all(item.eligible for item in sensitivity)
    )


def _component_assignment(
    previous: np.ndarray,
    current: np.ndarray,
    cancel_check: CancelCheck | None = None,
) -> tuple[np.ndarray, float, float]:
    """Exact best/runner-up squared-distance assignment in polynomial time."""
    _check_cancel(cancel_check)
    costs = (previous[:, None] - current[None, :]) ** 2
    rows, columns = linear_sum_assignment(costs)
    best = float(costs[rows, columns].sum())
    runner_up = np.inf
    if current.size > 1:
        # Every different assignment omits at least one edge in the optimum.
        for row, column in zip(rows, columns, strict=True):
            _check_cancel(cancel_check)
            saved = costs[row, column]
            costs[row, column] = np.inf
            alternative_rows, alternative_columns = linear_sum_assignment(costs)
            runner_up = min(runner_up, float(costs[alternative_rows, alternative_columns].sum()))
            costs[row, column] = saved
    return columns, float(np.sqrt(best / current.size)), float(np.sqrt(runner_up / current.size))


def _assign_component_identities(
    results: list[CPABandResult],
    *,
    source_records: list[SpectralRecord] | tuple[SpectralRecord, ...] | None = None,
    cancel_check: CancelCheck | None = None,
) -> None:
    """Label only identifiable, count-supported, uninterrupted model/spot series."""
    by_path = {result.filepath: result for result in results}
    grouped: dict[tuple[str, str], list[tuple[float, bool, str, CPABandResult | None]]] = {}
    if source_records is None:
        sources = (
            (result.metal, result.spot, result.voltage, result.is_voltage_applied, result.filepath)
            for result in results
        )
    else:
        sources = (
            (*_record_identity(record, require_cpa=False), float(record.voltage),
             bool(record.metadata.get("is_voltage_applied", True)), record.filepath)
            for record in source_records
        )
    expected_voltages: set[float] = set()
    for metal, spot, voltage, applied, path in sources:
        grouped.setdefault((metal, spot), []).append((voltage, applied, path, by_path.get(path)))
        if applied and np.isfinite(voltage):
            expected_voltages.add(voltage)
    voltage_indices = {voltage: index for index, voltage in enumerate(sorted(expected_voltages))}
    for result in results:
        for fit in result.fits:
            fit.component_labels = ()
            fit.assignment_rms_cm1 = None
            fit.assignment_runner_up_rms_cm1 = None
            if fit.choice.component_count == 1:
                fit.component_labels = ("envelope",)
                fit.component_identity_status = "effective_envelope"
                fit.component_identity_note = "Effective envelope center, not an identified normal-mode center."

    for series in grouped.values():
        series.sort(key=lambda item: (item[0] if np.isfinite(item[0]) else np.inf, item[2]))
        voltage_counts: dict[float, int] = {}
        missing_voltage = any(applied and not np.isfinite(voltage) for voltage, applied, _, _ in series)
        for voltage, applied, _, _ in series:
            if applied and np.isfinite(voltage):
                voltage_counts[voltage] = voltage_counts.get(voltage, 0) + 1
        model_keys = sorted({
            fit.key for _, _, _, result in series if result is not None
            for fit in result.fits if fit.choice.component_count > 1
        })
        for model_key in model_keys:
            previous_centers: np.ndarray | None = None
            previous_labels: tuple[str, ...] = ()
            previous_voltage_index: int | None = None
            segment = 0
            for voltage, applied, _, result in series:
                _check_cancel(cancel_check)
                fit = next((fit for fit in result.fits if fit.key == model_key), None) if result else None
                reason = ""
                if fit is None:
                    reason = "model_unavailable"
                elif missing_voltage:
                    reason = "missing_voltage"
                elif not applied:
                    reason = "non_applied_voltage"
                elif voltage_counts.get(voltage, 0) > 1:
                    reason = "replicate_voltage"
                elif result.preferred_component_count != fit.choice.component_count:
                    reason = "count_not_preferred"
                elif not _fit_is_identifiable(result, fit):
                    reason = "not_identifiable"
                if reason:
                    if fit is not None:
                        fit.component_identity_status = reason
                        fit.component_identity_note = (
                            "No branch identity: unsupported count/decomposition or incomplete, "
                            "non-applied, unknown, or replicated voltage evidence."
                        )
                    previous_centers, previous_labels, previous_voltage_index = None, (), None
                    continue
                centers = np.asarray(fit.centers_cm1, dtype=float)
                voltage_index = voltage_indices[voltage]
                if previous_voltage_index is not None and voltage_index != previous_voltage_index + 1:
                    previous_centers, previous_labels = None, ()
                if previous_centers is None:
                    segment += 1
                    prefix = "" if segment == 1 else f"segment-{segment}-"
                    labels = tuple(f"{prefix}branch-{index + 1}" for index in range(centers.size))
                else:
                    assignment, best, runner_up = _component_assignment(previous_centers, centers, cancel_check)
                    fit.assignment_rms_cm1 = best
                    fit.assignment_runner_up_rms_cm1 = runner_up
                    if runner_up - best <= result.settings.center_drift_limit_cm1:
                        fit.component_identity_status = "ambiguous_post_fit"
                        fit.component_identity_note = (
                            "Best and runner-up center-continuity assignments are not distinguishable; "
                            "no branch labels reported."
                        )
                        previous_centers, previous_labels, previous_voltage_index = None, (), None
                        continue
                    labels_by_component = [""] * centers.size
                    for branch_index, component_index in enumerate(assignment):
                        labels_by_component[component_index] = previous_labels[branch_index]
                    labels = tuple(labels_by_component)
                fit.component_labels = labels
                fit.component_identity_status = "tracked_post_fit"
                fit.component_identity_note = (
                    "Empirical center-continuity labels within this model, spot and uninterrupted "
                    "count-supported voltage segment; not chemical identities or a joint fit."
                )
                previous_labels, previous_centers = labels, centers
                previous_voltage_index = voltage_index


def run_cpa_band_analysis(
    records: list[SpectralRecord] | tuple[SpectralRecord, ...],
    output_dir: str | Path,
    settings: CPABandSettings | None = None,
    *,
    progress_callback: Callable[[str], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> Path:
    from .cpa_band_reporting import save_cpa_band_report

    settings = settings or CPABandSettings()
    if not records:
        raise ValueError("Select at least one CPA spectrum.")
    paths = [record.filepath for record in records]
    if len(paths) != len(set(paths)):
        raise ValueError("CPA analysis requires unique source records.")
    for record in records:
        _check_cancel(cancel_check)
        _record_identity(record)
        _raw_arrays(record, settings)
    results = []
    for index, record in enumerate(records, 1):
        if progress_callback is not None:
            applied = bool(record.metadata.get("is_voltage_applied", True))
            label = str(record.metadata.get("voltage_label", f"{record.voltage:g} V" if applied else "OCV"))
            progress_callback(f"CPA 2000 cm⁻¹: {index}/{len(records)} · {record.spot_folder} · {label}")
        results.append(compare_cpa_band(record, settings, cancel_check=cancel_check))
    _assign_component_identities(results)
    _check_cancel(cancel_check)
    return save_cpa_band_report(results, Path(output_dir), cancel_check=cancel_check)
