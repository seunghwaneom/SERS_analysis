from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from statistics import NormalDist

import numpy as np
import scipy

from .publication_estimands import SlopeEstimator
from .stark_spectral_benchmark import NativeSpectrum, SpectralFit, SpectralVariant, fit_spectral_variant
from .stark_trend_diagnostics import TrendInput, TrendProjection, project_trend
from .stark_validation_protocol import (
    FrozenStarkProtocol, TrialOutcome, assert_fresh_final_validation,
    generate_stark_trials, summarize_trial_outcomes,
)


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SpectrumIntervalProducer:
    variant: SpectralVariant
    component_id: str
    bootstrap_trials: int
    bootstrap_seed: int
    minimum_successful_refits: int
    minimum_success_fraction: float
    confidence_level: float = 0.95
    generation_noise: str = "gaussian_iid_plugin"
    noise_rho: float = 0.0
    fixed_estimator: SlopeEstimator | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.variant, SpectralVariant) or self.component_id not in self.variant.component_ids:
            raise ValueError("A declared fitted component is required.")
        if self.variant.baseline_degree < 0:
            raise ValueError("Full-baseline refitting requires a jointly fitted baseline.")
        for name in ("bootstrap_trials", "minimum_successful_refits"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 2:
                raise ValueError(f"{name} must be an integer of at least two.")
        if self.minimum_successful_refits > self.bootstrap_trials:
            raise ValueError("Minimum refits cannot exceed the planned refit count.")
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed < 0:
            raise ValueError("bootstrap_seed must be a nonnegative integer.")
        for name in ("confidence_level", "minimum_success_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must lie in (0, 1].")
        if self.confidence_level == 1:
            raise ValueError("confidence_level must be below one.")
        if self.generation_noise not in ("gaussian_iid_plugin", "gaussian_known_diagonal", "gaussian_ar1_plugin"):
            raise ValueError("Unsupported declared native-spectrum noise generator.")
        if not math.isfinite(self.noise_rho) or not -1 < self.noise_rho < 1:
            raise ValueError("noise_rho must lie strictly between minus and plus one.")
        if self.generation_noise != "gaussian_ar1_plugin" and self.noise_rho != 0:
            raise ValueError("Only the AR1 generator accepts a correlation parameter.")
        if self.fixed_estimator is not None:
            if not isinstance(self.fixed_estimator, SlopeEstimator) or self.fixed_estimator.kind != "fixed_target_projection":
                raise ValueError("The fixed estimator must project onto its predeclared target.")
            if self.fixed_estimator.target.component_id != self.component_id:
                raise ValueError("Fixed target and fitted component must agree.")
            if self.fixed_estimator.target.center_definition != "component_model_maximum":
                raise ValueError("Fixed target must use the fitted component maximum.")

    def to_dict(self) -> dict:
        source_dir = Path(__file__).parent
        source_hashes = {name: sha256((source_dir / name).read_bytes()).hexdigest() for name in (
            "stark_interval_validation.py", "stark_spectral_benchmark.py", "stark_trend_diagnostics.py",
            "stark_validation_protocol.py", "publication_estimands.py", "models.py")}
        environment = {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "machine": platform.machine(), "numpy": np.__version__, "scipy": scipy.__version__}
        return {"schema_version": "spectrum-interval-producer/v1", "variant": json.loads(json.dumps(asdict(self.variant))),
            "analysis_source_sha256": source_hashes,
            "environment": environment, "environment_id": _digest(environment),
            "fitter_configuration_id": self.variant.configuration_id, "component_id": self.component_id,
            "bootstrap_trials": self.bootstrap_trials, "bootstrap_seed": self.bootstrap_seed,
            "minimum_successful_refits": self.minimum_successful_refits,
            "minimum_success_fraction": self.minimum_success_fraction, "confidence_level": self.confidence_level,
            "generation_noise": self.generation_noise, "noise_rho": self.noise_rho,
            "fixed_estimator": None if self.fixed_estimator is None else self.fixed_estimator.to_dict(),
            "interval_rule": "basic_parametric_bootstrap_linear_quantiles",
            "success_threshold_scope": "computational_interval_availability_only",
            "noise_scale_rule": "known_native_diagonal" if self.generation_noise == "gaussian_known_diagonal" else "sqrt_rss_over_n_minus_p"}

    @property
    def producer_id(self) -> str:
        return "spectrum_interval_full_refit/v1:" + _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class SpectrumIntervals:
    producer_id: str
    input_id: str | None
    fit_success: bool
    estimate: float | None
    estimator_kind: str
    linear_map: tuple[float, ...]
    centers_cm1: tuple[float, ...]
    conditional_interval: tuple[float, float] | None
    conditional_standard_error: float | None
    bootstrap_interval: tuple[float, float] | None
    bootstrap_standard_error: float | None
    bootstrap_refits: tuple[dict, ...]
    reasons: tuple[str, ...]
    conditional_reasons: tuple[str, ...]
    bootstrap_reasons: tuple[str, ...]
    assumptions: tuple[str, ...]
    bootstrap_trials_planned: int

    def to_dict(self) -> dict:
        treatment = {"fixed_target_projection": "fixed_predeclared_map",
            "native_weight_gls": "estimated_native_weights_plugin",
            "descriptive_ols": "equal_design_weights_no_conditional_covariance", "none": "unavailable"}
        return {**asdict(self), "conditional_variance": None if self.conditional_standard_error is None else self.conditional_standard_error**2,
            "conditional_weight_treatment": treatment[self.estimator_kind],
            "bootstrap_variance": None if self.bootstrap_standard_error is None else self.bootstrap_standard_error**2,
            "variance_combination": "distinct_alternatives_not_added",
            "n_bootstrap_attempted": len(self.bootstrap_refits),
            "n_bootstrap_fit_success": sum(row["fit_success"] for row in self.bootstrap_refits),
            "n_bootstrap_estimate": sum(row["estimate"] is not None for row in self.bootstrap_refits)}


def _project_fit(fit: SpectralFit, producer: SpectrumIntervalProducer) -> tuple[TrendInput, TrendProjection]:
    ordered = tuple((record, producer.component_id) for record in fit.record_ids)
    indices = [fit.center_order.index(member) for member in ordered]
    covariance = None if fit.center_covariance is None else fit.center_covariance[np.ix_(indices, indices)]
    centers = np.asarray(fit.centers_cm1).reshape(-1)[indices]
    series = TrendInput(fit.record_ids, fit.potentials_v, tuple(centers), covariance, "component_model_maximum")
    return series, project_trend(series, fixed_estimator=producer.fixed_estimator)


def _synthetic_refit_input(spectra, fit, producer, rng):
    if producer.generation_noise == "gaussian_known_diagonal":
        sigma = None
    else:
        df = fit.n_observations - fit.parameter_count
        if df <= 0 or fit.residual_sum_squares is None:
            raise ValueError("noise_scale_unavailable")
        sigma = math.sqrt(fit.residual_sum_squares / df)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("noise_scale_unavailable")
    synthetic = []
    for row, fitted in zip(spectra, fit.records, strict=True):
        z = rng.normal(size=len(fitted.model))
        if producer.generation_noise == "gaussian_ar1_plugin":
            for j in range(1, len(z)):
                z[j] = producer.noise_rho * z[j - 1] + math.sqrt(1 - producer.noise_rho**2) * z[j]
        scale = row.noise_std[fitted.native_indices] if sigma is None else sigma
        y = np.array(row.y, copy=True)
        y[fitted.native_indices] = fitted.model + z * scale
        synthetic.append(NativeSpectrum(row.record_id, row.potential_v, row.x, y, noise_std=row.noise_std))
    return tuple(synthetic)


def estimate_spectrum_intervals(spectra: tuple[NativeSpectrum, ...], producer: SpectrumIntervalProducer) -> SpectrumIntervals:
    producer_binding = producer.to_dict()
    producer_id = "spectrum_interval_full_refit/v1:" + _digest(producer_binding)
    spectra = tuple(spectra)
    if not spectra or any(not isinstance(row, NativeSpectrum) for row in spectra):
        raise ValueError("Typed native spectra are required.")
    if any(row.baseline is not None for row in spectra):
        raise ValueError("External fixed baselines cannot stand in for full-baseline refitting.")
    if producer.generation_noise == "gaussian_known_diagonal" and any(row.noise_std is None for row in spectra):
        raise ValueError("Known diagonal generation requires native noise standard deviations.")
    if producer.fixed_estimator is not None:
        design = producer.fixed_estimator.target.design
        if tuple(row.record_id for row in spectra) != design.record_ids or tuple(row.potential_v for row in spectra) != design.potentials_v:
            raise ValueError("Fixed target requires its original ordered measurement design.")
    assumptions = ("conditional_on_selected_variant_and_roi", "joint_baseline_shape_centers_refit_each_repetition",
        "original_native_grid_and_potential_schedule_preserved", "no_wavenumber_point_resampling",
        "fitted_spectrum_mean_is_parametric_generating_mean", producer.generation_noise,
        "fixed_model_selection_not_reselected_within_bootstrap", "interval_conditional_on_successful_refits")
    fit = fit_spectral_variant(spectra, producer.variant)
    if not fit.fit_success:
        if producer.to_dict() != producer_binding:
            raise ValueError("The producer source or environment changed during spectrum fitting.")
        return SpectrumIntervals(producer_id, fit.input_id, False, None, "none", (), (), None, None,
            None, None, (), fit.failure_reasons, ("fit_failed",), ("fit_failed",), assumptions, producer.bootstrap_trials)
    series, projection = _project_fit(fit, producer)
    estimate, se = projection.slope_cm1_v, projection.standard_error_cm1_v
    conditional = None if estimate is None or se is None else (
        estimate - NormalDist().inv_cdf((1 + producer.confidence_level) / 2) * se,
        estimate + NormalDist().inv_cdf((1 + producer.confidence_level) / 2) * se)
    conditional_reasons = () if conditional is not None else tuple(filter(None, (
        projection.unavailable_reason, projection.uncertainty_unavailable_reason, "conditional_interval_unavailable")))
    refits, estimates = [], []
    bootstrap_reasons = []
    if estimate is not None:
        seed = int(_digest([producer.bootstrap_seed, fit.input_id, producer_id]), 16)
        rng = np.random.Generator(np.random.PCG64(seed))
        for repetition in range(producer.bootstrap_trials):
            try:
                synthetic = _synthetic_refit_input(spectra, fit, producer, rng)
                refit = fit_spectral_variant(synthetic, producer.variant)
                projected = _project_fit(refit, producer)[1] if refit.fit_success else None
                value = None if projected is None else projected.slope_cm1_v
                reasons = refit.failure_reasons if projected is None else tuple(filter(None, (projected.unavailable_reason,)))
                refits.append({"repetition": repetition, "fit_success": refit.fit_success, "estimate": value,
                    "failure_reasons": list(reasons), "input_id": refit.input_id})
                if value is not None:
                    estimates.append(value)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                refits.append({"repetition": repetition, "fit_success": False, "estimate": None,
                    "failure_reasons": [f"{type(exc).__name__}:{exc}"], "input_id": None})
    else:
        bootstrap_reasons.append("point_estimate_unavailable")
    interval, bootstrap_se = None, None
    if len(estimates) >= producer.minimum_successful_refits and len(estimates) / producer.bootstrap_trials >= producer.minimum_success_fraction:
        alpha = (1 - producer.confidence_level) / 2
        lo, hi = np.quantile(estimates, (alpha, 1 - alpha), method="linear")
        interval = (float(2 * estimate - hi), float(2 * estimate - lo))
        bootstrap_se = float(np.std(estimates, ddof=1))
    else:
        bootstrap_reasons.append("insufficient_successful_refits")
    if producer.to_dict() != producer_binding:
        raise ValueError("The producer source or environment changed during spectrum refitting.")
    return SpectrumIntervals(producer_id, fit.input_id, True, estimate, projection.estimator_kind,
        projection.linear_map, series.centers_cm1, conditional, se, interval, bootstrap_se, tuple(refits), (),
        conditional_reasons, tuple(bootstrap_reasons), assumptions, producer.bootstrap_trials)


def summarize_interval_trials(rows: tuple[dict, ...], *, maximum_mcse: float | None = None) -> dict:
    if not rows or len({row["trial_id"] for row in rows}) != len(rows):
        raise ValueError("Each planned trial requires one unique result row.")
    known = tuple(row["truth"] is not None for row in rows)
    if any(known) and not all(known):
        raise ValueError("A summary cannot mix known and unknown fixed-target truth.")
    if all(known):
        outcomes = tuple(TrialOutcome(row["trial_id"], row["fit_success"], row["estimate"], row["interval"], row["truth"]) for row in rows)
        summary = summarize_trial_outcomes(tuple(row["trial_id"] for row in rows), outcomes, maximum_mcse=maximum_mcse)
    else:
        n = len(rows)
        nfit = sum(row["fit_success"] for row in rows)
        ni = sum(row["interval"] is not None for row in rows)
        def rate(k):
            p = k / n
            mcse = math.sqrt(p * (1 - p) / n)
            return {"numerator": k, "denominator": n, "value": p, "mcse": mcse,
                "precision_status": "criterion_unset" if maximum_mcse is None else "met" if mcse <= maximum_mcse else "not_met"}
        unavailable = {"numerator": None, "denominator": None, "value": None, "mcse": None, "precision_status": "unavailable"}
        summary = {"n_trials": n, "n_fit_success": nfit, "n_estimate": sum(row["estimate"] is not None for row in rows),
            "n_interval": ni, "n_covered": None, "n_missing_prediction": 0,
            "fit_failure_fraction": rate(n - nfit), "interval_availability": rate(ni),
            "conditional_coverage": dict(unavailable), "success_and_coverage": dict(unavailable),
            "bias": None, "rmse": None, "error_denominator": 0, "truth_unavailable_reason": "fixed_target_not_declared"}
    summary["failure_reasons"] = dict(Counter(reason for row in rows for reason in row["reasons"]))
    summary["mean_interval_half_width"] = float(np.mean([(row["interval"][1] - row["interval"][0]) / 2
        for row in rows if row["interval"] is not None])) if summary["n_interval"] else None
    return summary


@dataclass(frozen=True, slots=True)
class DevelopmentSelection:
    protocol_id: str
    development_corpus_id: str
    producer_id: str
    report_sha256: str

    def __post_init__(self) -> None:
        for name in ("protocol_id", "development_corpus_id", "report_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise ValueError(f"{name} requires a lowercase SHA256.")
        prefix = "spectrum_interval_full_refit/v1:"
        if not isinstance(self.producer_id, str) or not self.producer_id.startswith(prefix):
            raise ValueError("A named spectrum interval producer is required.")
        digest = self.producer_id[len(prefix):]
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("producer_id requires a bound SHA256.")


def record_development_selection(protocol: FrozenStarkProtocol, producer: SpectrumIntervalProducer, report: dict) -> DevelopmentSelection:
    trials = generate_stark_trials(protocol, "development")
    expected = tuple(trial.trial_id for trial in trials)
    rows = report.get("trials", ())
    expected_pairs = {(trial_id, method) for trial_id in expected for method in ("conditional_plugin", "full_parametric_refit")}
    if (report.get("schema_version") != "spectrum-interval-validation/v1"
        or report.get("mode") != "characterize" or report.get("status") != "characterization"
        or report.get("scope") != "development" or report.get("protocol_id") != protocol.protocol_id
        or report.get("corpus_id") != protocol.corpus_id("development") or report.get("producer") != producer.to_dict()
        or report.get("producer_id") != producer.producer_id or tuple(report.get("trial_ids", ())) != expected
        or len(rows) != len(expected_pairs) or {(row.get("trial_id"), row.get("method")) for row in rows} != expected_pairs):
        raise ValueError("Selection requires the matching completed development report.")
    truth_by_id = {trial.trial_id: trial for trial in trials}
    for row in rows:
        trial = truth_by_id[row["trial_id"]]
        if (row.get("target_id") != protocol.target.target_id or row.get("scenario_id") != trial.scenario_id
            or row.get("truth") != trial.fixed_target_slope):
            raise ValueError("Development results must retain the original fixed truth and target.")
        required = {"fit_success", "estimate", "interval", "reasons", "result"}
        if not required <= row.keys() or type(row["fit_success"]) is not bool or not isinstance(row["reasons"], (list, tuple)):
            raise ValueError("A completed development row requires its executed result and failure fields.")
        result = row["result"]
        if result is None:
            if row["fit_success"] or row["estimate"] is not None or row["interval"] is not None or not row["reasons"]:
                raise ValueError("An execution error must retain its unavailable result and reason.")
            continue
        result_required = {item.name for item in fields(SpectrumIntervals)} | {
            "n_bootstrap_attempted", "n_bootstrap_fit_success", "n_bootstrap_estimate"}
        if not isinstance(result, dict) or not result_required <= result.keys():
            raise ValueError("A completed spectrum result requires its full fields and bootstrap counters.")
        refits = result["bootstrap_refits"]
        interval_name = "conditional_interval" if row["method"] == "conditional_plugin" else "bootstrap_interval"
        if (result["producer_id"] != producer.producer_id or result["fit_success"] != row["fit_success"]
            or result["estimate"] != row["estimate"] or _digest(result[interval_name]) != _digest(row["interval"])
            or result["bootstrap_trials_planned"] != producer.bootstrap_trials
            or result["n_bootstrap_attempted"] != len(refits)
            or tuple(item["repetition"] for item in refits) != tuple(range(len(refits)))
            or result["n_bootstrap_fit_success"] != sum(item["fit_success"] for item in refits)
            or result["n_bootstrap_estimate"] != sum(item["estimate"] is not None for item in refits)
            or len(refits) != (producer.bootstrap_trials if result["estimate"] is not None else 0)):
            raise ValueError("Executed development result and bootstrap counters must match the frozen producer.")
    expected_summaries = []
    for scenario in protocol.scenarios:
        for method in ("conditional_plugin", "full_parametric_refit"):
            group = tuple(row for row in rows if row["scenario_id"] == scenario.scenario_id and row["method"] == method)
            expected_summaries.append({"scenario_id": scenario.scenario_id, "method": method,
                **summarize_interval_trials(group, maximum_mcse=protocol.criteria.maximum_mcse)})
    if _digest(report.get("summaries")) != _digest(expected_summaries):
        raise ValueError("A completed development report requires reproducible scenario and method summaries.")
    return DevelopmentSelection(protocol.protocol_id, protocol.corpus_id("development"), producer.producer_id, _digest(report))


def run_interval_validation(protocol: FrozenStarkProtocol, producer: SpectrumIntervalProducer, *, scope: str,
    development_selection: DevelopmentSelection | None = None,
    previously_exposed_protocols: tuple[FrozenStarkProtocol, ...] = ()) -> dict:
    producer_binding = producer.to_dict()
    producer_id = "spectrum_interval_full_refit/v1:" + _digest(producer_binding)
    if scope not in ("development", "spectrum_interval_final"):
        raise ValueError("Spectrum intervals cannot certify hierarchy validation.")
    if protocol.split(scope).producer_id != producer_id:
        raise ValueError("The corpus must bind the exact frozen interval producer.")
    if producer.fixed_estimator is not None and producer.fixed_estimator.target.target_id != protocol.target.target_id:
        raise ValueError("The interval estimator must preserve the protocol's fixed target.")
    if scope == "spectrum_interval_final":
        if development_selection is None or (development_selection.protocol_id != protocol.protocol_id
            or development_selection.development_corpus_id != protocol.corpus_id("development")
            or development_selection.producer_id != producer_id):
            raise ValueError("Final exposure requires a matching development selection first.")
        for previous in previously_exposed_protocols:
            assert_fresh_final_validation(previous, protocol, scope)
    trials = generate_stark_trials(protocol, scope)
    all_rows, summaries = [], []
    for trial in trials:
        if producer.to_dict() != producer_binding:
            raise ValueError("The frozen producer source or environment changed during validation.")
        try:
            scenario = next(item for item in protocol.scenarios if item.scenario_id == trial.scenario_id)
            spectra = []
            for grid, potential, x, y, mean, baseline in zip(protocol.grids, protocol.target.design.potentials_v,
                trial.x, trial.y, trial.noiseless, trial.baseline, strict=True):
                noise_std = None
                if producer.variant.noise_model == "gaussian_known" or producer.generation_noise == "gaussian_known_diagonal":
                    noise_std = np.full(len(x), scenario.noise_std)
                    if scenario.noise_kind == "heteroscedastic":
                        noise_std *= np.sqrt(1 + np.maximum(mean - baseline, 0) / scenario.height)
                spectra.append(NativeSpectrum(grid.record_id, potential, x, y, noise_std=noise_std))
            spectra = tuple(spectra)
            result = estimate_spectrum_intervals(spectra, producer)
            for method, interval, reasons in (("conditional_plugin", result.conditional_interval, result.conditional_reasons),
                ("full_parametric_refit", result.bootstrap_interval, result.bootstrap_reasons)):
                mismatch = None if not result.linear_map or trial.fixed_target_slope is None else float(
                    np.asarray(result.linear_map) @ trial.centers_cm1 - trial.fixed_target_slope)
                center_error = None if not result.linear_map else float(np.asarray(result.linear_map) @ (
                    np.asarray(result.centers_cm1) - trial.centers_cm1))
                all_rows.append({"trial_id": trial.trial_id, "scenario_id": trial.scenario_id, "method": method,
                    "target_id": protocol.target.target_id, "fit_success": result.fit_success, "estimate": result.estimate,
                    "truth": trial.fixed_target_slope, "interval": interval, "estimator_kind": result.estimator_kind,
                    "projection_target_mismatch": mismatch, "center_estimation_contribution": center_error,
                    "reasons": list(result.reasons + reasons), "result": result.to_dict()})
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            for method in ("conditional_plugin", "full_parametric_refit"):
                all_rows.append({"trial_id": trial.trial_id, "scenario_id": trial.scenario_id, "method": method,
                    "target_id": protocol.target.target_id, "fit_success": False, "estimate": None,
                    "truth": trial.fixed_target_slope, "interval": None, "reasons": [f"{type(exc).__name__}:{exc}"], "result": None})
    for scenario in protocol.scenarios:
        for method in ("conditional_plugin", "full_parametric_refit"):
            rows = tuple(row for row in all_rows if row["scenario_id"] == scenario.scenario_id and row["method"] == method)
            summary = summarize_interval_trials(rows, maximum_mcse=protocol.criteria.maximum_mcse)
            summaries.append({"scenario_id": scenario.scenario_id, "method": method, **summary})
    if producer.to_dict() != producer_binding:
        raise ValueError("The frozen producer source or environment changed during validation; retain exposure and use a fresh final seed.")
    return {"schema_version": "spectrum-interval-validation/v1", "scope": scope,
        "protocol_id": protocol.protocol_id, "corpus_id": protocol.corpus_id(scope), "producer_id": producer_id,
        "producer": producer_binding, "target_id": protocol.target.target_id, "mode": protocol.scope_mode(scope),
        "validation_id": None if scope == "development" else protocol.validation_id(scope),
        "status": "characterization" if protocol.scope_mode(scope) == "characterize" else "criteria_evaluation_required",
        "unset_criteria": list(protocol.unset_criteria), "trial_ids": [trial.trial_id for trial in trials],
        "development_selection": None if development_selection is None else asdict(development_selection),
        "uncertainty_scope": "conditional_on_declared_spectral_generator_and_selected_analysis",
        "coverage_target": "fixed_predeclared_projection_truth",
        "native_estimator_alignment": "empirically_compared_to_fixed_truth_not_assumed_identical",
        "hierarchy_validation_supported": False, "summaries": summaries, "trials": all_rows}
