"""Read-only staged-input reconstruction and residual-background trial runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.integrate import quad

from .background_projection import (
    BackgroundBasis,
    BackgroundDesignError,
    background_coefficients,
    background_prediction,
    build_background_basis,
    physical_coefficients,
    project_jacobian,
    project_residual,
)
from .background_sensitivity_types import (
    CouplingDiagnostics,
    RecordTrialResult,
    SensitivityChoice,
    SensitivitySpec,
    SpotTrial,
)
from .config import AnalysisConfig
from .fit_status import assessment_status
from .fitters import (
    DEFAULT_COVARIANCE_CONDITIONING,
    DEFAULT_VOLTAGE_SOLVER,
    DEFAULT_WIDTH_PARAMETRIZATION,
    LEGACY_FIT_POLICY,
    STAGED_FIT_POLICY,
    RegionModelInput,
    StagedRegionFitter,
    _VoltageFitEvaluation,
    _fwhm_parameter_jacobian,
    _pooled_global_assessment,
    _sigma_to_fwhm_parameters,
    _validated_voltage_matrix_input_indices,
    build_voltage_matrices,
)
from .io import load_spectral_data
from .models import composite_pseudo_voigt
from .pipeline import (
    _build_staged_region_input,
    _prepare_staged_working_records,
    _thaw_staged_json,
    _validate_staged_plan_config,
    _validate_staged_record_identity,
)
from .preprocess import ProjectBaselineProvider
from .scenarios import load_analysis_plan
from .types import (
    AcquisitionProfile,
    AnalysisPlanDraft,
    FitResult,
    ModelChoice,
    ModelFamily,
    SelectedRegion,
    SpectralRecord,
    VoltageSetMatrix,
)


@dataclass(frozen=True, slots=True)
class SensitivityInputs:
    parent_plan_path: Path
    parent_plan_file_sha256: str
    plan: AnalysisPlanDraft
    config: AnalysisConfig
    region: SelectedRegion
    inputs: RegionModelInput
    records_by_id: Mapping[str, SpectralRecord]
    matrices: tuple[VoltageSetMatrix, ...]
    fitter_options: Mapping[str, Any]


def file_sha256(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def assert_parent_plan_unchanged(path: str | Path, expected_sha256: str) -> None:
    if file_sha256(path) != expected_sha256:
        raise ValueError("Parent analysis plan bytes changed during sensitivity analysis.")


def _inherited_fitter_options(plan: AnalysisPlanDraft, region_id: str) -> dict[str, Any]:
    provenance = cast(dict[str, Any], _thaw_staged_json(plan.preprocessing_provenance))
    fitting = provenance["fitting"]
    defaults = {
        "voltage_solver": DEFAULT_VOLTAGE_SOLVER,
        "covariance_conditioning": DEFAULT_COVARIANCE_CONDITIONING,
        "width_parametrization": DEFAULT_WIDTH_PARAMETRIZATION,
    }
    observed: dict[str, set[str]] = {name: set() for name in defaults}
    for region in provenance.get("optimization_audit", {}).get("regions", []):
        if region["region_id"] != region_id:
            continue
        for choice in region.get("choices", []):
            for matrix in choice.get("matrices", []):
                optimization = matrix.get("optimization", {})
                if optimization.get("execution") != "executed":
                    continue
                for name, default in defaults.items():
                    setting = optimization.get(name, default)
                    if isinstance(setting, dict):
                        setting = setting["requested"]
                    observed[name].add(str(setting))
    if any(len(values) > 1 for values in observed.values()):
        raise ValueError("Parent assessment has inconsistent numerical settings.")
    return {
        "fit_attempts": fitting["assessment_fit_attempts"],
        "fit_maxfev": fitting["assessment_fit_maxfev"],
        "fit_tolerance": fitting["assessment_fit_tolerance"],
        "random_seed": fitting["random_seed"],
        "policy": LEGACY_FIT_POLICY if plan.schema_version == 1 else STAGED_FIT_POLICY,
        **{
            name: next(iter(observed[name]), default)
            for name, default in defaults.items()
        },
    }


def load_sensitivity_inputs(
    analysis_plan: str | Path,
    base_dir: str | Path,
    analysis_type: str,
    region_id: str,
) -> SensitivityInputs:
    """Rebuild the complete parent region without rediscovery or reassessment."""
    if analysis_type != "nir":
        raise ValueError("Background sensitivity v1 requires --analysis-type nir.")
    path = Path(analysis_plan).expanduser().resolve(strict=True)
    parent_hash = file_sha256(path)
    try:
        plan = load_analysis_plan(path)
        if not isinstance(plan, AnalysisPlanDraft) or plan.lifecycle not in {
            "assessed", "awaiting_decisions",
        }:
            raise ValueError("An assessed or awaiting_decisions staged plan is required.")
        region = next(
            (item for item in plan.selected_regions if item.region_id == region_id), None
        )
        if region is None:
            raise ValueError(f"Region {region_id!r} is not selected in the parent plan.")
        if not any(item.region_id == region_id for item in plan.recommendations):
            raise ValueError("The selected region has no parent assessment.")
        provenance = cast(dict[str, Any], _thaw_staged_json(plan.preprocessing_provenance))
        try:
            despike = provenance["despike"]
            leveling = provenance["endpoint_leveling"]
            fitting = provenance["fitting"]
            config = AnalysisConfig(
                base_dir=str(Path(base_dir).expanduser().resolve(strict=True)),
                acquisition_profile=plan.acquisition_profile,
                acquisition_profile_sha256=provenance["profile_sha256"],
                profile_source_kind=provenance["profile_source_kind"],
                profile_base_id=provenance["profile_base_id"],
                spectrum_normalization=provenance["normalization"],
                despike_enabled=despike["enabled"],
                despike_threshold=despike["threshold"],
                despike_max_passes=despike["max_passes"],
                despike_max_width_cm1=despike["max_width_cm1"],
                endpoint_leveling_enabled=leveling["enabled"],
                endpoint_leveling_fraction=leveling["fraction"],
                **{name: fitting[name] for name in (
                    "assessment_fit_attempts", "assessment_fit_maxfev",
                    "assessment_fit_tolerance", "fit_attempts", "fit_maxfev", "random_seed",
                )},
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("Parent plan lacks complete frozen runtime provenance.") from exc
        _validate_staged_plan_config(plan, config, require_scientific_provenance=True)
        admission = load_spectral_data(config.base_dir, max_workers=config.io_workers)
        records = sorted(
            admission.require_complete().records,
            key=lambda record: (record.voltage, record.suffix, record.filepath),
        )
        _validate_staged_record_identity(records, plan)
        assert plan.candidates is not None
        by_id = {record.filepath: record for record in records}
        records = [by_id[record_id] for record_id in plan.candidates.record_ids]
        working = _prepare_staged_working_records(
            records, config, plan.acquisition_profile, cancel_check=None,
        )
        provider = ProjectBaselineProvider(
            maximum_spacing_ratio=plan.acquisition_profile.discovery.maximum_spacing_ratio
        )
        inputs = _build_staged_region_input(
            working, region, plan, provider, cancel_check=None,
        )
        records_by_id = {record.filepath: record for record in records}
        return SensitivityInputs(
            path, parent_hash, plan, config, region, inputs, records_by_id,
            build_voltage_matrices(region, inputs, records_by_id),
            _inherited_fitter_options(plan, region_id),
        )
    finally:
        assert_parent_plan_unchanged(path, parent_hash)


def _component_parameters(result: FitResult) -> np.ndarray:
    parameters: list[float] = []
    for component in result.components:
        parameters.extend((
            component.height, component.center_cm1, component.sigma_cm1, component.eta,
        ))
        if result.model_family == "asymmetric_pseudo_voigt":
            assert component.asymmetry is not None
            parameters.append(component.asymmetry)
    return np.asarray(parameters, dtype=float)


def _record_trial(
    record_id: str,
    voltage: float,
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    basis: BackgroundBasis,
    bounds: tuple[float, float],
    result: FitResult | None,
) -> tuple[RecordTrialResult, float, float]:
    parameters = _component_parameters(result) if result is not None else np.empty(0)
    family = result.model_family if result is not None else "pseudo_voigt"
    count = len(result.components) if result is not None else 0

    def peak_model(values: np.ndarray) -> np.ndarray:
        if count == 0:
            return np.zeros_like(values)
        return composite_pseudo_voigt(
            values, parameters, family=family, component_count=count,
        )

    peak = peak_model(x)
    weighted = (peak - y) / sigma
    beta = background_coefficients(basis, weighted)
    background = background_prediction(basis, beta)
    residual = project_residual(basis, weighted)
    chi2 = float(residual @ residual)
    likelihood = chi2 + float(np.sum(np.log(2.0 * np.pi * sigma**2)))
    b0, b1 = physical_coefficients(basis, beta)
    lower, upper = bounds
    centers = sorted(component.center_cm1 for component in result.components) if result else []
    area = float(quad(
        lambda value: float(peak_model(np.asarray([value]))[0]),
        lower, upper, points=centers,
    )[0]) if count else 0.0
    centroid = (
        float(quad(
            lambda value: value * float(peak_model(np.asarray([value]))[0]),
            lower, upper, points=centers,
        )[0]) / area
        if area > 0.0 else None
    )
    ordered = sorted(result.components, key=lambda item: item.center_cm1) if result else []
    noise = float(np.median(sigma))
    return RecordTrialResult(
        record_id=record_id,
        voltage=float(voltage) if np.isfinite(voltage) else None,
        noise_sigma=noise,
        n_points=int(x.size),
        centers_cm1=tuple(item.center_cm1 for item in ordered),
        heights=tuple(item.height for item in ordered),
        fwhm_cm1=tuple(item.fwhm_cm1 for item in ordered),
        background_b0=b0,
        background_b1_per_cm1=b1,
        background_z_offset=b0 / noise,
        background_z_span=abs(b1 or 0.0) * (upper - lower) / noise,
        background_z_rms=float(np.sqrt(np.mean((background / sigma)**2))),
        band_area=area,
        band_centroid_cm1=centroid,
        peak_max_over_sigma=float(np.max(peak / sigma)),
    ), chi2, likelihood


def _coupling_diagnostics(
    x_values: list[np.ndarray],
    y_values: list[np.ndarray],
    sigma_values: list[np.ndarray],
    bases: tuple[BackgroundBasis, ...],
    choice: ModelChoice | None,
    physical_parameters: np.ndarray | None,
    width_parametrization: str,
) -> CouplingDiagnostics:
    n = sum(value.size for value in x_values)
    if choice is None:
        peak_jacobian = np.empty((n, 0))
    else:
        assert physical_parameters is not None
        evaluation = _VoltageFitEvaluation(
            x_values, y_values, sigma_values, choice, analytic=True,
        )
        peak_jacobian = evaluation.jacobian(physical_parameters).toarray()
        if width_parametrization == "fwhm":
            shared_size = 3 if choice.family == "asymmetric_pseudo_voigt" else 2
            boundary = len(x_values) * 2 * choice.component_count
            width_indices = tuple(
                boundary + component * shared_size
                for component in range(choice.component_count)
            )
            optimizer_parameters = _sigma_to_fwhm_parameters(
                physical_parameters, choice, width_indices,
            )
            peak_jacobian = peak_jacobian @ _fwhm_parameter_jacobian(
                optimizer_parameters, choice, width_indices,
            ).toarray()
    q = sum(basis.coefficient_count for basis in bases)
    background_jacobian = np.zeros((n, q))
    projected = np.empty_like(peak_jacobian)
    row = column = 0
    for x, sigma, basis in zip(x_values, sigma_values, bases, strict=True):
        stop = row + x.size
        projected[row:stop] = project_jacobian(basis, peak_jacobian[row:stop])
        background_jacobian[row:stop, column:column + basis.coefficient_count] = (
            basis.design / sigma[:, None]
        )
        row = stop
        column += basis.coefficient_count
    full = np.column_stack((peak_jacobian, background_jacobian))
    norms = np.linalg.norm(full, axis=0)
    if norms.size == 0:
        return CouplingDiagnostics(False, 1.0, None)
    zero_columns = norms <= 0.0
    scaled = full / np.where(zero_columns, 1.0, norms)
    singular_values = np.linalg.svd(scaled, compute_uv=False)
    tolerance = max(scaled.shape) * np.finfo(float).eps * singular_values[0]
    deficient = bool(
        np.any(zero_columns)
        or np.count_nonzero(singular_values > tolerance) < full.shape[1]
    )
    condition = (
        None if deficient else float(singular_values[0] / singular_values[-1])
    )
    peak_norms = norms[:peak_jacobian.shape[1]]
    retained = (
        float(np.min(
            np.linalg.norm(projected, axis=0)
            / np.where(peak_norms > 0.0, peak_norms, 1.0)
        ))
        if peak_norms.size else None
    )
    return CouplingDiagnostics(deficient, condition, retained)


def run_background_sensitivity(
    inputs: RegionModelInput,
    region: SelectedRegion,
    profile: AcquisitionProfile,
    records_by_id: Mapping[str, SpectralRecord],
    *,
    fit_attempts: int = 2,
    fit_maxfev: int = 1200,
    fit_tolerance: float = 1e-8,
    random_seed: int = 0,
    policy: str = STAGED_FIT_POLICY,
    voltage_solver: str = DEFAULT_VOLTAGE_SOLVER,
    covariance_conditioning: str = DEFAULT_COVARIANCE_CONDITIONING,
    width_parametrization: str = DEFAULT_WIDTH_PARAMETRIZATION,
    spec: SensitivitySpec = SensitivitySpec(),
) -> tuple[SpotTrial, ...]:
    """Return every SPOT/model row, including numerical and design failures."""
    matrices = build_voltage_matrices(region, inputs, records_by_id)
    if not matrices:
        raise ValueError("The parent region has no SPOT voltage matrices.")
    choices = tuple(
        SensitivityChoice(count, family, mode)
        for mode in spec.background_modes
        for count in spec.component_counts
        for family in ((None,) if count == 0 else spec.families)
    )
    trials: list[SpotTrial] = []
    for choice in choices:
        for matrix in matrices:
            objective_rows = tuple(
                row for row in matrix.rows
                if row.row_status in ("included_global", "duplicate_replicate")
            )
            record_count = len(objective_rows)
            peak_local = 2 * record_count * choice.component_count
            peak_shared = (
                (3 if choice.family == "asymmetric_pseudo_voigt" else 2)
                * choice.component_count
            )
            background_count = spec.background_modes.index(choice.background_mode) * record_count
            n = sum(
                int(np.count_nonzero(inputs.fit_masks[inputs.record_ids.index(row.record_id)]))
                for row in objective_rows
            )
            row_fields = {
                "region_id": region.region_id,
                "spot_id": matrix.rows[0].spot_id,
                "choice": choice,
                "n_points": n,
                "k_peak_local": peak_local,
                "k_peak_shared": peak_shared,
                "k_background": background_count,
            }
            try:
                indices = _validated_voltage_matrix_input_indices(matrix, region, inputs)
                x_values, y_values, sigma_values = [
                    [np.asarray(values[index])[inputs.fit_masks[index]] for index in indices]
                    for values in (
                        inputs.x_values, inputs.corrected_y_values, inputs.sigma_values,
                    )
                ]
                bases = tuple(
                    build_background_basis(x, sigma, region.bounds_cm1, choice.background_mode)
                    for x, sigma in zip(x_values, sigma_values, strict=True)
                )
                model_choice = None
                parameters = None
                warnings: tuple[str, ...] = ()
                confirmed = True
                fitted: tuple[FitResult | None, ...] = tuple(None for _ in objective_rows)
                optimization: tuple[tuple[str, str], ...] = ()
                if choice.component_count:
                    model_choice = ModelChoice(
                        cast(ModelFamily, choice.family), choice.component_count,
                    )
                    fitter = StagedRegionFitter(
                        region, profile, fit_attempts=max(spec.minimum_starts, fit_attempts),
                        fit_maxfev=fit_maxfev, fit_tolerance=fit_tolerance,
                        random_seed=random_seed, assessment_max_rounds=1, policy=policy,
                        voltage_solver=voltage_solver,
                        covariance_conditioning=covariance_conditioning,
                        width_parametrization=width_parametrization,
                        residual_background=choice.background_mode,
                    )
                    results, provenance = fitter.fit_voltage_matrix(
                        matrix, inputs, model_choice, assessment_matrices=matrices,
                    )
                    if len(results) != record_count or not all(result.success for result in results):
                        reasons = "; ".join(result.error or "fit_failed" for result in results if not result.success)
                        raise RuntimeError(reasons or "Incomplete SPOT fit.")
                    diagnostics = fitter._last_voltage_fit_diagnostics
                    assessment, _ = _pooled_global_assessment(
                        inputs, region, profile, model_choice,
                        ((matrix, results, provenance, diagnostics),), policy=policy,
                    )
                    warnings = tuple(dict.fromkeys(
                        assessment.warning_codes
                        + tuple(code for result in results for code in result.warnings)
                    ))
                    confirmed = (
                        assessment_status(assessment, None).optimization
                        == "repeat_convergence_confirmed"
                    )
                    parameters = np.asarray(diagnostics["parameters"], dtype=float)
                    fitted = results
                    optimization = tuple(
                        (name, str(diagnostics[name]))
                        for name in (
                            "optimization_termination", "successful_full_grid_attempt_count",
                            "common_basin_start_count", "stronger_unconverged_start",
                        )
                        if name in diagnostics
                    )
                record_trials = tuple(
                    _record_trial(
                        row.record_id, row.voltage, x, y, sigma, basis,
                        region.bounds_cm1, result,
                    )
                    for row, x, y, sigma, basis, result in zip(
                        objective_rows, x_values, y_values, sigma_values, bases, fitted,
                        strict=True,
                    )
                )
                trials.append(SpotTrial(
                    **row_fields, status="ok", reason=None,
                    chi2=sum(item[1] for item in record_trials),
                    neg2_log_likelihood=sum(item[2] for item in record_trials),
                    repeat_convergence_confirmed=confirmed,
                    identity_ambiguous="component_identity_ambiguous" in warnings,
                    warning_codes=warnings,
                    coupling=_coupling_diagnostics(
                        x_values, y_values, sigma_values, bases, model_choice,
                        parameters, width_parametrization,
                    ),
                    records=tuple(item[0] for item in record_trials),
                    winner_source="direct_projection" if model_choice is None else "independent_starts_only",
                    optimization=optimization,
                ))
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                trials.append(SpotTrial(
                    **row_fields,
                    status="invalid_background_design" if isinstance(exc, BackgroundDesignError) else "failed",
                    reason=f"{type(exc).__name__}: {exc}",
                    chi2=None, neg2_log_likelihood=None,
                    repeat_convergence_confirmed=False,
                    winner_source="independent_starts_only" if choice.component_count else "direct_projection",
                ))
    return tuple(trials)
