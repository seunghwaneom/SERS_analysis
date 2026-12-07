"""Adapter exposing current candidate, baseline, assessment, and fit evidence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .candidate_discovery import discover_peak_candidates
from .config import AnalysisConfig, build_analysis_plan_draft, candidate_region_bounds
from .fitters import LEGACY_FIT_POLICY, StagedRegionFitter, assess_region_models
from .nir_publication_types import JsonObject, JsonValue
from .pipeline import _build_staged_region_input, _prepare_staged_working_records, _thaw_staged_json
from .scenarios import analysis_plan_to_dict
from .preprocess import ProjectBaselineProvider
from .types import CancelCheck, ModelChoice, SelectedRegion, SpectralRecord


@dataclass(frozen=True, slots=True)
class RecordEvidence:
    record_id: str
    state: str
    reason: str | None
    candidates: tuple[JsonObject, ...]
    fits: tuple[JsonObject, ...]


@dataclass(frozen=True, slots=True)
class CohortEvidence:
    records: tuple[RecordEvidence, ...]
    warnings: tuple[str, ...]


def _candidate_projection(candidate, record_id: str) -> JsonObject:
    observations = tuple(item for item in candidate.observations if item.record_id == record_id)
    return {
        "candidate_id": candidate.candidate_id,
        "center_cm1": candidate.center_cm1,
        "prominence": candidate.prominence,
        "width_cm1": candidate.width_cm1,
        "support_record_count": candidate.support_record_count,
        "support_fraction": candidate.support_fraction,
        "flags": list(candidate.flags),
        "observed_in_record": bool(observations),
    }


def _assessment_projection(recommendation) -> JsonObject:
    return {
        "status": recommendation.status,
        "assessment_operation": recommendation.assessment_operation,
        "rationale": recommendation.rationale,
        "assessments": [
            {
                "model_family": item.choice.family,
                "component_count": item.choice.component_count,
                "fit_status": item.fit_status,
                "eligible": item.eligible,
                "rejection_reasons": list(item.rejection_reasons),
                "record_count": item.record_count,
                "n_points": item.n_points,
                "aicc": item.aicc,
                "bic": item.bic,
                "reduced_chi2": item.reduced_chi2,
                "covariance_condition": item.covariance_condition,
                "residuals": [
                    {
                        "mean_standardized": residual.mean_standardized,
                        "std_standardized": residual.std_standardized,
                        "lag1_autocorrelation": residual.lag1_autocorrelation,
                        "max_abs_standardized": residual.max_abs_standardized,
                        "unresolved_peak_count": residual.unresolved_peak_count,
                        "flags": list(residual.flags),
                    }
                    for residual in item.residuals
                ],
            }
            for item in recommendation.assessments
        ],
    }


@dataclass(frozen=True, slots=True)
class FitProjectionContext:
    assessment: JsonObject
    sigma: np.ndarray
    record: SpectralRecord
    baseline_provenance: JsonValue
    profile_provenance: JsonObject


def _values(array: np.ndarray | None) -> JsonValue:
    return None if array is None else array.tolist()


def _fit_projection(result, context: FitProjectionContext) -> JsonObject:
    return {
        "region_id": result.region_id,
        "model_family": result.model_family,
        "parameter_order": list(result.parameter_order),
        "covariance": _values(result.covariance),
        "success": result.success,
        "error": result.error,
        "rmse": result.rmse,
        "r2_like": result.r2_like,
        "reduced_chi2": result.reduced_chi2,
        "aicc": result.aicc,
        "bic": result.bic,
        "background_method": result.background_method,
        "background_score": result.background_score,
        "fit_strategy": result.fit_strategy,
        "baseline_provenance": context.baseline_provenance,
        "profile_provenance": context.profile_provenance,
        "noise_provenance": {
            "estimator": "first_difference_mad_sigma",
            "likelihood": result.likelihood,
            "sigma_median": float(np.median(context.sigma)) if context.sigma.size else None,
        },
        "arrays": {
            "raw_wavenumbers_cm1": _values(context.record.wavenumbers),
            "raw_intensities": _values(context.record.intensities),
            "roi_wavenumbers_cm1": _values(result.x_roi),
            "roi_intensities": _values(result.y_roi),
            "corrected_wavenumbers_cm1": _values(result.x_corrected),
            "corrected_intensities": _values(result.y_corrected),
            "fitted_intensities": _values(result.fitted_y),
            "noise_sigma": _values(result.sigma),
            "fit_mask": _values(result.fit_mask),
            "baseline": _values(result.baseline),
        },
        "components": [
            {
                "component_id": component.component_id,
                "candidate_id": component.candidate_id,
                "height": component.height,
                "center_cm1": component.center_cm1,
                "sigma_cm1": component.sigma_cm1,
                "fwhm_cm1": component.fwhm_cm1,
                "eta": component.eta,
                "asymmetry": component.asymmetry,
                **({"power": component.power} if component.power is not None else {}),
                **({"ratio": component.ratio} if component.ratio is not None else {}),
                "standard_errors": [
                    {"name": item.name, "standard_error": item.standard_error}
                    for item in component.standard_errors
                ],
            }
            for component in result.components
        ],
        "assessment": context.assessment,
    }


def diagnose_original_cohort(
    records: list[SpectralRecord],
    config: AnalysisConfig,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> CohortEvidence:
    """Run unchanged production numerical routines for one compatible cohort."""
    working = _prepare_staged_working_records(
        records, config, config.acquisition_profile, cancel_check=cancel_check
    )
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=config.acquisition_profile.discovery.maximum_spacing_ratio
    )
    try:
        candidates = discover_peak_candidates(
            working, config.acquisition_profile, provider, cancel_check=cancel_check
        )
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        reason = f"candidate_discovery_failed:{type(exc).__name__}:{exc}"
        return CohortEvidence(
            tuple(RecordEvidence(item.filepath, "numerical_failure", reason, (), ()) for item in records),
            (reason,),
        )
    if not candidates.candidates:
        reason = "no_candidate_passed_current_discovery_gates"
        return CohortEvidence(
            tuple(RecordEvidence(item.filepath, "no_candidate", reason, (), ()) for item in records),
            candidates.warnings,
        )
    plan = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=config.acquisition_profile,
        candidates=candidates,
        preprocessing_provenance={"method": "ORIGINAL"},
    )
    plan_payload = analysis_plan_to_dict(plan)
    profile_provenance: JsonObject = {
        "profile_sha256": config.acquisition_profile_sha256,
        "profile": plan_payload["acquisition_profile"],
    }
    fits_by_record: dict[str, list[JsonObject]] = {item.filepath: [] for item in records}
    records_by_id = {item.filepath: item for item in records}
    total = len(candidates.candidates)
    for index, candidate in enumerate(candidates.candidates, start=1):
        if cancel_check is not None:
            cancel_check()
        bounds = candidate_region_bounds(config.acquisition_profile, (candidate,), candidates.search_range_cm1)
        region = SelectedRegion(
            f"diagnostic-{candidate.candidate_id}", bounds, (candidate.candidate_id,),
            "automatic", "Current ORIGINAL-method diagnostic candidate.",
        )
        inputs = _build_staged_region_input(
            working,
            region,
            plan,
            provider,
            cancel_check=cancel_check,
            use_shared_baseline_context=False,
        )
        recommendation = assess_region_models(
            inputs,
            region,
            config.acquisition_profile,
            fit_attempts=config.assessment_fit_attempts,
            fit_maxfev=config.assessment_fit_maxfev,
            fit_tolerance=config.assessment_fit_tolerance,
            random_seed=config.random_seed,
            cancel_check=cancel_check,
            policy=LEGACY_FIT_POLICY,
        )
        choice = recommendation.recommendation or ModelChoice("pseudo_voigt", 1)
        fitter = StagedRegionFitter(
            region,
            config.acquisition_profile,
            fit_attempts=config.fit_attempts,
            fit_maxfev=config.fit_maxfev,
            random_seed=config.random_seed,
            policy=LEGACY_FIT_POLICY,
        )
        assessment = _assessment_projection(recommendation)
        baseline_provenance = _thaw_staged_json(inputs.baseline_provenance)
        for record_id, result, sigma in zip(inputs.record_ids, fitter.fit(inputs, choice, cancel_check=cancel_check), inputs.sigma_values, strict=True):
            context = FitProjectionContext(
                assessment,
                sigma,
                records_by_id[record_id],
                baseline_provenance,
                profile_provenance,
            )
            fits_by_record[record_id].append(_fit_projection(result, context))
        if progress_callback is not None:
            progress_callback("publication_original_fit", index, total)
    evidence = tuple(
        RecordEvidence(
            record.filepath,
            "fit_evidence" if any(item["success"] for item in fits_by_record[record.filepath]) else "fit_failed",
            None if any(item["success"] for item in fits_by_record[record.filepath]) else "all_current_original_fits_failed",
            tuple(_candidate_projection(candidate, record.filepath) for candidate in candidates.candidates),
            tuple(fits_by_record[record.filepath]),
        )
        for record in records
    )
    return CohortEvidence(evidence, candidates.warnings)
