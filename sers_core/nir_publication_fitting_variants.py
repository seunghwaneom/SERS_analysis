"""Retained baseline and model alternatives for publication fitting."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from .candidate_discovery import _challenger_spec
from .config import AnalysisConfig
from .fitters import (
    STAGED_MODEL_CHOICES,
    LEGACY_FIT_POLICY,
    StagedRegionFitter,
    _alternative_evidence,
    _baseline_provenance_is_nonconverged,
    _component_identity_is_ambiguous,
    assess_model_eligibility,
    recommend_region_model,
)
from .pipeline import _build_staged_region_input
from .preprocess import ProjectBaselineProvider
from .types import (
    AnalysisPlanDraft,
    CancelCheck,
    BaselineSpec,
    ComponentRecommendation,
    FitResult,
    ModelAssessment,
    ModelChoice,
    SelectedRegion,
    SpectralRecord,
    canonical_sha256,
)


from .nir_publication_fitting_types import NOISE_IDENTITY, WarningPolicy
PUBLICATION_MODEL_CHOICES: Final = STAGED_MODEL_CHOICES


@dataclass(frozen=True, slots=True)
class ChoiceRun:
    choice: ModelChoice
    assessment: ModelAssessment | None
    fits: tuple[FitResult, ...] | None
    error: str | None


@dataclass(frozen=True, slots=True)
class BaselineRun:
    baseline: BaselineSpec
    configuration_sha256: str
    recommendation: ComponentRecommendation
    choices: tuple[ChoiceRun, ...]


@dataclass(frozen=True, slots=True)
class BaselineFitRequest:
    region: SelectedRegion
    working_records: tuple[SpectralRecord, ...]
    plan: AnalysisPlanDraft
    provider: ProjectBaselineProvider
    config: AnalysisConfig
    warning_policy: WarningPolicy
    cancel_check: CancelCheck | None
    baseline_specs: tuple[BaselineSpec, ...] | None = None
    policy: str = LEGACY_FIT_POLICY


def _baseline_specs(config: AnalysisConfig) -> tuple[BaselineSpec, ...]:
    profile = config.acquisition_profile
    primary = profile.discovery.baseline
    challengers = profile.discovery.challengers
    if not challengers.enabled:
        return (primary,)
    return tuple(dict.fromkeys((primary, *(_challenger_spec(method, profile) for method in challengers.methods))))


def _configuration_sha256(
    request: BaselineFitRequest,
    baseline: BaselineSpec,
) -> str:
    config = request.config
    return canonical_sha256(
        {
            "profile_sha256": config.acquisition_profile_sha256,
            "baseline": {
                "method": baseline.method,
                "parameters": baseline.parameters,
                "context_pad_cm1": baseline.context_pad_cm1,
                "provider": baseline.provider,
                "provider_version": baseline.provider_version,
                "irregular_grid_policy": baseline.irregular_grid_policy,
            },
            "normalization": config.spectrum_normalization,
            "noise_identity": NOISE_IDENTITY,
            "warning_policy": request.warning_policy,
            "despike": {
                "enabled": config.despike_enabled,
                "threshold": config.despike_threshold,
                "max_passes": config.despike_max_passes,
                "max_width_cm1": config.despike_max_width_cm1,
            },
            "fitting": {
                "fit_attempts": config.fit_attempts,
                "fit_maxfev": config.fit_maxfev,
                "fit_tolerance": config.assessment_fit_tolerance,
                "random_seed": config.random_seed,
            },
        }
    )


def _failed_recommendation(
    region_id: str,
    reason: str,
) -> ComponentRecommendation:
    return ComponentRecommendation(
        region_id=region_id,
        status="no_eligible_model",
        recommendation=None,
        assessments=(),
        rationale=reason,
        assessment_operation="failed",
    )


def _fit_baseline(
    request: BaselineFitRequest,
    baseline: BaselineSpec,
) -> BaselineRun:
    profile = request.config.acquisition_profile
    baseline_profile = replace(
        profile,
        discovery=replace(
            profile.discovery,
            baseline=baseline,
        ),
    )
    # This view exists only for the established region-input builder. It is
    # neither persisted nor promoted as a resolved analysis plan.
    baseline_plan = replace(
        request.plan,
        acquisition_profile=baseline_profile,
    )
    configuration_sha256 = _configuration_sha256(request, baseline)
    try:
        inputs = _build_staged_region_input(
            list(request.working_records),
            request.region,
            baseline_plan,
            request.provider,
            cancel_check=request.cancel_check,
        )
    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as exc:
        reason = f"baseline_input_failed:{type(exc).__name__}:{exc}"
        return BaselineRun(
            baseline,
            configuration_sha256,
            _failed_recommendation(request.region.region_id, reason),
            tuple(
                ChoiceRun(choice, None, None, reason)
                for choice in PUBLICATION_MODEL_CHOICES
            ),
        )

    fitter = StagedRegionFitter(
        request.region,
        baseline_profile,
        fit_attempts=request.config.fit_attempts,
        fit_maxfev=request.config.fit_maxfev,
        fit_tolerance=request.config.assessment_fit_tolerance,
        random_seed=request.config.random_seed,
        policy=request.policy,
    )
    choice_runs: list[ChoiceRun] = []
    assessments: list[ModelAssessment] = []
    component_identity_ambiguous = False
    for choice in PUBLICATION_MODEL_CHOICES:
        try:
            fits, details = fitter._fit_choice(
                inputs,
                choice,
                cancel_check=request.cancel_check,
            )
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as exc:
            reason = f"model_fit_failed:{type(exc).__name__}:{exc}"
            choice_runs.append(
                ChoiceRun(choice, None, None, reason)
            )
            continue

        try:
            assessment = assess_model_eligibility(
                _alternative_evidence(inputs, choice, details, policy=request.policy),
                request.region,
                profile,
                policy=request.policy,
            )
            component_identity_ambiguous = (
                component_identity_ambiguous
                or _component_identity_is_ambiguous(details, choice)
            )
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as exc:
            reason = f"model_assessment_failed:{type(exc).__name__}:{exc}"
            choice_runs.append(
                ChoiceRun(choice, None, fits, reason)
            )
            continue

        assessments.append(assessment)
        choice_runs.append(
            ChoiceRun(choice, assessment, fits, None)
        )

    if assessments:
        recommendation = recommend_region_model(
            request.region.region_id,
            tuple(assessments),
            baseline_sensitive=(
                any(
                    "baseline_sensitive" in candidate.flags
                    for candidate in inputs.selected_candidates
                )
                or _baseline_provenance_is_nonconverged(
                    inputs.baseline_provenance
                )
            ),
            component_identity_ambiguous=component_identity_ambiguous,
            warning_policy=request.warning_policy,
            policy=request.policy,
        )
    else:
        recommendation = _failed_recommendation(
            request.region.region_id,
            "No model assessment completed for this baseline.",
        )

    return BaselineRun(
        baseline,
        configuration_sha256,
        recommendation,
        tuple(choice_runs),
    )


def fit_baseline_variants(
    request: BaselineFitRequest,
) -> tuple[BaselineRun, ...]:
    """Fit every frozen model choice under primary and configured baselines."""
    specs = request.baseline_specs if request.baseline_specs is not None else _baseline_specs(request.config)
    return tuple(
        _fit_baseline(request, baseline)
        for baseline in dict.fromkeys(specs)
    )
