from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.extra_search import EXTRA_SEARCH_SCHEMA, compare_extra_search
from sers_core.fitters import AlternativeFitEvidence, assess_model_eligibility, recommend_region_model
from sers_core.types import (
    CandidateSet,
    ModelChoice,
    PeakCandidate,
    ResidualDiagnostics,
    SelectedRegion,
    freeze_json_mapping,
)


_ASSESSMENT_CHOICES = (
    ModelChoice("pseudo_voigt", 1),
    ModelChoice("asymmetric_pseudo_voigt", 1),
)
_ASSESSMENT_INPUT_SHA256 = (
    "c38099cdeb48ad70e8cfe9a18cfb162494c6f722c258541f5f40190ad3f6ef80"
)


def _candidate() -> PeakCandidate:
    return PeakCandidate(
        candidate_id="candidate-0",
        center_cm1=2230.0,
        prominence=100.0,
        width_cm1=4.0,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
    )


def _region(candidate: PeakCandidate, region_id: str) -> SelectedRegion:
    return SelectedRegion(
        region_id=region_id,
        bounds_cm1=(2218.0, 2252.0),
        candidate_ids=(candidate.candidate_id,),
        selection_origin="automatic",
        rationale="Synthetic extra-search fixture.",
    )


def _evidence(
    choice: ModelChoice,
    *,
    neg2_log_likelihood: float,
    converged_start_count: int = 2,
) -> AlternativeFitEvidence:
    component_count = choice.component_count
    n_parameters = 4 * component_count
    return AlternativeFitEvidence(
        choice=choice,
        record_count=1,
        n_points=100,
        n_parameters=n_parameters,
        neg2_log_likelihood=neg2_log_likelihood,
        chi2=float(100 - n_parameters),
        chi2_dof=100 - n_parameters,
        all_fits_complete=True,
        all_values_finite=True,
        component_heights=(100.0,) * component_count,
        component_noise_sigmas=(1.0,) * component_count,
        component_centers=(2230.0,) * component_count,
        component_fwhm_cm1=(4.0,) * component_count,
        robust_noise_sigma=1.0,
        covariance=np.eye(n_parameters),
        converged_start_count=converged_start_count,
        center_spans_cm1=(0.1,) * component_count,
        fwhm_relative_spans=(0.01,) * component_count,
        residuals=(
            ResidualDiagnostics(
                mean_standardized=0.0,
                std_standardized=1.0,
                lag1_autocorrelation=0.0,
                max_abs_standardized=1.0,
                unresolved_peak_count=0,
            ),
        ),
        selected_candidate_flags=(),
        row_labels=("A_0V.asc",),
    )


def _draft(
    neg2_log_likelihoods: tuple[float, float],
    *,
    region_id: str = "region-cn",
    converged_start_count: int = 2,
):
    candidate = _candidate()
    region = _region(candidate, region_id)
    profile = built_in_acquisition_profile()
    assessments = tuple(
        assess_model_eligibility(
            _evidence(
                choice,
                neg2_log_likelihood=neg2_log_likelihood,
                converged_start_count=converged_start_count,
            ),
            region,
            profile,
        )
        for choice, neg2_log_likelihood in zip(
            _ASSESSMENT_CHOICES,
            neg2_log_likelihoods,
            strict=True,
        )
    )
    recommendation = replace(
        recommend_region_model(region.region_id, assessments),
        assessment_input_sha256=_ASSESSMENT_INPUT_SHA256,
    )
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=CandidateSet(
            search_range_cm1=(2200.0, 2280.0),
            candidates=(candidate,),
            config=profile.discovery,
            record_ids=("synthetic-record",),
        ),
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance=freeze_json_mapping({"normalization": "minmax"}),
    )


def _models(comparison: dict[str, object]) -> dict[str, dict[str, object]]:
    region = comparison["regions"][0]
    return {model["family"]: model for model in region["models"]}


def test_compare_extra_search_classifies_model_changes_and_is_json_safe() -> None:
    prior = _draft((100.0, 200.0))
    new = _draft((90.0, 200.0))

    comparison = compare_extra_search(
        prior,
        new,
        factor=3,
        prior_plan_sha256="a" * 64,
        prior_fit_attempts=4,
        prior_fit_maxfev=500,
    )
    models = _models(comparison)

    assert comparison["schema"] == EXTRA_SEARCH_SCHEMA
    assert comparison["fit_attempts"] == {"prior": 4, "new": 12}
    assert comparison["fit_maxfev"] == {"prior": 500, "new": 1500}
    assert models["pseudo_voigt"]["classification"] == "improved"
    assert models["pseudo_voigt"]["delta_neg2_log_likelihood"] == -10.0
    assert models["asymmetric_pseudo_voigt"]["classification"] == "unchanged"
    assert comparison["summary"] == {
        "improved": 1,
        "unchanged": 1,
        "worse": 0,
        "not_comparable": 0,
        "recommendations_changed": 0,
    }
    json.dumps(comparison, allow_nan=False)

    worse = compare_extra_search(
        prior,
        _draft((110.0, 200.0)),
        factor=2,
        prior_plan_sha256="b" * 64,
        prior_fit_attempts=4,
        prior_fit_maxfev=500,
    )
    assert _models(worse)["pseudo_voigt"]["classification"] == "worse"


def test_compare_extra_search_handles_unavailable_scores_and_start_evidence() -> None:
    prior = _draft((100.0, 200.0), converged_start_count=1)
    new = _draft((float("nan"), 200.0))

    comparison = compare_extra_search(
        prior,
        new,
        factor=2,
        prior_plan_sha256="c" * 64,
        prior_fit_attempts=2,
        prior_fit_maxfev=100,
    )
    model = _models(comparison)["pseudo_voigt"]

    assert model["classification"] == "not_comparable"
    assert model["delta_neg2_log_likelihood"] is None
    assert model["new"]["neg2_log_likelihood"] is None
    assert model["prior"]["start_evidence"] == [
        {
            "code": "multi_start_no_common_basin",
            "subject": "model",
            "quantity": "converged_start_count",
            "observed": 1.0,
            "lower": 2.0,
            "upper": None,
            "status": "measured",
        }
    ]
    json.dumps(comparison, allow_nan=False)


def test_compare_extra_search_rejects_invalid_factor_and_region_ids() -> None:
    prior = _draft((100.0, 200.0))

    with pytest.raises(ValueError, match="factor"):
        compare_extra_search(
            prior,
            _draft((100.0, 200.0)),
            factor=1,
            prior_plan_sha256="d" * 64,
            prior_fit_attempts=2,
            prior_fit_maxfev=100,
        )

    with pytest.raises(ValueError, match="same region ids"):
        compare_extra_search(
            prior,
            _draft((100.0, 200.0), region_id="region-other"),
            factor=2,
            prior_plan_sha256="d" * 64,
            prior_fit_attempts=2,
            prior_fit_maxfev=100,
        )
