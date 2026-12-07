from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
from math import isinf
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.stats import norm

from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.fitters import (
    AlternativeFitEvidence,
    RegionModelInput,
    StagedRegionFitter,
    _baseline_provenance_is_nonconverged,
    _component_separation_flags,
    _component_fwhm_cm1,
    _region_assessment_input_digest,
    _global_voltage_center_covariance_values,
    _pooled_global_assessment,
    assess_model_eligibility,
    assess_region_models,
    assert_comparable_region_inputs,
    build_voltage_matrices,
    estimated_noise_information_criteria,
    recommend_region_model,
    standardized_residual_diagnostics,
)
from sers_core.models import (
    asymmetric_pseudo_voigt,
    component_parameter_names,
    composite_pseudo_voigt,
    pseudo_voigt,
)
from sers_core.preprocess import first_difference_mad_sigma
from sers_core.types import (
    CandidateSet,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    MatrixFitProvenance,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    PeakComponentFit,
    ParameterUncertainty,
    ResidualDiagnostics,
    SelectedRegion,
    SpectralRecord,
    FitResult,
    WarningEvidence,
    freeze_json_mapping,
)


ASSESSMENT_CHOICES = (
    ModelChoice("pseudo_voigt", 1),
    ModelChoice("asymmetric_pseudo_voigt", 1),
    ModelChoice("pseudo_voigt", 2),
    ModelChoice("asymmetric_pseudo_voigt", 2),
)
FIXTURE_ASSESSMENT_INPUT_SHA256 = "c38099cdeb48ad70e8cfe9a18cfb162494c6f722c258541f5f40190ad3f6ef80"


def _record(name: str, x: np.ndarray, y: np.ndarray) -> SpectralRecord:
    return SpectralRecord(
        filepath=f"/synthetic/{name}.asc",
        datetime=datetime(2026, 8, 28),
        voltage=0.0,
        suffix=0,
        spot_folder="SPOT A1",
        spot_letter="A",
        wavenumbers=np.asarray(x, dtype=float),
        intensities=np.asarray(y, dtype=float),
        metadata={},
    )


def _candidate(
    index: int,
    center: float,
    *,
    width: float = 4.0,
    prominence: float = 100.0,
    flags: tuple[str, ...] = (),
) -> PeakCandidate:
    return PeakCandidate(
        candidate_id=f"candidate-{index}",
        center_cm1=center,
        prominence=prominence,
        width_cm1=width,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
        flags=flags,  # type: ignore[arg-type]
    )


def _region(*candidates: PeakCandidate) -> SelectedRegion:
    return SelectedRegion(
        region_id="region-cn",
        bounds_cm1=(2218.0, 2252.0),
        candidate_ids=tuple(candidate.candidate_id for candidate in candidates),
        selection_origin="automatic",
        rationale="Synthetic staged-region fixture.",
    )


def _inputs(
    records: tuple[SpectralRecord, ...],
    candidates: tuple[PeakCandidate, ...],
    *,
    sigma: float = 0.2,
) -> RegionModelInput:
    return RegionModelInput(
        record_ids=tuple(record.filepath for record in records),
        filepaths=tuple(record.filepath for record in records),
        x_values=tuple(record.wavenumbers.copy() for record in records),
        corrected_y_values=tuple(record.intensities.copy() for record in records),
        fit_masks=tuple(np.ones(record.wavenumbers.size, dtype=bool) for record in records),
        sigma_values=tuple(np.full(record.wavenumbers.size, sigma) for record in records),
        baseline_values=tuple(np.zeros(record.wavenumbers.size) for record in records),
        selected_candidates=candidates,
        baseline_provenance=freeze_json_mapping(
            {"provider": "project_endpoint", "version": "project-endpoint/v1"}
        ),
        likelihood="estimated_noise_gaussian",
    )


def _residual(*, unresolved_peak_count: int = 0, flags: tuple[str, ...] = ()) -> ResidualDiagnostics:
    return ResidualDiagnostics(
        mean_standardized=0.0,
        std_standardized=1.0,
        lag1_autocorrelation=0.0,
        max_abs_standardized=1.0,
        unresolved_peak_count=unresolved_peak_count,
        flags=flags,
    )


def _assessment(
    choice: ModelChoice,
    *,
    aicc: float,
    bic: float,
    reduced_chi2: float = 1.0,
    eligible: bool = True,
    residuals: tuple[ResidualDiagnostics, ...] = (),
) -> ModelAssessment:
    n_parameters = 4 if choice.component_count == 1 else 8
    chi2_dof = 100 - n_parameters
    chi2 = reduced_chi2 * chi2_dof
    return ModelAssessment(
        choice=choice,
        record_count=1,
        n_points=100,
        n_parameters=n_parameters,
        neg2_log_likelihood=aicc - (8 if choice.component_count == 1 else 16),
        aic=aicc - (40 / 95 if choice.component_count == 1 else 144 / 91),
        aicc=aicc,
        bic=bic,
        covariance_condition=10.0,
        eligible=eligible,
        rejection_reasons=() if eligible else ("fixture_ineligible",),
        residuals=residuals,
        chi2=chi2,
        chi2_dof=chi2_dof,
        reduced_chi2=reduced_chi2,
        chi2_p_value=None,
        fit_status="fit_success" if eligible else "fit_failed",
    )


def test_finite_aicc_wins_despite_near_tie_bic_disagreement_and_baseline() -> None:
    winner = _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=20.0)
    rival = _assessment(ASSESSMENT_CHOICES[1], aicc=11.9, bic=9.0)
    recommendation = recommend_region_model(
        "region-cn", (winner, rival), baseline_sensitive=True,
        near_crossing_warning=True,
    )
    assert recommendation.status == "recommended"
    assert recommendation.recommendation == winner.choice
    assert {"aicc_near_tie", "bic_disagreement", "baseline_sensitive", "near_crossing"} <= set(recommendation.warning_codes)


def test_finite_fit_without_finite_aicc_needs_manual_review_not_fitting_failure() -> None:
    fitted = replace(_assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0), aicc=None)
    recommendation = recommend_region_model("region-cn", (fitted,))
    assert recommendation.status == "review_required_no_finite_aicc"
    assert recommendation.recommendation is None
    assert fitted.fit_status == "fit_success"


def test_all_models_without_finite_solutions_report_fitting_failure() -> None:
    failed = tuple(replace(_assessment(choice, aicc=10.0, bic=10.0, eligible=False), aicc=None)
                   for choice in ASSESSMENT_CHOICES)
    recommendation = recommend_region_model("region-cn", failed)
    assert recommendation.status == "fit_failed"
    assert recommendation.recommendation is None


def test_frozen_publication_paths_reproduce_pre_v2_fixture() -> None:
    from nir_publication_fitting_fixture import build_fitting_request
    from sers_core.nir_publication_fitting import fit_publication_region
    from sers_core.nir_publication_original import diagnose_original_cohort

    request = build_fitting_request()
    result = fit_publication_region(request)[0]
    assert result.recommendation.status == "ambiguous"
    assert result.recommendation.recommendation == ModelChoice("pseudo_voigt", 2)
    assert [(variant.variant_id, variant.role, variant.assessment.eligible,
             variant.assessment.rejection_reasons, variant.fit.success, variant.fit.aicc,
             variant.fit.components[0].center_cm1)
            for variant in result.variants] == [
        (f"{baseline}-{family}-{count}-independent_first_difference_mad-{digest}",
         "selected_candidate" if baseline == "arpls" and family == "pseudo_voigt" and count == 2 else "eligible_alternative",
         True, (), True, aicc, center)
        for baseline, digest, scores in (
            ("arpls", "3907443f154f145b141deb1698fc11d8eaf61ad9dc3007af184ea57647543683",
             ((34715.8328435096, 2230.0300619264053), (34096.09476182078, 2229.5533015989604),
              (314.69567970627463, 2230.000800360746), (319.3456790724753, 2229.9984920703764))),
            ("iarpls", "70eb225ecc4fb0f555b3d2461b97c56ae746d53f16e8fcc1abd80ff20f0d6ff8",
             ((35003.079364612684, 2230.033455245154), (34328.27331673043, 2229.5364809407915),
              (312.48490147326845, 2230.0007501714194), (317.15285506930604, 2229.9990623251933))),
        )
        for (family, count), (aicc, center) in zip(
            (("pseudo_voigt", 1), ("asymmetric_pseudo_voigt", 1),
             ("pseudo_voigt", 2), ("asymmetric_pseudo_voigt", 2)), scores, strict=True
        )
    ]
    original = diagnose_original_cohort(list(request.records), request.config)
    assert [(record.state, len(record.candidates),
             [(fit["assessment"]["status"], fit["success"], fit["aicc"])
              for fit in record.fits]) for record in original.records] == [
        ("fit_evidence", 2, [("ambiguous", True, 43513.821946573255),
                             ("ambiguous", True, 47063.921487080384)])
    ]


def test_clean_ranked_winner_is_not_vetoed_by_nonwinner_residual_warning() -> None:
    # Given: both models are eligible, but only the clearly poorer model has a warning.
    winner = _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0)
    runner = _assessment(
        ASSESSMENT_CHOICES[1], aicc=20.0, bic=20.0,
        residuals=(_residual(unresolved_peak_count=1),),
    )
    # When: the region recommendation is made.
    recommendation = recommend_region_model("region-cn", (winner, runner))
    # Then: the clean winner is selected without deleting the nonwinner evidence.
    assert recommendation.status == "recommended"
    assert recommendation.recommendation == winner.choice
    assert recommendation.assessments == (winner, runner)
    assert recommendation.assessments[1].residuals[0].unresolved_peak_count == 1


def test_warning_on_ranked_winner_does_not_veto_recommendation() -> None:
    # Given: the clearly ranked winner has its own residual warning.
    winner = _assessment(
        ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0,
        residuals=(_residual(flags=("residual_mean",)),),
    )
    runner = _assessment(ASSESSMENT_CHOICES[1], aicc=20.0, bic=20.0)
    # When: the region recommendation is made.
    recommendation = recommend_region_model("region-cn", (winner, runner))
    # Then: ranking is retained; the diagnostic is published as a warning.
    assert recommendation.status == "recommended"
    assert recommendation.recommendation == winner.choice
    assert "residual_flags" in recommendation.warning_codes


def test_conflicting_rankings_keep_aicc_winner_and_bic_warning() -> None:
    # Given: AICc and BIC disagree.
    first = _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0)
    second = _assessment(
        ASSESSMENT_CHOICES[1], aicc=20.0, bic=9.0,
        residuals=(_residual(unresolved_peak_count=1),),
    )
    # When: the region recommendation is made.
    recommendation = recommend_region_model("region-cn", (first, second))
    # Then: AICc selects the model and BIC disagreement is advisory.
    assert recommendation.status == "recommended"
    assert recommendation.recommendation == first.choice
    assert "bic_disagreement" in recommendation.warning_codes
    assert recommendation.assessments == (first, second)


def test_original_warning_policy_remains_available_for_frozen_comparison() -> None:
    # Given: the frozen reference policy considers every eligible alternative.
    winner = _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0)
    runner = _assessment(
        ASSESSMENT_CHOICES[1], aicc=20.0, bic=20.0,
        residuals=(_residual(unresolved_peak_count=1),),
    )
    # When: that explicit policy is requested for a reference comparison.
    recommendation = recommend_region_model(
        "region-cn", (winner, runner), warning_policy="all_eligible",
        policy="legacy_eligibility_v1",
    )
    # Then: the original classification and evidence are preserved.
    assert recommendation.status == "ambiguous"
    assert recommendation.recommendation == winner.choice
    assert recommendation.assessments == (winner, runner)


def _eligible_evidence(
    choice: ModelChoice = ModelChoice("pseudo_voigt", 1),
) -> AlternativeFitEvidence:
    component_count = choice.component_count
    n_parameters = 4 * component_count
    return AlternativeFitEvidence(
        choice=choice,
        record_count=1,
        n_points=100,
        n_parameters=n_parameters,
        neg2_log_likelihood=120.0,
        chi2=float(100 - n_parameters),
        chi2_dof=100 - n_parameters,
        all_fits_complete=True,
        all_values_finite=True,
        component_heights=(100.0,) * component_count,
        component_noise_sigmas=(1.0,) * component_count,
        component_centers=tuple(2230.0 + 10.0 * index for index in range(component_count)),
        component_fwhm_cm1=(4.0,) * component_count,
        robust_noise_sigma=1.0,
        covariance=np.eye(n_parameters),
        converged_start_count=2,
        center_spans_cm1=(0.1,) * component_count,
        fwhm_relative_spans=(0.01,) * component_count,
        residuals=(_residual(),),
        selected_candidate_flags=(),
    )


def test_composite_model_uses_generic_component_parameter_order() -> None:
    x = np.linspace(2220.0, 2248.0, 101)
    parameters = np.array([90.0, 2228.0, 2.0, 0.35, 70.0, 2240.0, 2.5, 0.6])

    actual = composite_pseudo_voigt(
        x,
        parameters,
        family="pseudo_voigt",
        component_count=2,
    )

    expected = pseudo_voigt(x, 90.0, 2228.0, 2.0, 0.35) + pseudo_voigt(
        x, 70.0, 2240.0, 2.5, 0.6
    )
    np.testing.assert_allclose(actual, expected)
    assert component_parameter_names("pseudo_voigt", 2) == (
        "component_0.height",
        "component_0.center_cm1",
        "component_0.sigma_cm1",
        "component_0.eta",
        "component_1.height",
        "component_1.center_cm1",
        "component_1.sigma_cm1",
        "component_1.eta",
    )
    assert component_parameter_names("asymmetric_pseudo_voigt", 1) == (
        "component_0.height",
        "component_0.center_cm1",
        "component_0.sigma_cm1",
        "component_0.eta",
        "component_0.asymmetry",
    )


def test_estimated_noise_information_criteria_match_hand_calculation() -> None:
    y = np.array([1.0, 1.5, 2.0])
    prediction = np.array([0.9, 1.6, 1.8])
    sigma = np.array([0.5, 1.0, 2.0])

    neg2_log_likelihood, aic, aicc, bic = estimated_noise_information_criteria(
        y, prediction, sigma, n_parameters=1
    )

    expected_neg2_log_likelihood = float(
        np.sum(np.log(2.0 * np.pi * sigma**2) + ((y - prediction) / sigma) ** 2)
    )
    expected_aic = expected_neg2_log_likelihood + 2.0
    expected_aicc = expected_aic + 4.0
    expected_bic = expected_neg2_log_likelihood + np.log(3.0)
    assert neg2_log_likelihood == pytest.approx(expected_neg2_log_likelihood)
    assert aic == pytest.approx(expected_aic)
    assert aicc == pytest.approx(expected_aicc)
    assert bic == pytest.approx(expected_bic)


@pytest.mark.parametrize("noise_sigma", [1e-200, 1e200], ids=["underflow", "overflow"])
def test_likelihood_remains_finite_across_noise_scales(noise_sigma: float) -> None:
    y = noise_sigma * np.array([1.0, -2.0, 0.5, 3.0, -1.5, 0.0])
    sigma = np.full(y.size, noise_sigma)
    expected_neg2 = float(-2.0 * np.sum(norm.logpdf(y, scale=sigma)))
    expected_aic = expected_neg2 + 2.0

    with np.errstate(all="raise"):
        actual = estimated_noise_information_criteria(y, np.zeros_like(y), sigma, 1)

    np.testing.assert_allclose(
        actual,
        (expected_neg2, expected_aic, expected_aic + 1.0, expected_neg2 + np.log(y.size)),
        rtol=1e-14,
    )


def test_assessment_reports_standardized_residual_score_without_calibrated_p_value() -> None:
    observed = (
        np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]),
        np.array([3.0, 5.0, 7.0, 11.0, 13.0, 17.0]),
    )
    fitted = (
        np.array([0.5, 2.5, 3.0, 9.0, 15.0, 34.0]),
        np.array([2.0, 4.0, 8.0, 10.0, 15.0, 16.0]),
    )
    sigma = (
        np.array([0.5, 1.0, 2.0, 1.0, 0.5, 2.0]),
        np.array([1.0, 0.5, 2.0, 1.0, 2.0, 0.5]),
    )
    standardized = tuple(
        (record_observed - record_fitted) / record_sigma
        for record_observed, record_fitted, record_sigma in zip(
            observed, fitted, sigma
        )
    )
    expected_chi2 = float(
        sum(np.sum(record_standardized**2) for record_standardized in standardized)
    )
    n_parameters = 8
    expected_dof = sum(values.size for values in observed) - n_parameters
    evidence = replace(
        _eligible_evidence(),
        record_count=len(observed),
        n_points=sum(values.size for values in observed),
        n_parameters=n_parameters,
        chi2=expected_chi2,
        chi2_dof=expected_dof,
    )

    assessment = assess_model_eligibility(
        evidence,
        _region(_candidate(1, 2230.0)),
        built_in_acquisition_profile(),
    )

    assert assessment.chi2 == pytest.approx(expected_chi2)
    assert assessment.chi2_dof == expected_dof
    assert assessment.reduced_chi2 == pytest.approx(
        expected_chi2 / expected_dof
    )
    assert assessment.chi2_p_value is None
    assert assessment.neg2_log_likelihood == pytest.approx(
        evidence.neg2_log_likelihood
    )
    assert assessment.aic == pytest.approx(
        evidence.neg2_log_likelihood + 2.0 * evidence.n_parameters
    )
    assert assessment.bic == pytest.approx(
        evidence.neg2_log_likelihood
        + evidence.n_parameters * np.log(evidence.n_points)
    )


def test_estimated_noise_chi_square_does_not_claim_calibrated_p_values() -> None:
    region = _region(_candidate(1, 2230.0))
    profile = built_in_acquisition_profile()

    calibrated = assess_model_eligibility(
        replace(
            _eligible_evidence(),
            n_points=14,
            n_parameters=4,
            chi2=18.0,
            chi2_dof=10,
        ),
        region,
        profile,
    )
    lack_of_fit = assess_model_eligibility(
        replace(
            _eligible_evidence(),
            n_points=14,
            n_parameters=4,
            chi2=19.0,
            chi2_dof=10,
        ),
        region,
        profile,
    )
    low_tail = assess_model_eligibility(
        replace(
            _eligible_evidence(),
            n_points=14,
            n_parameters=4,
            chi2=0.0,
            chi2_dof=10,
        ),
        region,
        profile,
    )
    undefined = assess_model_eligibility(
        replace(
            _eligible_evidence(),
            all_fits_complete=False,
            chi2=None,
            chi2_dof=None,
        ),
        region,
        profile,
    )

    assert calibrated.chi2_p_value is None
    assert "chi_square_lack_of_fit" not in calibrated.rejection_reasons
    assert lack_of_fit.chi2_p_value is None
    assert "chi_square_lack_of_fit" not in lack_of_fit.rejection_reasons
    assert lack_of_fit.eligible
    assert low_tail.chi2_p_value is None
    assert "chi_square_lack_of_fit" not in low_tail.rejection_reasons
    assert undefined.chi2 is None
    assert undefined.chi2_dof is None
    assert undefined.reduced_chi2 is None
    assert undefined.chi2_p_value is None
    assert "chi_square_undefined" in undefined.warning_codes


@pytest.mark.parametrize("n_points,n_parameters", [(3, 2), (3, 3)])
def test_known_sigma_aicc_is_infinite_when_n_is_not_greater_than_k_plus_one(
    n_points: int, n_parameters: int
) -> None:
    values = np.linspace(0.0, 1.0, n_points)

    _, _, aicc, _ = estimated_noise_information_criteria(
        values,
        np.zeros_like(values),
        np.ones_like(values),
        n_parameters=n_parameters,
    )

    assert isinf(aicc)


@pytest.mark.parametrize(
    "changed_input",
    [
        pytest.param("record_ids", id="record-id-order"),
        pytest.param("x_values", id="x"),
        pytest.param("corrected_y_values", id="corrected-y"),
        pytest.param("fit_masks", id="fit-mask"),
        pytest.param("sigma_values", id="sigma"),
        pytest.param("baseline_values", id="numeric-baseline"),
        pytest.param("baseline_provenance", id="baseline-provenance"),
        pytest.param("likelihood", id="likelihood"),
    ],
)
def test_comparability_rejects_any_nonidentical_region_input(changed_input: str) -> None:
    x = np.linspace(2218.0, 2252.0, 80)
    candidates = (_candidate(0, 2230.0),)
    reference = _inputs((_record("one", x, pseudo_voigt(x, 80.0, 2230.0, 2.0, 0.4)),), candidates)
    changes: dict[str, object] = {
        "record_ids": ("different-record",),
        "x_values": (reference.x_values[0] + 0.01,),
        "corrected_y_values": (reference.corrected_y_values[0] + 0.01,),
        "fit_masks": (np.zeros_like(reference.fit_masks[0]),),
        "sigma_values": (reference.sigma_values[0] * 2.0,),
        "baseline_values": (reference.baseline_values[0] + 0.01,),
        "baseline_provenance": freeze_json_mapping({"provider": "different"}),
        "likelihood": "different_likelihood",
    }
    alternative = replace(reference, **{changed_input: changes[changed_input]})

    with pytest.raises(ValueError, match="comparable"):
        assert_comparable_region_inputs(reference, alternative)


def test_single_record_assessment_compares_independent_finite_models_without_a_fallback() -> None:
    x = np.linspace(2218.0, 2252.0, 81)
    candidate = _candidate(0, 2230.0)
    record = _record("single-record", x, pseudo_voigt(x, 80.0, 2230.0, 2.0, 0.4))
    recommendation = assess_region_models(
        _inputs((record,), (candidate,)), _region(candidate), built_in_acquisition_profile(),
        records_by_id={record.filepath: record}, fit_attempts=2,
    )
    assert recommendation.status == "recommended"
    assert recommendation.assessment_input_sha256 is not None
    assert recommendation.recommendation in ASSESSMENT_CHOICES[:2]
    assert all(item.eligible and item.rejection_reasons == () for item in recommendation.assessments)


def test_finite_independent_fit_without_finite_aicc_is_reviewable() -> None:
    x = np.linspace(2218.0, 2252.0, 5)
    candidate = _candidate(0, 2230.0)
    record = _record("short", x, pseudo_voigt(x, 80.0, 2230.0, 2.0, 0.4))
    recommendation = assess_region_models(
        _inputs((record,), (candidate,)), _region(candidate), built_in_acquisition_profile(),
        fit_attempts=1, fit_maxfev=50,
    )
    assert recommendation.status == "review_required_no_finite_aicc"
    assert recommendation.recommendation is None
    fitted = [item for item in recommendation.assessments if item.fit_status == "fit_success"]
    assert fitted and all(item.eligible and item.aicc is None for item in fitted)
    assert all("aicc_undefined" in item.warning_codes for item in fitted)


def test_assessment_returns_peak_compatible_family_choices_in_stable_order() -> None:
    x = np.linspace(2218.0, 2252.0, 401)
    candidate = _candidate(0, 2230.0)
    inputs = _inputs((_record("four", x, pseudo_voigt(x, 100.0, 2230.0, 2.0, 0.35)),), (candidate,))

    recommendation = assess_region_models(inputs, _region(candidate), built_in_acquisition_profile())

    assert tuple(assessment.choice for assessment in recommendation.assessments) == (
        *ASSESSMENT_CHOICES[:2], ModelChoice("generalized_gaussian", 1),
        ModelChoice("uniform_lorentzian", 1),
    )
    assert len(recommendation.assessments) == 4


def test_one_component_symmetric_signal_recovers_ordered_generic_component() -> None:
    x = np.linspace(2218.0, 2252.0, 501)
    candidate = _candidate(0, 2231.0)
    inputs = _inputs((_record("symmetric", x, pseudo_voigt(x, 120.0, 2231.0, 2.2, 0.42)),), (candidate,), sigma=0.1)
    fitter = StagedRegionFitter(
        _region(candidate),
        built_in_acquisition_profile(),
        fit_attempts=6,
        fit_maxfev=6000,
        random_seed=0,
    )

    results = fitter.fit(inputs, ModelChoice("pseudo_voigt", 1))

    assert len(results) == 1
    result = results[0]
    assert isinstance(result, FitResult)
    assert result.success, result.error
    assert result.parameter_order == component_parameter_names("pseudo_voigt", 1)
    assert len(result.components) == 1
    component = result.components[0]
    assert isinstance(component, PeakComponentFit)
    assert component.component_id == "component-0-candidate-0"
    assert component.center_cm1 == pytest.approx(2231.0, abs=0.25)
    assert component.asymmetry is None


@pytest.mark.parametrize("voltage_sets", [False, True], ids=["independent", "voltage-sets"])
def test_fitting_rejects_nonboolean_masks_before_selecting_points(voltage_sets: bool) -> None:
    x = np.linspace(2218.0, 2252.0, 101)
    candidate = _candidate(0, 2230.0)
    record = _record("invalid-mask", x, pseudo_voigt(x, 80.0, 2230.0, 2.0, 0.4))
    mask = np.ones(x.size)
    mask[:2] = [np.nan, 0.25]
    inputs = replace(_inputs((record,), (candidate,)), fit_masks=(mask,))
    fitter = StagedRegionFitter(
        _region(candidate), built_in_acquisition_profile(), fit_attempts=1
    )
    choice = ModelChoice("pseudo_voigt", 1)

    with pytest.raises(ValueError, match="boolean"):
        if voltage_sets:
            fitter.fit_voltage_sets(inputs, choice, {record.filepath: record})
        else:
            fitter.fit(inputs, choice)


def test_expected_optimizer_failures_retain_actionable_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.linspace(2218.0, 2252.0, 101)
    candidate = _candidate(0, 2231.0)
    inputs = _inputs(
        (_record("optimizer-failure", x, pseudo_voigt(x, 120.0, 2231.0, 2.2, 0.42)),),
        (candidate,),
        sigma=0.1,
    )

    def fail_optimizer(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("maximum evaluations exceeded")

    monkeypatch.setattr("sers_core.fitters.curve_fit", fail_optimizer)
    result = StagedRegionFitter(
        _region(candidate),
        built_in_acquisition_profile(),
        fit_attempts=3,
    ).fit(inputs, ModelChoice("pseudo_voigt", 1))[0]

    assert not result.success
    assert result.error is not None
    assert "RuntimeError(3): maximum evaluations exceeded" in result.error


def test_unassigned_component_id_is_center_ordered_and_deterministic() -> None:
    x = np.linspace(2218.0, 2252.0, 501)
    record = _record(
        "unassigned",
        x,
        pseudo_voigt(x, 120.0, 2231.0, 2.2, 0.42),
    )
    fitter = StagedRegionFitter(
        _region(),
        built_in_acquisition_profile(),
        fit_attempts=6,
        fit_maxfev=6000,
        random_seed=0,
    )
    inputs = _inputs((record,), (), sigma=0.1)

    first = fitter.fit(inputs, ModelChoice("pseudo_voigt", 1))
    second = fitter.fit(inputs, ModelChoice("pseudo_voigt", 1))

    assert first[0].success, first[0].error
    assert second[0].success, second[0].error
    assert [component.component_id for component in first[0].components] == [
        "component-0-unassigned"
    ]
    assert [component.component_id for component in second[0].components] == [
        "component-0-unassigned"
    ]


def test_one_component_asymmetric_signal_selects_asymmetric_family_evidence() -> None:
    x = np.linspace(2218.0, 2252.0, 501)
    candidate = _candidate(0, 2232.0)
    y = asymmetric_pseudo_voigt(x, 120.0, 2232.0, 2.2, 0.35, 0.55)
    recommendation = assess_region_models(
        _inputs((_record("asymmetric", x, y),), (candidate,), sigma=0.1),
        _region(candidate),
        built_in_acquisition_profile(),
    )

    asymmetric = next(
        assessment
        for assessment in recommendation.assessments
        if assessment.choice == ModelChoice("asymmetric_pseudo_voigt", 1)
    )
    assert asymmetric.eligible
    assert recommendation.recommendation == ModelChoice("asymmetric_pseudo_voigt", 1)


def test_resolved_narrow_doublet_is_globally_eligible_at_three_potentials() -> None:
    # Given: a resolved sub-spacing doublet at three distinct applied voltages.
    x = np.linspace(2218.0, 2252.0, 301)
    rng = np.random.default_rng(42)
    candidates = (_candidate(0, 2230.0, width=1.5), _candidate(1, 2234.0, width=1.5))
    records = []
    for index, voltage in enumerate((-0.5, 0.0, 0.5)):
        y = (1.0 - 0.1 * index) * (
            pseudo_voigt(x, 100.0, 2230.0, 0.65, 0.4)
            + pseudo_voigt(x, 75.0, 2234.0, 0.65, 0.4)
        ) + rng.normal(0.0, 0.1, x.size)
        record = _record(f"narrow-doublet-{index}", x, y)
        record.voltage = voltage
        record.metadata["is_voltage_applied"] = True
        records.append(record)
    profile = built_in_acquisition_profile()
    assert len({record.voltage for record in records}) == 3
    assert all(record.metadata["is_voltage_applied"] for record in records)
    assert 2.0 * _component_fwhm_cm1(0.65, 0.4, None) <= 4.0 < profile.discovery.minimum_separation_cm1

    # When: the real global assessment fits every selected-pool alternative.
    recommendation = assess_region_models(
        _inputs(tuple(records), candidates, sigma=0.1), _region(*candidates), profile,
        records_by_id={record.filepath: record for record in records},
        random_seed=7, fit_attempts=3, fit_maxfev=1500,
    )

    # Then: resolution admits the symmetric doublet without an eligibility override.
    assessment = next(item for item in recommendation.assessments if item.choice == ModelChoice("pseudo_voigt", 2))
    assert assessment.eligible, assessment.rejection_reasons
    assert assessment.fit_status == "fit_success"
    assert assessment.rejection_reasons == ()
    assert recommendation.assessment_input_sha256
    assert tuple(item.choice for item in recommendation.assessments) == tuple(
        ModelChoice(family, count) for count in (1, 2) for family in (
            "pseudo_voigt", "asymmetric_pseudo_voigt", "generalized_gaussian", "uniform_lorentzian",
        )
    )


def test_resolved_narrow_doublet_preserves_advisory_residual_flags() -> None:
    # Given: a resolved pair with a residual advisory, but no other hard failure.
    evidence = replace(
        _eligible_evidence(ModelChoice("pseudo_voigt", 2)),
        component_centers=(2230.0, 2234.0), component_fwhm_cm1=(1.5, 1.5),
        residuals=(_residual(flags=("residual_mean",)),),
    )
    # When: the pair is assessed and passed to the recommendation surface.
    assessment = assess_model_eligibility(evidence, _region(), built_in_acquisition_profile())
    recommendation = recommend_region_model("region-cn", (assessment,))
    # Then: the advisory survives separately from hard rejection and requires review.
    assert assessment.eligible, assessment.rejection_reasons
    assert assessment.rejection_reasons == ()
    assert assessment.residuals[0].flags == ("residual_mean",)
    assert recommendation.status == "recommended"
    assert "residual_flags" in recommendation.warning_codes


@pytest.mark.parametrize("count", (2, 3))
@pytest.mark.parametrize("widths", ((1.5, 1.5), (0.75, 1.5), (4.0, 4.0)))
@pytest.mark.parametrize("direction", (-1, 0, 1))
def test_resolved_pair_exception_boundary_and_last_pair(
    count: int, widths: tuple[float, float], direction: int,
) -> None:
    # Given: the last adjacent pair straddles its effective threshold by one ULP.
    threshold = min(5.0, 2.0 * max(widths))
    boundary = 2232.0 + threshold
    last_center = float(np.nextafter(boundary, boundary + direction)) if direction else boundary
    centers = (2232.0, last_center) if count == 2 else (2222.0, 2232.0, last_center)
    fwhms = widths if count == 2 else (4.0, *widths)
    choice = ModelChoice("pseudo_voigt", count)
    evidence = replace(_eligible_evidence(choice), component_centers=centers, component_fwhm_cm1=fwhms)
    components = tuple(
        PeakComponentFit(f"component-{index}", None, 100.0, center, 0.65, 0.4, None, width, ())
        for index, (center, width) in enumerate(zip(centers, fwhms, strict=True))
    )
    result = FitResult("fixture", "region-cn", (2218.0, 2252.0), "pseudo_voigt", components, (), None, True, None)
    # When: both separation consumers assess the same component-aligned widths.
    assessment = assess_model_eligibility(evidence, _region(), built_in_acquisition_profile())
    flags = _component_separation_flags((result,), choice, 5.0)
    # Then: equality is admitted; the last pair below threshold still rejects.
    assert assessment.eligible
    assert assessment.rejection_reasons == ()
    assert assessment.warning_codes == (() if direction >= 0 else ("insufficient_component_separation",))
    assert flags == ((True, False) if direction < 0 else (False, True))


@pytest.mark.parametrize("width", (float("nan"), float("inf"), 0.0, -1.0))
@pytest.mark.parametrize("invalid_index", (0, 1))
def test_resolved_pair_keeps_old_threshold_when_width_is_invalid(width: float, invalid_index: int) -> None:
    # Given: either member has an invalid width at a sub-spacing gap.
    widths = (width, 1.5) if invalid_index == 0 else (1.5, width)
    choice = ModelChoice("pseudo_voigt", 2)
    evidence = replace(_eligible_evidence(choice), component_centers=(2230.0, 2234.0), component_fwhm_cm1=widths)
    components = tuple(
        PeakComponentFit(f"component-{index}", None, 100.0, center, 0.65, 0.4, None, fwhm, ())
        for index, (center, fwhm) in enumerate(zip(evidence.component_centers, widths, strict=True))
    )
    result = FitResult("fixture", "region-cn", (2218.0, 2252.0), "pseudo_voigt", components, (), None, True, None)
    # When: both consumers evaluate the pair.
    assessment = assess_model_eligibility(evidence, _region(), built_in_acquisition_profile())
    flags = _component_separation_flags((result,), choice, 5.0)
    # Then: width rejection and the original spacing gate both survive, in order.
    assert assessment.eligible and assessment.rejection_reasons == ()
    assert assessment.warning_codes == ("width_out_of_bounds", "insufficient_component_separation")
    assert flags == (True, False)


@pytest.mark.parametrize("standard_error", (None, 0.1))
@pytest.mark.parametrize("gap", (3.1, 4.0))
def test_resolved_pair_near_crossing_uses_effective_threshold(gap: float, standard_error: float | None) -> None:
    # Given: a narrow pair near or comfortably beyond the effective 3 cm^-1 threshold.
    errors = () if standard_error is None else (ParameterUncertainty("component.center_cm1", standard_error),)
    component = PeakComponentFit("left", None, 100.0, 2230.0, 0.65, 0.4, None, 1.5, errors)
    result = FitResult("fixture", "region-cn", (2218.0, 2252.0), "pseudo_voigt", (component, replace(component, component_id="right", center_cm1=2230.0 + gap)), (), None, True, None)
    # When: the global separation diagnostic runs with or without center SEs.
    flags = _component_separation_flags((result,), ModelChoice("pseudo_voigt", 2), 5.0)
    # Then: only the close pair has the advisory; neither is a hard rejection.
    assert flags == (False, gap == 3.1)


def test_resolved_pair_policy_hash_requires_reassessment() -> None:
    # Given: valid matrix evidence and the real serialized assessment scope.
    inputs, region, choice, runs = _pooled_assessment_fixture()
    profile = built_in_acquisition_profile()
    matrices = tuple(matrix for matrix, _, _, _ in runs)
    options = dict(random_seed=7, fit_attempts=3, fit_tolerance=1e-12, fit_maxfev=1500)
    with patch("sers_core.fitters.sha256", wraps=sha256) as digest:
        current_hash = _region_assessment_input_digest(region, inputs, profile, matrices, **options)
    serialized = digest.call_args.args[0]
    prefix, encoded = serialized.split(b"\0", 1)
    payload = json.loads(encoded)
    # When: the archived pre-exception policy is compared with the current scope.
    optimizer = payload["optimizer"]
    assert optimizer.pop("component_separation_policy") == "configured_spacing_or_resolved_fwhm_pair/v1"
    assert optimizer.pop("resolved_component_separation_fwhm_factor_hex") == float(2.0).hex()
    old_hash = sha256(prefix + b"\0" + json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    with patch("sers_core.fitters.RESOLVED_COMPONENT_SEPARATION_FWHM_FACTOR", 3.0):
        changed_factor_hash = _region_assessment_input_digest(region, inputs, profile, matrices, **options)
    assessment, _ = _pooled_global_assessment(inputs, region, profile, choice, runs)
    archived = replace(assessment, matrix_fit_provenance=tuple(
        replace(provenance, assessment_input_sha256=old_hash)
        for provenance in assessment.matrix_fit_provenance
    ))
    records = {
        record_id: replace(_record("scope", x, y), filepath=record_id, voltage=float(index % 2), metadata={"is_voltage_applied": True}, spot_folder=f"pooled-{index // 2}")
        for index, (record_id, x, y) in enumerate(zip(inputs.record_ids, inputs.x_values, inputs.corrected_y_values, strict=True))
    }
    # Then: the policy and factor change the hash; an old bundle cannot serve the new scope.
    assert old_hash != current_hash != changed_factor_hash
    with pytest.raises(ValueError, match="fitted bundle changed"):
        StagedRegionFitter(region, profile, **options).fit_voltage_sets(
            inputs, choice, records, assessment=archived, assessment_input_sha256=current_hash,
        )


def test_resolved_symmetric_doublet_recovers_center_ordered_components() -> None:
    x = np.linspace(2218.0, 2252.0, 601)
    candidates = (_candidate(0, 2228.0), _candidate(1, 2242.0))
    y = pseudo_voigt(x, 100.0, 2228.0, 2.0, 0.3) + pseudo_voigt(x, 75.0, 2242.0, 2.4, 0.6)
    fitter = StagedRegionFitter(
        _region(*candidates),
        built_in_acquisition_profile(),
        fit_attempts=8,
        fit_maxfev=6000,
        random_seed=0,
    )

    results = fitter.fit(
        _inputs((_record("doublet", x, y),), candidates, sigma=0.1),
        ModelChoice("pseudo_voigt", 2),
    )

    assert results[0].success, results[0].error
    assert [component.center_cm1 for component in results[0].components] == pytest.approx([2228.0, 2242.0], abs=0.35)
    assert [component.component_id for component in results[0].components] == [
        "component-0-candidate-0",
        "component-1-candidate-1",
    ]


def test_voltage_set_global_fit_shares_line_shape_across_voltages() -> None:
    x = np.linspace(2218.0, 2252.0, 121)
    records = []
    for index, (voltage, center_shift, scale) in enumerate(
        ((-0.5, -0.35, 1.0), (0.5, 0.40, 0.82))
    ):
        y = (
            pseudo_voigt(x, 42.0 * scale, 2228.0 + center_shift, 3.2, 0.45)
            + pseudo_voigt(x, 31.0 * scale, 2236.0 + center_shift, 3.2, 0.45)
        )
        record = _record(f"global-{index}", x, y)
        record.voltage = voltage
        record.metadata["is_voltage_applied"] = True
        records.append(record)

    candidates = (
        _candidate(0, 2228.0, width=6.5),
        _candidate(1, 2236.0, width=6.5),
    )
    fitter = StagedRegionFitter(
        _region(*candidates),
        built_in_acquisition_profile(),
        fit_attempts=3,
        random_seed=7,
    )

    results = fitter.fit_voltage_sets(
        _inputs(tuple(records), candidates, sigma=0.15),
        ModelChoice("pseudo_voigt", 2),
        {record.filepath: record for record in records},
    )

    assert len(results) == 2
    assert all(result.success for result in results)
    assert {result.fit_strategy for result in results} == {"global_voltage_set"}
    assert len({result.global_fit_id for result in results}) == 1
    np.testing.assert_allclose(
        [component.sigma_cm1 for component in results[0].components],
        [component.sigma_cm1 for component in results[1].components],
        rtol=0,
        atol=1e-10,
    )
    assert results[0].components[0].center_cm1 < results[1].components[0].center_cm1


def test_resolved_asymmetric_doublet_exposes_asymmetric_family_evidence() -> None:
    x = np.linspace(2218.0, 2252.0, 601)
    candidates = (_candidate(0, 2228.0), _candidate(1, 2242.0))
    y = asymmetric_pseudo_voigt(x, 100.0, 2228.0, 2.0, 0.3, -0.45) + asymmetric_pseudo_voigt(
        x, 75.0, 2242.0, 2.4, 0.6, 0.4
    )

    recommendation = assess_region_models(
        _inputs((_record("asymmetric-doublet", x, y),), candidates, sigma=0.1),
        _region(*candidates),
        built_in_acquisition_profile(),
    )

    asymmetric_doublet = next(
        assessment
        for assessment in recommendation.assessments
        if assessment.choice == ModelChoice("asymmetric_pseudo_voigt", 2)
    )
    assert asymmetric_doublet.eligible
    assert recommendation.recommendation == ModelChoice("asymmetric_pseudo_voigt", 2)


def test_single_maximum_with_curvature_shoulder_carries_residual_warning() -> None:
    from scipy.signal import find_peaks

    x = np.linspace(2218.0, 2252.0, 501)
    candidate = _candidate(0, 2230.0)
    y = pseudo_voigt(x, 120.0, 2230.0, 2.8, 0.4) + pseudo_voigt(
        x,
        25.0,
        2235.5,
        2.8,
        0.4,
    )

    assert len(find_peaks(y)[0]) == 1
    recommendation = assess_region_models(
        _inputs((_record("shouldered", x, y),), (candidate,), sigma=0.1),
        _region(candidate),
        built_in_acquisition_profile(),
    )

    assert recommendation.recommendation is not None
    assert recommendation.recommendation.component_count == 1
    assert recommendation.status == "recommended"
    assert "unresolved_residual_peak" in recommendation.warning_codes
    assert tuple(
        assessment.choice for assessment in recommendation.assessments
    ) == (*ASSESSMENT_CHOICES[:2], ModelChoice("generalized_gaussian", 1),
          ModelChoice("uniform_lorentzian", 1))


def test_noise_only_region_is_exactly_no_eligible_model() -> None:
    x = np.linspace(2218.0, 2252.0, 301)

    recommendation = assess_region_models(
        _inputs((_record("noise", x, np.zeros_like(x)),), (), sigma=0.2),
        _region(),
        built_in_acquisition_profile(),
    )

    assert recommendation.status == "fit_failed"
    assert recommendation.recommendation is None
    assert not any(assessment.eligible for assessment in recommendation.assessments)


def test_lower_count_individual_identity_tracks_fitted_center_not_pool_prominence() -> None:
    x = np.linspace(2218.0, 2252.0, 301)
    primary = _candidate(1, 2230.0, prominence=200.0)
    alternate = _candidate(2, 2240.0, prominence=100.0)
    inputs = _inputs(
        (
            _record("left", x, pseudo_voigt(x, 100.0, 2230.0, 2.0, 0.4)),
            _record("right", x, pseudo_voigt(x, 100.0, 2240.0, 2.0, 0.4)),
        ),
        (primary, alternate),
    )

    results = StagedRegionFitter(
        _region(primary, alternate),
        built_in_acquisition_profile(),
    ).fit(inputs, ModelChoice("pseudo_voigt", 1))

    assert all(result.success for result in results)
    assert tuple(result.components[0].candidate_id for result in results) == (
        primary.candidate_id, alternate.candidate_id,
    )


@pytest.mark.parametrize(
    ("evidence_change", "expected_reason"),
    [
        (dict(n_points=5, n_parameters=4), "aicc_undefined"),
        (dict(component_heights=(0.0,)), "nonpositive_height"),
        (dict(component_heights=(1.49,)), "below_minimum_prominence"),
        (dict(component_centers=(2218.0,)), "center_at_or_outside_bound"),
        (dict(component_fwhm_cm1=(0.1,)), "width_out_of_bounds"),
        (
            dict(
                choice=ModelChoice("pseudo_voigt", 2),
                n_parameters=8,
                component_heights=(100.0, 100.0),
                component_centers=(2230.0, 2231.0),
                component_fwhm_cm1=(4.0, 4.0),
                covariance=np.eye(8),
                center_spans_cm1=(0.1, 0.1),
                fwhm_relative_spans=(0.01, 0.01),
            ),
            "insufficient_component_separation",
        ),
        (dict(covariance=np.diag([1.0, 1.0, 1.0, 1e13])), "ill_conditioned_covariance"),
        (dict(selected_candidate_flags=("possible_saturation",)), "possible_saturation"),
    ],
)
def test_former_eligibility_gates_emit_warnings_without_rejection(
    evidence_change: dict[str, object], expected_reason: str
) -> None:
    evidence = replace(_eligible_evidence(), **evidence_change)

    assessment = assess_model_eligibility(evidence, _region(), built_in_acquisition_profile())

    assert assessment.eligible and assessment.rejection_reasons == ()
    assert expected_reason in assessment.warning_codes


def test_component_prominence_uses_its_own_record_noise() -> None:
    evidence = replace(
        _eligible_evidence(ModelChoice("pseudo_voigt", 2)),
        component_heights=(10.0, 1000.0),
        component_noise_sigmas=(1.0, 100.0),
    )

    assessment = assess_model_eligibility(
        evidence,
        _region(_candidate(1, 2230.0), _candidate(2, 2240.0)),
        built_in_acquisition_profile(),
    )

    assert assessment.eligible
    assert "below_minimum_prominence" not in assessment.warning_codes


def test_model_eligibility_relaxes_component_signal_threshold_without_changing_discovery() -> None:
    profile = built_in_acquisition_profile()
    relaxed_threshold = 1.5

    at_threshold = assess_model_eligibility(
        replace(
            _eligible_evidence(),
            component_heights=(relaxed_threshold,),
            component_noise_sigmas=(1.0,),
        ),
        _region(),
        profile,
    )
    below_threshold = assess_model_eligibility(
        replace(
            _eligible_evidence(),
            component_heights=(np.nextafter(relaxed_threshold, 0.0),),
            component_noise_sigmas=(1.0,),
        ),
        _region(),
        profile,
    )

    assert profile.discovery.minimum_prominence_noise_ratio == pytest.approx(3.0)
    assert at_threshold.eligible
    assert "below_minimum_prominence" not in at_threshold.warning_codes
    assert below_threshold.eligible and below_threshold.rejection_reasons == ()
    assert "below_minimum_prominence" in below_threshold.warning_codes


def test_multi_start_diagnostics_warn_without_vetoing_finite_solutions() -> None:
    profile = built_in_acquisition_profile()
    scenarios = (
        (replace(_eligible_evidence(), converged_start_count=0), "multi_start_no_common_basin"),
        (replace(_eligible_evidence(), converged_start_count=1), "multi_start_no_common_basin"),
        (replace(_eligible_evidence(), all_fits_complete=False), "multi_start_no_common_basin"),
        (replace(_eligible_evidence(), all_values_finite=False), "multi_start_no_common_basin"),
        (replace(_eligible_evidence(), center_spans_cm1=(float("inf"),)), "multi_start_excess_center_spread"),
        (replace(_eligible_evidence(), fwhm_relative_spans=(float("nan"),)), "multi_start_excess_fwhm_spread"),
    )

    for evidence, expected_reason in scenarios:
        assessment = assess_model_eligibility(evidence, _region(), profile)
        assert assessment.eligible is evidence.all_values_finite
        assert assessment.rejection_reasons == ()
        assert expected_reason in assessment.warning_codes


@pytest.mark.parametrize(
    ("minimum_separation", "field", "limit", "expected_reason"),
    [
        (5.0, "center_spans_cm1", 2.0, "multi_start_excess_center_spread"),
        (2.0, "center_spans_cm1", 1.0, "multi_start_excess_center_spread"),
        (5.0, "fwhm_relative_spans", 0.25, "multi_start_excess_fwhm_spread"),
    ],
)
def test_multi_start_spread_accepts_relaxed_boundary_but_rejects_excess(
    minimum_separation: float,
    field: str,
    limit: float,
    expected_reason: str,
) -> None:
    profile = built_in_acquisition_profile()
    profile = replace(
        profile,
        discovery=replace(profile.discovery, minimum_separation_cm1=minimum_separation),
    )
    at_boundary = assess_model_eligibility(
        replace(_eligible_evidence(), **{field: (limit,)}), _region(), profile
    )
    beyond_boundary = assess_model_eligibility(
        replace(_eligible_evidence(), **{field: (np.nextafter(limit, float("inf")),)}),
        _region(),
        profile,
    )

    assert at_boundary.eligible
    assert beyond_boundary.eligible and beyond_boundary.rejection_reasons == ()
    assert beyond_boundary.warning_codes == (expected_reason,)


@pytest.mark.parametrize("last_center", [2237.0, np.nextafter(2237.0, 0.0)])
def test_three_component_eligibility_checks_last_adjacent_pair(last_center: float) -> None:
    evidence = replace(
        _eligible_evidence(ModelChoice("pseudo_voigt", 3)),
        component_centers=(2222.0, 2232.0, last_center),
    )
    assessment = assess_model_eligibility(
        evidence, _region(), built_in_acquisition_profile()
    )

    expected_eligible = last_center - 2232.0 >= 5.0
    assert assessment.eligible and assessment.rejection_reasons == ()
    assert assessment.warning_codes == (
        () if expected_eligible else ("insufficient_component_separation",)
    )


def test_standardized_residual_diagnostics_preserve_all_required_metrics_and_flags() -> None:
    standardized_residual = np.arange(1.0, 21.0)

    diagnostics = standardized_residual_diagnostics(
        standardized_residual,
        np.zeros_like(standardized_residual),
        np.ones_like(standardized_residual),
        unresolved_peak_count=1,
    )

    assert diagnostics.mean_standardized == pytest.approx(float(np.mean(standardized_residual)))
    assert diagnostics.std_standardized == pytest.approx(float(np.std(standardized_residual)))
    assert diagnostics.lag1_autocorrelation is not None
    assert diagnostics.max_abs_standardized == pytest.approx(20.0)
    assert diagnostics.unresolved_peak_count == 1
    assert set(diagnostics.flags) == {
        "residual_mean",
        "residual_std",
        "residual_lag1_autocorrelation",
        "residual_max_abs",
    }


def test_standardized_residual_score_does_not_override_aicc_selection() -> None:
    pseudo_voigt = _assessment(
        ASSESSMENT_CHOICES[0],
        reduced_chi2=2.058,
        aicc=20.0,
        bic=20.0,
    )
    asymmetric_pseudo_voigt = _assessment(
        ASSESSMENT_CHOICES[1],
        reduced_chi2=1.775,
        aicc=24.0,
        bic=24.0,
    )
    assessments = (
        pseudo_voigt,
        asymmetric_pseudo_voigt,
        _assessment(
            ASSESSMENT_CHOICES[2],
            reduced_chi2=1.0,
            aicc=10.0,
            bic=10.0,
            eligible=False,
        ),
        _assessment(
            ASSESSMENT_CHOICES[3],
            reduced_chi2=0.9,
            aicc=9.0,
            bic=9.0,
            eligible=False,
        ),
    )

    recommendation = recommend_region_model("region-cn", assessments)

    assert pseudo_voigt.chi2_p_value is None
    assert asymmetric_pseudo_voigt.chi2_p_value is None
    assert recommendation.status == "recommended"
    assert recommendation.recommendation == pseudo_voigt.choice


def test_unresolved_residual_peak_is_a_recommendation_warning() -> None:
    evidence = replace(
        _eligible_evidence(),
        residuals=(_residual(unresolved_peak_count=1),),
    )
    assessment = assess_model_eligibility(
        evidence,
        _region(),
        built_in_acquisition_profile(),
    )
    ineligible = tuple(
        _assessment(
            choice,
            aicc=40.0 + index,
            bic=40.0 + index,
            eligible=False,
        )
        for index, choice in enumerate(ASSESSMENT_CHOICES[1:])
    )

    recommendation = recommend_region_model(
        "region-cn",
        (assessment, *ineligible),
    )

    assert assessment.residuals[0].unresolved_peak_count == 1
    assert "unresolved_residual_peak" not in assessment.rejection_reasons
    assert assessment.eligible
    assert recommendation.status == "recommended"
    assert recommendation.recommendation == assessment.choice
    assert "unresolved_residual_peak" in recommendation.warning_codes


def test_residual_baseline_and_identity_warnings_keep_recommendation() -> None:
    winner = _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0, residuals=(_residual(flags=("residual_mean",)),))
    runner = _assessment(ASSESSMENT_CHOICES[1], aicc=14.0, bic=14.0)
    ineligible = tuple(
        _assessment(choice, aicc=40.0 + index, bic=40.0 + index, eligible=False)
        for index, choice in enumerate(ASSESSMENT_CHOICES[2:])
    )
    assessments = (winner, runner, *ineligible)

    residual_warning = recommend_region_model("region-cn", assessments)
    baseline_sensitive = recommend_region_model("region-cn", assessments[1:], baseline_sensitive=True)
    identity_crossing = recommend_region_model("region-cn", assessments[1:], component_identity_ambiguous=True)

    assert residual_warning.status == "recommended"
    assert residual_warning.recommendation == winner.choice
    assert "residual_flags" in residual_warning.warning_codes
    assert baseline_sensitive.status == "recommended"
    assert "baseline_sensitive" in baseline_sensitive.warning_codes
    assert identity_crossing.status == "recommended"
    assert "component_identity_ambiguous" in identity_crossing.warning_codes


def test_aicc_selection_overrides_lower_reduced_chi_square() -> None:
    reduced_chi_square_winner = _assessment(
        ASSESSMENT_CHOICES[0],
        reduced_chi2=0.8,
        aicc=30.0,
        bic=31.0,
    )
    information_criterion_winner = _assessment(
        ASSESSMENT_CHOICES[1],
        reduced_chi2=1.1,
        aicc=10.0,
        bic=11.0,
    )

    recommendation = recommend_region_model(
        "region-cn",
        (
            reduced_chi_square_winner,
            information_criterion_winner,
            _assessment(
                ASSESSMENT_CHOICES[2],
                reduced_chi2=0.5,
                aicc=5.0,
                bic=5.0,
                eligible=False,
            ),
            _assessment(
                ASSESSMENT_CHOICES[3],
                reduced_chi2=0.4,
                aicc=4.0,
                bic=4.0,
                eligible=False,
            ),
        ),
    )

    assert recommendation.status == "recommended"
    assert recommendation.recommendation == information_criterion_winner.choice
    assert recommendation.status == "recommended"


def test_aicc_selection_does_not_depend_on_reduced_chi_square_ties() -> None:
    recommendation = recommend_region_model(
        "region-cn",
        (
            _assessment(
                ASSESSMENT_CHOICES[0],
                reduced_chi2=1.0,
                aicc=14.0,
                bic=15.0,
            ),
            _assessment(
                ASSESSMENT_CHOICES[1],
                reduced_chi2=1.0,
                aicc=10.0,
                bic=11.0,
            ),
            _assessment(
                ASSESSMENT_CHOICES[2],
                reduced_chi2=1.2,
                aicc=5.0,
                bic=5.0,
                eligible=False,
            ),
            _assessment(
                ASSESSMENT_CHOICES[3],
                reduced_chi2=1.3,
                aicc=4.0,
                bic=4.0,
                eligible=False,
            ),
        ),
    )

    assert recommendation.status == "recommended"
    assert recommendation.recommendation == ASSESSMENT_CHOICES[1]
    assert recommendation.status == "recommended"


def test_aicc_bic_disagreement_and_small_margin_are_warnings() -> None:
    disagreement = recommend_region_model(
        "region-cn",
        (
            _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=20.0),
            _assessment(ASSESSMENT_CHOICES[1], aicc=13.0, bic=10.0),
            _assessment(ASSESSMENT_CHOICES[2], aicc=40.0, bic=40.0, eligible=False),
            _assessment(ASSESSMENT_CHOICES[3], aicc=41.0, bic=41.0, eligible=False),
        ),
    )
    small_margin = recommend_region_model(
        "region-cn",
        (
            _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0),
            _assessment(ASSESSMENT_CHOICES[1], aicc=11.9, bic=12.5),
            _assessment(ASSESSMENT_CHOICES[2], aicc=40.0, bic=40.0, eligible=False),
            _assessment(ASSESSMENT_CHOICES[3], aicc=41.0, bic=41.0, eligible=False),
        ),
    )

    assert disagreement.status == "recommended"
    assert disagreement.recommendation == ASSESSMENT_CHOICES[0]
    assert "bic_disagreement" in disagreement.warning_codes
    assert small_margin.status == "recommended"
    assert small_margin.recommendation == ASSESSMENT_CHOICES[0]
    assert "aicc_near_tie" in small_margin.warning_codes


def test_nonconverged_baseline_provenance_requires_review() -> None:
    provenance = freeze_json_mapping(
        {
            "records": [
                {
                    "record_id": "sample.asc",
                    "converged": False,
                    "termination": "iteration_limit",
                }
            ]
        }
    )

    assert _baseline_provenance_is_nonconverged(provenance)


def test_single_eligible_and_clear_common_ic_winner_are_recommended() -> None:
    single_eligible = recommend_region_model(
        "region-cn",
        (
            _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0),
            *(
                _assessment(choice, aicc=40.0 + index, bic=40.0 + index, eligible=False)
                for index, choice in enumerate(ASSESSMENT_CHOICES[1:])
            ),
        ),
    )
    clear_winner = recommend_region_model(
        "region-cn",
        (
            _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0),
            _assessment(ASSESSMENT_CHOICES[1], aicc=12.0, bic=12.0),
            _assessment(ASSESSMENT_CHOICES[2], aicc=40.0, bic=40.0, eligible=False),
            _assessment(ASSESSMENT_CHOICES[3], aicc=41.0, bic=41.0, eligible=False),
        ),
    )

    assert single_eligible.status == "recommended"
    assert single_eligible.recommendation == ASSESSMENT_CHOICES[0]
    assert clear_winner.status == "recommended"
    assert clear_winner.recommendation == ASSESSMENT_CHOICES[0]


def test_recommendation_keeps_an_eligible_nonwinner_available_for_analyst_override() -> None:
    recommended = recommend_region_model(
        "region-cn",
        (
            _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=10.0),
            _assessment(ASSESSMENT_CHOICES[1], aicc=14.0, bic=14.0),
            _assessment(ASSESSMENT_CHOICES[2], aicc=40.0, bic=40.0, eligible=False),
            _assessment(ASSESSMENT_CHOICES[3], aicc=41.0, bic=41.0, eligible=False),
        ),
    )

    assert recommended.status == "recommended"
    alternate = next(assessment for assessment in recommended.assessments if assessment.choice == ASSESSMENT_CHOICES[1])
    assert alternate.eligible


def test_cancellation_before_assessment_or_fit_attempt_propagates_without_partial_output() -> None:
    x = np.linspace(2218.0, 2252.0, 401)
    candidate = _candidate(0, 2230.0)
    inputs = _inputs((_record("cancel", x, pseudo_voigt(x, 100.0, 2230.0, 2.0, 0.4)),), (candidate,))

    def cancel_now() -> None:
        raise CancelledError()

    with pytest.raises(CancelledError):
        assess_region_models(inputs, _region(candidate), built_in_acquisition_profile(), cancel_check=cancel_now)
    with pytest.raises(CancelledError):
        StagedRegionFitter(_region(candidate), built_in_acquisition_profile()).fit(
            inputs,
            ModelChoice("pseudo_voigt", 1),
            cancel_check=cancel_now,
        )


def test_disagreement_warning_with_aicc_winner_builds_an_assessed_draft() -> None:
    profile = built_in_acquisition_profile()
    candidate = _candidate(0, 2230.0)
    recommendation = recommend_region_model(
        "region-cn",
        (
            _assessment(ASSESSMENT_CHOICES[0], aicc=10.0, bic=20.0),
            _assessment(ASSESSMENT_CHOICES[1], aicc=13.0, bic=10.0),
        ),
    )
    recommendation = replace(
        recommendation,
        assessment_input_sha256=FIXTURE_ASSESSMENT_INPUT_SHA256,
        assessments=tuple(
            replace(assessment, fit_status="fit_success")
            for assessment in recommendation.assessments
        ),
    )

    draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=CandidateSet(
            search_range_cm1=profile.region_search.search_range_cm1,
            candidates=(candidate,),
            config=profile.discovery,
            record_ids=("synthetic-record",),
        ),
        selected_regions=(_region(candidate),),
        recommendations=(recommendation,),
        preprocessing_provenance=freeze_json_mapping({"normalization": "minmax"}),
    )

    assert recommendation.status == "recommended"
    assert recommendation.recommendation == ASSESSMENT_CHOICES[0]
    assert "bic_disagreement" in recommendation.warning_codes
    assert draft.recommendations == (recommendation,)


def test_unresolved_residual_peak_detection_is_invariant_to_known_sigma() -> None:
    x = np.linspace(2218.0, 2252.0, 681)
    candidate = _candidate(0, 2227.0)
    primary = pseudo_voigt(x, 120.0, 2227.0, 2.0, 0.4)
    unresolved = 0.5 * np.exp(-0.5 * ((x - 2240.0) / 1.0) ** 2)
    record = _record("unresolved-residual", x, primary + unresolved)
    profile = built_in_acquisition_profile()
    region = _region(candidate)
    choice = ModelChoice("pseudo_voigt", 1)
    low_sigma_inputs = _inputs((record,), (candidate,), sigma=0.001)
    high_sigma_inputs = _inputs((record,), (candidate,), sigma=1.0)

    fitted = StagedRegionFitter(region, profile, fit_attempts=6, random_seed=0).fit(
        low_sigma_inputs,
        choice,
    )[0]
    assert fitted.success, fitted.error
    residual = fitted.y_roi - fitted.fitted_y
    robust_noise = first_difference_mad_sigma(residual)
    residual_peak_index = int(np.argmax(residual))
    assert residual[residual_peak_index] / robust_noise >= profile.discovery.minimum_prominence_noise_ratio

    low_sigma_recommendation = assess_region_models(
        low_sigma_inputs,
        region,
        profile,
    )
    high_sigma_recommendation = assess_region_models(
        high_sigma_inputs,
        region,
        profile,
    )
    low_sigma_assessment = next(
        assessment
        for assessment in low_sigma_recommendation.assessments
        if assessment.choice == choice
    )
    high_sigma_assessment = next(
        assessment
        for assessment in high_sigma_recommendation.assessments
        if assessment.choice == choice
    )

    assert low_sigma_assessment.residuals[0].unresolved_peak_count > 0
    assert (
        high_sigma_assessment.residuals[0].unresolved_peak_count
        == low_sigma_assessment.residuals[0].unresolved_peak_count
    )
    assert low_sigma_assessment.eligible
    assert high_sigma_assessment.eligible
    assert low_sigma_recommendation.status == "recommended"
    assert high_sigma_recommendation.status == "recommended"
    assert "unresolved_residual_peak" in low_sigma_recommendation.warning_codes
    assert "unresolved_residual_peak" in high_sigma_recommendation.warning_codes


def test_finite_fit_without_covariance_or_aicc_is_canonicalizable() -> None:
    import json

    from sers_core.scenarios import analysis_plan_to_dict
    from sers_core.types import ComponentRecommendation

    candidate = _candidate(0, 2230.0)
    region = _region(candidate)
    assessments = tuple(
        assess_model_eligibility(
            replace(
                _eligible_evidence(choice),
                    n_points=(4 if choice.component_count == 1 else 8) + 1,
                    n_parameters=4 if choice.component_count == 1 else 8,
                    chi2=1.0,
                    chi2_dof=1,
                    covariance=np.full(
                    (4 if choice.component_count == 1 else 8,) * 2,
                    np.nan,
                ),
            ),
            region,
            built_in_acquisition_profile(),
        )
        for choice in ASSESSMENT_CHOICES[:2]
    )

    assert all(assessment.eligible and assessment.rejection_reasons == () for assessment in assessments)
    assert all("aicc_undefined" in assessment.warning_codes for assessment in assessments)
    assert all(
        value is None or np.isfinite(value)
        for assessment in assessments
        for value in (
            assessment.neg2_log_likelihood,
            assessment.aic,
            assessment.aicc,
            assessment.bic,
            assessment.covariance_condition,
        )
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=built_in_acquisition_profile(),
        candidates=CandidateSet(
            search_range_cm1=(2200.0, 2280.0),
            candidates=(candidate,),
            config=built_in_acquisition_profile().discovery,
            record_ids=("synthetic-record",),
        ),
        selected_regions=(region,),
        recommendations=(
            ComponentRecommendation(
                region_id=region.region_id,
                status="review_required_no_finite_aicc",
                recommendation=None,
                assessments=assessments,
                rationale="Finite fit without comparable AICc.",
                assessment_input_sha256=FIXTURE_ASSESSMENT_INPUT_SHA256,
            ),
        ),
        preprocessing_provenance=freeze_json_mapping({"normalization": "minmax"}),
    )

    json.dumps(analysis_plan_to_dict(draft), allow_nan=False)


def _pooled_assessment_fixture():
    x = np.linspace(2220.0, 2240.0, 12)
    candidate = _candidate(0, 2230.0, prominence=200.0)
    region = _region(candidate)
    records = []
    for parent_index in range(2):
        for voltage in (0.0, 1.0):
            filepath = f"C:/synthetic/pooled-{parent_index}/A_{voltage:.0f}V.asc"
            y = pseudo_voigt(x, 100.0, 2230.0 + 0.1 * voltage, 2.0, 0.4)
            records.append(SpectralRecord(filepath, None, voltage, 0, f"pooled-{parent_index}", "A", x.copy(), y.copy(), {"is_voltage_applied": True}))
    inputs = _inputs(tuple(records), (candidate,), sigma=2.0)
    matrices = build_voltage_matrices(region, inputs, {record.filepath: record for record in records})
    runs = []
    for matrix in matrices:
        results = []
        order = []
        objective_rows = tuple(row for row in matrix.rows if row.row_status in ("included_global", "duplicate_replicate"))
        for row_index, row in enumerate(objective_rows):
            source_index = inputs.record_ids.index(row.record_id)
            observed = inputs.corrected_y_values[source_index].copy()
            sigma = inputs.sigma_values[source_index].copy()
            prediction = observed - sigma * (0.25 + 0.05 * row_index)
            results.append(FitResult(
                filepath=row.record_id, region_id=region.region_id, region_bounds_cm1=region.bounds_cm1,
                model_family="pseudo_voigt", components=(PeakComponentFit("component-0-candidate-0", "candidate-0", 100.0, 2230.0, 2.0, 0.4, None, 4.0, ()),),
                parameter_order=(), covariance=np.eye(4), success=True, error=None,
                neg2_log_likelihood=1.0, aic=2.0, aicc=3.0, bic=4.0,
                x_roi=inputs.x_values[source_index].copy(), y_roi=observed, fitted_y=prediction,
                sigma=sigma, fit_strategy="global_voltage_set", global_fit_id=matrix.matrix_id,
            ))
            order.append(CenterCovarianceOrderEntry(matrix.matrix_id, row.spot_id, row.voltage_hex, row.record_id, "candidate-0", "component-0-candidate-0"))
        covariance = CenterCovariance(np.eye(len(order)), tuple(order), "winning_full_native_grid_weighted_jacobian", "dense", 1.0)
        provenance = MatrixFitProvenance(
            matrix.matrix_id, matrix.matrix_input_sha256, "a" * 64, "pseudo_voigt_1", "fit_success", "recommended",
            tuple(row.identity for row in objective_rows), covariance, covariance.method, covariance.source, True, covariance.scalar_identity,
        )
        runs.append((matrix, tuple(results), provenance, {
            "successful_full_grid_attempt_count": 2, "center_spans_cm1": (0.0,), "fwhm_relative_spans": (0.0,),
            "active_bounds": (), "component_identity_ambiguous": False, "hard_separation_failure": False, "near_crossing_warning": False,
        }))
    return inputs, region, ModelChoice("pseudo_voigt", 1), tuple(runs)


def test_region_global_evidence_uses_exact_gaussian_neg2ll_with_fixed_candidate_independent_sigma() -> None:
    inputs, region, choice, runs = _pooled_assessment_fixture()
    assessment, _ = _pooled_global_assessment(inputs, region, built_in_acquisition_profile(), choice, runs)
    observed = np.concatenate([np.asarray(result.y_roi) for _, results, _, _ in runs for result in results])
    predicted = np.concatenate([np.asarray(result.fitted_y) for _, results, _, _ in runs for result in results])
    sigma = np.concatenate([np.asarray(result.sigma) for _, results, _, _ in runs for result in results])
    standardized = (observed - predicted) / sigma
    expected = float(np.sum(standardized**2 + 2.0 * np.log(sigma) + np.log(2.0 * np.pi)))
    assert assessment.neg2_log_likelihood == pytest.approx(expected)
    changed = list(runs)
    matrix, results, provenance, diagnostics = changed[0]
    changed_results = list(results)
    changed_results[0] = replace(changed_results[0], sigma=np.full(12, 3.0))
    changed[0] = (matrix, tuple(changed_results), provenance, diagnostics)
    rejected, _ = _pooled_global_assessment(inputs, region, built_in_acquisition_profile(), choice, tuple(changed))
    assert rejected.fit_status == "fit_success" and rejected.aicc is None
    assert "matrix_fit_failed" in rejected.warning_codes


def test_region_global_evidence_sums_neg2ll_n_and_matrix_local_plus_shared_k() -> None:
    inputs, region, choice, runs = _pooled_assessment_fixture()
    assessment, _ = _pooled_global_assessment(inputs, region, built_in_acquisition_profile(), choice, runs)
    expected_n = sum(np.asarray(result.y_roi).size for _, results, _, _ in runs for result in results)
    expected_k = sum(2 * len(results) + 2 for _, results, _, _ in runs)
    expected_chi2 = sum(float(np.sum(((np.asarray(result.y_roi) - np.asarray(result.fitted_y)) / np.asarray(result.sigma)) ** 2)) for _, results, _, _ in runs for result in results)
    assert (assessment.n_points, assessment.n_parameters) == (expected_n, expected_k)
    assert assessment.chi2 == pytest.approx(expected_chi2)
    assert assessment.aic == pytest.approx(assessment.neg2_log_likelihood + 2 * expected_k)
    assert assessment.aicc == pytest.approx(assessment.aic + 2 * expected_k * (expected_k + 1) / (expected_n - expected_k - 1))
    assert assessment.bic == pytest.approx(assessment.neg2_log_likelihood + expected_k * np.log(expected_n))


def test_global_choice_preserves_partial_fit_without_inventing_pooled_aicc() -> None:
    inputs, region, choice, runs = _pooled_assessment_fixture()
    changed = list(runs)
    matrix, results, provenance, diagnostics = changed[1]
    changed[1] = (matrix, results, replace(provenance, fit_status="fit_failed", used_all_active_native_points=False), diagnostics)
    assessment, _ = _pooled_global_assessment(inputs, region, built_in_acquisition_profile(), choice, tuple(changed))
    assert assessment.eligible and assessment.fit_status == "fit_success"
    assert assessment.aicc is None
    assert "matrix_fit_failed" in assessment.warning_codes
    assert len(assessment.matrix_fit_provenance) == 2


def test_global_covariance_dense_and_schur_paths_publish_full_cross_row_center_covariance_or_fail_closed() -> None:
    rng = np.random.default_rng(912)
    jacobian = np.zeros((48, 20))
    for row_index in range(4):
        block = slice(row_index * 12, (row_index + 1) * 12)
        jacobian[block, row_index * 4:(row_index + 1) * 4] = rng.normal(size=(12, 4))
        jacobian[block, 16:] = rng.normal(size=(12, 4))
    dense, dense_method, _ = _global_voltage_center_covariance_values(jacobian, (12,) * 4, local_size=4, shared_size=4, component_count=2)
    schur, schur_method, _ = _global_voltage_center_covariance_values(csr_matrix(jacobian), (12,) * 4, local_size=4, shared_size=4, component_count=2, dense_parameter_limit=0)
    assert dense_method == "dense" and schur_method == "schur"
    np.testing.assert_allclose(schur, dense, rtol=1e-10, atol=1e-12)
    assert dense is not None and abs(dense[0, 2]) > 1e-12


@pytest.mark.parametrize(
    "parameter_name",
    [
        "row_0.component_0.height",
        "row_0.component_0.center_cm1",
        "shared.component_0.sigma_cm1",
        "shared.component_0.asymmetry",
        "unknown_parameter",
        "",
    ],
)
def test_global_choice_warns_at_active_non_mixture_parameter_bounds(
    parameter_name: str,
) -> None:
    inputs, region, choice, runs = _pooled_assessment_fixture()
    changed = list(runs)
    matrix, results, provenance, diagnostics = changed[0]
    changed[0] = (matrix, results, provenance, {**diagnostics, "active_bounds": ({"parameter_index": 0, "parameter_name": parameter_name},)})
    assessment, _ = _pooled_global_assessment(inputs, region, built_in_acquisition_profile(), choice, tuple(changed))
    assert assessment.eligible and assessment.rejection_reasons == ()
    assert "active_parameter_bound" in assessment.warning_codes


@pytest.mark.parametrize(("side", "eta"), [("lower", 0.0), ("upper", 1.0)])
def test_global_choice_allows_pure_gaussian_and_lorentzian_mixture_endpoints(
    side: str, eta: float
) -> None:
    inputs, region, choice, runs = _pooled_assessment_fixture()
    changed = list(runs)
    matrix, results, provenance, diagnostics = changed[0]
    changed_results = tuple(
        replace(
            result,
            components=(replace(result.components[0], eta=eta),),
        )
        for result in results
    )
    changed[0] = (
        matrix,
        changed_results,
        provenance,
        {
            **diagnostics,
            "active_bounds": ({
                "parameter_index": 5,
                "parameter_name": "shared.component_0.eta",
                "side": side,
                "value": eta,
                "bound": eta,
            },),
        },
    )
    assessment, _ = _pooled_global_assessment(
        inputs, region, built_in_acquisition_profile(), choice, tuple(changed)
    )

    assert assessment.eligible
    assert "active_parameter_bound" not in assessment.warning_codes


def test_component_assignment_rejects_near_equal_permutation_scores_without_lexical_rescue() -> None:
    inputs, region, _, runs = _pooled_assessment_fixture()
    left, right = _candidate(0, 2220.0), _candidate(1, 2240.0)
    tied_region = SelectedRegion(region.region_id, region.bounds_cm1, (left.candidate_id, right.candidate_id), region.selection_origin, region.rationale)
    tied_inputs = replace(inputs, selected_candidates=(left, right))
    matrix, results, _, _ = runs[0]
    tied_results = tuple(replace(result, components=(replace(result.components[0], component_id="left", center_cm1=2230.0), replace(result.components[0], component_id="right", center_cm1=2230.0))) for result in results)
    fitter = StagedRegionFitter(tied_region, built_in_acquisition_profile())
    objective_rows = tuple(row for row in matrix.rows if row.row_status in ("included_global", "duplicate_replicate"))
    assert fitter._matrix_component_assignment(tied_inputs, objective_rows, tied_results, ModelChoice("pseudo_voigt", 2)) is None
    lower_results = tuple(
        replace(result, components=(result.components[0],)) for result in tied_results
    )
    assert fitter._matrix_component_assignment(
        tied_inputs, objective_rows, lower_results, ModelChoice("pseudo_voigt", 1)
    ) is None


def test_center_gap_hard_failure_and_se_or_fallback_near_crossing_warning_are_distinct() -> None:
    minimum = built_in_acquisition_profile().discovery.minimum_separation_cm1
    def result(gap: float, standard_error: float | None) -> FitResult:
        uncertainty = ((ParameterUncertainty("component.center_cm1", standard_error),) if standard_error is not None else ())
        component = PeakComponentFit("component", None, 10.0, 2230.0, 2.0, 0.4, None, 4.0, uncertainty)
        return FitResult("fixture", "region-cn", (2218.0, 2252.0), "pseudo_voigt", (component, replace(component, component_id="component-2", center_cm1=2230.0 + gap)), (), None, True, None)
    assert _component_separation_flags((result(minimum - 0.01, 0.1),), ModelChoice("pseudo_voigt", 2), minimum) == (True, False)
    assert _component_separation_flags((result(minimum + 0.1, 0.1),), ModelChoice("pseudo_voigt", 2), minimum) == (False, True)
    assert _component_separation_flags((result(1.2 * minimum, None),), ModelChoice("pseudo_voigt", 2), minimum) == (False, True)
    assert _component_separation_flags((result(minimum + 1.0, 0.01),), ModelChoice("pseudo_voigt", 2), minimum) == (False, False)


@pytest.mark.parametrize(
    ("last_gap", "standard_error", "expected_flags"),
    [
        (4.99, 0.1, (True, False)),
        (5.1, 0.1, (False, True)),
        (6.0, None, (False, True)),
        (6.0, 0.01, (False, False)),
    ],
)
def test_three_component_separation_checks_last_pair_for_failure_and_near_crossing(
    last_gap: float,
    standard_error: float | None,
    expected_flags: tuple[bool, bool],
) -> None:
    uncertainty = (
        (ParameterUncertainty("component.center_cm1", standard_error),)
        if standard_error is not None else ()
    )
    component = PeakComponentFit(
        "component-0", None, 10.0, 2222.0, 2.0, 0.4, None, 4.0, uncertainty
    )
    result = FitResult(
        "fixture", "region-cn", (2218.0, 2252.0), "pseudo_voigt",
        (
            component,
            replace(component, component_id="component-1", center_cm1=2232.0),
            replace(component, component_id="component-2", center_cm1=2232.0 + last_gap),
        ),
        (), None, True, None,
    )

    assert _component_separation_flags(
        (result,), ModelChoice("pseudo_voigt", 3), 5.0
    ) == expected_flags


def test_global_aicc_bic_warnings_never_veto_finite_aicc_winner() -> None:
    first, second = ASSESSMENT_CHOICES[:2]
    recommended = recommend_region_model("region-cn", (_assessment(first, aicc=10.0, bic=10.0), _assessment(second, aicc=12.0, bic=12.0)))
    disagreement = recommend_region_model("region-cn", (_assessment(first, aicc=10.0, bic=20.0), _assessment(second, aicc=12.0, bic=10.0)))
    small_margin = recommend_region_model("region-cn", (_assessment(first, aicc=10.0, bic=10.0), _assessment(second, aicc=11.9, bic=12.0)))
    no_eligible = recommend_region_model("region-cn", (_assessment(first, aicc=10.0, bic=10.0, eligible=False), _assessment(second, aicc=12.0, bic=12.0, eligible=False)))
    assert recommended.status == "recommended" and recommended.recommendation == first
    assert disagreement.status == "recommended" and disagreement.recommendation == first
    assert "bic_disagreement" in disagreement.warning_codes
    assert small_margin.status == "recommended" and small_margin.recommendation == first
    assert "aicc_near_tie" in small_margin.warning_codes
    assert no_eligible.status == "fit_failed" and no_eligible.recommendation is None


def test_global_single_basin_warns_without_excluding_the_fitted_model():
    inputs, region, choice, runs = _pooled_assessment_fixture()
    baseline, _ = _pooled_global_assessment(inputs, region, built_in_acquisition_profile(), choice, runs)
    assert baseline.eligible
    changed = list(runs)
    matrix, results, provenance, diagnostics = changed[0]
    changed[0] = (matrix, results, provenance, {
        **diagnostics, "successful_full_grid_attempt_count": 6, "common_basin_start_count": 1,
    })
    assessment, _ = _pooled_global_assessment(
        inputs, region, built_in_acquisition_profile(), choice, tuple(changed),
    )
    assert assessment.eligible and assessment.rejection_reasons == ()
    assert "multi_start_no_common_basin" in assessment.warning_codes


def test_warning_evidence_names_subject_observation_and_rule() -> None:
    profile = built_in_acquisition_profile()
    evidence = replace(
        _eligible_evidence(),
        component_heights=(1.0,),
        component_fwhm_cm1=(0.1,),
        covariance=None,
        residuals=(ResidualDiagnostics(0.0, 2.5, 0.1, 3.0, 0, ("residual_std",)),),
        row_labels=("A_0V.asc",),
    )

    assessment = assess_model_eligibility(evidence, _region(), profile)

    # A code may carry several items (e.g. residual_std adds a lag-1 adjusted
    # value); the first one is the rule's own observation.
    by_code: dict[str, WarningEvidence] = {}
    for item in assessment.warning_evidence:
        by_code.setdefault(item.code, item)
    prominence = by_code["below_minimum_prominence"]
    assert prominence.subject == "A_0V.asc · component 1"
    assert prominence.observed == pytest.approx(1.0)
    assert prominence.lower == pytest.approx(0.5 * profile.discovery.minimum_prominence_noise_ratio)
    width = by_code["width_out_of_bounds"]
    assert (width.observed, width.lower, width.upper) == pytest.approx(
        (0.1, profile.discovery.minimum_width_cm1, profile.discovery.maximum_width_cm1)
    )
    covariance = by_code["ill_conditioned_covariance"]
    assert covariance.status == "covariance_unavailable" and covariance.observed is None
    residual = by_code["residual_std"]
    assert (residual.subject, residual.observed, residual.lower, residual.upper) == (
        "A_0V.asc", 2.5, 0.5, 2.0,
    )
    # Evidence explains warnings; it never adds or removes one.
    plain = assess_model_eligibility(replace(evidence, row_labels=()), _region(), profile)
    assert plain.warning_codes == assessment.warning_codes
    assert {item.code for item in assessment.warning_evidence} <= {
        *assessment.warning_codes, "residual_std",
    }


def test_pooled_warning_evidence_names_spot_and_voltage_rows() -> None:
    inputs, region, choice, runs = _pooled_assessment_fixture()

    assessment, _ = _pooled_global_assessment(inputs, region, built_in_acquisition_profile(), choice, runs)

    subjects = {item.subject for item in assessment.warning_evidence if item.code == "residual_mean"}
    assert subjects and all(subject.endswith((" 0 V", " 1 V")) for subject in subjects)
    assert all("·" in subject for subject in subjects)


def test_warning_evidence_round_trips_and_is_omitted_when_empty() -> None:
    from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict

    candidate = _candidate(0, 2230.0)
    region = _region(candidate)
    profile = built_in_acquisition_profile()

    def draft(with_evidence: bool):
        assessments = tuple(
            assess_model_eligibility(
                replace(
                    _eligible_evidence(choice),
                    component_heights=(1.0,) * choice.component_count,
                    row_labels=("A_0V.asc",),
                ),
                region,
                profile,
            )
            for choice in ASSESSMENT_CHOICES[:2]
        )
        if not with_evidence:
            assessments = tuple(replace(item, warning_evidence=()) for item in assessments)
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
            recommendations=(
                replace(
                    recommend_region_model(region.region_id, assessments),
                    assessment_input_sha256=FIXTURE_ASSESSMENT_INPUT_SHA256,
                ),
            ),
            preprocessing_provenance=freeze_json_mapping({"normalization": "minmax"}),
        )

    with_evidence = draft(True)
    payload = json.loads(json.dumps(analysis_plan_to_dict(with_evidence), allow_nan=False))
    restored = analysis_plan_from_dict(payload)
    assert restored.recommendations[0].assessments == with_evidence.recommendations[0].assessments
    assert restored.recommendations[0].assessments[0].warning_evidence

    without = analysis_plan_to_dict(draft(False))
    assert all(
        "warning_evidence" not in assessment
        for recommendation in without["recommendations"]
        for assessment in recommendation["assessments"]
    )


def test_estimate_flank_ar1_noise_distinguishes_white_vs_correlated_and_short_flanks() -> None:
    from sers_core.pipeline import estimate_flank_ar1_noise

    rng = np.random.default_rng(2026)
    x = np.linspace(2180.0, 2300.0, 241)
    active = (x >= 2220.0) & (x <= 2260.0)

    white = rng.normal(0.0, 2.0, size=x.size)
    sigma_white, rho_white, source_white = estimate_flank_ar1_noise(x, white, active)
    assert source_white == "flanks"
    assert 0.0 <= rho_white <= 0.25
    assert sigma_white == pytest.approx(2.0, rel=0.35)

    # Strong AR(1) innovations -> rho_hat catches autocorrelation and inflates sigma vs naive MAD.
    corr = np.zeros_like(x)
    rho_true = 0.7
    innov = rng.normal(0.0, 1.0, size=x.size)
    for t in range(1, x.size):
        corr[t] = rho_true * corr[t - 1] + innov[t]
    sigma_corr, rho_corr, source_corr = estimate_flank_ar1_noise(x, corr, active)
    assert source_corr == "flanks"
    assert rho_corr > 0.45
    assert sigma_corr > first_difference_mad_sigma(corr[~active]) * 1.15

    # Fewer than 8 flank points triggers ROI fallback with rho = 0.0.
    short_active = (x >= 2181.5) & (x <= 2298.5)
    sigma_fb, rho_fb, source_fb = estimate_flank_ar1_noise(x, white, short_active)
    assert source_fb == "roi_fallback"
    assert rho_fb == 0.0
    assert sigma_fb == pytest.approx(first_difference_mad_sigma(white[short_active]))


def test_profile_ar1_information_criteria_is_scale_invariant_and_reflects_whitening() -> None:
    from sers_core.fitters import profile_ar1_information_criteria

    rng = np.random.default_rng(99)
    obs = rng.normal(0.0, 3.0, size=80)
    pred = np.zeros_like(obs)
    sig = np.full_like(obs, 1.5)

    base = profile_ar1_information_criteria(obs, pred, sig, 4, 0.5)
    scaled = profile_ar1_information_criteria(obs, pred, sig * 7.25, 4, 0.5)
    for left, right in zip(base, scaled, strict=True):
        assert left == pytest.approx(right, rel=1e-12, abs=1e-12)

    # Positive AR(1) residuals achieve lower profiled neg2ll when rho matches autocorrelation.
    ar_obs = np.zeros(120)
    for t in range(1, 120):
        ar_obs[t] = 0.75 * ar_obs[t - 1] + rng.normal(0.0, 1.0)
    unit_sig = np.ones_like(ar_obs)
    ic_zero = profile_ar1_information_criteria(ar_obs, np.zeros_like(ar_obs), unit_sig, 4, 0.0)
    ic_ar = profile_ar1_information_criteria(ar_obs, np.zeros_like(ar_obs), unit_sig, 4, 0.75)
    assert ic_ar[0] < ic_zero[0]
    assert ic_ar[2] < ic_zero[2]


def test_recommend_region_model_prefers_nonblocked_candidate_and_falls_back_gracefully() -> None:
    blocked_low_aicc = replace(
        _assessment(ASSESSMENT_CHOICES[3], aicc=100.0, bic=120.0),
        warning_codes=("ill_conditioned_covariance",),
    )
    clean_runner = replace(
        _assessment(ASSESSMENT_CHOICES[1], aicc=110.0, bic=130.0),
        warning_codes=("residual_lag1_autocorrelation",),
    )
    preferred = recommend_region_model("region-cn", (blocked_low_aicc, clean_runner))
    assert preferred.status == "recommended"
    assert preferred.recommendation == clean_runner.choice
    assert "recommended_with_blocker_warnings" not in preferred.warning_codes
    assert "without blocking warnings" in preferred.rationale

    # When every alternative carries a blocking warning, lowest finite AICc wins with explicit flag.
    all_blocked = recommend_region_model(
        "region-cn",
        (
            blocked_low_aicc,
            replace(_assessment(ASSESSMENT_CHOICES[1], aicc=110.0, bic=130.0), warning_codes=("active_parameter_bound",)),
        ),
    )
    assert all_blocked.status == "recommended"
    assert all_blocked.recommendation == blocked_low_aicc.choice
    assert "recommended_with_blocker_warnings" in all_blocked.warning_codes
