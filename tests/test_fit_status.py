from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace
import xml.etree.ElementTree as ET

import pytest

from sers_core.fit_status import FitQuantificationStatus, assessment_status
from sers_core.types import ModelAssessment, ModelChoice, ResidualDiagnostics


def _assessment() -> ModelAssessment:
    return ModelAssessment(
        choice=ModelChoice("pseudo_voigt", 1),
        record_count=2,
        n_points=40,
        n_parameters=4,
        neg2_log_likelihood=12.0,
        aic=20.0,
        aicc=22.0,
        bic=24.0,
        covariance_condition=10.0,
        eligible=True,
        rejection_reasons=(),
        residuals=(),
        fit_status="fit_success",
    )


def test_successful_assessment_allows_centers_and_confirms_repeat_convergence() -> None:
    assessment = _assessment()
    before = asdict(assessment)

    status = assessment_status(assessment, assessment.choice)

    assert status == FitQuantificationStatus(
        model_comparison="lowest_finite_aicc",
        optimization="repeat_convergence_confirmed",
        center_quantification="allowed",
        reasons=(),
    )
    assert asdict(assessment) == before
    with pytest.raises(FrozenInstanceError):
        setattr(status, "center_quantification", "withheld")


@pytest.mark.parametrize(
    "recommendation",
    (ModelChoice("asymmetric_pseudo_voigt", 1), ModelChoice("pseudo_voigt", 2), None),
)
def test_finite_aicc_without_matching_recommendation_is_not_lowest(
    recommendation: ModelChoice | None,
) -> None:
    status = assessment_status(_assessment(), recommendation)
    assert status.model_comparison == "not_lowest"
    assert status.center_quantification == "allowed"


@pytest.mark.parametrize("aicc", (None, float("nan"), float("inf"), float("-inf")))
@pytest.mark.parametrize("matching_recommendation", (True, False))
def test_missing_or_nonfinite_aicc_takes_precedence_over_recommendation(
    aicc: float | None, matching_recommendation: bool,
) -> None:
    assessment = replace(_assessment(), aicc=aicc)
    status = assessment_status(
        assessment, assessment.choice if matching_recommendation else None,
    )
    assert status.model_comparison == "no_finite_aicc"
    assert status.center_quantification == "allowed"
    assert status.reasons == ()


@pytest.mark.parametrize(
    ("code", "withheld"),
    (
        ("multi_start_no_common_basin", True),
        ("budget_limited_best_finite", False),
        ("multi_start_excess_center_spread", True),
        ("multi_start_excess_fwhm_spread", False),
    ),
)
def test_each_optimization_warning_prevents_repeat_convergence_confirmation(
    code: str, withheld: bool,
) -> None:
    assessment = replace(_assessment(), warning_codes=(code,))
    status = assessment_status(assessment, assessment.choice)
    assert status.optimization == "repeat_convergence_not_confirmed"
    assert status.center_quantification == ("withheld" if withheld else "allowed")
    assert status.reasons == ((code,) if withheld else ())
    assert status.model_comparison == "lowest_finite_aicc"


@pytest.mark.parametrize(
    "code",
    (
        "multi_start_no_common_basin",
        "multi_start_excess_center_spread",
        "ill_conditioned_covariance",
        "covariance_unavailable",
        "insufficient_component_separation",
        "below_minimum_prominence",
        "nonpositive_height",
        "center_at_or_outside_bound",
        "width_out_of_bounds",
        "component_identity_ambiguous",
        "active_parameter_bound",
    ),
)
def test_each_center_warning_withholds_quantification(code: str) -> None:
    assessment = replace(_assessment(), warning_codes=(code,))
    status = assessment_status(assessment, assessment.choice)
    assert status.center_quantification == "withheld"
    assert status.reasons == (code,)
    assert status.model_comparison == "lowest_finite_aicc"
    if code not in {"multi_start_no_common_basin", "multi_start_excess_center_spread"}:
        assert status.optimization == "repeat_convergence_confirmed"


def test_withheld_reasons_preserve_warning_order_and_append_fit_failed() -> None:
    assessment = replace(
        _assessment(),
        warning_codes=(
            "active_parameter_bound",
            "residual_std",
            "multi_start_excess_fwhm_spread",
            "covariance_unavailable",
            "multi_start_no_common_basin",
            "active_parameter_bound",
        ),
        fit_status="fit_failed",
    )
    status = assessment_status(assessment, assessment.choice)
    assert status.reasons == (
        "active_parameter_bound",
        "covariance_unavailable",
        "multi_start_no_common_basin",
        "active_parameter_bound",
        "fit_failed",
    )
    assert status.center_quantification == "withheld"
    assert status.optimization == "repeat_convergence_not_confirmed"


def test_explicitly_failed_fit_withholds_centers() -> None:
    assessment = replace(_assessment(), fit_status="fit_failed")
    status = assessment_status(assessment, assessment.choice)
    assert status.center_quantification == "withheld"
    assert status.reasons == ("fit_failed",)
    assert status.optimization == "repeat_convergence_confirmed"


def test_unrecorded_fit_status_without_warnings_allows_centers() -> None:
    assessment = replace(_assessment(), fit_status=None)
    status = assessment_status(assessment, assessment.choice)
    assert status.center_quantification == "allowed"
    assert status.reasons == ()
    assert status.optimization == "repeat_convergence_confirmed"


def test_residual_flags_and_legacy_rejection_reasons_do_not_change_status() -> None:
    assessment = replace(
        _assessment(),
        eligible=False,
        rejection_reasons=("active_parameter_bound", "multi_start_no_common_basin"),
        warning_codes=("residual_std", "residual_lag1_autocorrelation", "aicc_near_tie"),
        residuals=(
            ResidualDiagnostics(
                mean_standardized=0.0,
                std_standardized=1.4,
                lag1_autocorrelation=0.6,
                max_abs_standardized=3.0,
                unresolved_peak_count=1,
                flags=("multi_start_no_common_basin", "covariance_unavailable"),
            ),
        ),
    )
    status = assessment_status(assessment, assessment.choice)
    assert status.center_quantification == "allowed"
    assert status.optimization == "repeat_convergence_confirmed"
    assert status.reasons == ()


@pytest.mark.parametrize("language", ("en", "ko"))
def test_table_exposes_status_separately_from_recommended_row(
    language: str, monkeypatch,
) -> None:
    from sers_core.explorer_redesign import (
        StagedAssessmentCard,
        build_staged_assessment_table_html,
    )
    from sers_core.rejection_catalog import describe_rejection

    monkeypatch.setattr("sers_core.ui_text._language", language)
    sentinel = '<unsafe> & "reason"'
    monkeypatch.setattr(
        "sers_core.explorer_redesign.describe_rejection",
        lambda code: replace(
            describe_rejection(code), label_en=sentinel, label_ko=sentinel,
        ),
    )
    recommended = replace(
        _assessment(),
        warning_codes=("multi_start_no_common_basin", "component_identity_ambiguous"),
    )
    alternate = replace(
        _assessment(), choice=ModelChoice("asymmetric_pseudo_voigt", 1), aicc=25.0,
    )
    before = (asdict(recommended), asdict(alternate))
    card = StagedAssessmentCard(
        region_id="region-1",
        status="recommended",
        recommendation=recommended.choice,
        assessments=(alternate, recommended),
        rationale="fixture",
        sensitivity_reasons=(),
    )

    rendered = build_staged_assessment_table_html((card,))
    root = ET.fromstring(f"<div>{rendered}</div>")
    rows = root.findall(".//tbody/tr")
    assert [row.attrib["data-recommended"] for row in rows] == ["true", "false"]
    statuses = root.findall(".//div[@data-center-quantification]")
    assert [item.attrib["data-center-quantification"] for item in statuses] == [
        "withheld", "allowed",
    ]
    assert [item.attrib["data-optimization"] for item in statuses] == [
        "repeat_convergence_not_confirmed", "repeat_convergence_confirmed",
    ]
    assert sentinel in (statuses[0].text or "")
    assert not root.findall(".//unsafe")
    assert (asdict(recommended), asdict(alternate)) == before
