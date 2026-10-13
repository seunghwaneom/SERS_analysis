from __future__ import annotations

from dataclasses import replace
from math import sqrt

import numpy as np
import pytest

from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    AlternativeFitEvidence,
    assess_model_eligibility,
    standardized_residual_diagnostics,
)
from sers_core.preprocess import first_difference_mad_sigma
from sers_core.types import ModelChoice, ResidualDiagnostics, SelectedRegion


def _region() -> SelectedRegion:
    return SelectedRegion(
        region_id="region-cn",
        bounds_cm1=(2218.0, 2252.0),
        candidate_ids=(),
        selection_origin="automatic",
        rationale="Synthetic residual-evidence fixture.",
    )


def _eligible_evidence() -> AlternativeFitEvidence:
    return AlternativeFitEvidence(
        choice=ModelChoice("pseudo_voigt", 1),
        record_count=1,
        n_points=100,
        n_parameters=4,
        neg2_log_likelihood=120.0,
        chi2=96.0,
        chi2_dof=96,
        all_fits_complete=True,
        all_values_finite=True,
        component_heights=(100.0,),
        component_noise_sigmas=(1.0,),
        component_centers=(2230.0,),
        component_fwhm_cm1=(4.0,),
        robust_noise_sigma=1.0,
        covariance=np.eye(4),
        converged_start_count=2,
        center_spans_cm1=(0.1,),
        fwhm_relative_spans=(0.01,),
        residuals=(),
        selected_candidate_flags=(),
    )


def _assess(residual: ResidualDiagnostics):
    evidence = replace(
        _eligible_evidence(),
        residuals=(residual,),
        row_labels=("A_0V.asc",),
    )
    return assess_model_eligibility(
        evidence,
        _region(),
        built_in_acquisition_profile(),
    )


def test_lag1_adjusted_residual_std_evidence_is_within_allowed_range() -> None:
    assessment = _assess(
        ResidualDiagnostics(
            0.0,
            2.25,
            0.8,
            4.0,
            0,
            ("residual_std", "residual_lag1_autocorrelation"),
        )
    )

    adjusted = next(
        item
        for item in assessment.warning_evidence
        if item.quantity == "lag1_adjusted_residual_std"
    )

    assert adjusted.code == "residual_std"
    assert adjusted.subject == "A_0V.asc"
    assert adjusted.observed == pytest.approx(2.25 * sqrt(0.2))
    assert adjusted.lower == pytest.approx(0.5)
    assert adjusted.upper == pytest.approx(2.0)
    assert adjusted.observed is not None
    assert 0.5 <= adjusted.observed <= 2.0


def test_residual_std_without_lag1_has_no_adjusted_evidence() -> None:
    assessment = _assess(
        ResidualDiagnostics(0.0, 2.25, None, 4.0, 0, ("residual_std",))
    )

    assert {
        item.quantity for item in assessment.warning_evidence
    } == {"std_standardized_residual"}


def test_negative_lag1_uses_the_unclipped_adjustment() -> None:
    lag1 = -0.5
    std_standardized = 2.25
    assessment = _assess(
        ResidualDiagnostics(
            0.0,
            std_standardized,
            lag1,
            4.0,
            0,
            ("residual_std",),
        )
    )
    adjusted = next(
        item
        for item in assessment.warning_evidence
        if item.quantity == "lag1_adjusted_residual_std"
    )

    assert adjusted.observed == pytest.approx(
        std_standardized * sqrt(1.0 - lag1)
    )


def test_first_difference_noise_scale_adjusts_ar1_residual_std() -> None:
    rng = np.random.default_rng(731)
    innovations = rng.normal(size=4000)
    rho1 = 0.8
    ar1_noise = np.empty_like(innovations)
    ar1_noise[0] = innovations[0] / sqrt(1.0 - rho1**2)
    for index in range(1, ar1_noise.size):
        ar1_noise[index] = rho1 * ar1_noise[index - 1] + innovations[index]

    ar1_sigma = first_difference_mad_sigma(ar1_noise)
    ar1_residual = standardized_residual_diagnostics(
        ar1_noise,
        np.zeros_like(ar1_noise),
        np.full(ar1_noise.size, ar1_sigma),
    )
    assessment = _assess(ar1_residual)
    adjusted = next(
        item
        for item in assessment.warning_evidence
        if item.quantity == "lag1_adjusted_residual_std"
    )

    assert "residual_std" in ar1_residual.flags
    assert adjusted.observed is not None
    assert 0.5 <= adjusted.observed <= 2.0

    white_sigma = first_difference_mad_sigma(innovations)
    white_residual = standardized_residual_diagnostics(
        innovations,
        np.zeros_like(innovations),
        np.full(innovations.size, white_sigma),
    )
    assert "residual_std" not in white_residual.flags


def test_lag1_adjustment_does_not_change_warning_codes() -> None:
    with_lag1 = _assess(
        ResidualDiagnostics(0.0, 2.25, 0.8, 4.0, 0, ("residual_std",))
    )
    without_lag1 = _assess(
        ResidualDiagnostics(0.0, 2.25, None, 4.0, 0, ("residual_std",))
    )

    assert with_lag1.warning_codes == without_lag1.warning_codes
    assert "lag1_adjusted_residual_std" in {
        item.quantity for item in with_lag1.warning_evidence
    }
    assert "lag1_adjusted_residual_std" not in {
        item.quantity for item in without_lag1.warning_evidence
    }
