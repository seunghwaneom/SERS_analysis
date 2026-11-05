from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from sers_core.center_permissions import region_center_permissions
from sers_core.fit_status import (
    assessment_status,
    descriptive_assessment_status,
    descriptive_final_fit_status,
    final_fit_status,
)
from sers_core.stark_trend_diagnostics import TrendInput, project_trend
from sers_core.types import (
    CenterCovariance,
    CenterCovarianceOrderEntry,
    ComponentRecommendation,
    FinalRegionDecision,
    FitResult,
    MatrixFitProvenance,
    ModelAssessment,
    ModelChoice,
    PeakComponentFit,
    RegionAnalysisResult,
    SelectedRegion,
    VoltageMatrixRow,
    VoltageSetMatrix,
)


def _assessment(**changes):
    values = dict(
        choice=ModelChoice("pseudo_voigt", 1), record_count=5,
        n_points=50, n_parameters=10, neg2_log_likelihood=10.0,
        aic=30.0, aicc=32.0, bic=35.0, covariance_condition=1.0,
        eligible=True, rejection_reasons=(), residuals=(), fit_status="fit_success",
    )
    values.update(changes)
    return ModelAssessment(**values)


def _region(
    centers=None, *, voltages=(-2.0, -1.0, 0.0, 1.0, 2.0),
    spots=("SPOTA1",), components=1, covariance=True,
):
    matrix_id, input_sha, assessment_sha = "a" * 64, "b" * 64, "c" * 64
    u = np.asarray(voltages)
    c = 2225 + 4 * u if centers is None else np.asarray(centers)
    fits, rows, order = [], [], []
    for i, voltage in enumerate(voltages):
        for spot in spots:
            record_id = f"/cohort/{spot}/{i}.asc"
            fitted_components = tuple(
                PeakComponentFit(
                    component_id=f"component-{j+1}", candidate_id=f"candidate-{j+1}",
                    height=100.0, center_cm1=float(c[i] if j == 0 else 2240 + 2 * voltage),
                    sigma_cm1=2.0, eta=0.5, asymmetry=None, fwhm_cm1=4.0,
                    standard_errors=(),
                ) for j in range(components)
            )
            fits.append(FitResult(
                filepath=record_id, region_id="region-1", region_bounds_cm1=(2200, 2260),
                model_family="pseudo_voigt", components=fitted_components,
                parameter_order=(), covariance=None, success=True, error=None,
                voltage=voltage, spot_folder=f"/cohort/{spot}", spot_letter="A",
                fit_strategy="global_voltage_set", global_fit_id=matrix_id,
            ))
            row = VoltageMatrixRow(
                matrix_id, "A", voltage, record_id, record_id, "included_global",
            )
            rows.append(row)
            order.extend(CenterCovarianceOrderEntry(
                matrix_id, "A", row.voltage_hex, record_id,
                component.candidate_id, component.component_id,
            ) for component in fitted_components)
    values = np.eye(len(order)) * 0.01 if covariance is True else covariance
    center_covariance = None if values is None else CenterCovariance(
        values, tuple(order), "winning_full_native_grid_weighted_jacobian",
        "dense", 1.0,
    )
    provenance = MatrixFitProvenance(
        matrix_id=matrix_id, matrix_input_sha256=input_sha,
        assessment_input_sha256=assessment_sha,
        choice_id=f"pseudo_voigt_{components}", fit_status="fit_success",
        decision_status="recommended", objective_row_ids=tuple(row.identity for row in rows),
        center_covariance=center_covariance,
        covariance_method=None if center_covariance is None else center_covariance.method,
        covariance_source=None if center_covariance is None else center_covariance.source,
        used_all_active_native_points=True,
        center_covariance_axis_ids=(
            () if center_covariance is None else center_covariance.scalar_identity
        ),
    )
    choice = ModelChoice("pseudo_voigt", components)
    selected = SelectedRegion(
        "region-1", (2200, 2260),
        tuple(f"candidate-{j+1}" for j in range(components)), "manual", "synthetic",
    )
    numerical = np.ones((len(rows), 2))
    matrix = VoltageSetMatrix(
        matrix_id=matrix_id, matrix_input_sha256=input_sha, region_id="region-1",
        region_bounds_cm1=selected.bounds_cm1, canonical_parent="/cohort",
        selected_candidate_ids=selected.candidate_ids, rows=tuple(rows),
        exclusions=(), qc_cells=(), status="global_eligible", input_errors=(),
        x=numerical, y=numerical, sigma=numerical,
        active_mask=np.ones_like(numerical, dtype=bool),
    )
    return RegionAnalysisResult(
        selected,
        ComponentRecommendation(
            "region-1", "recommended", choice, (_assessment(choice=choice),),
            "synthetic", assessment_input_sha256=assessment_sha,
        ),
        FinalRegionDecision("region-1", choice, "analyst_accept", None, None, None),
        tuple(fits), {}, voltage_matrices=(matrix,), final_fit_provenance=(provenance,),
    )


@pytest.mark.parametrize("warning", [
    "multi_start_no_common_basin", "multi_start_excess_center_spread",
    "multi_start_excess_fwhm_spread", "budget_limited_best_finite",
    "ill_conditioned_covariance", "covariance_unavailable",
    "insufficient_component_separation", "below_minimum_prominence",
    "nonpositive_height", "center_at_or_outside_bound", "width_out_of_bounds",
    "active_parameter_bound",
])
def test_numerical_warnings_remain_visible_without_blocking_descriptive_centers(warning):
    assessment = _assessment(warning_codes=(warning,))
    historical = assessment_status(assessment, assessment.choice)
    descriptive = descriptive_assessment_status(assessment, assessment.choice)
    assert assessment.warning_codes == (warning,)
    assert descriptive.center_quantification == "allowed"
    assert descriptive.optimization == historical.optimization
    assert descriptive.model_comparison == historical.model_comparison
    fit = _region().fits[0]
    fit.warnings = (warning,)
    status = descriptive_final_fit_status([fit], assessment, assessment.choice)
    assert status.center_quantification == "allowed"
    assert status.optimization == final_fit_status([fit], assessment).optimization
    assert fit.warnings == (warning,)


@pytest.mark.parametrize("code", [
    "matrix_input_integrity_error", "component_identity_ambiguous",
    "nonfinite_fit_output", "matrix_fit_failed",
])
@pytest.mark.parametrize("source", ["warning_codes", "rejection_reasons"])
def test_assessment_hard_blockers_are_preserved(code, source):
    assessment = _assessment(**{source: (code,)})
    status = descriptive_assessment_status(assessment, assessment.choice)
    assert status.center_quantification == "withheld"
    assert code in status.reasons
    fit = _region().fits[0]
    assert descriptive_final_fit_status(
        [fit], assessment, assessment.choice,
    ).center_quantification == "withheld"


def test_exact_matrix_integrity_warning_blocks_final_fits():
    fit = _region().fits[0]
    fit.warnings = ("matrix_input_integrity_error",)
    assert descriptive_final_fit_status([fit]).reasons == ("matrix_input_integrity_error",)


@pytest.mark.parametrize("slope", [0.0, 4.0])
def test_flat_and_linear_centers_are_allowed_without_mutating_results(slope):
    region = _region(2225 + slope * np.arange(-2, 3))
    before = tuple(fit.components[0].center_cm1 for fit in region.fits)
    permission, = region_center_permissions(region)
    assert permission.center_quantification == "allowed"
    assert permission.trend_quantification == "allowed"
    assert permission.residual_rmse_cm1 == pytest.approx(0.0, abs=1e-11)
    assert permission.residual_p_value == pytest.approx(1.0)
    assert permission.distinct_voltage_count == 5
    assert tuple(fit.components[0].center_cm1 for fit in region.fits) == before
    assert region.spot_slopes == ()
    with pytest.raises(FrozenInstanceError):
        permission.trend_quantification = "withheld"


@pytest.mark.parametrize("centers", [
    2225 + 4 * np.arange(-2, 3) + 3 * np.arange(-2, 3) ** 2,
    np.array([2217, 2221, 2235, 2229, 2233]),
])
def test_severe_curvature_and_isolated_excursion_only_block_trends(centers):
    permission, = region_center_permissions(_region(centers))
    assert permission.center_quantification == "allowed"
    assert permission.trend_quantification == "withheld"
    assert permission.residual_p_value < 0.001
    assert permission.residual_rmse_cm1 > 1.0
    assert permission.reasons == ("severe_linear_inadequacy",)


@pytest.mark.parametrize(("p_value", "rmse", "expected"), [
    (0.0009, 1.01, "withheld"),
    (0.001, 1.01, "allowed"),
    (0.0009, 1.0, "allowed"),
    (0.0009, 0.99, "allowed"),
    (0.1, 5.0, "allowed"),
])
def test_severe_threshold_is_a_strict_conjunction(monkeypatch, p_value, rmse, expected):
    reference = project_trend(TrendInput(
        tuple(f"r{i}" for i in range(5)), tuple(range(5)),
        (2225.0,) * 5, np.eye(5), "component_model_maximum",
    ))
    monkeypatch.setattr("sers_core.center_permissions.project_trend", lambda _: replace(
        reference, residual_p_value=p_value, rmse_cm1=rmse,
    ))
    permission, = region_center_permissions(_region())
    assert permission.trend_quantification == expected
    assert permission.center_quantification == "allowed"


def test_small_but_statistically_detectable_departure_does_not_block():
    centers = 2225 + 4 * np.arange(-2, 3) + np.array([0, 0, 0.2, 0, 0])
    permission, = region_center_permissions(_region(centers, covariance=np.eye(5) * 1e-6))
    assert permission.residual_p_value < 0.001
    assert permission.residual_rmse_cm1 < 1.0
    assert permission.trend_quantification == "allowed"


def test_large_but_uncertain_departure_does_not_block():
    centers = 2225 + 4 * np.arange(-2, 3) + np.array([0, 0, 10, 0, 0])
    permission, = region_center_permissions(_region(centers, covariance=np.eye(5) * 100))
    assert permission.residual_p_value > 0.001
    assert permission.residual_rmse_cm1 > 1.0
    assert permission.trend_quantification == "allowed"


@pytest.mark.parametrize("covariance", [None, np.ones((5, 5))])
def test_missing_or_singular_covariance_is_not_assessed(covariance):
    permission, = region_center_permissions(_region(covariance=covariance))
    assert permission.center_quantification == "allowed"
    assert permission.trend_quantification == "not_assessed"
    assert permission.residual_p_value is None


def test_complete_provenance_absence_is_not_assessed():
    region = _region()
    region.final_fit_provenance = ()
    permission, = region_center_permissions(region)
    assert permission.center_quantification == "allowed"
    assert permission.trend_quantification == "not_assessed"
    assert permission.residual_p_value is None


@pytest.mark.parametrize("voltages", [
    (-2.0, -1.0, 0.0, 1.0), (-1.0, -1.0, 0.0, 1.0, 1.0),
])
def test_minimum_counts_distinct_applied_voltages(voltages):
    permission, = region_center_permissions(_region(voltages=voltages))
    assert permission.distinct_voltage_count == len(set(voltages))
    assert permission.trend_quantification == "not_assessed"
    assert permission.center_quantification == "allowed"
    assert permission.residual_p_value is None


def test_ocv_excluded_without_becoming_a_zero_voltage_reference():
    region = _region()
    ocv = replace(region.fits[0], filepath="/cohort/SPOTA1/ocv.asc",
                  is_voltage_applied=False, voltage=0.0,
                  components=(replace(region.fits[0].components[0], center_cm1=10000),))
    region.fits += (ocv,)
    permission, = region_center_permissions(region)
    assert permission.trend_quantification == "allowed"
    assert permission.distinct_voltage_count == 5
    assert permission.residual_rmse_cm1 == pytest.approx(0.0, abs=1e-10)
    assert ocv.filepath in permission.record_ids


def test_repeated_spots_are_separate_sweeps_and_other_component_is_unaffected():
    region = _region(spots=("SPOTA1", "SPOTA2"), components=2)
    for fit in region.fits:
        if "SPOTA1" in fit.filepath:
            fit.components[0].center_cm1 += 3 * fit.voltage ** 2
    permissions = region_center_permissions(region)
    assert len(permissions) == 4
    assert len({item.sweep_id for item in permissions}) == 2
    assert {item.spot_id for item in permissions} == {"SPOTA1", "SPOTA2"}
    for permission in permissions:
        severe = permission.spot_id == "SPOTA1" and permission.component_id == "component-1"
        assert permission.trend_quantification == ("withheld" if severe else "allowed")
        assert permission.center_quantification == "allowed"
        assert len(permission.record_ids) == 5


def test_full_correlated_covariance_and_exact_axes_are_used():
    shared = np.array([0.1, 0.2, 0.5, 0.4, 0.8])
    covariance = np.diag([0.01, 0.02, 0.03, 0.04, 0.08]) + np.outer(shared, shared)
    centers = 2225 + 4 * np.arange(-2, 3) + np.array([0, 1, -2, 0, 3])
    region = _region(centers, covariance=covariance)
    # Reverse the selected fits, while covariance retains its provenance order.
    region.fits = tuple(reversed(region.fits))
    permission, = region_center_permissions(region)
    expected = project_trend(TrendInput(
        tuple(fit.filepath for fit in region.fits),
        tuple(fit.voltage for fit in region.fits),
        tuple(fit.components[0].center_cm1 for fit in region.fits),
        covariance[::-1, ::-1], "component_model_maximum",
    ))
    independent = project_trend(TrendInput(
        expected.linear_map and tuple(fit.filepath for fit in region.fits),
        tuple(fit.voltage for fit in region.fits),
        tuple(fit.components[0].center_cm1 for fit in region.fits),
        np.diag(np.diag(covariance[::-1, ::-1])), "component_model_maximum",
    ))
    assert permission.residual_rmse_cm1 == pytest.approx(expected.rmse_cm1)
    assert permission.residual_p_value == pytest.approx(expected.residual_p_value)
    assert permission.residual_rmse_cm1 != pytest.approx(independent.rmse_cm1)


@pytest.mark.parametrize("mismatch", ["matrix_input", "duplicate_provenance", "choice", "voltage", "spot"])
def test_provenance_input_mismatch_is_a_hard_blocker(mismatch):
    region = _region()
    provenance, = region.final_fit_provenance
    if mismatch == "matrix_input":
        region.final_fit_provenance = (replace(provenance, matrix_input_sha256="d" * 64),)
    elif mismatch == "duplicate_provenance":
        region.final_fit_provenance = (provenance, provenance)
    elif mismatch == "choice":
        region.final_fit_provenance = (replace(provenance, choice_id="pseudo_voigt_2"),)
    elif mismatch == "voltage":
        region.fits[0].voltage = -3.0
    else:
        region.fits[0].spot_letter = "B"
    permissions = region_center_permissions(region)
    assert all(item.center_quantification == "withheld" for item in permissions)
    assert all(item.trend_quantification == "withheld" for item in permissions)
    assert all("input_integrity_mismatch" in item.reasons for item in permissions)


def test_final_budget_digest_is_independent_of_screening_digest():
    region = _region()
    provenance, = region.final_fit_provenance
    region.final_fit_provenance = (
        replace(provenance, assessment_input_sha256="d" * 64),
    )

    permission, = region_center_permissions(region)

    assert permission.center_quantification == "allowed"
    assert permission.trend_quantification == "allowed"


def test_assessment_component_identity_blocks_an_apparently_straight_final_track():
    region = _region()
    region.recommendation = replace(
        region.recommendation,
        assessments=(replace(
            region.recommendation.assessments[0],
            warning_codes=("component_identity_ambiguous",),
        ),),
    )

    permission, = region_center_permissions(region)

    assert permission.center_quantification == "withheld"
    assert permission.trend_quantification == "withheld"
    assert "component_identity_ambiguous" in permission.reasons


@pytest.mark.parametrize("failure", [
    "failed", "nonfinite", "missing_candidate", "missing_component", "missing_fit",
    "nonfinite_voltage", "duplicate_fit", "integrity_warning",
])
def test_hard_blockers_do_not_disappear_through_filtering(failure):
    region = _region()
    fit = region.fits[0]
    if failure == "failed":
        fit.success = False
    elif failure == "nonfinite":
        fit.components[0].center_cm1 = float("nan")
    elif failure == "missing_candidate":
        fit.components[0].candidate_id = None
    elif failure == "missing_component":
        fit.components = ()
    elif failure == "missing_fit":
        region.fits = region.fits[1:]
    elif failure == "nonfinite_voltage":
        fit.voltage = float("nan")
    elif failure == "duplicate_fit":
        region.fits += (fit,)
    else:
        fit.warnings = ("matrix_input_integrity_error",)
    permissions = region_center_permissions(region)
    assert permissions
    assert any(item.center_quantification == "withheld" for item in permissions)
    assert all(
        item.trend_quantification == "withheld"
        for item in permissions if item.center_quantification == "withheld"
    )
    assert any(fit.filepath in item.record_ids for item in permissions)
