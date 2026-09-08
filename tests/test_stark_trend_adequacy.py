from dataclasses import replace
from concurrent.futures import CancelledError
from hashlib import sha256
import json

import numpy as np
import pytest

from sers_core.publication_estimands import ProjectionDesign, SlopeEstimator, SlopeTarget, WeightDefinition
from sers_core.stark_trend_diagnostics import TrendInput, diagnose_trend, decompose_projection_change, project_trend


def series(u=None, centers=None, covariance=True, **changes):
    u = np.asarray([-0.5, -0.25, 0, 0.25, 0.5] if u is None else u, dtype=float)
    c = 2225 + 4 * u if centers is None else np.asarray(centers, dtype=float)
    args = dict(record_ids=tuple(f"r{i}" for i in range(len(u))), potentials_v=tuple(u),
                centers_cm1=tuple(c), covariance_cm2=np.eye(len(u)) if covariance is True else covariance,
                center_definition="component_model_maximum")
    args.update(changes)
    return TrendInput(**args)


def fixed_estimator(data):
    digest = sha256(b"task6 declaration").hexdigest()
    design = ProjectionDesign(data.record_ids, data.potentials_v, data.mask,
                              (("region", digest, "choice", "candidate", "component", "spot"),),
                              digest, planned_potentials_unavailable_reason="Unknown")
    weight = WeightDefinition("fixed_predeclared", "identity", data.record_ids,
                              tuple(tuple(row) for row in np.eye(len(data.record_ids))), declaration_id=digest)
    target = SlopeTarget("design_projection", "observed_spot_slope", data.center_definition,
                         "component", design, None, None, (min(data.potentials_v), max(data.potentials_v)),
                         0.0, weight, (("reference_scale", "Unknown"), ("ir_convention", "Unknown")))
    return SlopeEstimator("fixed_target_projection", target, weight, "Identical declared design and weight")


def test_linear_offsets_and_conditional_assumptions():
    base = diagnose_trend(series(), adequacy_alpha=0.05, reference_potential_v=0)
    shifted = diagnose_trend(series(np.asarray(series().potentials_v) + 1e8, np.asarray(series().centers_cm1) + 1e6))
    assert base.native.slope_cm1_v == pytest.approx(4)
    assert shifted.native.slope_cm1_v == pytest.approx(4)
    assert base.native.residual_q == pytest.approx(0, abs=1e-18)
    assert base.linear_trend_adequacy == "adequate"
    assert base.potential_effect_attribution == "unresolved"
    assert diagnose_trend(series()).linear_trend_adequacy == "not_assessed"
    assert base.native.uncertainty_kind == "conditional_fit_covariance"
    json.dumps(base.to_dict(), allow_nan=False)


def test_curved_native_fixed_and_local_derivative_are_distinct():
    u = np.asarray(series().potentials_v)
    data = series(centers=2225 + 4*u + 6*u*u, covariance=np.diag([1, 1, 1, 1, 1/9]))
    result = diagnose_trend(data, fixed_estimator=fixed_estimator(data), reference_potential_v=0.25)
    assert result.native.slope_cm1_v == pytest.approx(4.82758620689655)
    assert result.fixed_target.slope_cm1_v == pytest.approx(4)
    assert result.quadratic.curvature_cm1_v2 == pytest.approx(6)
    assert result.quadratic.local_derivative_cm1_v == pytest.approx(7)
    assert result.quadratic.derivative_quantity_kind == "local_derivative"
    assert result.native.quantity_kind == "design_projection"
    assert diagnose_trend(data).quadratic.local_derivative_cm1_v is None


def test_conditional_lovo_removes_every_repeat_and_honors_three_voltage_policy():
    data = series([-1, -1, 0, 1, 1])
    result = diagnose_trend(data)
    assert len(result.conditional_lovo) == 3
    assert result.conditional_lovo[0].removed_record_ids == ("r0", "r1")
    for entry in result.conditional_lovo:
        assert entry.scope == "conditional_centers"
        assert entry.projection.slope_cm1_v is None
        assert entry.projection.unavailable_reason == "product_policy_requires_three_distinct_potentials"
        assert entry.projection.standard_error_cm1_v is None
    assert result.native.slope_cm1_v == pytest.approx(4)


def test_full_pipeline_lovo_calls_actual_refit_and_preserves_failure():
    data = series()
    calls = []
    def refit(ids):
        calls.append(ids)
        if ids == ("r0", "r1", "r2", "r3"):
            raise RuntimeError("fit did not converge")
        indexes = [data.record_ids.index(record) for record in ids]
        u = np.asarray(data.potentials_v)[indexes]
        return TrendInput(ids, tuple(u), tuple(2225 + 7*u), np.eye(len(ids)), data.center_definition)
    result = diagnose_trend(data, refit=refit)
    assert len(calls) == 5
    assert result.full_pipeline_lovo[0].projection.slope_cm1_v == pytest.approx(7)
    assert result.conditional_lovo[0].projection.slope_cm1_v == pytest.approx(4)
    assert result.full_pipeline_lovo[-1].projection is None
    assert "fit did not converge" in result.full_pipeline_lovo[-1].unavailable_reason
    assert len(data.record_ids) == 5


def test_refit_reordered_basis_is_failure_not_silent_reindexing():
    data = series()
    def refit(ids):
        ids = tuple(reversed(ids))
        indices = [data.record_ids.index(record) for record in ids]
        return TrendInput(ids, tuple(np.asarray(data.potentials_v)[indices]),
                          tuple(np.asarray(data.centers_cm1)[indices]), np.eye(len(ids)), data.center_definition)
    result = diagnose_trend(data, refit=refit)
    assert all(entry.projection is None for entry in result.full_pipeline_lovo)
    assert all("record order" in entry.unavailable_reason for entry in result.full_pipeline_lovo)


def test_calibration_and_confounded_drift_do_not_establish_attribution():
    t = np.arange(5, dtype=float)
    u = -0.5 + 0.25*t
    gamma = 0.75
    data = series(u, 2225 + 4*u + gamma*t)
    result = diagnose_trend(data, adequacy_alpha=0.05, acquisition_times_s=tuple(t),
                            drift_rate_cm1_s=gamma, calibration_shift_cm1=tuple(gamma*t))
    assert result.linear_trend_adequacy == "adequate"
    assert result.potential_effect_attribution == "unsupported"
    assert result.drift_sensitivity.perfectly_confounded
    assert result.drift_sensitivity.sweep_rate_v_s == pytest.approx(0.25)
    assert result.drift_sensitivity.confounded_bias_cm1_v == pytest.approx(gamma/0.25)
    assert result.calibration_slope_shift_cm1_v == pytest.approx(gamma/0.25)
    assert result.native.slope_cm1_v == pytest.approx(7)


def test_sensitivity_both_allocations_and_cross_term():
    u = np.asarray(series().potentials_v)
    a = series(centers=2225 + 4*u + 6*u*u)
    b = series(centers=np.asarray(a.centers_cm1) + [0.1, -0.2, 0.4, 0.3, -0.1],
               covariance=np.diag([1, 1, 1, 1, 1/9]))
    d = decompose_projection_change(a, b, reference_variant_id="a", comparison_variant_id="b")
    assert d.center_at_reference_weights + d.weight_at_comparison_centers == pytest.approx(d.delta_slope)
    assert d.center_at_comparison_weights + d.weight_at_reference_centers == pytest.approx(d.delta_slope)
    assert d.center_at_comparison_weights - d.center_at_reference_weights == pytest.approx(d.cross_term)
    assert d.interpretation == "algebraic_sensitivity_not_causal_attribution"
    assert d.reference_weight_kind == "observed_reference_not_predeclared_target"
    json.dumps(d.to_dict(), allow_nan=False)


@pytest.mark.parametrize("changed", [dict(mask=(True, True, True, True, False)),
                                       dict(center_definition="centroid"),
                                       dict(potentials_v=(-0.4, -0.25, 0, 0.25, 0.5))])
def test_sensitivity_rejects_different_scientific_basis(changed):
    a = series()
    with pytest.raises(ValueError, match="same"):
        decompose_projection_change(a, replace(a, **changed), reference_variant_id="a", comparison_variant_id="b")


def test_missing_and_singular_covariance_are_descriptive_only():
    for covariance in (None, np.ones((5, 5))):
        r = diagnose_trend(series(covariance=covariance), adequacy_alpha=0.05)
        assert r.native.slope_cm1_v == pytest.approx(4)
        assert r.native.estimator_kind == "descriptive_ols"
        assert r.native.standard_error_cm1_v is None
        assert r.native.residual_q is None
        assert r.linear_trend_adequacy == "unsupported"
        assert r.native.uncertainty_unavailable_reason


def test_fixed_projection_requires_exact_basis():
    data = series()
    with pytest.raises(ValueError, match="same"):
        diagnose_trend(replace(data, center_definition="centroid"), fixed_estimator=fixed_estimator(data))


def test_extreme_potential_scale_and_covariance_scale():
    data = series(np.arange(5)*1e-100, 2225 + np.arange(5)*4, covariance=np.eye(5)*1e-200)
    result = diagnose_trend(data)
    assert result.native.slope_cm1_v == pytest.approx(4e100)
    assert result.native.standard_error_cm1_v == pytest.approx(np.sqrt(0.1))
    assert result.native.residual_q is not None


def test_nonsymmetric_covariance_and_nonfinite_data_rejected():
    covariance = np.eye(5); covariance[0, 1] = 0.2
    with pytest.raises(ValueError, match="symmetric"):
        series(covariance=covariance)
    with pytest.raises(ValueError, match="finite"):
        series(centers=[1, 2, np.nan, 4, 5])


def test_q_is_raw_quadratic_form_and_reduced_q_is_separate():
    covariance = np.eye(5) + np.full((5, 5), 0.2)
    data = series(centers=[2223.1, 2223.7, 2225.5, 2225.8, 2227.2], covariance=covariance)
    result = project_trend(data)
    residual = np.asarray(result.residuals_cm1)
    expected_q = residual @ np.linalg.solve(covariance, residual)
    assert result.residual_q == pytest.approx(expected_q)
    assert result.reduced_chi_square == pytest.approx(expected_q/3)
    assert result.standard_error_cm1_v**2 == pytest.approx(np.asarray(result.linear_map) @ covariance @ result.linear_map)


def test_repeated_voltage_full_refit_and_mask_do_not_change_group_membership():
    data = series([-1, -1, 0, 1, 1], mask=(True, False, True, True, True))
    calls = []
    def refit(ids):
        calls.append(ids)
        return data.subset(ids)
    result = diagnose_trend(data, refit=refit)
    assert calls == [("r2", "r3", "r4"), ("r0", "r3", "r4"), ("r0", "r2")]
    assert result.native.linear_map[1] == 0
    assert all(entry.projection.unavailable_reason == "product_policy_requires_three_distinct_potentials" for entry in result.full_pipeline_lovo)


def test_weight_only_curved_sensitivity_preserves_exact_centers():
    u = np.asarray(series().potentials_v)
    a = series(centers=2225 + 4*u + 6*u*u)
    b = replace(a, covariance_cm2=np.diag([1, 1, 1, 1, 1/9]))
    d = decompose_projection_change(a, b, reference_variant_id="equal", comparison_variant_id="native")
    assert d.delta_slope == pytest.approx(0.82758620689655)
    assert d.center_at_reference_weights == 0
    assert d.center_at_comparison_weights == 0
    assert d.cross_term == 0
    assert d.weight_at_reference_centers == pytest.approx(d.delta_slope)
    assert d.comparison_slope_at_reference_weights == pytest.approx(4)


def test_fixed_target_keeps_point_and_target_identity_without_covariance():
    data = series(covariance=None)
    estimator = fixed_estimator(data)
    result = project_trend(data, fixed_estimator=estimator)
    assert result.slope_cm1_v == pytest.approx(4)
    assert result.standard_error_cm1_v is None
    assert result.estimator_kind == "fixed_target_projection"
    assert result.target_id == estimator.target.target_id
    assert result.uncertainty_unavailable_reason == "center_covariance_unavailable"


def test_excursion_and_curvature_can_fail_explicit_diagnostic_criterion():
    excursion = diagnose_trend(series(centers=[2223, 2224, 2245, 2226, 2227]), adequacy_alpha=0.05)
    assert excursion.linear_trend_adequacy == "inadequate"
    assert len(excursion.series.record_ids) == 5
    u = np.asarray(series().potentials_v)
    curved = diagnose_trend(series(centers=2225 + 4*u + 20*u*u), adequacy_alpha=0.05)
    assert curved.linear_trend_adequacy == "inadequate"
    assert curved.quadratic.improvement_p_value < 0.05


def test_calibration_exact_map_and_unknown_gamma():
    data = series(covariance=np.eye(5) + 0.3)
    shifts = (0.1, -0.2, 0.4, 0.7, 0.3)
    result = diagnose_trend(data, calibration_shift_cm1=shifts, acquisition_times_s=(0, 1, 2, 3, 4))
    assert result.calibration_slope_shift_cm1_v == pytest.approx(np.asarray(result.native.linear_map) @ shifts)
    assert result.drift_sensitivity.perfectly_confounded
    assert result.drift_sensitivity.confounded_bias_cm1_v is None
    assert result.potential_effect_attribution == "unsupported"
    constant = diagnose_trend(data, calibration_shift_cm1=(7, 7, 7, 7, 7))
    assert constant.calibration_slope_shift_cm1_v == 0


def test_saturated_quadratic_is_screening_not_trend_validation():
    data = series([-1, 0, 1], [2221, 2227, 2229])
    result = diagnose_trend(data)
    assert result.quadratic.saturated
    assert result.quadratic.residual_df == 0
    assert result.quadratic.interpretation == "saturated_quadratic_screening_only"
    assert result.linear_trend_adequacy == "not_assessed"


def test_projection_identity_binds_values_covariance_order_and_lovo_parent():
    data = series(covariance_source="spectral_fit_center_covariance")
    result = diagnose_trend(data, fixed_estimator=fixed_estimator(data), refit=data.subset)
    assert result.native.projection_id == project_trend(data).projection_id
    assert result.native.center_input_id == data.input_id
    assert result.native.covariance_id == data.covariance_id
    assert result.native.covariance_source == "spectral_fit_center_covariance"
    assert result.native.target_id is None
    assert result.native.identity_unavailable_reason
    assert result.fixed_target.target_id == fixed_estimator(data).target.target_id
    assert result.fixed_target.estimate_id is None
    assert result.fixed_target.identity_unavailable_reason
    altered = replace(data, covariance_cm2=np.eye(5)*2)
    assert project_trend(altered).projection_id != result.native.projection_id
    assert altered.covariance_id != data.covariance_id
    for entry in result.conditional_lovo + result.full_pipeline_lovo:
        assert entry.baseline_projection_id == result.native.projection_id
        assert entry.projection.projection_id != result.native.projection_id
        assert entry.projection.identity_unavailable_reason
    decomposition = decompose_projection_change(data, altered, reference_variant_id="a", comparison_variant_id="b")
    assert decomposition.reference_projection_id == result.native.projection_id
    assert decomposition.to_dict()["decomposition_order"] == ("center_then_weight", "weight_then_center")
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("cancel_error", [InterruptedError, CancelledError])
def test_lovo_cancellation_propagates_instead_of_becoming_a_fit_failure(cancel_error):
    def refit(ids):
        raise cancel_error("User cancelled analysis")
    with pytest.raises(cancel_error):
        diagnose_trend(series(), refit=refit)
