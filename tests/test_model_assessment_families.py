"""Four-family assessment uses the existing native-data fitting and review path."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    RegionModelInput, StagedRegionFitter, assess_region_models,
    assessment_policy_for_selected_peaks,
)
from sers_core.models import (
    MODEL_FAMILIES, _pseudo_voigt_value_and_jacobian, component_parameters,
    composite_pseudo_voigt, publication_quantities,
)
from sers_core.types import ModelChoice, PeakCandidate, SelectedRegion, SpectralRecord, freeze_json_mapping


NEW_FAMILIES = ("generalized_gaussian", "uniform_lorentzian")


def family_fixture(family, *, count=1, voltages=(-0.2, 0.0, 0.2)):
    x = np.linspace(2218.0, 2252.0, 171)
    centers = (2235.0,) if count == 1 else (2228.0, 2242.0)
    width = 10.0 if count == 1 else 6.0
    shape = 4.0 if family == "generalized_gaussian" else 3.0
    candidates = tuple(
        PeakCandidate(f"candidate-{i}", center, 30.0, width, len(voltages), len(voltages), 1.0, (), ())
        for i, center in enumerate(centers)
    )
    region = SelectedRegion("region-cn", (2218.0, 2252.0), tuple(c.candidate_id for c in candidates),
                            "manual", "Synthetic model-family regression.")
    rng = np.random.default_rng(42)
    records = []
    for i, voltage in enumerate(voltages):
        parameters = np.array([v for j, center in enumerate(centers)
                               for v in (30.0 + 2 * i - 5 * j, center + voltage * 0.5, width, shape)])
        y = composite_pseudo_voigt(x, parameters, family=family, component_count=count)
        y = y + rng.normal(0.0, 0.08, len(x))
        records.append(SpectralRecord(
            f"C:/synthetic/model-families/{family}-{i}.asc", None, voltage, 0,
            "SPOT A1", "A", x.copy(), y,
            {"is_voltage_applied": True, "voltage_label": f"{voltage:+.2f} V"},
        ))
    inputs = RegionModelInput(
        record_ids=tuple(r.filepath for r in records), filepaths=tuple(r.filepath for r in records),
        x_values=tuple(r.wavenumbers for r in records),
        corrected_y_values=tuple(r.intensities for r in records),
        fit_masks=tuple(np.ones(x.size, dtype=bool) for _ in records),
        sigma_values=tuple(np.full(x.size, 0.08) for _ in records),
        baseline_values=tuple(np.zeros(x.size) for _ in records), selected_candidates=candidates,
        baseline_provenance=freeze_json_mapping({"provider": "project_endpoint", "version": "project-endpoint/v1"}),
        likelihood="estimated_noise_gaussian",
    )
    return region, inputs, {r.filepath: r for r in records}


def test_assessment_pool_contains_four_families_for_each_selected_count():
    region, _, _ = family_fixture("generalized_gaussian", count=2)
    status, choices, _ = assessment_policy_for_selected_peaks(region)
    assert status == "ready"
    assert choices == tuple(ModelChoice(family, count) for count in (1, 2) for family in MODEL_FAMILIES)
    assert set(MODEL_FAMILIES) == {"pseudo_voigt", "asymmetric_pseudo_voigt", *NEW_FAMILIES}


@pytest.mark.parametrize("family,shape", [
    ("generalized_gaussian", 2.0), ("generalized_gaussian", 4.0), ("generalized_gaussian", 8.0),
    ("uniform_lorentzian", 0.0), ("uniform_lorentzian", 1e-6),
    ("uniform_lorentzian", 2.0), ("uniform_lorentzian", 10.0),
])
def test_profile_jacobian_matches_independent_finite_differences(family, shape):
    x = np.linspace(-20.0, 20.0, 401)
    parameters = np.array([10.0, 0.1, 8.0, shape])
    value, jacobian = _pseudo_voigt_value_and_jacobian(x, parameters, family=family)
    fn = lambda p: composite_pseudo_voigt(x, p, family=family, component_count=1)
    numerical = approx_derivative(
        fn, parameters, method="3-point",
        bounds=([0.0, -np.inf, 1e-8, 2.0 if family == "generalized_gaussian" else 0.0], [np.inf] * 4),
    )
    np.testing.assert_allclose(value, fn(parameters), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(jacobian, numerical, atol=1e-7, rtol=1e-4)
    broadcast_value, broadcast_jacobian = _pseudo_voigt_value_and_jacobian(
        x[None, None, :], np.broadcast_to(parameters, (3, 2, 1, 4)), family=family,
    )
    np.testing.assert_allclose(broadcast_value, np.broadcast_to(value, (3, 2, len(x))))
    np.testing.assert_allclose(broadcast_jacobian, np.broadcast_to(jacobian, (3, 2, len(x), 4)))


@pytest.mark.parametrize("family", NEW_FAMILIES)
@pytest.mark.parametrize("width_mode", ("sigma", "fwhm"))
@pytest.mark.parametrize("count", (1, 2))
def test_independent_fit_preserves_family_parameters_and_covariance(family, width_mode, count):
    region, inputs, _ = family_fixture(family, count=count, voltages=(0.0,))
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=2,
                               fit_maxfev=600, width_parametrization=width_mode)
    fit, = fitter.fit(inputs, ModelChoice(family, count))
    assert fit.success, fit.error
    assert fit.covariance is not None and fit.covariance.shape == (4 * count, 4 * count)
    assert all("sigma_cm1" not in name and "eta" not in name for name in fit.parameter_order)
    for component in fit.components:
        assert component.sigma_cm1 is None and component.eta is None and component.asymmetry is None
        assert component.fwhm_cm1 == pytest.approx(10.0 if count == 1 else 6.0, abs=0.04)
        assert component_parameters(component, family)[3] == pytest.approx(
            4.0 if family == "generalized_gaussian" else 3.0, abs=0.08)
        assert {error.name for error in component.standard_errors} <= set(fit.parameter_order)
    np.testing.assert_allclose(
        composite_pseudo_voigt(fit.x_roi, np.concatenate([component_parameters(c, family) for c in fit.components]),
                              family=family, component_count=count), fit.fitted_y,
    )
    quantities = publication_quantities(fit, region.bounds_cm1)
    for quantity, component in zip(quantities.components, fit.components, strict=True):
        assert quantity.fwhm_cm1 == pytest.approx(component.fwhm_cm1)
        assert quantity.area > 0.0


@pytest.mark.parametrize("family", NEW_FAMILIES)
def test_assessment_and_final_joint_fit_compare_same_native_domain(family):
    region, inputs, records = family_fixture(family)
    profile = built_in_acquisition_profile()
    recommendation = assess_region_models(inputs, region, profile, records_by_id=records,
                                         fit_attempts=2, fit_maxfev=600, random_seed=42)
    assert recommendation.recommendation == ModelChoice(family, 1)
    assert tuple(a.choice.family for a in recommendation.assessments) == MODEL_FAMILIES
    for assessment in recommendation.assessments:
        assert assessment.n_points == 3 * 171
        assert assessment.n_parameters == (9 if assessment.choice.family == "asymmetric_pseudo_voigt" else 8)
        assert assessment.fit_status == "fit_success"
        assert assessment.aic == pytest.approx(assessment.neg2_log_likelihood + 2 * assessment.n_parameters)
        expected = assessment.aic + 2 * assessment.n_parameters * (assessment.n_parameters + 1) / (
            assessment.n_points - assessment.n_parameters - 1)
        assert assessment.aicc == pytest.approx(expected)
    selected = next(a for a in recommendation.assessments if a.choice == recommendation.recommendation)
    fitter = StagedRegionFitter(region, profile, fit_attempts=2, fit_maxfev=600, random_seed=42)
    fits = fitter.fit_voltage_sets(inputs, selected.choice, records, assessment=selected,
                                   assessment_input_sha256=recommendation.assessment_input_sha256)
    assert len(fits) == 3 and all(f.success and f.fit_strategy == "global_voltage_set" for f in fits)
    for fit, x, y in zip(fits, inputs.x_values, inputs.corrected_y_values, strict=True):
        np.testing.assert_array_equal(fit.x_roi, x)
        np.testing.assert_array_equal(fit.y_roi, y)
        assert fit.model_family == family
        from sers_core._cpa_evidence_cn_fit import _fit_result_from_payload, _fit_result_payload
        payload = _fit_result_payload(fit)
        restored = _fit_result_from_payload(payload, "fit")
        assert _fit_result_payload(restored) == payload
        np.testing.assert_array_equal(restored.fitted_y, fit.fitted_y)
        np.testing.assert_array_equal(restored.covariance, fit.covariance)


@pytest.mark.parametrize("family", NEW_FAMILIES)
def test_new_component_serialization_is_explicit_and_old_payload_stays_unchanged(family):
    from sers_core._cpa_evidence_cn_fit import _component_payload, _component_from_payload
    from sers_core.reporting import _a_plain, _a_validate_component, _plain_json
    from sers_core.types import PeakComponentFit

    component = PeakComponentFit("component-0", "candidate-0", 30.0, 2235.0, None, None, None, 10.0, (),
                                 power=4.0 if family == "generalized_gaussian" else None,
                                 ratio=3.0 if family == "uniform_lorentzian" else None)
    payload = _component_payload(component)
    assert _component_from_payload(payload, "component", family) == component
    plain = _a_plain(component, "component")
    assert plain == _plain_json(component)
    _a_validate_component(plain, "component", family)
    with pytest.raises(ValueError):
        _a_validate_component({**plain, "eta": 0.5}, "component", family)
    legacy = replace(component, sigma_cm1=4.5, eta=0.5, power=None, ratio=None)
    legacy_payload = _component_payload(legacy)
    assert "power" not in legacy_payload and "ratio" not in legacy_payload
    legacy_plain = _a_plain(legacy, "component")
    assert legacy_plain == _plain_json(legacy)
    assert "power" not in legacy_plain and "ratio" not in legacy_plain
    assert _component_from_payload(legacy_payload, "component") == legacy


@pytest.mark.parametrize("family", NEW_FAMILIES)
def test_four_family_plan_roundtrip_and_incomplete_pool_rejection(family):
    from sers_core.config import accept_recommended_decisions, resolve_analysis_plan
    from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
    from tests.test_staged_plan import candidate_set, draft, profile, recommendation, region

    profile_value = profile()
    selected_region = region()
    original = recommendation(selected_region.region_id)
    evidence = tuple(replace(original.assessments[0], choice=ModelChoice(name, 1),
                             aicc=20.0 if name == family else 24.0)
                     for name in MODEL_FAMILIES)
    expanded = replace(original, assessments=evidence, recommendation=ModelChoice(family, 1))
    options = dict(profile_value=profile_value, candidates=candidate_set(profile_value),
                   selected_regions=(selected_region,))
    assessed = draft("assessed", recommendations=(expanded,), **options)
    restored = analysis_plan_from_dict(analysis_plan_to_dict(assessed))
    assert restored == assessed
    resolved = resolve_analysis_plan(accept_recommended_decisions(restored, decided_by="test"))
    assert analysis_plan_from_dict(analysis_plan_to_dict(resolved)) == resolved
    assert resolved.final_decisions[0].choice.family == family
    incomplete = replace(expanded, assessments=evidence[:-1])
    with pytest.raises(ValueError, match="complete model-family set"):
        draft("assessed", recommendations=(incomplete,), **options)
