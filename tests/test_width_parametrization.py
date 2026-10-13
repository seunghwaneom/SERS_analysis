from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import csr_matrix

from sers_core.config import built_in_acquisition_profile
import sers_core.fitters as fitters
from sers_core.fitters import (
    DEFAULT_WIDTH_PARAMETRIZATION,
    WIDTH_PARAMETRIZATIONS,
    StagedRegionFitter,
    _alternative_evidence,
    _fwhm_covariance_to_sigma,
    _fwhm_parameter_jacobian,
    _fwhm_to_sigma_parameters,
    _sigma_to_fwhm_parameters,
    _voltage_audit_payload,
    assess_model_eligibility,
    build_region_assessment_scope,
)
from sers_core.models import composite_pseudo_voigt
from sers_core.types import ModelChoice

from test_fit_performance_accuracy import _fixture


def _broad_peak_fixture():
    region, inputs, records, _ = _fixture(count=1, points=161)
    region = replace(region, bounds_cm1=(-80.0, 80.0))
    x = np.linspace(*region.bounds_cm1, 161)
    y_values = tuple(
        composite_pseudo_voigt(
            x, np.array([30.0 + row, 0.0, 21.0, 0.0]),
            family="pseudo_voigt", component_count=1,
        )
        for row in range(3)
    )
    inputs = replace(
        inputs,
        x_values=(x,) * 3,
        corrected_y_values=y_values,
        selected_candidates=(replace(inputs.selected_candidates[0], center_cm1=0.0, width_cm1=46.0),),
    )
    records = {
        path: replace(record, wavenumbers=x, intensities=y)
        for (path, record), y in zip(records.items(), y_values, strict=True)
    }
    profile = built_in_acquisition_profile()
    profile = replace(
        profile,
        discovery=replace(profile.discovery, minimum_width_cm1=0.5, maximum_width_cm1=40.0),
    )
    return region, inputs, records, profile


@pytest.mark.parametrize("global_fit", (False, True))
@pytest.mark.parametrize("solver", ("lsmr", "dense_exact", "numerical"))
def test_actual_fwhm_bounds_prevent_gaussian_width_warning(global_fit, solver) -> None:
    region, inputs, records, profile = _broad_peak_fixture()
    choice = ModelChoice("pseudo_voigt", 1)
    results_by_mode = {}
    warnings_by_mode = {}
    for mode in WIDTH_PARAMETRIZATIONS:
        fitter = StagedRegionFitter(
            region, profile, width_parametrization=mode,
            voltage_solver="dense_exact" if solver == "dense_exact" else "lsmr",
            fit_attempts=2, fit_maxfev=1200, random_seed=7, assessment_max_rounds=1,
        )
        if solver == "numerical":
            fitter._voltage_jacobian_mode = "numerical"
        if global_fit:
            results = fitter.fit_voltage_sets(inputs, choice, records)
            warnings = tuple(code for result in results for code in result.warnings)
            if mode == "fwhm":
                bounds = fitter._last_voltage_fit_diagnostics["active_bounds"]
                width_bounds = [bound for bound in bounds if "fwhm_cm1" in bound["parameter_name"]]
                assert width_bounds and all(bound["side"] == "upper" for bound in width_bounds)
                assert all("sigma_cm1" not in bound["parameter_name"] for bound in bounds)
        else:
            results, details = fitter._fit_choice(inputs, choice, cancel_check=None)
            assessment = assess_model_eligibility(
                _alternative_evidence(inputs, choice, details), region, profile,
            )
            warnings = assessment.warning_codes
        assert all(result.success for result in results)
        assert all("sigma_cm1" in name or "fwhm_cm1" not in name for result in results for name in result.parameter_order)
        results_by_mode[mode] = results
        warnings_by_mode[mode] = warnings

    assert all(result.components[0].fwhm_cm1 > 40.0 for result in results_by_mode["sigma"])
    assert "width_out_of_bounds" in warnings_by_mode["sigma"]
    assert all(0.5 <= result.components[0].fwhm_cm1 <= 40.0 * (1.0 + 1e-9)
               for result in results_by_mode["fwhm"])
    assert "width_out_of_bounds" not in warnings_by_mode["fwhm"]


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
@pytest.mark.parametrize("shared", (False, True))
def test_coordinate_mapping_jacobian_matches_finite_differences(family, shared) -> None:
    choice = ModelChoice(family, 2)
    shape = [5.0, 0.23] + ([0.37] if family == "asymmetric_pseudo_voigt" else [])
    second_shape = [7.0, 0.81] + ([-0.41] if family == "asymmetric_pseudo_voigt" else [])
    if shared:
        vector = np.array([10.0, 2.0, 12.0, 14.0, 11.0, 2.1, 13.0, 14.1] + shape + second_shape)
        indices = (8, 8 + len(shape))
    else:
        vector = np.array([10.0, 2.0] + shape + [12.0, 14.0] + second_shape)
        indices = (2, 4 + len(shape))
    mapping = _fwhm_parameter_jacobian(vector, choice, indices)
    reference = approx_derivative(
        lambda values: _fwhm_to_sigma_parameters(values, choice, indices),
        vector, method="3-point", abs_step=1e-6,
    )

    assert isinstance(mapping, csr_matrix)
    np.testing.assert_allclose(mapping.toarray(), reference, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(
        _sigma_to_fwhm_parameters(_fwhm_to_sigma_parameters(vector, choice, indices), choice, indices),
        vector, rtol=1e-14,
    )
    rng = np.random.default_rng(41)
    base = rng.normal(size=(vector.size, vector.size))
    covariance = base @ base.T + np.eye(vector.size)
    expected = reference @ covariance @ reference.T
    np.testing.assert_allclose(
        _fwhm_covariance_to_sigma(covariance, vector, choice, indices),
        expected, rtol=1e-5, atol=1e-8,
    )


@pytest.mark.parametrize("eta", (0.0, 1.0))
@pytest.mark.parametrize("asymmetry", (-0.85, 0.85))
def test_coordinate_mapping_uses_one_sided_shape_derivatives_at_bounds(eta, asymmetry) -> None:
    choice = ModelChoice("asymmetric_pseudo_voigt", 1)
    vector = np.array([10.0, 2.0, 5.0, eta, asymmetry])
    mapping = _fwhm_parameter_jacobian(vector, choice, (2,)).toarray()
    for index, direction in ((3, 1.0 if eta == 0.0 else -1.0),
                             (4, 1.0 if asymmetry == -0.85 else -1.0)):
        shifted = vector.copy()
        shifted[index] += direction * 1e-6
        expected = (
            _fwhm_to_sigma_parameters(shifted, choice, (2,))
            - _fwhm_to_sigma_parameters(vector, choice, (2,))
        ) / (direction * 1e-6)
        np.testing.assert_allclose(mapping[:, index], expected, rtol=1e-5, atol=1e-9)


def test_fitter_rejects_unknown_width_parametrization() -> None:
    region, _, _, _ = _fixture(count=1)
    with pytest.raises(ValueError, match="width_parametrization must be one of"):
        StagedRegionFitter(region, built_in_acquisition_profile(), width_parametrization="unknown")


def test_default_digest_and_audit_omit_width_option(monkeypatch) -> None:
    region, inputs, records, _ = _fixture(count=1, points=81)
    profile = built_in_acquisition_profile()
    payloads = []
    canonical = fitters._canonical_json_bytes

    def capture(payload):
        if "optimizer" in payload:
            payloads.append(payload)
        return canonical(payload)

    monkeypatch.setattr(fitters, "_canonical_json_bytes", capture)
    options = dict(random_seed=7, fit_attempts=2, fit_tolerance=1e-12, fit_maxfev=1200)
    _, _, default_digest = build_region_assessment_scope(region, inputs, profile, records, **options)
    _, _, sigma_digest = build_region_assessment_scope(
        region, inputs, profile, records, width_parametrization="sigma", **options,
    )
    _, _, fwhm_digest = build_region_assessment_scope(
        region, inputs, profile, records, width_parametrization="fwhm", **options,
    )
    audit_options = dict(
        matrix_id="matrix", region_id=region.region_id, choice=ModelChoice("pseudo_voigt", 1),
        fit_attempts=2, fit_maxfev=1200, random_seed=7, rounds=[],
    )
    default_audit = _voltage_audit_payload(**audit_options)
    sigma_audit = _voltage_audit_payload(width_parametrization="sigma", **audit_options)
    fwhm_audit = _voltage_audit_payload(width_parametrization="fwhm", **audit_options)

    assert WIDTH_PARAMETRIZATIONS == ("sigma", "fwhm")
    assert DEFAULT_WIDTH_PARAMETRIZATION == "sigma"
    assert default_digest == sigma_digest != fwhm_digest
    assert payloads[0] == payloads[1]
    assert "width_parametrization" not in payloads[0]["optimizer"]
    assert payloads[2]["optimizer"]["width_parametrization"] == "fwhm"
    assert default_audit == sigma_audit
    assert "width_parametrization" not in default_audit
    assert fwhm_audit == {**default_audit, "width_parametrization": "fwhm"}


@pytest.mark.parametrize("global_fit", (False, True))
@pytest.mark.parametrize("mode", WIDTH_PARAMETRIZATIONS)
def test_fitted_audit_keeps_sigma_coordinates_and_opt_in_key(global_fit, mode) -> None:
    region, inputs, records, _ = _fixture(count=1, points=81)
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), width_parametrization=mode,
        fit_attempts=1, fit_maxfev=1200, random_seed=7, assessment_max_rounds=1,
    )
    choice = ModelChoice("pseudo_voigt", 1)
    results = fitter.fit_voltage_sets(inputs, choice, records) if global_fit else fitter.fit(inputs, choice)
    assert all(result.success for result in results)
    audits = fitter.last_voltage_audit.values() if global_fit else fitter._last_record_audits
    for audit_index, audit in enumerate(audits):
        if mode == "fwhm":
            assert audit["width_parametrization"] == mode
        else:
            assert "width_parametrization" not in audit
        event = audit["rounds"][-1]["events"][0]
        values = event["final_parameters"]["values"]
        width_index = 2 * len(results) if global_fit else 2
        result = results[0 if global_fit else audit_index]
        assert values[width_index] == pytest.approx(result.components[0].sigma_cm1, rel=1e-6)
