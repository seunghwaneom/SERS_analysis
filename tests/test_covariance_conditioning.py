from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from sers_core.config import built_in_acquisition_profile
import sers_core.fitters as fitters
from sers_core.fitters import (
    COVARIANCE_CONDITIONINGS,
    DEFAULT_COVARIANCE_CONDITIONING,
    AlternativeFitEvidence,
    StagedRegionFitter,
    _global_voltage_covariance,
    _validated_covariance_from_normal,
    _voltage_audit_payload,
    assess_model_eligibility,
    build_region_assessment_scope,
)
from sers_core.types import ModelChoice, ResidualDiagnostics, SelectedRegion

from test_fit_performance_accuracy import _fixture


def test_column_scaling_recovers_orthogonal_columns_with_different_units() -> None:
    jacobian = np.diag([1e-7, 1.0])
    normal = jacobian.T @ jacobian

    raw, _ = _validated_covariance_from_normal(normal)
    scaled, condition = _validated_covariance_from_normal(normal, conditioning="column_scaled")

    assert raw is None
    assert scaled is not None
    assert condition == pytest.approx(1.0, rel=1e-9)
    np.testing.assert_allclose(scaled, np.linalg.inv(normal), rtol=1e-9)


def test_column_scaling_is_invariant_to_weighted_jacobian_parameter_units() -> None:
    sigma = np.linspace(0.5, 2.0, 16)
    jacobian = np.random.default_rng(41).normal(size=(16, 4)) / sigma[:, None]
    units = np.array([1e6, 1.0, 1.0, 1.0])
    changed = jacobian @ np.diag(units)

    covariance, condition = _validated_covariance_from_normal(
        jacobian.T @ jacobian, conditioning="column_scaled",
    )
    transformed, transformed_condition = _validated_covariance_from_normal(
        changed.T @ changed, conditioning="column_scaled",
    )

    assert covariance is not None and transformed is not None
    assert transformed_condition == pytest.approx(condition, rel=1e-9)
    inverse_units = np.diag(1.0 / units)
    np.testing.assert_allclose(
        transformed, inverse_units @ covariance @ inverse_units, rtol=1e-9, atol=0.0,
    )


@pytest.mark.parametrize("conditioning", COVARIANCE_CONDITIONINGS)
def test_genuinely_rank_deficient_columns_have_no_covariance(conditioning) -> None:
    jacobian = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    covariance, condition = _validated_covariance_from_normal(
        jacobian.T @ jacobian, conditioning=conditioning,
    )

    assert covariance is None
    assert condition > 1e12


@pytest.mark.parametrize("diagonal", (0.0, -1.0, np.nan, np.inf))
def test_column_scaling_rejects_invalid_or_zero_sensitivity(diagonal) -> None:
    covariance, _ = _validated_covariance_from_normal(
        np.diag([diagonal, 1.0]), conditioning="column_scaled",
    )

    assert covariance is None


def test_fitter_rejects_unknown_covariance_conditioning() -> None:
    region = SelectedRegion("region-cn", (2218.0, 2252.0), (), "automatic", "Synthetic fixture.")

    with pytest.raises(ValueError, match="covariance_conditioning must be one of"):
        StagedRegionFitter(
            region, built_in_acquisition_profile(), covariance_conditioning="unknown",
        )


@pytest.mark.parametrize("variance", (1e13, 0.0, -1e13))
def test_ill_conditioned_covariance_has_unit_free_warning_evidence(variance) -> None:
    evidence = AlternativeFitEvidence(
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
        covariance=np.diag([1.0, 1.0, 1.0, variance]),
        converged_start_count=2,
        center_spans_cm1=(0.1,),
        fwhm_relative_spans=(0.01,),
        residuals=(ResidualDiagnostics(0.0, 1.0, 0.0, 1.0, 0, ()),),
        selected_candidate_flags=(),
    )
    region = SelectedRegion("region-cn", (2218.0, 2252.0), (), "automatic", "Synthetic fixture.")

    assessment = assess_model_eligibility(evidence, region, built_in_acquisition_profile())
    items = [
        item for item in assessment.warning_evidence
        if item.quantity == "scaled_covariance_condition"
    ]

    assert assessment.warning_codes == ("ill_conditioned_covariance",)
    assert len(items) == 1
    item = items[0]
    assert item.code == "ill_conditioned_covariance" and item.subject == "model"
    assert item.upper == 1e12
    if variance > 0.0:
        assert item.observed == pytest.approx(1.0, rel=1e-9)
    else:
        assert item.observed is None and item.status == "not_computed"


@pytest.mark.parametrize("dense_parameter_limit", (48, 0))
@pytest.mark.parametrize("sparse", (False, True))
def test_global_covariance_gates_are_unit_invariant(dense_parameter_limit, sparse) -> None:
    rng = np.random.default_rng(7)
    jacobian = np.zeros((36, 8))
    for row in range(3):
        target = slice(row * 12, (row + 1) * 12)
        jacobian[target, row * 2:row * 2 + 2] = rng.normal(size=(12, 2))
        jacobian[target, 6:] = rng.normal(size=(12, 2))
    units = np.array([1e-7, 1.0, 1e-7, 1.0, 1e-7, 1.0, 1e6, 1.0])
    changed = jacobian * units
    options = dict(
        local_size=2, shared_size=2, component_count=1,
        dense_parameter_limit=dense_parameter_limit, conditioning="column_scaled",
    )
    original = _global_voltage_covariance(
        csr_matrix(jacobian) if sparse else jacobian, (12,) * 3, **options,
    )
    transformed = _global_voltage_covariance(
        csr_matrix(changed) if sparse else changed, (12,) * 3, **options,
    )
    raw = _global_voltage_covariance(
        changed, (12,) * 3, **{**options, "conditioning": "raw"},
    )

    assert raw.centers is None
    assert original.centers is not None and transformed.centers is not None
    assert original.normal_rank == transformed.normal_rank == 8
    assert transformed.condition == pytest.approx(original.condition, rel=1e-9)
    np.testing.assert_allclose(transformed.centers, original.centers, rtol=1e-9, atol=1e-12)
    reference = np.linalg.inv(jacobian.T @ jacobian)
    for row, (covariance, transformed_covariance) in enumerate(zip(
        original.records, transformed.records, strict=True,
    )):
        indices = np.array([row * 2, row * 2 + 1, 6, 7])
        np.testing.assert_allclose(covariance, reference[np.ix_(indices, indices)], rtol=1e-9)
        inverse_units = np.diag(1.0 / units[indices])
        np.testing.assert_allclose(
            transformed_covariance, inverse_units @ covariance @ inverse_units,
            rtol=1e-9, atol=1e-12,
        )


def test_raw_digest_and_audit_stay_unchanged_and_scaled_option_is_bound() -> None:
    region, inputs, records, _ = _fixture(count=1, points=81)
    profile = built_in_acquisition_profile()
    options = dict(random_seed=7, fit_attempts=2, fit_tolerance=1e-12, fit_maxfev=1200)
    _, _, default_digest = build_region_assessment_scope(region, inputs, profile, records, **options)
    _, _, raw_digest = build_region_assessment_scope(
        region, inputs, profile, records, covariance_conditioning="raw", **options,
    )
    _, _, scaled_digest = build_region_assessment_scope(
        region, inputs, profile, records, covariance_conditioning="column_scaled", **options,
    )
    audit_options = dict(
        matrix_id="matrix", region_id=region.region_id, choice=ModelChoice("pseudo_voigt", 1),
        fit_attempts=2, fit_maxfev=1200, random_seed=7, rounds=[],
    )
    default_audit = _voltage_audit_payload(**audit_options)
    raw_audit = _voltage_audit_payload(covariance_conditioning="raw", **audit_options)
    scaled_audit = _voltage_audit_payload(covariance_conditioning="column_scaled", **audit_options)

    assert COVARIANCE_CONDITIONINGS == ("raw", "column_scaled")
    assert DEFAULT_COVARIANCE_CONDITIONING == "raw"
    assert default_digest == raw_digest != scaled_digest
    assert default_audit == raw_audit
    assert "covariance_conditioning" not in default_audit
    assert scaled_audit == {**default_audit, "covariance_conditioning": "column_scaled"}


@pytest.mark.parametrize("global_fit", (False, True))
def test_fitter_threads_conditioning_to_covariance_and_audits(monkeypatch, global_fit) -> None:
    region, inputs, records, _ = _fixture(count=1, points=81)
    calls = []
    original = fitters._validated_covariance_from_normal

    def covariance_from_normal(normal, *, conditioning="raw"):
        calls.append(conditioning)
        return original(normal, conditioning=conditioning)

    monkeypatch.setattr(fitters, "_validated_covariance_from_normal", covariance_from_normal)
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), covariance_conditioning="column_scaled",
        fit_attempts=2, fit_maxfev=1200, random_seed=7, assessment_max_rounds=1,
    )
    choice = ModelChoice("pseudo_voigt", 1)
    results = (
        fitter.fit_voltage_sets(inputs, choice, records) if global_fit else fitter.fit(inputs, choice)
    )

    assert all(result.success for result in results)
    assert calls and set(calls) == {"column_scaled"}
    audits = fitter.last_voltage_audit.values() if global_fit else fitter._last_record_audits
    assert audits
    assert all(audit["covariance_conditioning"] == "column_scaled" for audit in audits)
