from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import csr_matrix

from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    LEGACY_FIT_POLICY,
    STAGED_FIT_POLICY,
    RegionModelInput,
    StagedRegionFitter,
    _VoltageFitEvaluation,
    _global_voltage_covariance,
)
from sers_core.models import (
    _pseudo_voigt_value_and_jacobian,
    composite_pseudo_voigt,
)
from sers_core.types import ModelChoice, PeakCandidate, SelectedRegion, SpectralRecord, freeze_json_mapping


def _fixture(count=2, family="pseudo_voigt", points=121, variable_grids=False, separation=12.0, weak=False):
    centers = np.arange(1, count + 1, dtype=float) * separation
    region = SelectedRegion("accuracy", (0.0, float((count + 1) * separation)),
                            tuple(f"candidate-{i}" for i in range(count)), "cli_plan", "Accuracy fixture")
    x_values, y_values, sigmas, masks, baselines, paths, records = [], [], [], [], [], [], {}
    vectors = []
    for row, voltage in enumerate((-0.5, 0.0, 0.5)):
        x = np.linspace(*region.bounds_cm1, points + row * 7 if variable_grids else points)
        parameters = []
        for component, center in enumerate(centers):
            height = (10.0 + component + voltage) * (0.04 if weak and component == count - 1 else 1.0)
            parameters.extend((height, center + voltage * (component + 1) * 0.2,
                               1.8 + 0.1 * component, 0.3 + 0.07 * component))
            if family == "asymmetric_pseudo_voigt":
                parameters.append(0.12 - 0.03 * component)
        y = composite_pseudo_voigt(x, np.asarray(parameters), family=family, component_count=count)
        y = y + 0.0002 * np.sin(x * 1.7 + row)
        path = f"C:/fixture/accuracy/row-{row}-{voltage:+.2f}V.asc"
        paths.append(path)
        x_values.append(x)
        y_values.append(y)
        sigmas.append(np.full(x.size, 0.08))
        mask = np.ones(x.size, dtype=bool)
        if variable_grids:
            mask[row + 3::17] = False
        masks.append(mask)
        baselines.append(np.zeros(x.size))
        records[path] = SpectralRecord(
            path, None, voltage, row, "accuracy", None, x.copy(), y.copy(),
            {"is_voltage_applied": True, "voltage_label": f"{voltage} V"},
        )
        vectors.append(np.asarray(parameters))
    candidates = tuple(PeakCandidate(f"candidate-{i}", float(center), 10.0 + i, 4.2,
                                      3, 3, 1.0, (), ()) for i, center in enumerate(centers))
    inputs = RegionModelInput(tuple(paths), tuple(paths), tuple(x_values), tuple(y_values),
                              tuple(masks), tuple(sigmas), tuple(baselines), candidates,
                              freeze_json_mapping({"method": "synthetic"}))
    block = 5 if family == "asymmetric_pseudo_voigt" else 4
    local = np.concatenate([values.reshape(count, block)[:, :2].ravel() for values in vectors])
    shared = vectors[0].reshape(count, block)[:, 2:].ravel()
    return region, inputs, records, np.concatenate((local, shared))


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
@pytest.mark.parametrize("count", (1, 2, 3, 5))
@pytest.mark.parametrize("variable_grids", (False, True))
def test_weighted_sparse_jacobian_matches_independent_finite_difference(family, count, variable_grids):
    _, inputs, _, vector = _fixture(count, family, points=67, variable_grids=variable_grids)
    arrays = [list(np.asarray(value)[mask] for value, mask in zip(values, inputs.fit_masks))
              for values in (inputs.x_values, inputs.corrected_y_values, inputs.sigma_values)]
    choice = ModelChoice(family, count)
    analytic = _VoltageFitEvaluation(*arrays, choice, analytic=True)
    reference = _VoltageFitEvaluation(*arrays, choice, analytic=False)
    observed = analytic.residuals(vector)
    jacobian = analytic.jacobian(vector)
    expected = approx_derivative(reference.residuals, vector, method="3-point")
    assert isinstance(jacobian, csr_matrix)
    np.testing.assert_allclose(observed, reference.residuals(vector), rtol=1e-13, atol=2e-13)
    np.testing.assert_allclose(jacobian.toarray(), expected, rtol=2e-5, atol=2e-5)
    assert analytic.model_evaluations == 1
    assert analytic.residual_calls == analytic.jacobian_calls == 1
    assert not np.any(jacobian.toarray()[~analytic.sparsity.toarray()])


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
@pytest.mark.parametrize("eta", (0.0, 1.0))
@pytest.mark.parametrize("asymmetry", (-0.85, 0.85))
def test_component_jacobian_at_optimizer_bounds_uses_interior_derivative(family, eta, asymmetry):
    parameters = np.asarray([2.0, 0.0, 1e-4, eta] + ([asymmetry] if family == "asymmetric_pseudo_voigt" else []))
    x = np.linspace(-5e-4, 5e-4, 91)
    observed, jacobian = _pseudo_voigt_value_and_jacobian(x, parameters, family=family)
    model = lambda p: composite_pseudo_voigt(x, p, family=family, component_count=1)
    lower = np.asarray([0.0, -1.0, 1e-4, 0.0] + ([-0.85] if parameters.size == 5 else []))
    upper = np.asarray([10.0, 1.0, 80.0, 1.0] + ([0.85] if parameters.size == 5 else []))
    expected = approx_derivative(model, parameters, method="3-point", abs_step=np.asarray([1e-4, 5e-10, 5e-10, 1e-4] + ([1e-5] if parameters.size == 5 else [])), bounds=(lower, upper))
    np.testing.assert_allclose(observed, model(parameters), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(jacobian, expected, rtol=5e-5, atol=3e-6)


@pytest.mark.parametrize(
    "sigma, eta, asymmetry",
    ((2e-8, 0.37, -0.8), (7e-9, 1.2, 1.1)),
)
def test_asymmetric_jacobian_respects_local_width_and_parameter_clipping(
    sigma, eta, asymmetry,
):
    # The first shape clips only its narrowed tail; the second also clips
    # the base width, eta and asymmetry. These chain-rule branches differ.
    x = np.asarray([-4.0, -1.7, -0.4, 0.2, 0.7, 2.0, 5.0]) * 1e-8
    parameters = np.asarray([2.0, 0.0, sigma, eta, asymmetry])
    family = "asymmetric_pseudo_voigt"
    observed, jacobian = _pseudo_voigt_value_and_jacobian(
        x, parameters, family=family,
    )

    def model(values):
        return composite_pseudo_voigt(x, values, family=family, component_count=1)

    numerical = approx_derivative(
        model, parameters, method="3-point",
        abs_step=np.asarray([1e-5, 1e-13, 1e-13, 1e-5, 1e-5]),
    )
    np.testing.assert_allclose(observed, model(parameters), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(jacobian, numerical, rtol=5e-5, atol=1e-6)


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
@pytest.mark.parametrize("count", (1, 2, 3, 5))
def test_fitted_centers_objective_and_uncertainty_preserve_numerical_reference(family, count):
    region, inputs, records, _ = _fixture(count, family, variable_grids=True)
    _assert_reference_fits_match(region, inputs, records, ModelChoice(family, count))


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
@pytest.mark.parametrize("case", ("overlap", "weak", "native_high_resolution"))
def test_challenging_peak_fits_preserve_numerical_reference(family, case):
    region, inputs, records, _ = _fixture(
        2, family, points=701 if case == "native_high_resolution" else 181,
        variable_grids=True, separation=4.0 if case == "overlap" else 12.0,
        weak=case == "weak",
    )
    _assert_reference_fits_match(
        region, inputs, records, ModelChoice(family, 2),
        fit_maxfev=4000 if case == "overlap" else 1200,
    )


def _assert_reference_fits_match(region, inputs, records, choice, *, fit_maxfev=1200):
    options = dict(fit_attempts=2, fit_tolerance=1e-10, fit_maxfev=fit_maxfev, random_seed=7)
    analytic = StagedRegionFitter(region, built_in_acquisition_profile(), **options)
    numerical = StagedRegionFitter(region, built_in_acquisition_profile(), **options)
    numerical._voltage_jacobian_mode = "numerical"
    observed = analytic.fit_voltage_sets(inputs, choice, records)
    expected = numerical.fit_voltage_sets(inputs, choice, records)
    assert all(result.success for result in observed + expected)
    for result, reference in zip(observed, expected, strict=True):
        np.testing.assert_allclose([p.center_cm1 for p in result.components],
                                   [p.center_cm1 for p in reference.components], atol=1e-3, rtol=0)
        np.testing.assert_allclose(np.sqrt(np.diag(result.covariance)),
                                   np.sqrt(np.diag(reference.covariance)), rtol=1e-3, atol=1e-10)
    objective = analytic._last_voltage_fit_diagnostics["winning_full_grid_chi2"]
    reference = numerical._last_voltage_fit_diagnostics["winning_full_grid_chi2"]
    assert objective <= reference * (1.0 + 1e-6) + 1e-10
    assert [(p.fit_status, p.decision_status, p.center_covariance is not None) for p in analytic.last_matrix_fit_provenance] == [(p.fit_status, p.decision_status, p.center_covariance is not None) for p in numerical.last_matrix_fit_provenance]


@pytest.mark.parametrize("count", (1, 2, 3, 5))
@pytest.mark.parametrize("shape_size", (2, 3))
def test_schur_bundle_matches_dense_covariance_without_nuisance_allocation(count, shape_size):
    random = np.random.default_rng(410 + count + shape_size)
    record_count = 9
    local_size, shared_size = 2 * count, shape_size * count
    sizes = (local_size + shared_size + 7,) * record_count
    parameter_count = record_count * local_size + shared_size
    jacobian = np.zeros((sum(sizes), parameter_count))
    for row, size in enumerate(sizes):
        target = slice(row * size, (row + 1) * size)
        jacobian[target, row * local_size:(row + 1) * local_size] = random.normal(size=(size, local_size))
        jacobian[target, -shared_size:] = random.normal(size=(size, shared_size))
    expected = np.linalg.inv(jacobian.T @ jacobian)
    with patch("sers_core.fitters.np.linalg.pinv", side_effect=AssertionError("Dense inverse forbidden")):
        result = _global_voltage_covariance(csr_matrix(jacobian), sizes, local_size=local_size,
                                            shared_size=shared_size, component_count=count,
                                            dense_parameter_limit=0)
    center_indices = np.arange(1, record_count * local_size, 2)
    assert result.method == "schur" and result.normal_rank == parameter_count
    np.testing.assert_allclose(result.centers, expected[np.ix_(center_indices, center_indices)], rtol=1e-8, atol=1e-11)
    assert np.any(np.abs(result.centers[:count, count:2 * count]) > 1e-12)
    for row, observed in enumerate(result.records):
        indices = np.asarray([index for component in range(count)
                              for index in (row * local_size + component * 2,
                                            row * local_size + component * 2 + 1,
                                            *range(record_count * local_size + component * shape_size,
                                                   record_count * local_size + (component + 1) * shape_size))])
        np.testing.assert_allclose(observed, expected[np.ix_(indices, indices)], rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("failure", ("local_rank", "shared_rank", "nonfinite", "ill_conditioned"))
def test_schur_covariance_retains_unavailable_uncertainty(failure):
    random = np.random.default_rng(12)
    jacobian = np.zeros((80, 10))
    for row in range(4):
        jacobian[row * 20:(row + 1) * 20, row * 2:row * 2 + 2] = random.normal(size=(20, 2))
        jacobian[row * 20:(row + 1) * 20, -2:] = random.normal(size=(20, 2))
    if failure == "local_rank":
        jacobian[:, 1] = jacobian[:, 0]
    elif failure == "shared_rank":
        jacobian[:, -1] = jacobian[:, -2]
    elif failure == "nonfinite":
        jacobian[0, 0] = np.nan
    else:
        jacobian[:, 1] *= 1e-8
    result = _global_voltage_covariance(csr_matrix(jacobian), (20,) * 4, local_size=2,
                                        shared_size=2, component_count=1, dense_parameter_limit=0)
    assert result.centers is None
    assert all(np.isnan(record).all() for record in result.records)


@pytest.mark.parametrize("failure", (None, "gradient", "nan_gradient", "cost", "fun", "parameters", "jacobian", "missing_gradient"))
def test_identical_objective_reuses_only_finite_gradient_converged_solution(failure):
    region, inputs, records, _ = _fixture()
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=1)
    calls = []

    def fake(residuals, candidate, **kwargs):
        calls.append(len(candidate))
        values = residuals(candidate)
        answer = SimpleNamespace(success=True, x=candidate.copy(), fun=values,
                                 cost=float(values @ values / 2.0), optimality=0.0,
                                 jac=kwargs["jac"](candidate), message="fixture")
        if len(calls) == 1:
            if failure == "gradient":
                answer.optimality = 1e-3
            elif failure == "nan_gradient":
                answer.optimality = np.nan
            elif failure == "cost":
                answer.cost = np.inf
            elif failure == "fun":
                answer.fun = np.full(values.shape, np.nan)
            elif failure == "parameters":
                answer.x[:] = np.nan
            elif failure == "jacobian":
                answer.jac = np.full(answer.jac.shape, np.nan)
            elif failure == "missing_gradient":
                del answer.optimality
        return answer

    with patch("sers_core.fitters.least_squares", fake):
        results = fitter._fit_voltage_set(
            inputs, ModelChoice("pseudo_voigt", 2), tuple(range(len(inputs.record_ids))),
            "reuse-fixture", cancel_check=None,
        )
    assert all(result.success for result in results)
    assert len(calls) == (1 if failure is None else 2)
    assert fitter._last_voltage_fit_diagnostics["reused_warm_result_count"] == (1 if failure is None else 0)
    assert fitter._last_voltage_fit_diagnostics["normal_rank"] == fitter._last_voltage_fit_diagnostics["parameter_count"]


def test_high_resolution_refines_every_seed_even_if_warm_gradient_converged():
    region, inputs, records, _ = _fixture(points=701)
    fitter = StagedRegionFitter(region, built_in_acquisition_profile())
    sizes = []

    def fake(residuals, candidate, **kwargs):
        values = residuals(candidate)
        sizes.append(values.size)
        return SimpleNamespace(success=True, x=candidate.copy(), fun=values,
                               cost=float(values @ values / 2.0), optimality=0.0,
                               jac=kwargs["jac"](candidate), message="fixture")

    with patch("sers_core.fitters.least_squares", fake):
        results = fitter._fit_voltage_set(
            inputs, ModelChoice("pseudo_voigt", 2), tuple(range(len(inputs.record_ids))),
            "native-grid-fixture", cancel_check=None,
        )
    assert sizes == [3 * 601, 3 * 701] * 6
    assert fitter._last_voltage_fit_diagnostics["optimizer_calls"] == 12
    assert all(result.x_roi.size == 701 for result in results)
    assert fitter._last_voltage_fit_diagnostics["reused_warm_result_count"] == 0


def test_budget_limited_warm_fit_continues_to_recover_three_peak_centers():
    region, inputs, records, vector = _fixture(count=3)
    choice = ModelChoice("pseudo_voigt", 3)
    options = dict(fit_attempts=1, fit_tolerance=1e-8, random_seed=7)
    receipts = []

    def solve_with_receipt(*args, **kwargs):
        result = least_squares(*args, **kwargs)
        receipts.append(result)
        return result

    # Stop one evaluation before this actual problem normally converges.
    # This remains deterministic across SciPy versions without mocking a fit.
    with patch("sers_core.fitters.least_squares", solve_with_receipt):
        reference = StagedRegionFitter(
            region, built_in_acquisition_profile(), fit_maxfev=1200, **options,
        ).fit_voltage_sets(inputs, choice, records)
    assert all(result.success for result in reference)
    evaluation_limit = receipts[0].nfev - 1
    assert evaluation_limit > 1
    receipts.clear()

    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_maxfev=evaluation_limit, **options,
    )
    with patch("sers_core.fitters.least_squares", solve_with_receipt):
        results = fitter.fit_voltage_sets(inputs, choice, records)

    assert receipts[0].status == 0
    assert all(result.success for result in results)
    expected_centers = vector[:18].reshape(3, 3, 2)[:, :, 1]
    np.testing.assert_allclose(
        [[component.center_cm1 for component in result.components] for result in results],
        expected_centers, atol=0.001, rtol=0,
    )
    assert fitter.last_matrix_fit_provenance[0].fit_status == "fit_success"


@pytest.mark.parametrize("policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_exhausted_native_refinement_remains_a_failed_fit(policy):
    region, inputs, records, _ = _fixture(count=3)
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1, fit_maxfev=1,
        policy=policy,
    )
    results = fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 3), records)

    provenance = fitter.last_matrix_fit_provenance[0]
    if policy == LEGACY_FIT_POLICY:
        assert all(not result.success and not result.components for result in results)
        assert provenance.fit_status == "fit_failed"
        assert provenance.center_covariance is None
    else:
        assert all(result.success and len(result.components) == 3 for result in results)
        assert all("budget_limited_best_finite" in result.warnings for result in results)
        assert provenance.fit_status == "fit_success"


def test_assess_region_models_parallel_workers_matches_serial_identically():
    from sers_core.fitters import assess_region_models

    region, inputs, records, _ = _fixture(count=2, points=81)
    profile = built_in_acquisition_profile()
    serial_audit: dict[str, dict[str, dict[str, object]]] = {}
    parallel_audit: dict[str, dict[str, dict[str, object]]] = {}

    serial = assess_region_models(
        inputs,
        region,
        profile,
        fit_attempts=2,
        fit_maxfev=400,
        random_seed=7,
        records_by_id=records,
        optimization_audit=serial_audit,
        max_workers=1,
    )
    parallel = assess_region_models(
        inputs,
        region,
        profile,
        fit_attempts=2,
        fit_maxfev=400,
        random_seed=7,
        records_by_id=records,
        optimization_audit=parallel_audit,
        max_workers=2,
    )

    assert parallel.status == serial.status
    assert parallel.recommendation == serial.recommendation
    assert parallel.warning_codes == serial.warning_codes
    assert parallel.rationale == serial.rationale
    assert parallel.assessment_input_sha256 == serial.assessment_input_sha256
    assert len(parallel.assessments) == len(serial.assessments)
    for p_item, s_item in zip(parallel.assessments, serial.assessments, strict=True):
        assert p_item.choice == s_item.choice
        assert p_item.aicc == s_item.aicc
        assert p_item.bic == s_item.bic
        assert p_item.neg2_log_likelihood == s_item.neg2_log_likelihood
        assert p_item.chi2 == s_item.chi2
        assert p_item.warning_codes == s_item.warning_codes
        assert p_item.eligible == s_item.eligible
        assert p_item.fit_status == s_item.fit_status
        assert repr(p_item) == repr(s_item)
        for p_prov, s_prov in zip(
            p_item.matrix_fit_provenance, s_item.matrix_fit_provenance, strict=True,
        ):
            if p_prov.center_covariance is not None or s_prov.center_covariance is not None:
                assert p_prov.center_covariance is not None and s_prov.center_covariance is not None
                np.testing.assert_array_equal(
                    p_prov.center_covariance.values, s_prov.center_covariance.values,
                )
    assert list(parallel_audit.keys()) == list(serial_audit.keys())
    assert parallel_audit == serial_audit


def test_lsmr_warm_reuse_skips_redundant_full_solve_on_same_objective():
    region, inputs, _records, _ = _fixture(count=2, points=101)
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=1,
        fit_tolerance=1e-12,
        fit_maxfev=200,
        voltage_solver="lsmr",
    )
    calls: list[object] = []

    def fake(residuals, candidate, **kwargs):
        values = residuals(candidate)
        calls.append(kwargs.get("tr_solver"))
        return SimpleNamespace(
            success=True,
            status=2,
            x=candidate.copy(),
            fun=values,
            cost=float(values @ values / 2.0),
            optimality=5e-5,
            nfev=3,
            jac=kwargs["jac"](candidate),
            message="fixture lsmr converged within dx tolerance",
        )

    with patch("sers_core.fitters.least_squares", fake):
        results = fitter._fit_voltage_set(
            inputs,
            ModelChoice("pseudo_voigt", 2),
            tuple(range(len(inputs.record_ids))),
            "lsmr-reuse-fixture",
            cancel_check=None,
        )

    assert all(result.success for result in results)
    assert calls == [None]
    assert fitter._last_voltage_fit_diagnostics["reused_warm_result_count"] == 1
    event = fitter._last_voltage_fit_diagnostics["optimization_audit"]["rounds"][0]["events"][0]
    assert event["full"]["executed"] is False
    assert event["full"]["reused"] is True
