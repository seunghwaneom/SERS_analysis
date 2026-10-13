from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import csr_matrix

import sers_core.fitters as fitters
from sers_core.background_projection import BACKGROUND_MODES
from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    RegionModelInput,
    StagedRegionFitter,
    _VoltageFitEvaluation,
    _pooled_global_assessment,
    build_region_assessment_scope,
    build_voltage_matrices,
)
from sers_core.models import composite_pseudo_voigt
from sers_core.types import ModelChoice, PeakCandidate, SelectedRegion, SpectralRecord, freeze_json_mapping

from test_fit_performance_accuracy import _fixture


CHOICE = ModelChoice("asymmetric_pseudo_voigt", 1)
BOUNDS = (2200.0, 2251.2)


def _background_fixture(*, zero_background=False):
    x = np.linspace(*BOUNDS, 81)
    x0 = sum(BOUNDS) / 2.0
    region = SelectedRegion("background", BOUNDS, ("peak",), "cli_plan", "Synthetic background")
    parameters, offsets, slopes, paths, observed, records = [], [], [], [], [], {}
    for row in range(7):
        peak = np.array([25.0 + 3.0 * row, 2223.0 + 0.35 * row, 2.5, 0.3, 0.1])
        b0 = 0.0 if zero_background else -1.0 + 0.35 * row
        b1 = 0.0 if zero_background else -0.06 + 0.02 * row
        y = composite_pseudo_voigt(x, peak, family=CHOICE.family, component_count=1)
        y = y + b0 + b1 * (x - x0)
        voltage = -0.6 + 0.1 * row
        path = f"C:/fixture/background/SPOTA1/row-{row}.asc"
        records[path] = SpectralRecord(
            path, None, voltage, row, "SPOTA1", "A", x.copy(), y.copy(),
            {"is_voltage_applied": True, "voltage_label": f"{voltage} V"},
        )
        parameters.append(peak)
        offsets.append(b0)
        slopes.append(b1)
        paths.append(path)
        observed.append(y)
    candidate = PeakCandidate("peak", 2224.0, 30.0, 5.5, 7, 7, 1.0, (), ())
    inputs = RegionModelInput(
        tuple(paths), tuple(paths), (x,) * 7, tuple(observed),
        tuple(np.ones(81, dtype=bool) for _ in paths),
        tuple(np.ones(81) for _ in paths), tuple(np.zeros(81) for _ in paths),
        (candidate,), freeze_json_mapping({"method": "synthetic"}),
    )
    return region, inputs, records, parameters, np.asarray(offsets), np.asarray(slopes)


def _near_truth_starts(monkeypatch, parameters):
    def initial(self, inputs, index, choice, x, y):
        result = parameters[index].copy()
        result[0] *= 1.01
        result[1] += 0.02
        result[2] *= 1.02
        result[3:] += 0.01
        return result

    monkeypatch.setattr(StagedRegionFitter, "_initial_parameters", initial)


@pytest.mark.parametrize(
    "solver,width,jacobian",
    (("dense_exact", "sigma", "analytic"), ("lsmr", "sigma", "analytic"),
     ("dense_exact", "fwhm", "analytic"), ("dense_exact", "sigma", "numerical")),
)
def test_known_linear_background_recovery_and_nominal_counts(monkeypatch, solver, width, jacobian):
    region, inputs, records, parameters, offsets, slopes = _background_fixture()
    _near_truth_starts(monkeypatch, parameters)
    profile = built_in_acquisition_profile()
    matrix = build_voltage_matrices(region, inputs, records)[0]
    assert matrix.status == "global_eligible"
    initial_vectors = []
    for mode, expected_k in zip(BACKGROUND_MODES, (17, 24, 31), strict=True):
        fitter = StagedRegionFitter(
            region, profile, residual_background=mode, voltage_solver=solver,
            width_parametrization=width, fit_attempts=1, fit_maxfev=1200,
        )
        fitter._voltage_jacobian_mode = jacobian
        results, provenance = fitter.fit_voltage_matrix(matrix, inputs, CHOICE)
        assert all(result.success for result in results)
        diagnostics = fitter._last_voltage_fit_diagnostics
        assert diagnostics["parameter_count"] == expected_k
        assessment, _ = _pooled_global_assessment(
            inputs, region, profile, CHOICE, ((matrix, results, provenance, diagnostics),),
        )
        assert assessment.n_parameters == expected_k
        assert assessment.n_points == 7 * 81
        audit = diagnostics["optimization_audit"]
        initial_vectors.append(audit["rounds"][0]["events"][0]["initial_parameters"])
        if mode == "none":
            assert "residual_background" not in audit
            assert all(result.diagnostics == () and result.peak_prediction is None
                       and result.background_prediction is None for result in results)
        else:
            assert audit["residual_background"] == mode
        chi2 = sum(np.sum(((result.y_roi - result.fitted_y) / result.sigma) ** 2) for result in results)
        neg2logl = chi2 + 7 * 81 * np.log(2.0 * np.pi)
        assert diagnostics["winning_full_grid_chi2"] == pytest.approx(chi2, abs=1e-10)
        assert results[0].neg2_log_likelihood == pytest.approx(neg2logl)
        assert results[0].aic == pytest.approx(neg2logl + 2 * expected_k)
        assert results[0].aicc == pytest.approx(
            neg2logl + 2 * expected_k + 2 * expected_k * (expected_k + 1) / (7 * 81 - expected_k - 1),
        )
        assert results[0].bic == pytest.approx(neg2logl + expected_k * np.log(7 * 81))
        assert results[0].reduced_chi2 == pytest.approx(chi2 / (7 * 81 - expected_k))
        assert assessment.aicc == pytest.approx(results[0].aicc)
        for result in results:
            assert result.rmse == pytest.approx(np.sqrt(np.mean((result.y_roi - result.fitted_y) ** 2)))
            if mode == "constant":
                assert dict(result.diagnostics)["background_b1_per_cm1"] is None
        if mode != "linear":
            continue
        truth_by_path = dict(zip(inputs.filepaths, parameters, strict=True))
        background_by_path = dict(zip(inputs.filepaths, zip(offsets, slopes, strict=True), strict=True))
        for result in results:
            truth = truth_by_path[result.filepath]
            assert abs(result.components[0].center_cm1 - truth[1]) < 0.01
            assert abs(result.components[0].height / truth[0] - 1.0) < 0.001
            background = dict(result.diagnostics)
            assert background["residual_background_mode"] == "linear"
            assert background["background_x0_cm1"] == pytest.approx(sum(BOUNDS) / 2.0)
            b0, b1 = background_by_path[result.filepath]
            endpoints = np.asarray(BOUNDS) - background["background_x0_cm1"]
            recovered = background["background_b0"] + background["background_b1_per_cm1"] * endpoints
            np.testing.assert_allclose(recovered, b0 + b1 * endpoints, rtol=0.0, atol=0.01)
            np.testing.assert_allclose(result.fitted_y, result.peak_prediction + result.background_prediction)
            np.testing.assert_allclose(result.background_prediction,
                                       background["background_b0"] + background["background_b1_per_cm1"]
                                       * (result.x_roi - background["background_x0_cm1"]))
            fitted_peak = result.components[0]
            np.testing.assert_allclose(
                result.peak_prediction,
                composite_pseudo_voigt(
                    result.x_roi, np.array([fitted_peak.height, fitted_peak.center_cm1,
                                            fitted_peak.sigma_cm1, fitted_peak.eta, fitted_peak.asymmetry]),
                    family=CHOICE.family, component_count=1,
                ),
            )
    assert initial_vectors[0] == initial_vectors[1] == initial_vectors[2]


@pytest.mark.parametrize("mode", ("constant", "linear"))
def test_zero_background_preserves_centers_and_recovers_zero(monkeypatch, mode):
    region, inputs, records, parameters, _, _ = _background_fixture(zero_background=True)
    _near_truth_starts(monkeypatch, parameters)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    results_by_mode = {}
    for current_mode in ("none", mode):
        fitter = StagedRegionFitter(
            region, built_in_acquisition_profile(), residual_background=current_mode,
            voltage_solver="dense_exact", fit_attempts=1, fit_maxfev=1200,
        )
        results_by_mode[current_mode], _ = fitter.fit_voltage_matrix(matrix, inputs, CHOICE)
    for original, profiled in zip(results_by_mode["none"], results_by_mode[mode], strict=True):
        assert original.success and profiled.success
        assert abs(profiled.components[0].center_cm1 - original.components[0].center_cm1) < 1e-3
        background = dict(profiled.diagnostics)
        assert abs(background["background_b0"]) < 1e-6
        if mode == "linear":
            assert abs(background["background_b1_per_cm1"]) < 1e-6
        else:
            assert background["background_b1_per_cm1"] is None
        assert np.max(np.abs(profiled.background_prediction)) < 1e-6


@pytest.mark.parametrize("analytic", (False, True))
def test_none_evaluator_is_array_identical_and_never_projects(monkeypatch, analytic):
    region, inputs, _, vector = _fixture(count=2, family="asymmetric_pseudo_voigt", variable_grids=True)
    arrays = [list(value[mask] for value, mask in zip(values, inputs.fit_masks, strict=True))
              for values in (inputs.x_values, inputs.corrected_y_values, inputs.sigma_values)]
    choice = ModelChoice("asymmetric_pseudo_voigt", 2)

    def forbidden(*args, **kwargs):
        raise AssertionError("none must not construct a basis or call projection")

    for name in ("build_background_basis", "project_residual", "project_jacobian"):
        monkeypatch.setattr(fitters, name, forbidden)
    original = _VoltageFitEvaluation(*arrays, choice, analytic=analytic)
    explicit_none = _VoltageFitEvaluation(
        *arrays, choice, analytic=analytic, residual_background="none", bounds=region.bounds_cm1,
    )
    assert np.array_equal(original.residuals(vector), explicit_none.residuals(vector))
    assert original.background_bases == explicit_none.background_bases == ()
    if analytic:
        previous = original.jacobian(vector)
        current = explicit_none.jacobian(vector)
        assert np.array_equal(previous.data, current.data)
        assert np.array_equal(previous.indices, current.indices)
        assert np.array_equal(previous.indptr, current.indptr)


@pytest.mark.parametrize("mode", ("constant", "linear"))
def test_projected_evaluator_matches_independent_lstsq_and_finite_differences(mode):
    region, inputs, _, vector = _fixture(count=2, family="asymmetric_pseudo_voigt", variable_grids=True)
    arrays = [list(value[mask] for value, mask in zip(values, inputs.fit_masks, strict=True))
              for values in (inputs.x_values, inputs.corrected_y_values, inputs.sigma_values)]
    arrays[2] = [sigma * np.linspace(0.8, 1.2, sigma.size) for sigma in arrays[2]]
    choice = ModelChoice("asymmetric_pseudo_voigt", 2)
    original = _VoltageFitEvaluation(*arrays, choice, analytic=True)
    profiled = _VoltageFitEvaluation(
        *arrays, choice, analytic=True, residual_background=mode, bounds=region.bounds_cm1,
    )
    numerical = _VoltageFitEvaluation(
        *arrays, choice, analytic=False, residual_background=mode, bounds=region.bounds_cm1,
    )
    unprojected = original.residuals(vector)
    jacobian = profiled.jacobian(vector)
    assert isinstance(jacobian, csr_matrix)
    assert np.array_equal(jacobian.indices, original.jacobian(vector).indices)
    assert np.array_equal(jacobian.indptr, original.jacobian(vector).indptr)
    offset = 0
    for x, sigma in zip(arrays[0], arrays[2], strict=True):
        rows = slice(offset, offset + x.size)
        design = np.ones((x.size, 1 if mode == "constant" else 2))
        if mode == "linear":
            design[:, 1] = (x - sum(region.bounds_cm1) / 2.0) / (np.ptp(region.bounds_cm1) / 2.0)
        weighted = design / sigma[:, None]
        beta = np.linalg.lstsq(weighted, -unprojected[rows], rcond=None)[0]
        residual = unprojected[rows] + weighted @ beta
        np.testing.assert_allclose(profiled.residuals(vector)[rows], residual, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(weighted.T @ residual, 0.0, atol=1e-10)
        peak_jacobian = original.jacobian(vector)[rows].toarray()
        expected = peak_jacobian - weighted @ np.linalg.lstsq(weighted, peak_jacobian, rcond=None)[0]
        np.testing.assert_allclose(jacobian[rows].toarray(), expected, rtol=1e-8, atol=1e-10)
        offset += x.size
    np.testing.assert_allclose(profiled.residuals(vector), numerical.residuals(vector), rtol=1e-13, atol=2e-13)
    for step in (1e-5, 2e-5):
        reference = approx_derivative(numerical.residuals, vector, method="3-point", abs_step=step)
        assert np.linalg.norm(jacobian.toarray() - reference) / np.linalg.norm(reference) < 1e-5


def test_background_option_validation_and_default_digest():
    region, inputs, records, _, _, _ = _background_fixture()
    profile = built_in_acquisition_profile()
    with pytest.raises(ValueError, match="residual_background must be one of"):
        StagedRegionFitter(region, profile, residual_background="unknown")
    options = dict(random_seed=0, fit_attempts=1, fit_tolerance=1e-12, fit_maxfev=1200)
    _, _, default = build_region_assessment_scope(region, inputs, profile, records, **options)
    digests = [
        build_region_assessment_scope(region, inputs, profile, records,
                                      residual_background=mode, **options)[2]
        for mode in BACKGROUND_MODES
    ]
    assert default == digests[0]
    assert len(set(digests)) == 3
