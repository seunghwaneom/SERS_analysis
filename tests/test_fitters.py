from __future__ import annotations

import inspect
import hashlib
import itertools
import json
import os
import struct
import unicodedata
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import curve_fit
from scipy.sparse import csr_matrix

from sers_core.config import acquisition_profile_sha256, built_in_acquisition_profile
from sers_core.fitters import (
    LEGACY_FIT_POLICY,
    RegionModelInput,
    StagedRegionFitter,
    _alternative_evidence,
    _component_fwhm_cm1,
    _compute_fit_metrics,
    _count_unresolved_residual_peaks,
    _fit_content_seed,
    _global_voltage_center_covariance_values,
    _global_voltage_record_covariances,
    _order_free_sum,
    _pooled_global_assessment,
    assess_model_eligibility,
    build_voltage_matrices,
    estimated_noise_information_criteria,
)
from sers_core.models import component_parameter_names, composite_pseudo_voigt, pseudo_voigt
from sers_core.types import (
    VoltageMatrixExclusion,
    ModelChoice,
    PeakCandidate,
    PeakObservation,
    SelectedRegion,
    SpectralRecord,
    freeze_json_mapping,
)


def test_generic_parameter_order_covers_one_and_two_components() -> None:
    assert component_parameter_names("pseudo_voigt", 1) == (
        "component_0.height",
        "component_0.center_cm1",
        "component_0.sigma_cm1",
        "component_0.eta",
    )
    assert len(component_parameter_names("asymmetric_pseudo_voigt", 2)) == 10


def test_generic_composite_matches_explicit_component_sum() -> None:
    x = np.linspace(2200.0, 2260.0, 301)
    parameters = np.asarray([100.0, 2220.0, 2.0, 0.4, 70.0, 2240.0, 2.5, 0.6])
    actual = composite_pseudo_voigt(x, parameters, family="pseudo_voigt", component_count=2)
    expected = pseudo_voigt(x, *parameters[:4]) + pseudo_voigt(x, *parameters[4:])
    np.testing.assert_allclose(actual, expected)


def test_estimated_noise_information_criteria_use_declared_parameter_count() -> None:
    y = np.asarray([1.0, 2.0, 3.0, 4.0])
    prediction = np.asarray([1.1, 1.9, 3.1, 3.9])
    sigma = np.full(4, 0.2)
    neg2, aic, aicc, bic = estimated_noise_information_criteria(
        y, prediction, sigma, 2
    )
    assert np.isfinite(neg2)
    assert aic == neg2 + 4.0
    assert np.isfinite(aicc)
    assert np.isfinite(bic)


def test_region_fitter_accepts_explicit_model_choice() -> None:
    assert "choice" in inspect.signature(StagedRegionFitter.fit).parameters


def _global_voltage_input(
    *,
    points: int = 181,
) -> tuple[
    SelectedRegion,
    RegionModelInput,
    dict[str, SpectralRecord],
]:
    region = SelectedRegion(
        region_id="region-global",
        bounds_cm1=(2200.0, 2265.0),
        candidate_ids=("candidate-left", "candidate-right"),
        selection_origin="cli_plan",
        rationale="Synthetic overlapped two-peak voltage set.",
    )
    x = np.linspace(*region.bounds_cm1, points)
    voltages = (-0.4, 0.0, 0.4)
    x_values: list[np.ndarray] = []
    y_values: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    sigmas: list[np.ndarray] = []
    baselines: list[np.ndarray] = []
    filepaths: list[str] = []
    records_by_id: dict[str, SpectralRecord] = {}
    for voltage in voltages:
        left = pseudo_voigt(x, 24.0 + 2.0 * voltage, 2220.0 + 1.2 * voltage, 2.2, 0.45)
        right = pseudo_voigt(x, 31.0 - 3.0 * voltage, 2240.0 - 0.8 * voltage, 2.8, 0.55)
        y = left + right + 0.02 * np.sin(x / 3.0)
        x_values.append(x.copy())
        y_values.append(y)
        masks.append(np.ones_like(x, dtype=bool))
        sigmas.append(np.full_like(x, 0.08))
        baselines.append(np.zeros_like(x))
        filepath = f"C:/synthetic/global-voltage/sample-{voltage:+.1f}V.asc"
        filepaths.append(filepath)
        records_by_id[filepath] = SpectralRecord(
            filepath=filepath,
            datetime=None,
            voltage=voltage,
            suffix=0,
            spot_folder="global-voltage",
            spot_letter=None,
            wavenumbers=x.copy(),
            intensities=y.copy(),
            metadata={
                "is_voltage_applied": True,
                "voltage_label": f"{voltage:+.1f} V",
            },
        )
    candidates = (
        PeakCandidate(
            candidate_id="candidate-left",
            center_cm1=2220.0,
            prominence=24.0,
            width_cm1=4.8,
            support_record_count=3,
            total_record_count=3,
            support_fraction=1.0,
            observations=(),
            flags=(),
        ),
        PeakCandidate(
            candidate_id="candidate-right",
            center_cm1=2240.0,
            prominence=31.0,
            width_cm1=5.9,
            support_record_count=3,
            total_record_count=3,
            support_fraction=1.0,
            observations=(),
            flags=(),
        ),
    )
    return (
        region,
        RegionModelInput(
            record_ids=tuple(filepaths),
            filepaths=tuple(filepaths),
            x_values=tuple(x_values),
            corrected_y_values=tuple(y_values),
            fit_masks=tuple(masks),
            sigma_values=tuple(sigmas),
            baseline_values=tuple(baselines),
            selected_candidates=candidates,
            baseline_provenance=freeze_json_mapping({"method": "synthetic"}),
        ),
        records_by_id,
    )


def test_reduced_chi_square_requires_independent_noise() -> None:
    y = np.asarray([0.0, 2.0, -1.0, 4.0, 1.0])
    prediction = np.zeros_like(y)
    assert _compute_fit_metrics(y, prediction, n_params=1)[2] is None
    assert _compute_fit_metrics(y * 100.0, prediction, n_params=1)[2] is None
    sigma = np.full_like(y, 2.0)
    assert _compute_fit_metrics(y, prediction, sigma, n_params=1)[2] == pytest.approx(
        np.sum((y / sigma) ** 2) / 4.0
    )


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
def test_optimizer_sigma_bounds_enclose_profile_fwhm_shapes(family: str) -> None:
    region, _, _ = _global_voltage_input()
    profile = built_in_acquisition_profile()
    profile = replace(
        profile,
        discovery=replace(profile.discovery, minimum_width_cm1=3.0, maximum_width_cm1=12.0),
    )
    fitter = StagedRegionFitter(region, profile)
    lower, upper = fitter._bounds(ModelChoice(family, 1))
    asymmetries = (None,) if family == "pseudo_voigt" else (-0.85, -0.4, 0.0, 0.4, 0.85)
    factors = [
        _component_fwhm_cm1(1.0, eta, asymmetry)
        for eta in (0.0, 0.3, 1.0)
        for asymmetry in asymmetries
    ]
    for factor in factors:
        assert lower[2] <= 3.0 / factor + 1e-12
        assert upper[2] >= 12.0 / factor - 1e-12
    assert lower[2] * max(factors) == pytest.approx(3.0)
    assert upper[2] * min(factors) == pytest.approx(12.0)


@pytest.mark.parametrize("voltage_sets", (False, True))
def test_profile_without_maximum_width_keeps_fits_finite(voltage_sets: bool) -> None:
    region, inputs, records = _global_voltage_input()
    profile = built_in_acquisition_profile()
    profile = replace(
        profile, discovery=replace(profile.discovery, maximum_width_cm1=None)
    )
    fitter = StagedRegionFitter(region, profile, fit_attempts=1)
    choice = ModelChoice("pseudo_voigt", 2)
    assert np.isposinf(fitter._bounds(choice)[1][2])
    results = (
        fitter.fit_voltage_sets(inputs, choice, records)
        if voltage_sets else fitter.fit(inputs, choice)
    )
    assert all(result.success for result in results)
    for result in results:
        np.testing.assert_allclose(
            result.fitted_y, result.y_roi, atol=0.03, rtol=0.0,
        )


@pytest.mark.parametrize("invalid_covariance", (np.inf, np.nan))
def test_record_fit_keeps_finite_solution_without_optimizer_covariance(invalid_covariance: float) -> None:
    region, inputs, _ = _global_voltage_input()
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=1)

    def fit_without_covariance(*args, **kwargs):
        parameters, covariance = curve_fit(*args, **kwargs)
        # Numerical optimizers may return valid parameters without estimable
        # uncertainty. Inject that external failure after a real converged fit.
        covariance[:] = invalid_covariance
        return parameters, covariance

    with patch("sers_core.fitters.curve_fit", fit_without_covariance):
        detail = fitter._fit_record(
            inputs, 0, ModelChoice("pseudo_voigt", 2), cancel_check=None,
        )
    assert detail.result.success
    assert detail.result.covariance is None
    assert "covariance_unavailable" in detail.result.warnings
    assert all(not component.standard_errors for component in detail.result.components)


@pytest.mark.parametrize("only_budget", (False, True))
def test_independent_budget_limited_native_vector_is_retained_in_final_routing(only_budget: bool) -> None:
    region, inputs, records = _global_voltage_input()
    # Individual-only row in the final fit_voltage_sets routing.
    for record in records.values():
        record.metadata["is_voltage_applied"] = False
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=2)
    calls = 0
    converged_chi2 = {}

    def budget_limited(model, x, y, **options):
        nonlocal calls
        calls += 1
        candidate = np.asarray(options["p0"], dtype=float).copy()
        if calls % 2 == 1 and not only_budget:
            candidate[0] *= 0.5
            prediction = model(x, *candidate)
            converged_chi2[str(calls // 2)] = float(np.sum(((y - prediction) / options["sigma"]) ** 2))
            return candidate, np.eye(candidate.size)
        model(x, *candidate)
        raise RuntimeError("maximum evaluations exceeded")

    with patch("sers_core.fitters.curve_fit", budget_limited):
        results = fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)
    assert calls == len(inputs.record_ids) * 2
    assert all(result.success and result.fit_strategy == "individual" for result in results)
    assert all("budget_limited_best_finite" in result.warnings for result in results)
    for result in results:
        expected_chi2 = float(np.sum(((result.y_roi - result.fitted_y) / result.sigma) ** 2))
        assert result.reduced_chi2 == pytest.approx(expected_chi2 / (result.y_roi.size - len(result.parameter_order)))
        assert all(np.isfinite(component.center_cm1) for component in result.components)
    if not only_budget:
        assert all(float(np.sum(((item.y_roi - item.fitted_y) / item.sigma) ** 2)) <
                   converged_chi2[str(index)] for index, item in enumerate(results))


def test_no_finite_independent_attempt_fails_in_assessment_and_final_routing() -> None:
    from sers_core.fitters import assess_region_models

    region, inputs, records = _global_voltage_input()
    for record in records.values():
        record.metadata["is_voltage_applied"] = False

    def no_iterate(*args, **kwargs):
        raise RuntimeError("no finite iterate")

    with patch("sers_core.fitters.curve_fit", no_iterate):
        recommendation = assess_region_models(
            inputs, region, built_in_acquisition_profile(), fit_attempts=2,
        )
        final = StagedRegionFitter(
            region, built_in_acquisition_profile(), fit_attempts=2,
        ).fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)
    assert recommendation.status == "fit_failed"
    assert recommendation.recommendation is None
    assert all(not item.success and item.fit_strategy == "individual" for item in final)


def test_unresolved_features_include_both_residual_polarities() -> None:
    x = np.linspace(-30.0, 30.0, 601)
    feature = np.maximum(1.0 - np.abs((x + 12.0) / 3.0), 0.0) ** 2
    trough = np.maximum(1.0 - np.abs((x - 12.0) / 3.0), 0.0) ** 2
    profile = built_in_acquisition_profile()
    assert _count_unresolved_residual_peaks(x, feature, profile) == 1
    assert _count_unresolved_residual_peaks(x, -feature, profile) == 1
    assert _count_unresolved_residual_peaks(x, feature - trough, profile) == 2


def test_region_fitter_fits_voltage_set_with_shared_shape_parameters() -> None:
    region, inputs, records_by_id = _global_voltage_input()
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=3,
        fit_maxfev=20000,
        random_seed=7,
    )

    results = fitter.fit_voltage_sets(
        inputs,
        ModelChoice("pseudo_voigt", 2),
        records_by_id,
    )

    assert len(results) == 3
    assert all(result.success for result in results)
    assert {result.fit_strategy for result in results} == {"global_voltage_set"}
    global_fit_ids = {result.global_fit_id for result in results}
    assert len(global_fit_ids) == 1
    assert global_fit_ids == {matrix.matrix_id for matrix in fitter.last_voltage_matrices}
    assert all(identifier is not None and len(identifier) == 64 for identifier in global_fit_ids)
    assert all(result.parameter_order == component_parameter_names("pseudo_voigt", 2) for result in results)
    assert all(result.covariance.shape == (len(result.parameter_order),) * 2 for result in results)
    assert len({result.global_shared_parameters for result in results}) == 1
    left_sigmas = [result.components[0].sigma_cm1 for result in results]
    right_sigmas = [result.components[1].sigma_cm1 for result in results]
    assert max(left_sigmas) - min(left_sigmas) < 1e-10
    assert max(right_sigmas) - min(right_sigmas) < 1e-10
    np.testing.assert_allclose(
        [result.components[0].center_cm1 for result in results],
        [2219.52, 2220.0, 2220.48],
        atol=0.12,
    )
    np.testing.assert_allclose(
        [result.components[1].center_cm1 for result in results],
        [2240.32, 2240.0, 2239.68],
        atol=0.12,
    )


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
def test_normalized_broad_peak_sparse_fit_reaches_dense_chi_square_minimum(family: str) -> None:
    """Prevent early sparse-solver success with biased voltage-dependent centers."""
    from scipy.optimize import least_squares

    region, inputs, records = _global_voltage_input()
    region = replace(region, candidate_ids=("candidate-left",))
    observed = tuple(
        pseudo_voigt(x, 0.24 + 0.02 * index, 2220.0 + 2.0 * (index - 1),
                     8.0 + 0.8 * index, 0.4)
        + 0.002 * np.sin(x / 2.0 + index)
        for index, x in enumerate(inputs.x_values)
    )
    inputs = replace(
        inputs,
        corrected_y_values=observed,
        selected_candidates=inputs.selected_candidates[:1],
        sigma_values=tuple(np.full_like(x, 0.003) for x in inputs.x_values),
    )
    choice = ModelChoice(family, 1)
    options = dict(fit_attempts=2, fit_maxfev=1200, fit_tolerance=1e-8, random_seed=7)
    actual = StagedRegionFitter(region, built_in_acquisition_profile(), **options).fit_voltage_sets(inputs, choice, records)

    def dense_reference(function, initial, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.pop("jac_sparsity", None)
        kwargs.pop("tr_options", None)
        jacobian = kwargs.get("jac")
        if callable(jacobian):
            kwargs["jac"] = lambda parameters: jacobian(parameters).toarray()
        kwargs["x_scale"] = "jac"
        return least_squares(function, initial, **kwargs)

    with patch("sers_core.fitters.least_squares", dense_reference):
        reference = StagedRegionFitter(region, built_in_acquisition_profile(), **options).fit_voltage_sets(inputs, choice, records)

    assert all(result.success for result in actual + reference)
    actual_chi2 = sum(np.sum(((result.y_roi - result.fitted_y) / result.sigma) ** 2) for result in actual)
    reference_chi2 = sum(np.sum(((result.y_roi - result.fitted_y) / result.sigma) ** 2) for result in reference)
    np.testing.assert_allclose(actual_chi2, reference_chi2, rtol=1e-6)
    np.testing.assert_allclose(
        [result.components[0].center_cm1 for result in actual],
        [result.components[0].center_cm1 for result in reference],
        rtol=0.0,
        atol=1e-3,
    )
    assert all(result.covariance is not None and np.all(np.isfinite(result.covariance)) for result in actual)


def test_final_five_matrix_fit_uses_one_complete_region_input_digest() -> None:
    region, inputs, originals = _global_voltage_input()
    record_ids = []
    records = {}
    for spot in "ABCDE":
        for record_id, record in originals.items():
            copied_id = record_id.replace("global-voltage/", f"global-voltage/{spot}/")
            record_ids.append(copied_id)
            records[copied_id] = replace(record, filepath=copied_id, spot_folder=spot, spot_letter=spot)
    inputs = replace(
        inputs,
        record_ids=tuple(record_ids), filepaths=tuple(record_ids),
        x_values=inputs.x_values * 5,
        corrected_y_values=inputs.corrected_y_values * 5,
        fit_masks=inputs.fit_masks * 5,
        sigma_values=inputs.sigma_values * 5,
        baseline_values=inputs.baseline_values * 5,
    )
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=1)
    results = fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)
    assert len(results) == 15 and all(result.success for result in results)
    assert len(fitter.last_voltage_matrices) == len(fitter.last_matrix_fit_provenance) == 5
    expected = _independent_assessment_digest(region, inputs, fitter.last_voltage_matrices, fitter)
    assert {item.assessment_input_sha256 for item in fitter.last_matrix_fit_provenance} == {expected}
    assert {item.matrix_id for item in fitter.last_matrix_fit_provenance} == {item.matrix_id for item in fitter.last_voltage_matrices}


def test_voltage_set_fitter_preserves_full_native_grid_fit_arrays() -> None:
    region, inputs, records_by_id = _global_voltage_input(points=5001)
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=1,
        fit_maxfev=20000,
        random_seed=7,
    )

    def finite_solution(residuals, candidate, **_kwargs):  # type: ignore[no-untyped-def]
        values = residuals(candidate)
        return SimpleNamespace(
            success=True,
            x=np.asarray(candidate, dtype=float),
            jac=np.eye(len(candidate), dtype=float),
            cost=float(np.sum(values**2) / 2.0),
            message="captured",
        )

    with patch("sers_core.fitters.least_squares", finite_solution):
        results = fitter.fit_voltage_sets(
            inputs,
            ModelChoice("pseudo_voigt", 2),
            records_by_id,
        )

    assert len(results) == 3
    assert all(result.success for result in results)
    assert all(result.fit_strategy == "global_voltage_set" for result in results)
    for result, x, y in zip(
        results, inputs.x_values, inputs.corrected_y_values, strict=True
    ):
        np.testing.assert_array_equal(result.x_roi, x)
        np.testing.assert_array_equal(result.y_roi, y)
        assert result.fitted_y is not None and result.fitted_y.shape == x.shape


def test_large_voltage_covariance_uses_block_structure_without_dense_global_inverse() -> None:
    rng = np.random.default_rng(19)
    record_count = 12
    local_size = 4
    shared_size = 4
    residual_sizes = (9,) * record_count
    total_parameters = record_count * local_size + shared_size
    jacobian = np.zeros((sum(residual_sizes), total_parameters), dtype=float)
    row_offset = 0
    for record_offset, residual_size in enumerate(residual_sizes):
        jacobian[
            row_offset : row_offset + residual_size,
            record_offset * local_size : (record_offset + 1) * local_size,
        ] = rng.normal(size=(residual_size, local_size))
        jacobian[row_offset : row_offset + residual_size, -shared_size:] = rng.normal(
            size=(residual_size, shared_size)
        )
        row_offset += residual_size
    expected_global = np.linalg.pinv(jacobian.T @ jacobian)

    with patch("sers_core.fitters.np.linalg.pinv", side_effect=AssertionError):
        actual = _global_voltage_record_covariances(
            csr_matrix(jacobian),
            residual_sizes,
            local_size=local_size,
            shared_size=shared_size,
            component_count=2,
        )

    assert all(np.all(np.isfinite(covariance)) for covariance in actual)
    for record_offset, covariance in enumerate(actual):
        local_offset = record_offset * local_size
        indices = np.asarray(
            [
                local_offset,
                local_offset + 1,
                total_parameters - shared_size,
                total_parameters - shared_size + 1,
                local_offset + 2,
                local_offset + 3,
                total_parameters - shared_size + 2,
                total_parameters - shared_size + 3,
            ]
        )
        np.testing.assert_allclose(
            covariance,
            expected_global[np.ix_(indices, indices)],
            rtol=1e-10,
            atol=1e-11,
        )


def test_rank_deficient_large_voltage_covariance_has_nan_uncertainty() -> None:
    residual_sizes = (9,) * 12
    local_size = 4
    shared_size = 4
    total_parameters = len(residual_sizes) * local_size + shared_size
    jacobian = np.zeros((sum(residual_sizes), total_parameters), dtype=float)
    for record_offset, residual_size in enumerate(residual_sizes):
        row_start = record_offset * residual_size
        local_start = record_offset * local_size
        jacobian[row_start : row_start + residual_size, local_start : local_start + 3] = np.eye(
            residual_size,
            3,
        )
        jacobian[row_start : row_start + residual_size, -shared_size:] = np.eye(
            residual_size,
            shared_size,
        )

    covariances = _global_voltage_record_covariances(
        csr_matrix(jacobian),
        residual_sizes,
        local_size=local_size,
        shared_size=shared_size,
        component_count=2,
    )

    assert all(np.all(np.isnan(covariance)) for covariance in covariances)


def test_voltage_set_fitter_keeps_ocv_record_individual() -> None:
    region, inputs, records_by_id = _global_voltage_input()
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=3,
        fit_maxfev=20000,
        random_seed=7,
    )

    records_by_id[inputs.record_ids[1]].metadata["is_voltage_applied"] = False
    results = fitter.fit_voltage_sets(
        inputs,
        ModelChoice("pseudo_voigt", 2),
        records_by_id,
    )

    assert results[1].success
    assert results[1].fit_strategy == "individual"
    assert results[1].global_fit_id is None
    assert results[0].fit_strategy == "global_voltage_set"
    assert results[2].fit_strategy == "global_voltage_set"
    assert results[0].global_fit_id == results[2].global_fit_id


def test_model_assessment_fit_remains_recordwise() -> None:
    region, inputs, _records_by_id = _global_voltage_input()
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=3,
        fit_maxfev=20000,
        random_seed=7,
    )

    results, details = fitter._fit_choice(
        inputs,
        ModelChoice("pseudo_voigt", 2),
        cancel_check=None,
    )
    evidence = _alternative_evidence(inputs, ModelChoice("pseudo_voigt", 2), details)

    assert {result.fit_strategy for result in results} == {"individual"}
    assert evidence.n_parameters == 24


def _relocated(
    region: SelectedRegion,
    inputs: RegionModelInput,
    records_by_id: dict[str, SpectralRecord],
    *,
    old_root: str,
    new_root: str,
    region_id: str,
) -> tuple[SelectedRegion, RegionModelInput, dict[str, SpectralRecord]]:
    def move(path: str) -> str:
        assert path.startswith(old_root)
        return new_root + path[len(old_root):]

    return (
        replace(region, region_id=region_id),
        replace(
            inputs,
            record_ids=tuple(move(item) for item in inputs.record_ids),
            filepaths=tuple(move(item) for item in inputs.filepaths),
        ),
        {
            move(key): replace(record, filepath=move(record.filepath))
            for key, record in records_by_id.items()
        },
    )


def test_fit_starts_ignore_record_paths_and_region_ordinal() -> None:
    """Byte-identical spectra copied to another folder and region number fit identically."""
    region, inputs, records_by_id = _global_voltage_input()
    moved = _relocated(
        region,
        inputs,
        records_by_id,
        old_root="C:/synthetic/",
        new_root="E:/copied elsewhere/synthetic/",
        region_id="region-5",
    )
    choice = ModelChoice("pseudo_voigt", 2)
    runs = []
    for selected, model_input, records in ((region, inputs, records_by_id), moved):
        fitter = StagedRegionFitter(
            selected,
            built_in_acquisition_profile(),
            fit_attempts=3,
            fit_maxfev=20000,
            random_seed=7,
        )
        record_seeds = [
            fitter._record_seed(model_input, index, choice)
            for index in range(len(model_input.record_ids))
        ]
        record_fits, _details = fitter._fit_choice(model_input, choice, cancel_check=None)
        assert fitter._last_record_fit_audit["rng"]["seed"] in record_seeds
        voltage_fits = fitter.fit_voltage_sets(model_input, choice, records)
        voltage_seed = fitter._last_voltage_fit_diagnostics["optimization_audit"]["rng"]["seed"]
        runs.append((record_seeds, list(record_fits) + list(voltage_fits), voltage_seed))

    (seeds_a, fits_a, voltage_seed_a), (seeds_b, fits_b, voltage_seed_b) = runs
    assert seeds_a == seeds_b
    assert voltage_seed_a == voltage_seed_b
    for left, right in zip(fits_a, fits_b, strict=True):
        assert left.filepath != right.filepath
        assert [component.center_cm1 for component in left.components] == [
            component.center_cm1 for component in right.components
        ]
        np.testing.assert_array_equal(left.covariance, right.covariance)
        np.testing.assert_array_equal(left.fitted_y, right.fitted_y)
        assert left.aicc == right.aicc


def test_fit_seed_follows_fitted_content_and_settings_only() -> None:
    region, inputs, _records_by_id = _global_voltage_input()
    choice = ModelChoice("pseudo_voigt", 2)

    def seed(
        selected: SelectedRegion = region,
        model_input: RegionModelInput = inputs,
        random_seed: int = 7,
        model: ModelChoice = choice,
    ) -> int:
        fitter = StagedRegionFitter(selected, built_in_acquisition_profile(), random_seed=random_seed)
        return fitter._record_seed(model_input, 0, model)

    base = seed()
    nudged = list(inputs.corrected_y_values)
    nudged[0] = nudged[0] + 1e-9
    assert seed(model_input=replace(inputs, corrected_y_values=tuple(nudged))) != base
    assert seed(random_seed=8) != base
    assert seed(selected=replace(region, bounds_cm1=(2200.0, 2264.0))) != base
    assert seed(model=ModelChoice("asymmetric_pseudo_voigt", 2)) != base
    assert seed(selected=replace(region, region_id="region-9")) == base

    masks = list(inputs.fit_masks)
    masks[0] = masks[0].copy()
    masks[0][:10] = False
    masked = replace(inputs, fit_masks=tuple(masks))
    outside = list(masked.corrected_y_values)
    outside[0] = outside[0].copy()
    outside[0][:10] += 5.0
    assert seed(model_input=replace(masked, corrected_y_values=tuple(outside))) == seed(model_input=masked)
    assert seed(model_input=masked) != base

    def voltage_seed(model_input: RegionModelInput, indices: tuple[int, ...] = (0, 1, 2)) -> int:
        return _fit_content_seed(
            7, region.bounds_cm1, "pseudo_voigt", 2, model_input, indices, scope="voltage_set"
        )

    nudged_last = list(inputs.corrected_y_values)
    nudged_last[2] = nudged_last[2] + 1e-9
    assert voltage_seed(replace(inputs, corrected_y_values=tuple(nudged_last))) != voltage_seed(inputs)
    assert voltage_seed(inputs, (0,)) != base


def test_legacy_policy_keeps_archived_path_keyed_seeds() -> None:
    region, inputs, _records_by_id = _global_voltage_input()
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), random_seed=7, policy=LEGACY_FIT_POLICY
    )
    payload = "\0".join(("7", region.region_id, inputs.filepaths[0], "pseudo_voigt", "2"))
    expected = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "little")
    assert fitter._record_seed(inputs, 0, ModelChoice("pseudo_voigt", 2)) == expected


def _equal_centre_tie_input(
    narrow_id: str,
    broad_id: str,
) -> tuple[SelectedRegion, RegionModelInput, dict[str, SpectralRecord]]:
    """Two region candidates whose centre, prominence and support tie exactly."""
    region, inputs, records_by_id = _global_voltage_input()
    voltages = (-0.4, 0.0, 0.4)
    x = inputs.x_values[0]

    def candidate(candidate_id: str, width: float, offset: float) -> PeakCandidate:
        return PeakCandidate(
            candidate_id=candidate_id,
            center_cm1=2230.0,
            prominence=30.0,
            width_cm1=width,
            support_record_count=3,
            total_record_count=3,
            support_fraction=1.0,
            observations=tuple(
                PeakObservation(
                    record_id, 300 + index, 2230.0 + 0.9 * voltage + offset,
                    30.0, width, None, None, None,
                )
                for index, (record_id, voltage) in enumerate(
                    zip(inputs.record_ids, voltages, strict=True)
                )
            ),
        )

    return (
        replace(region, candidate_ids=(narrow_id, broad_id)),
        replace(
            inputs,
            corrected_y_values=tuple(
                pseudo_voigt(x, 30.0 + 2.0 * voltage, 2230.0 + 0.9 * voltage, 2.6, 0.5)
                + 0.02 * np.sin(x / 3.0)
                for voltage in voltages
            ),
            selected_candidates=(
                candidate(narrow_id, 4.0, -0.3),
                candidate(broad_id, 8.0, 0.3),
            ),
        ),
        records_by_id,
    )


def test_equal_centre_candidates_fit_identically_when_candidate_ids_swap() -> None:
    """Path-bearing candidate ids only break ties after candidate content does."""
    choice = ModelChoice("pseudo_voigt", 1)
    runs = []
    for narrow_id, broad_id in (("peak-1a", "peak-9b"), ("peak-9a", "peak-1b")):
        region, inputs, records = _equal_centre_tie_input(narrow_id, broad_id)
        content = {narrow_id: "narrow", broad_id: "broad"}
        fitter = StagedRegionFitter(
            region,
            built_in_acquisition_profile(),
            fit_attempts=3,
            fit_maxfev=20000,
            random_seed=7,
        )
        selected = [content[item.candidate_id] for item in fitter._selected_candidates(inputs)]
        starts = [
            fitter._seed_components(
                inputs, index, choice, inputs.x_values[index], inputs.corrected_y_values[index]
            )
            for index in range(len(inputs.record_ids))
        ]
        associated = [
            content.get(item)
            for item in fitter._associate_candidates((2230.0,), inputs)
        ]
        record_fits, _details = fitter._fit_choice(inputs, choice, cancel_check=None)
        voltage_fits = fitter.fit_voltage_sets(inputs, choice, records)
        fits = [
            (
                [
                    (content.get(component.candidate_id), component.center_cm1, component.fwhm_cm1)
                    for component in fit.components
                ],
                fit.aicc,
                fit.fitted_y,
            )
            for fit in (*record_fits, *voltage_fits)
        ]
        runs.append((selected, starts, associated, fits))

    (selected_a, starts_a, associated_a, fits_a), (selected_b, starts_b, associated_b, fits_b) = runs
    assert selected_a == selected_b
    assert starts_a == starts_b
    assert associated_a == associated_b
    for left, right in zip(fits_a, fits_b, strict=True):
        assert left[0] == right[0]
        assert left[1] == right[1]
        np.testing.assert_array_equal(left[2], right[2])


def _single_voltage_input(
    scales: tuple[float, ...],
) -> tuple[SelectedRegion, RegionModelInput]:
    """Independent records of very different intensity scales at one voltage."""
    region, inputs, _records_by_id = _global_voltage_input()
    paths = tuple(f"C:/single-voltage/record-{index}.asc" for index in range(len(scales)))

    def take(values: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        return tuple(values[index % len(values)] for index in range(len(scales)))

    return region, replace(
        inputs,
        record_ids=paths,
        filepaths=paths,
        x_values=take(inputs.x_values),
        corrected_y_values=tuple(
            scale * y + np.random.default_rng(index).normal(0.0, 0.05 * scale, y.size)
            for index, (scale, y) in enumerate(zip(scales, take(inputs.corrected_y_values), strict=True))
        ),
        fit_masks=take(inputs.fit_masks),
        sigma_values=tuple(
            scale * sigma for scale, sigma in zip(scales, take(inputs.sigma_values), strict=True)
        ),
        baseline_values=take(inputs.baseline_values),
    )


def _reordered(
    inputs: RegionModelInput,
    details: tuple[object, ...],
    order: tuple[int, ...],
) -> tuple[RegionModelInput, tuple[object, ...]]:
    def pick(values: tuple[object, ...]) -> tuple[object, ...]:
        return tuple(values[index] for index in order)

    return replace(
        inputs,
        **{
            name: pick(getattr(inputs, name))
            for name in (
                "record_ids", "filepaths", "x_values", "corrected_y_values",
                "fit_masks", "sigma_values", "baseline_values",
            )
        },
    ), pick(details)


def test_staged_record_evidence_sums_do_not_depend_on_record_order() -> None:
    """Record order follows paths; staged pooled evidence must not."""
    region, inputs = _single_voltage_input((1.0, 2.0, 3.0, 4.0, 5.0))
    profile = built_in_acquisition_profile()
    choice = ModelChoice("pseudo_voigt", 2)
    fitter = StagedRegionFitter(region, profile, fit_attempts=1)
    _results, details = fitter._fit_choice(inputs, choice, cancel_check=None)

    def numbers(model_input: RegionModelInput, model_details: tuple[object, ...]) -> tuple[object, ...]:
        evidence = _alternative_evidence(model_input, choice, model_details)
        assessment = assess_model_eligibility(evidence, region, profile)
        return (
            evidence.neg2_log_likelihood, evidence.chi2,
            assessment.aicc, assessment.bic, assessment.reduced_chi2,
        )

    expected = numbers(inputs, tuple(details))
    assert all(value is not None and np.isfinite(value) for value in expected)
    for order in itertools.permutations(range(len(inputs.record_ids))):
        assert numbers(*_reordered(inputs, tuple(details), order)) == expected, order

    # A compensated running sum still depends on order for adversarial
    # magnitudes; the exactly rounded staged sum does not.
    terms = (4.0, -12.0, -5.0 * 2.0**54, -7.0 * 2.0**-53)
    four, four_details = _reordered(inputs, tuple(details), (0, 1, 2, 3))
    adversarial = tuple(
        replace(item, result=replace(item.result, neg2_log_likelihood=term))
        for item, term in zip(four_details, terms, strict=True)
    )
    reversed_four, reversed_adversarial = _reordered(four, adversarial, (3, 2, 1, 0))
    forward = _alternative_evidence(four, choice, adversarial)
    backward = _alternative_evidence(reversed_four, choice, reversed_adversarial)
    assert forward.neg2_log_likelihood == backward.neg2_log_likelihood

    legacy = _alternative_evidence(inputs, choice, tuple(details), policy=LEGACY_FIT_POLICY)
    assert legacy.neg2_log_likelihood == sum(
        float(item.result.neg2_log_likelihood) for item in details
    )
    pooled = 0.0
    for item in details:
        pooled += float(np.sum(((item.result.y_roi - item.result.fitted_y) / item.result.sigma) ** 2))
    assert legacy.chi2 == pooled


def test_order_free_sum_keeps_ieee_outcomes_instead_of_raising() -> None:
    assert _order_free_sum([]) == 0.0
    assert _order_free_sum([1e308, 1e308]) == float("inf")
    assert _order_free_sum([-1e308, -1e308]) == float("-inf")
    assert _order_free_sum([1e308, 1e308, -1e308]) == _order_free_sum([1e308, -1e308, 1e308]) == 1e308
    assert np.isnan(_order_free_sum([float("inf"), float("-inf")]))


def test_staged_pooled_matrix_assessment_does_not_depend_on_matrix_order() -> None:
    """Matrices follow parent-folder order; staged pooled numbers must not."""
    region, inputs, originals = _global_voltage_input()
    record_ids: list[str] = []
    records: dict[str, SpectralRecord] = {}
    y_values: list[np.ndarray] = []
    sigma_values: list[np.ndarray] = []
    for spot, scale in (("A", 1.0), ("B", 2.0)):
        for (record_id, record), y, sigma in zip(
            originals.items(), inputs.corrected_y_values, inputs.sigma_values, strict=True
        ):
            copied_id = record_id.replace("global-voltage/", f"global-voltage/{spot}/")
            record_ids.append(copied_id)
            records[copied_id] = replace(
                record, filepath=copied_id, spot_folder=spot, spot_letter=spot,
                intensities=scale * record.intensities,
            )
            y_values.append(scale * y)
            sigma_values.append(scale * sigma)
    inputs = replace(
        inputs,
        record_ids=tuple(record_ids),
        filepaths=tuple(record_ids),
        x_values=inputs.x_values * 2,
        corrected_y_values=tuple(y_values),
        fit_masks=inputs.fit_masks * 2,
        sigma_values=tuple(sigma_values),
        baseline_values=inputs.baseline_values * 2,
    )
    profile = built_in_acquisition_profile()
    choice = ModelChoice("pseudo_voigt", 2)
    fitter = StagedRegionFitter(region, profile, fit_attempts=1)
    matrices = build_voltage_matrices(region, inputs, records)
    assert len(matrices) == 2
    runs = []
    for matrix in matrices:
        results, provenance = fitter.fit_voltage_matrix(
            matrix, inputs, choice, assessment_matrices=matrices
        )
        runs.append((matrix, results, provenance, dict(fitter._last_voltage_fit_diagnostics)))

    def numbers(matrix_runs: tuple[object, ...], policy: str | None = None) -> tuple[float | None, ...]:
        assessment, _near_crossing = _pooled_global_assessment(
            inputs, region, profile, choice, matrix_runs,
            **({} if policy is None else {"policy": policy}),
        )
        return assessment.neg2_log_likelihood, assessment.chi2, assessment.aicc, assessment.bic

    forward = numbers(tuple(runs))
    assert all(value is not None and np.isfinite(value) for value in forward)
    assert numbers(tuple(reversed(runs))) == forward

    observed = np.concatenate([result.y_roi for _, results, _, _ in runs for result in results])
    prediction = np.concatenate([result.fitted_y for _, results, _, _ in runs for result in results])
    sigma = np.concatenate([result.sigma for _, results, _, _ in runs for result in results])
    standardized = (observed - prediction) / sigma
    legacy_neg2, legacy_chi2, _aicc, _bic = numbers(tuple(runs), LEGACY_FIT_POLICY)
    assert legacy_chi2 == float(standardized @ standardized)
    assert legacy_neg2 == float(np.sum(standardized**2 + 2.0 * np.log(sigma) + np.log(2.0 * np.pi)))


def _matrix_fixture(
    rows: tuple[tuple[str, str, float, str | None, bool, int], ...] = (
        ("r-neg", "C:/fixture/common/A_-0.0V.asc", -0.0, "A", True, 5),
        ("r-pos", "C:/fixture/common/A_1.0V.asc", 1.0, "A", True, 7),
    ),
) -> tuple[SelectedRegion, RegionModelInput, dict[str, SpectralRecord]]:
    region = SelectedRegion("region-matrix", (100.0, 110.0), ("candidate",), "cli_plan", "fixture")
    ids, paths, xs, ys, masks, sigmas, baselines = [], [], [], [], [], [], []
    records: dict[str, SpectralRecord] = {}
    for record_id, filepath, voltage, spot, applied, points in rows:
        x = np.linspace(100.0, 110.0, points)
        y = pseudo_voigt(x, 8.0, 105.0 + (0.1 * voltage if np.isfinite(voltage) else 0.0), 1.0, 0.5)
        ids.append(record_id); paths.append(filepath); xs.append(x); ys.append(y)
        masks.append(np.ones(points, dtype=bool)); sigmas.append(np.full(points, 0.2)); baselines.append(np.zeros(points))
        records[record_id] = SpectralRecord(
            filepath=filepath, datetime=None, voltage=voltage, suffix=0,
            spot_folder="common", spot_letter=spot, wavenumbers=x, intensities=y,
            metadata={"is_voltage_applied": applied},
        )
    candidate = PeakCandidate("candidate", 105.0, 8.0, 2.0, len(rows), len(rows), 1.0, (), ())
    inputs = RegionModelInput(tuple(ids), tuple(paths), tuple(xs), tuple(ys), tuple(masks), tuple(sigmas), tuple(baselines), (candidate,), freeze_json_mapping({"method": "fixture"}))
    return region, inputs, records


def _canonical_path(value: str) -> str:
    return unicodedata.normalize("NFC", os.path.normcase(os.path.normpath(str(Path(value).resolve(strict=False))))).replace("\\", "/")


def _frame(tag: str, payload: bytes) -> bytes:
    encoded = tag.encode("ascii")
    return struct.pack("<H", len(encoded)) + encoded + struct.pack("<Q", len(payload)) + payload


def _independent_assessment_json_value(value: object) -> object:
    if isinstance(value, dict):
        return {
            str(key): _independent_assessment_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        if type(value).__name__ == "_FrozenJsonObject" or (
            type(value) is tuple
            and bool(value)
            and all(
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                for item in value
            )
        ):
            return {
                item[0]: _independent_assessment_json_value(item[1])
                for item in value
            }
        return [_independent_assessment_json_value(item) for item in value]
    if isinstance(value, list):
        return [_independent_assessment_json_value(item) for item in value]
    if isinstance(value, float):
        return float(np.float64(value)).hex()
    return value


def _independent_assessment_digest(
    region: SelectedRegion,
    inputs: RegionModelInput,
    matrices: tuple[object, ...],
    fitter: StagedRegionFitter,
) -> str:
    selected = list(region.candidate_ids)
    payload = {
        "schema": "sers-region-assessment/v2",
        "region_id": region.region_id,
        "region_bounds_hex": [
            float(np.float64(value)).hex() for value in region.bounds_cm1
        ],
        "selected_candidate_ids": selected,
        "matrix_refs": [
            {
                "matrix_id": matrix.matrix_id,
                "matrix_input_sha256": matrix.matrix_input_sha256,
            }
            for matrix in sorted(
                matrices,
                key=lambda item: (item.canonical_parent, item.matrix_id),
            )
        ],
        "choices": [
            {
                "choice_id": f"{family}_{component_count}",
                "family": family,
                "component_count": component_count,
                "selected_candidate_ids": selected,
            }
            for component_count in range(1, len(selected) + 1)
            for family in (
                "pseudo_voigt", "asymmetric_pseudo_voigt",
                "generalized_gaussian", "uniform_lorentzian",
            )
        ],
        "model_search_policy": "selected_candidate_pool_counts_1_through_n/v1",
        "provenance": {
            "acquisition_profile_sha256": acquisition_profile_sha256(
                fitter.profile
            ),
            "baseline_provenance": _independent_assessment_json_value(
                inputs.baseline_provenance
            ),
            "likelihood": inputs.likelihood,
        },
        "optimizer": {
            "center_constraint_policy": "region_bounds_with_postfit_identity_and_separation/v1",
            "component_separation_policy": "configured_spacing_or_resolved_fwhm_pair/v1",
            "resolved_component_separation_fwhm_factor_hex": float(2.0).hex(),
            "start_component_alignment": "matrix_median_center/v1",
            "candidate_pool_start_policy": "bounded_lexicographic_subsets_then_jitter/v1",
            "common_basin_delta_chi2_hex": float(1.0).hex(),
            "seed": fitter.random_seed,
            "seed_derivation": "fitted_content_region_bounds/v1",
            "attempt_count": fitter.fit_attempts,
            "ftol_hex": float(np.float64(fitter.fit_tolerance)).hex(),
            "xtol_hex": float(np.float64(fitter.fit_tolerance)).hex(),
            "gtol_hex": float(np.float64(fitter.fit_tolerance)).hex(),
            "max_nfev": fitter.fit_maxfev,
            "x_scale": "jac",
            "jacobian_policy": "analytic_csr/v1",
            "same_grid_warm_reuse_policy": "finite_final_gradient/v1",
            "warm_start_continuation_policy": "finite_budget_limited_iterate/v1",
            "assessment_reoptimization_policy": "best_finite_native_chi2_aicc/v2",
            "assessment_max_rounds": 3,
            "round_total_start_count": "requested_attempt_count_times_round",
            "round_max_nfev": "requested_max_nfev_times_round",
            "round_continuation_policy": "best_finite_native_iterate_per_independent_start/v1",
            "tr_solver": "lsmr",
            "lsmr_atol_hex": float(1e-12).hex(),
            "lsmr_btol_hex": float(1e-12).hex(),
            "warm_start_max_points_per_record": 601,
            "final_grid": "all_active_native_points",
        },
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(b"sers-region-assessment/v2\0" + canonical).hexdigest()


def test_voltage_matrix_hashes_published_canonical_json_and_framed_binary_golden() -> None:
    region = SelectedRegion("region-golden", (100.0, 110.0), ("candidate",), "cli_plan", "fixture")
    paths = ("C:/fixture/golden/A_0V.asc", "C:/fixture/golden/A_1V.asc")
    x_values = (np.asarray([100.0, 101.0]), np.asarray([100.0, 105.0, 110.0]))
    y_values = (np.asarray([1.25, 9.0]), np.asarray([2.0, 3.0, 4.0]))
    masks = (np.asarray([True, False]), np.asarray([True, True, True]))
    sigma_values = (np.asarray([0.5, 7.0]), np.asarray([0.25, 0.5, 1.0]))
    candidate = PeakCandidate("candidate", 105.0, 8.0, 2.0, 2, 2, 1.0, (), ())
    inputs = RegionModelInput(
        ("gold-0", "gold-1"), paths, x_values, y_values, masks, sigma_values,
        (np.zeros(2), np.zeros(3)), (candidate,), freeze_json_mapping({"method": "fixture"}),
    )
    records = {
        record_id: SpectralRecord(
            filepath=filepath, datetime=None, voltage=voltage, suffix=0,
            spot_folder="golden", spot_letter="A", wavenumbers=x, intensities=y,
            metadata={"is_voltage_applied": True},
        )
        for record_id, filepath, voltage, x, y in zip(
            inputs.record_ids, paths, (0.0, 1.0), x_values, y_values, strict=True
        )
    }
    matrix = build_voltage_matrices(region, inputs, records)[0]
    canonical = (
        b'{"canonical_parent":"c:/fixture/golden","region_bounds_hex":["0x1.9000000000000p+6",'
        b'"0x1.b800000000000p+6"],"region_id":"region-golden","rows":[{"canonical_filepath":'
        b'"c:/fixture/golden/a_0v.asc","record_id":"gold-0","row_status":"included_global",'
        b'"spot_id":"A","voltage_hex":"0x0.0p+0"},{"canonical_filepath":"c:/fixture/golden/a_1v.asc",'
        b'"record_id":"gold-1","row_status":"included_global","spot_id":"A","voltage_hex":'
        b'"0x1.0000000000000p+0"}],"schema":"sers-voltage-matrix/v1","selected_candidate_ids":["candidate"]}'
    )
    framed = b"sers-voltage-input/v1\0" + _frame("matrix-json", canonical)
    framed += _frame("shape", struct.pack("<QQ", 2, 3))
    independent_rows = (
        (np.asarray([1, 0, 0], dtype=np.uint8), np.asarray([100.0]), np.asarray([1.25]), np.asarray([0.5])),
        (np.asarray([1, 1, 1], dtype=np.uint8), np.asarray([100.0, 105.0, 110.0]), np.asarray([2.0, 3.0, 4.0]), np.asarray([0.25, 0.5, 1.0])),
    )
    for row_index, (mask, x_active, y_active, sigma_active) in enumerate(independent_rows):
        framed += _frame("row-index", struct.pack("<Q", row_index))
        framed += _frame("active-mask", mask.tobytes(order="C"))
        for tag, values in (("x-active", x_active), ("y-active", y_active), ("sigma-active", sigma_active)):
            framed += _frame(tag, np.asarray(values, dtype="<f8").tobytes(order="C"))
    expected_matrix_digest = "57dfd879d50d80009c7a27dc1eb8ec3da07a388a50999e0404b702089ef07889"
    expected_input_digest = "0edb234b67bcdfe77cda97d26e26caef6733a61a67874a4c99496415f9b39fcf"
    assert canonical.hex() == "7b2263616e6f6e6963616c5f706172656e74223a22633a2f666978747572652f676f6c64656e222c22726567696f6e5f626f756e64735f686578223a5b223078312e39303030303030303030303030702b36222c223078312e62383030303030303030303030702b36225d2c22726567696f6e5f6964223a22726567696f6e2d676f6c64656e222c22726f7773223a5b7b2263616e6f6e6963616c5f66696c6570617468223a22633a2f666978747572652f676f6c64656e2f615f30762e617363222c227265636f72645f6964223a22676f6c642d30222c22726f775f737461747573223a22696e636c756465645f676c6f62616c222c2273706f745f6964223a2241222c22766f6c746167655f686578223a223078302e30702b30227d2c7b2263616e6f6e6963616c5f66696c6570617468223a22633a2f666978747572652f676f6c64656e2f615f31762e617363222c227265636f72645f6964223a22676f6c642d31222c22726f775f737461747573223a22696e636c756465645f676c6f62616c222c2273706f745f6964223a2241222c22766f6c746167655f686578223a223078312e30303030303030303030303030702b30227d5d2c22736368656d61223a22736572732d766f6c746167652d6d61747269782f7631222c2273656c65637465645f63616e6469646174655f696473223a5b2263616e646964617465225d7d"
    assert hashlib.sha256(b"sers-voltage-matrix/v1\0" + canonical).hexdigest() == expected_matrix_digest
    assert hashlib.sha256(framed).hexdigest() == expected_input_digest
    assert matrix.matrix_id == expected_matrix_digest
    assert matrix.matrix_input_sha256 == expected_input_digest
    artifact_dir = os.environ.get("SERS_TEST_ARTIFACT_DIR")
    if artifact_dir:
        artifact = {
            "canonical_json_utf8": canonical.decode("utf-8"),
            "framed_bytes_hex": framed.hex(),
            "matrix_id": matrix.matrix_id,
            "matrix_input_sha256": expected_input_digest,
            "shape": list(matrix.x.shape),
            "active_counts": matrix.active_mask.sum(axis=1).astype(int).tolist(),
        }
        Path(artifact_dir, "task-4-matrix-fixture.json").write_text(
            json.dumps(artifact, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def test_voltage_matrix_orders_rows_and_masks_padding_without_interpolation() -> None:
    region, inputs, records = _matrix_fixture(rows=(
        ("late", "C:/fixture/common/A_1V.asc", 1.0, "A", True, 7),
        ("first", "C:/fixture/common/A_0V.asc", 0.0, "A", True, 5),
    ))
    matrix = build_voltage_matrices(region, inputs, records)[0]
    assert [row.record_id for row in matrix.rows] == ["first", "late"]
    assert matrix.x.shape == (2, 7)
    assert matrix.active_mask.sum(axis=1).tolist() == [5, 7]
    assert np.all(np.isnan(matrix.x[0, 5:])) and not np.any(matrix.active_mask[0, 5:])
    np.testing.assert_array_equal(matrix.x[0, :5], inputs.x_values[1])


def test_loader_potential_states_reach_matrix_and_objective_without_non_applied_rows(tmp_path: Path) -> None:
    from sers_core.fitters import _validated_voltage_matrix_input_indices
    from sers_core.io import load_spectral_data

    folder = tmp_path / "SPOTA1"
    folder.mkdir()
    x = np.linspace(100.0, 110.0, 41)
    filenames = (
        "unknown.asc",
        "mixed OCV 0_25V.asc",
        "sample OCV.asc",
        "sample -1V.asc",
        "sample 0V.asc",
        "sample +1V.asc",
    )
    for index, filename in enumerate(filenames):
        y = pseudo_voigt(x, 8.0, 105.0 + index * 0.02, 1.0, 0.5)
        np.savetxt(folder / filename, np.column_stack((x, y)))
    records = list(load_spectral_data(str(tmp_path)).require_complete().records)
    candidate = PeakCandidate("candidate", 105.0, 8.0, 2.0, len(records), len(records), 1.0, (), ())
    inputs = RegionModelInput(
        tuple(record.filepath for record in records),
        tuple(record.filepath for record in records),
        tuple(record.wavenumbers for record in records),
        tuple(record.intensities for record in records),
        tuple(np.ones(record.wavenumbers.size, dtype=bool) for record in records),
        tuple(np.full(record.wavenumbers.size, 0.2) for record in records),
        tuple(np.zeros(record.wavenumbers.size) for record in records),
        (candidate,),
        freeze_json_mapping({"method": "loader-contract"}),
    )
    region = SelectedRegion("region-loader-contract", (100.0, 110.0), (candidate.candidate_id,), "cli_plan", "fixture")

    matrix = build_voltage_matrices(
        region,
        inputs,
        {record.filepath: record for record in records},
    )[0]
    objective_indices = _validated_voltage_matrix_input_indices(matrix, region, inputs)

    assert matrix.status == "global_eligible"
    assert {
        Path(record.filepath).name: (
            record.metadata["voltage_kind"],
            record.metadata["voltage_label"],
            record.metadata["is_voltage_applied"],
        )
        for record in records
    } == {
        "unknown.asc": ("none", "unknown", False),
        "mixed OCV 0_25V.asc": ("none", "ambiguous", False),
        "sample OCV.asc": ("ocv", "OCV", False),
        "sample -1V.asc": ("applied", "-1.00V", True),
        "sample 0V.asc": ("applied", "0.00V", True),
        "sample +1V.asc": ("applied", "1.00V", True),
    }
    assert {Path(inputs.record_ids[index]).name for index in objective_indices} == {
        "sample -1V.asc", "sample 0V.asc", "sample +1V.asc",
    }
    assert {
        Path(row.record_id).name: row.row_status for row in matrix.rows
    } == {
        "sample -1V.asc": "included_global",
        "sample 0V.asc": "included_global",
        "sample +1V.asc": "included_global",
        "unknown.asc": "individual_only_non_applied",
        "mixed OCV 0_25V.asc": "individual_only_non_applied",
        "sample OCV.asc": "individual_only_non_applied",
    }


def test_voltage_matrix_row_and_qc_classification_precedence_is_total() -> None:
    rows = (
        ("a0", "C:/fixture/common/A_0a.asc", -0.0, "A", True, 5),
        ("a0b", "C:/fixture/common/A_0b.asc", 0.0, "A", True, 5),
        ("a1", "C:/fixture/common/A_1.asc", 1.0, "A", True, 5),
        ("b0", "C:/fixture/common/B_0.asc", 0.0, "B", True, 5),
        ("ocv", "C:/fixture/common/B_ocv.asc", 0.5, "B", False, 5),
        ("nan", "C:/fixture/common/B_nan.asc", float("nan"), "B", False, 5),
    )
    region, inputs, records = _matrix_fixture(rows=rows)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    statuses = {row.record_id: row.row_status for row in matrix.rows}
    assert statuses == {"a0": "included_global", "a0b": "duplicate_replicate", "b0": "included_global", "a1": "included_global", "ocv": "individual_only_non_applied", "nan": "individual_only_nonfinite_voltage"}
    qc = {(cell.spot_id, float(np.float64(cell.voltage)).hex()): (cell.status, cell.record_ids) for cell in matrix.qc_cells}
    assert qc[("A", float(0.0).hex())][0] == "duplicate_replicate"
    assert qc[("A", float(1.0).hex())][0] == "observed"
    assert qc[("B", float(0.0).hex())][0] == "observed"
    assert qc[("B", float(1.0).hex())][0] == "missing_expected_voltage"


def test_voltage_matrix_rejects_malformed_shapes_masks_active_values_sigma_and_bounds() -> None:
    region, inputs, records = _matrix_fixture()
    base = {name: getattr(inputs, name) for name in RegionModelInput.__dataclass_fields__}

    def malformed(field: str, first: np.ndarray) -> SimpleNamespace:
        data = dict(base)
        data[field] = (first, getattr(inputs, field)[1])
        return SimpleNamespace(**data)

    cases = (
        (malformed("corrected_y_values", np.ones(4)), (("shape", "equal_lengths_required"),)),
        (malformed("x_values", np.ones((1, 5))), (("x", "one_dimensional_required"),)),
        (SimpleNamespace(**{**base, "x_values": (np.asarray([]), inputs.x_values[1]), "corrected_y_values": (np.asarray([]), inputs.corrected_y_values[1]), "fit_masks": (np.asarray([], dtype=bool), inputs.fit_masks[1]), "sigma_values": (np.asarray([]), inputs.sigma_values[1])}), (("x", "nonempty_required"), ("y", "nonempty_required"), ("active_mask", "nonempty_required"), ("sigma", "nonempty_required"), ("active_mask", "active_point_required"))),
        (malformed("fit_masks", np.ones(4, dtype=bool)), (("shape", "equal_lengths_required"),)),
        (malformed("fit_masks", np.zeros(5, dtype=bool)), (("active_mask", "active_point_required"),)),
        (malformed("x_values", np.asarray([np.inf, 1.0, 2.0, 3.0, 4.0])), (("x", "finite_active_values_required"),)),
        (malformed("corrected_y_values", np.asarray([np.nan, 1.0, 2.0, 3.0, 4.0])), (("y", "finite_active_values_required"),)),
        (malformed("sigma_values", np.asarray([np.inf, 1.0, 1.0, 1.0, 1.0])), (("sigma", "finite_active_values_required"),)),
        (malformed("sigma_values", np.asarray([0.0, 1.0, 1.0, 1.0, 1.0])), (("sigma", "positive_active_values_required"),)),
    )
    with patch("sers_core.fitters.least_squares") as optimizer, patch("sers_core.fitters.estimated_noise_information_criteria") as evidence:
        for malformed_inputs, expected in cases:
            matrix = build_voltage_matrices(region, malformed_inputs, records)[0]
            observed = tuple((error.field, error.reason) for error in matrix.input_errors)
            assert matrix.status == "input_integrity_error"
            assert observed == expected
            assert matrix.matrix_input_sha256 is None
            assert matrix.qc_cells == () and matrix.x.size == 0
        for bounds in ((110.0, 100.0), (100.0, float("inf"))):
            invalid = SelectedRegion(region.region_id, bounds, region.candidate_ids, "cli_plan", "bad")
            matrix = build_voltage_matrices(invalid, inputs, records)[0]
            assert tuple((error.field, error.reason) for error in matrix.input_errors) == (("region_bounds_cm1", "finite_increasing_bounds_required"),)
            assert matrix.status == "input_integrity_error" and matrix.matrix_input_sha256 is None
        optimizer.assert_not_called()
        evidence.assert_not_called()


def test_voltage_matrix_common_parent_filename_spot_letters_remain_distinct() -> None:
    region, inputs, records = _matrix_fixture(rows=(
        ("a", "C:/fixture/common/A_0V.asc", 0.0, "A", True, 5),
        ("b", "C:/fixture/common/B_1V.asc", 1.0, "B", True, 5),
    ))
    matrix = build_voltage_matrices(region, inputs, records)[0]
    assert len({row.spot_id for row in matrix.rows}) == 2
    assert len({matrix.canonical_parent}) == 1


def test_voltage_matrix_objective_membership_counts_replicates_individual_rows_and_missing_exclusions() -> None:
    region, inputs, records = _matrix_fixture(rows=(
        ("a0", "C:/fixture/common/A_0a.asc", 0.0, "A", True, 5),
        ("a0b", "C:/fixture/common/A_0b.asc", 0.0, "A", True, 6),
        ("a1", "C:/fixture/common/A_1.asc", 1.0, "A", True, 7),
        ("ocv", "C:/fixture/common/A_ocv.asc", 0.5, "A", False, 8),
    ))
    exclusion = VoltageMatrixExclusion(region.region_id, _canonical_path("C:/fixture/common"), "missing", "excluded_missing_record", "missing")
    matrix = build_voltage_matrices(region, inputs, records, exclusions=(exclusion,))[0]
    objective_indices = [index for index, row in enumerate(matrix.rows) if row.row_status in ("included_global", "duplicate_replicate")]
    assert len(matrix.rows) == 4 and len(objective_indices) == 3
    assert sum(int(matrix.active_mask[index].sum()) for index in objective_indices) == 18
    assert 2 * len(objective_indices) + 2 == 8
    assert len(matrix.exclusions) == 1


def test_voltage_matrix_requires_two_admitted_rows_and_two_distinct_applied_voltages() -> None:
    region, inputs, records = _matrix_fixture(rows=(("a", "C:/fixture/common/A_0.asc", 0.0, "A", True, 5),))
    assert build_voltage_matrices(region, inputs, records)[0].status == "global_ineligible_insufficient_voltage"
    region, inputs, records = _matrix_fixture(rows=(("a", "C:/fixture/common/A_0a.asc", 0.0, "A", True, 5), ("b", "C:/fixture/common/A_0b.asc", -0.0, "A", True, 5)))
    assert build_voltage_matrices(region, inputs, records)[0].status == "global_ineligible_insufficient_voltage"


def test_matrix_reports_lower_finite_unconverged_native_vector_and_its_own_metrics_covariance() -> None:
    region, inputs, records = _global_voltage_input(points=701)
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=2)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    full_vectors = []
    calls = 0
    seed = None

    def controlled(residuals, candidate, **kwargs):
        nonlocal calls, seed
        calls += 1
        native = residuals(candidate).size == 2103
        if seed is None:
            seed = np.asarray(candidate, dtype=float).copy()
        vector = seed.copy()
        if not native or not full_vectors:
            vector[1:12:2] += 3.0  # warm and converged solution are worse on the native grid
        if native:
            full_vectors.append(vector.copy())
        prediction_error = residuals(vector)
        return SimpleNamespace(
            success=bool(native and len(full_vectors) == 1),
            status=1 if native and len(full_vectors) == 1 else 0,
            x=vector,
            cost=float(prediction_error @ prediction_error) / 2.0,
            jac=np.full((prediction_error.size, vector.size), np.nan),
            message="budget" if not native or len(full_vectors) > 1 else "converged",
        )

    with patch("sers_core.fitters.least_squares", controlled):
        fitted, provenance = fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))
    assert len(full_vectors) == 2 and calls == 4
    objective = lambda vector: sum(
        np.sum(((y - composite_pseudo_voigt(x, np.ravel([
            *[vector[row * 4 + part] for part in (0, 1)], vector[12], vector[13],
            *[vector[row * 4 + part] for part in (2, 3)], vector[14], vector[15]
        ]), family="pseudo_voigt", component_count=2)) / sigma) ** 2)
        for row, (x, y, sigma) in enumerate(zip(inputs.x_values, inputs.corrected_y_values, inputs.sigma_values, strict=True))
    )
    assert objective(full_vectors[1]) < objective(full_vectors[0])
    assert all(item.success for item in fitted)
    assert fitter._last_voltage_fit_diagnostics["winning_full_grid_chi2"] == pytest.approx(objective(full_vectors[1]))
    assert sum(float(np.sum(((item.y_roi - item.fitted_y) / item.sigma) ** 2)) for item in fitted) == pytest.approx(objective(full_vectors[1]))
    np.testing.assert_allclose(fitter._last_voltage_fit_diagnostics["parameters"], full_vectors[1])
    assert provenance.center_covariance is not None  # not the poisoned solver Jacobian
    from sers_core.fitters import _VoltageFitEvaluation
    evaluation = _VoltageFitEvaluation(
        list(inputs.x_values), list(inputs.corrected_y_values), list(inputs.sigma_values),
        ModelChoice("pseudo_voigt", 2), analytic=True, cancel_check=None,
    )
    expected_covariance, _, _ = _global_voltage_center_covariance_values(
        evaluation.jacobian(full_vectors[1]), (701,) * 3,
        local_size=4, shared_size=4, component_count=2,
    )
    np.testing.assert_allclose(provenance.center_covariance.values, expected_covariance)
    assert all("budget_limited_best_finite" in item.warnings for item in fitted)


def test_matrix_without_any_finite_solver_iterate_reports_failure() -> None:
    region, inputs, records = _global_voltage_input()
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=1)
    with patch("sers_core.fitters.least_squares", side_effect=RuntimeError("no iterate")):
        results, provenance = fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))
    assert provenance.fit_status == "fit_failed"
    assert provenance.decision_status == "fit_failed"
    assert all(not result.success and result.covariance is None for result in results)


def test_voltage_set_keeps_best_unstable_basin_over_worse_stable_retries() -> None:
    region, inputs, records = _global_voltage_input(points=701)
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=2, random_seed=3, policy="legacy_eligibility_v1")
    calls = []
    full_solutions = []
    def fake(residuals, candidate, **kwargs):  # type: ignore[no-untyped-def]
        size = residuals(candidate).size; calls.append(size)
        final = size == 2103; attempt = (len(calls) - 1) // 2
        cost = (1.0 if attempt == 1 else 5.0) if final else (0.1 if attempt == 0 else 9.0)
        solution = np.asarray(candidate, dtype=float).copy()
        if final:
            solution[1:12:2] += 0.35 if attempt == 0 else -0.20
            full_solutions.append(solution.copy())
        jac = np.eye(size, len(candidate))
        return SimpleNamespace(success=True, x=solution, jac=jac, cost=cost / 2, message="ok")
    with patch("sers_core.fitters.least_squares", fake):
        result = fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)
    assert fitter._last_voltage_fit_diagnostics["optimization_rounds"] == 3
    assert fitter._last_voltage_fit_diagnostics["optimization_termination"] == "round_limit"
    assert fitter._last_voltage_fit_diagnostics["common_basin_start_count"] == 1
    assert "multi_start_no_common_basin" in fitter._last_voltage_fit_diagnostics["optimization_rejection_reasons"]
    assert all(item.success for item in result)
    assert not np.array_equal(full_solutions[0], full_solutions[1])
    expected_winner_centers = np.sort(full_solutions[1][1:12:2].reshape(3, 2), axis=1)
    observed_centers = np.asarray(
        [[component.center_cm1 for component in item.components] for item in result]
    )
    np.testing.assert_allclose(observed_centers, expected_winner_centers)


def test_center_covariance_dense_and_schur_paths_match_dense_reference_including_cross_rows() -> None:
    rng = np.random.default_rng(42); residual_sizes = (10,) * 4
    jac = np.zeros((40, 20))
    for row in range(4):
        jac[row*10:(row+1)*10, row*4:(row+1)*4] = rng.normal(size=(10,4))
        jac[row*10:(row+1)*10, 16:] = rng.normal(size=(10,4))
    expected = np.linalg.inv(jac.T @ jac)
    center_indices = np.asarray([1,3,5,7,9,11,13,15])
    dense, dm, _ = _global_voltage_center_covariance_values(jac, residual_sizes, local_size=4, shared_size=4, component_count=2, dense_parameter_limit=48)
    schur, sm, _ = _global_voltage_center_covariance_values(csr_matrix(jac), residual_sizes, local_size=4, shared_size=4, component_count=2, dense_parameter_limit=0)
    np.testing.assert_allclose(dense, expected[np.ix_(center_indices, center_indices)], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(schur, dense, rtol=1e-10, atol=1e-11)
    assert dm == "dense" and sm == "schur" and abs(dense[0, 2]) > 1e-12


def test_dense_covariance_fails_closed_for_rank_deficient_or_ill_conditioned_jacobian() -> None:
    residual_sizes = (6, 6)
    jacobian = np.ones((12, 6), dtype=float)
    record_covariances = _global_voltage_record_covariances(
        jacobian,
        residual_sizes,
        local_size=2,
        shared_size=2,
        component_count=1,
    )
    centers, method, condition = _global_voltage_center_covariance_values(
        jacobian,
        residual_sizes,
        local_size=2,
        shared_size=2,
        component_count=1,
    )
    assert method == "dense"
    assert centers is None and not np.isfinite(condition)
    assert all(np.all(np.isnan(covariance)) for covariance in record_covariances)


def test_voltage_set_fitter_uses_601_point_warm_start_then_full_1601_point_refinement_for_winner_covariance_and_evidence() -> None:
    region, inputs, records = _global_voltage_input(points=1601)
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=1, random_seed=7, policy="legacy_eligibility_v1")
    sizes = []
    solutions = []
    jacobians = []
    def fake(residuals, candidate, **kwargs):  # type: ignore[no-untyped-def]
        probe = residuals(candidate)
        sizes.append(probe.size)
        solution = np.asarray(candidate, dtype=float).copy()
        if probe.size == 1803:
            solution[1:12:2] += 0.125
            scale = 3.0
        else:
            solution[1:12:2] -= 0.075
            scale = 2.0
        values = residuals(solution)
        jac = np.zeros((values.size, len(solution)))
        jac[:len(solution)] = np.eye(len(solution)) * scale
        solutions.append(solution.copy())
        jacobians.append(jac.copy())
        return SimpleNamespace(success=True, x=solution, jac=jac, cost=float(np.sum(values**2) / 2), message="ok")
    matrix = build_voltage_matrices(region, inputs, records)[0]
    with patch("sers_core.fitters.least_squares", fake):
        results, provenance = fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))
    assert set(sizes) == {1803, 4803}
    assert not np.array_equal(solutions[0], solutions[1])
    assert not np.array_equal(jacobians[0], jacobians[1][:1803])
    assert all(result.x_roi is not None and result.x_roi.size == 1601 for result in results)
    assert provenance.used_all_active_native_points
    assert provenance.center_covariance is not None
    assert provenance.center_covariance.source == "winning_full_native_grid_weighted_jacobian"
    assert provenance.center_covariance.values.shape == (6, 6)
    full_solution = solutions[1]
    full_jacobian = jacobians[1]
    full_covariance = np.linalg.inv(full_jacobian.T @ full_jacobian)
    center_indices = np.asarray([1, 3, 5, 7, 9, 11])
    np.testing.assert_allclose(
        provenance.center_covariance.values,
        full_covariance[np.ix_(center_indices, center_indices)],
        rtol=1e-12,
        atol=1e-14,
    )
    assert abs(provenance.center_covariance.values[0, 2]) < 1e-15
    for row_index, result in enumerate(results):
        source_indices = np.asarray(
            [
                row_index * 4,
                row_index * 4 + 1,
                12,
                13,
                row_index * 4 + 2,
                row_index * 4 + 3,
                14,
                15,
            ]
        )
        expected_record_covariance = full_covariance[
            np.ix_(source_indices, source_indices)
        ]
        np.testing.assert_allclose(result.covariance, expected_record_covariance)
        expected_standard_errors = np.sqrt(np.diag(expected_record_covariance))
        observed_standard_errors = np.asarray(
            [
                uncertainty.standard_error
                for component in result.components
                for uncertainty in component.standard_errors
            ]
        )
        np.testing.assert_allclose(observed_standard_errors, expected_standard_errors)
    pooled_y = np.concatenate(inputs.corrected_y_values)
    pooled_sigma = np.concatenate(inputs.sigma_values)
    pooled_prediction = np.concatenate([np.asarray(result.fitted_y) for result in results])
    residual = (pooled_y - pooled_prediction) / pooled_sigma
    expected_chi2 = float(residual @ residual)
    expected_neg2 = float(
        np.sum(residual**2 + 2.0 * np.log(pooled_sigma) + np.log(2.0 * np.pi))
    )
    n = pooled_y.size
    k = full_solution.size
    expected_aic = expected_neg2 + 2.0 * k
    expected_aicc = expected_aic + 2.0 * k * (k + 1) / (n - k - 1)
    expected_bic = expected_neg2 + k * np.log(n)
    assert fitter._last_voltage_fit_diagnostics["winning_full_grid_chi2"] == pytest.approx(expected_chi2)
    for result in results:
        assert result.neg2_log_likelihood == pytest.approx(expected_neg2)
        assert result.aic == pytest.approx(expected_aic)
        assert result.aicc == pytest.approx(expected_aicc)
        assert result.bic == pytest.approx(expected_bic)
        assert result.reduced_chi2 == pytest.approx(expected_chi2 / (n - k))


def test_voltage_matrix_fit_rejects_same_identity_companion_array_drift_before_fit_or_evidence() -> None:
    region, inputs, records = _global_voltage_input(points=181)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    original_digest = matrix.matrix_input_sha256
    cases = []
    for field in ("x_values", "corrected_y_values", "sigma_values", "fit_masks"):
        values = {name: getattr(inputs, name) for name in RegionModelInput.__dataclass_fields__}
        collection = list(values[field])
        collection[0] = np.asarray(collection[0]).copy()
        if field == "fit_masks":
            collection[0][0] = False
        else:
            collection[0][0] += 17.0
        values[field] = tuple(collection)
        cases.append((matrix, RegionModelInput(**values), region))
    cases.append((replace(matrix, matrix_input_sha256="0" * 64), inputs, region))
    cases.append(
        (
            matrix,
            inputs,
            SelectedRegion(region.region_id, (2199.0, 2265.0), region.candidate_ids, "cli_plan", "changed bounds"),
        )
    )
    with patch.object(StagedRegionFitter, "_fit_voltage_set", side_effect=AssertionError("fit must not run")) as fit_call, patch("sers_core.fitters.estimated_noise_information_criteria") as evidence_call:
        for candidate_matrix, candidate_inputs, candidate_region in cases:
            fitter = StagedRegionFitter(candidate_region, built_in_acquisition_profile(), fit_attempts=1)
            with pytest.raises(ValueError, match="matrix input integrity"):
                fitter.fit_voltage_matrix(candidate_matrix, candidate_inputs, ModelChoice("pseudo_voigt", 2))
    assert matrix.matrix_input_sha256 == original_digest
    fit_call.assert_not_called()
    evidence_call.assert_not_called()


def test_voltage_matrix_fit_binds_assessment_digest_before_fit_or_evidence() -> None:
    region, inputs, records = _global_voltage_input(points=181)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=1,
        random_seed=13,
    )
    expected = _independent_assessment_digest(region, inputs, (matrix,), fitter)
    assert expected != matrix.matrix_input_sha256

    rejected = ("0" * 64, "", "a" * 63, "G" * 64, matrix.matrix_input_sha256)
    with patch.object(
        StagedRegionFitter,
        "_fit_voltage_set",
        side_effect=AssertionError("fit must not run"),
    ) as fit_call, patch(
        "sers_core.fitters.estimated_noise_information_criteria",
        side_effect=AssertionError("evidence must not run"),
    ) as evidence_call:
        for supplied in rejected:
            with pytest.raises(ValueError, match="assessment input integrity"):
                fitter.fit_voltage_matrix(
                    matrix,
                    inputs,
                    ModelChoice("pseudo_voigt", 2),
                    assessment_input_sha256=supplied,
                )

        changed_values = {
            name: getattr(inputs, name) for name in RegionModelInput.__dataclass_fields__
        }
        changed_y = list(inputs.corrected_y_values)
        changed_y[0] = np.asarray(changed_y[0]).copy()
        changed_y[0][0] += 0.25
        changed_values["corrected_y_values"] = tuple(changed_y)
        changed_inputs = RegionModelInput(**changed_values)
        changed_matrix = build_voltage_matrices(region, changed_inputs, records)[0]
        with pytest.raises(ValueError, match="assessment input integrity"):
            fitter.fit_voltage_matrix(
                changed_matrix,
                changed_inputs,
                ModelChoice("pseudo_voigt", 2),
                assessment_input_sha256=expected,
            )

        changed_candidate = replace(
            inputs.selected_candidates[0], candidate_id="candidate-reselected"
        )
        changed_region = SelectedRegion(
            region.region_id,
            region.bounds_cm1,
            (changed_candidate.candidate_id,),
            "cli_plan",
            "changed selection",
        )
        changed_values = {
            name: getattr(inputs, name) for name in RegionModelInput.__dataclass_fields__
        }
        changed_values["selected_candidates"] = (changed_candidate,)
        changed_inputs = RegionModelInput(**changed_values)
        changed_matrix = build_voltage_matrices(changed_region, changed_inputs, records)[0]
        changed_fitter = StagedRegionFitter(
            changed_region,
            fitter.profile,
            fit_attempts=1,
            random_seed=13,
        )
        with pytest.raises(ValueError, match="assessment input integrity"):
            changed_fitter.fit_voltage_matrix(
                changed_matrix,
                changed_inputs,
                ModelChoice("pseudo_voigt", 1),
                assessment_input_sha256=expected,
            )

    fit_call.assert_not_called()
    evidence_call.assert_not_called()

    results, provenance = fitter.fit_voltage_matrix(
        matrix,
        inputs,
        ModelChoice("pseudo_voigt", 2),
        assessment_input_sha256=expected,
        expected_selected_choice_id="pseudo_voigt_2",
    )
    assert all(result.success for result in results)
    assert provenance.assessment_input_sha256 == expected
    assert provenance.choice_id == "pseudo_voigt_2"


def test_voltage_matrix_fit_requires_exact_expected_choice_for_assessment_reuse_before_fit_or_evidence() -> None:
    region, inputs, records = _global_voltage_input(points=181)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=1,
        random_seed=13,
    )
    expected_digest = _independent_assessment_digest(region, inputs, (matrix,), fitter)

    rejected = (
        (ModelChoice("pseudo_voigt", 2), None),
        (ModelChoice("pseudo_voigt", 2), ""),
        (ModelChoice("pseudo_voigt", 2), "Pseudo_Voigt_2"),
        (ModelChoice("pseudo_voigt", 2), "lorentzian_2"),
        (ModelChoice("pseudo_voigt", 2), "asymmetric_pseudo_voigt_2"),
        (ModelChoice("asymmetric_pseudo_voigt", 2), "pseudo_voigt_2"),
    )
    with patch.object(
        StagedRegionFitter,
        "_fit_voltage_set",
        side_effect=AssertionError("fit must not run"),
    ) as fit_call, patch(
        "sers_core.fitters.estimated_noise_information_criteria",
        side_effect=AssertionError("evidence must not run"),
    ) as evidence_call:
        for choice, expected_choice_id in rejected:
            kwargs = {
                "assessment_input_sha256": expected_digest,
            }
            if expected_choice_id is not None:
                kwargs["expected_selected_choice_id"] = expected_choice_id
            with pytest.raises(ValueError, match="assessment input integrity mismatch: selected choice"):
                fitter.fit_voltage_matrix(matrix, inputs, choice, **kwargs)

    fit_call.assert_not_called()
    evidence_call.assert_not_called()


def test_voltage_matrix_rejects_duplicate_record_or_canonical_path_within_matrix_only() -> None:
    region, inputs, records = _matrix_fixture()
    dup_ids = SimpleNamespace(**{name: getattr(inputs, name) for name in RegionModelInput.__dataclass_fields__})
    dup_ids.record_ids = ("r-neg", "r-neg")
    assert build_voltage_matrices(region, dup_ids, records)[0].status == "input_integrity_error"
    records["r-pos"].filepath = records["r-neg"].filepath
    same_path = SimpleNamespace(**{name: getattr(inputs, name) for name in RegionModelInput.__dataclass_fields__}); same_path.filepaths = (inputs.filepaths[0], inputs.filepaths[0])
    records["r-pos"].filepath = inputs.filepaths[0]
    assert build_voltage_matrices(region, same_path, records)[0].status == "input_integrity_error"
    other_region = SelectedRegion("region-other", region.bounds_cm1, region.candidate_ids, "cli_plan", "other")
    assert build_voltage_matrices(other_region, inputs, records)


@pytest.mark.parametrize("cross_one_row", (False, True))
def test_global_multistart_aligns_equivalent_component_labels_and_rejects_crossing(cross_one_row):
    region, inputs, records = _global_voltage_input()
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=2, random_seed=7, policy="legacy_eligibility_v1")
    permuted = False
    canonical = None
    permutation = np.asarray([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13])

    def equivalent_start(residuals, candidate, **kwargs):
        nonlocal canonical, permuted
        if canonical is None:
            canonical = np.asarray(candidate, dtype=float).copy()
            canonical[12:] = (2.0, 0.3, 3.0, 0.7)
        elif not np.array_equal(candidate, canonical):
            permuted = True
        solution = canonical.copy()
        if permuted:
            solution = solution[permutation]
            if cross_one_row:
                solution[:4] = solution[:4][[2, 3, 0, 1]]
        values = residuals(solution)
        jacobian = np.zeros((values.size, solution.size))
        jacobian[:solution.size] = np.diag(np.arange(1.0, solution.size + 1.0))
        if permuted:
            jacobian = jacobian[:, permutation]
        return SimpleNamespace(success=True, x=solution, jac=jacobian,
                               cost=1.0 if permuted else 1.25, message="equivalent labels")

    with patch("sers_core.fitters.least_squares", equivalent_start):
        results = fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)

    assert all(result.success for result in results)
    diagnostics = fitter._last_voltage_fit_diagnostics
    assert diagnostics["component_identity_ambiguous"] is cross_one_row
    if cross_one_row:
        assert "component_identity_ambiguous" in diagnostics["optimization_rejection_reasons"]
    else:
        np.testing.assert_allclose(diagnostics["center_spans_cm1"], (0.0, 0.0))
        np.testing.assert_allclose(diagnostics["fwhm_relative_spans"], (0.0, 0.0))
        for result in results:
            assert result.components[0].sigma_cm1 == 2.0
            assert result.components[1].sigma_cm1 == 3.0
            shared = dict(result.global_shared_parameters)
            assert shared["component_0_sigma_cm1"] == 2.0
            assert shared["component_1_sigma_cm1"] == 3.0
        expected_diagonal = 1.0 / np.asarray([2.0, 4.0, 6.0, 8.0, 10.0, 12.0]) ** 2
        np.testing.assert_allclose(
            np.diag(fitter.last_matrix_fit_provenance[0].center_covariance.values),
            expected_diagonal,
        )


@pytest.mark.parametrize("competing_chi2,expected_span", ((1.5, 5.0), (1000.0, 0.0)))
def test_common_basin_retains_competitive_minima_across_further_optimization(
    competing_chi2, expected_span
):
    region, inputs, records = _global_voltage_input()
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=3, random_seed=7, policy="legacy_eligibility_v1")
    canonical = None

    def competing_start(residuals, candidate, **kwargs):
        nonlocal canonical
        if canonical is None:
            canonical = np.asarray(candidate, dtype=float).copy()
        solution = canonical.copy()
        competing = (
            kwargs["max_nfev"] == fitter.fit_maxfev
            and not np.array_equal(candidate, canonical)
        )
        if competing:
            solution[1:12:2] += 5.0
        size = residuals(solution).size
        jacobian = np.zeros((size, solution.size))
        jacobian[:solution.size] = np.eye(solution.size)
        return SimpleNamespace(success=True, x=solution, jac=jacobian,
                               cost=(competing_chi2 if competing else 1.0) / 2.0, message="local minimum")

    with patch("sers_core.fitters.least_squares", competing_start):
        fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)

    diagnostics = fitter._last_voltage_fit_diagnostics
    np.testing.assert_allclose(diagnostics["center_spans_cm1"], (expected_span, expected_span))
    assert (
        "multi_start_excess_center_spread"
        in diagnostics["optimization_rejection_reasons"]
    ) is (expected_span > 0.0)


def test_flat_folder_spot_underscore_files_keep_distinct_spots_in_voltage_matrix(tmp_path: Path) -> None:
    from sers_core.io import load_spectral_data

    x = np.linspace(100.0, 110.0, 41)
    filenames = (
        "SPOT_A_-0_20V.asc",
        "SPOT_A_0_00V.asc",
        "SPOT_B_-0_20V.asc",
        "SPOT_B_0_00V.asc",
    )
    for offset, filename in enumerate(filenames):
        y = pseudo_voigt(x, 8.0 + offset, 105.0, 1.0, 0.5)
        np.savetxt(tmp_path / filename, np.column_stack((x, y)))

    records = list(load_spectral_data(str(tmp_path)).require_complete().records)
    candidate = PeakCandidate("candidate", 105.0, 8.0, 2.0, len(records), len(records), 1.0, (), ())
    inputs = RegionModelInput(
        tuple(record.filepath for record in records),
        tuple(record.filepath for record in records),
        tuple(record.wavenumbers for record in records),
        tuple(record.intensities for record in records),
        tuple(np.ones(record.wavenumbers.size, dtype=bool) for record in records),
        tuple(np.full(record.wavenumbers.size, 0.2) for record in records),
        tuple(np.zeros(record.wavenumbers.size) for record in records),
        (candidate,),
        freeze_json_mapping({"method": "flat-spot-matrix"}),
    )
    region = SelectedRegion("region-flat-spot", (100.0, 110.0), (candidate.candidate_id,), "cli_plan", "fixture")
    matrix = build_voltage_matrices(region, inputs, {record.filepath: record for record in records})[0]
    assert matrix.status == "global_eligible"
    assert [(row.spot_id, row.voltage, row.row_status) for row in matrix.rows] == [
        ("A", -0.2, "included_global"),
        ("B", -0.2, "included_global"),
        ("A", 0.0, "included_global"),
        ("B", 0.0, "included_global"),
    ]
    assert all(cell.status == "observed" for cell in matrix.qc_cells)
