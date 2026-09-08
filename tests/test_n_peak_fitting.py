from dataclasses import replace

import numpy as np
import pytest

from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    RegionModelInput, StagedRegionFitter, _pooled_global_assessment,
    assess_region_models, build_voltage_matrices,
)
from sers_core.models import asymmetric_pseudo_voigt, component_parameter_names, composite_pseudo_voigt
from sers_core.reporting import _validate_model_choice_identity
from sers_core.types import ModelChoice, PeakCandidate, SelectedRegion, SpectralRecord, freeze_json_mapping


def n_peak_inputs(count: int, family: str):
    region = SelectedRegion(
        "n-peak", (2200.0, 2215.0 + 15.0 * count),
        tuple(f"peak-{index}" for index in reversed(range(count))), "manual", "Selected n peaks.",
    )
    x = np.linspace(*region.bounds_cm1, 301)
    voltages = (-0.4, 0.0, 0.4)
    candidates = tuple(
        PeakCandidate(f"peak-{index}", 2210.0 + 15.0 * index, 25.0 + index,
                      4.5, 3, 3, 1.0, ())
        for index in range(count)
    )
    records = {}
    values = []
    expected_centers = []
    for voltage in voltages:
        centers = [candidate.center_cm1 + voltage * (1.0 + index / count)
                   for index, candidate in enumerate(candidates)]
        parameters = []
        for index, center in enumerate(centers):
            parameters.extend((25.0 + index + voltage, center, 1.7 + 0.1 * index, 0.4))
            if family == "asymmetric_pseudo_voigt":
                parameters.append(0.12)
        y = composite_pseudo_voigt(x, np.asarray(parameters), family=family, component_count=count)
        y += 0.002 * np.sin(x / 3.0 + voltage)
        filepath = f"C:/synthetic/n-peak/sample-{voltage:+.1f}V.asc"
        records[filepath] = SpectralRecord(
            filepath, None, voltage, 0, "n-peak", None, x.copy(), y.copy(),
            {"is_voltage_applied": True, "voltage_label": f"{voltage:+.1f} V"},
        )
        values.append(y)
        expected_centers.append(centers)
    inputs = RegionModelInput(
        record_ids=tuple(records), filepaths=tuple(records),
        x_values=tuple(x.copy() for _ in voltages), corrected_y_values=tuple(values),
        fit_masks=tuple(np.ones(x.size, dtype=bool) for _ in voltages),
        sigma_values=tuple(np.full(x.size, 0.08) for _ in voltages),
        baseline_values=tuple(np.zeros(x.size) for _ in voltages),
        selected_candidates=tuple(reversed(candidates)), baseline_provenance=freeze_json_mapping({"provider": "synthetic"}),
        likelihood="estimated_noise_gaussian",
    )
    return region, inputs, records, expected_centers


@pytest.mark.parametrize("count", (3, 5))
@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
def test_n_peak_global_fit_preserves_centers_identity_and_shared_shapes(count, family):
    region, inputs, records, expected = n_peak_inputs(count, family)
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=2,
                                fit_maxfev=1200, fit_tolerance=1e-8, random_seed=7)
    results = fitter.fit_voltage_sets(inputs, ModelChoice(family, count), records)

    assert len(results) == 3 and all(result.success for result in results)
    assert all(len(result.components) == count for result in results)
    assert all(tuple(component.candidate_id for component in result.components)
               == tuple(f"peak-{index}" for index in range(count)) for result in results)
    np.testing.assert_allclose([[component.center_cm1 for component in result.components]
                                for result in results], expected, atol=0.02)
    assert len({result.global_shared_parameters for result in results}) == 1
    parameter_count = count * (5 if family == "asymmetric_pseudo_voigt" else 4)
    assert all(result.covariance.shape == (parameter_count, parameter_count) for result in results)
    assert fitter.last_matrix_fit_provenance[0].center_covariance.values.shape == (3 * count, 3 * count)


def test_n_peak_global_assessment_compares_all_pool_counts_and_exact_input_hash():
    region, inputs, records, _ = n_peak_inputs(3, "pseudo_voigt")
    recommendation = assess_region_models(
        inputs, region, built_in_acquisition_profile(), records_by_id=records,
        fit_attempts=2, fit_maxfev=1200, fit_tolerance=1e-8,
    )

    assert recommendation.assessment_operation == "ready"
    assert len(recommendation.assessment_input_sha256) == 64
    assert [item.choice for item in recommendation.assessments] == [
        ModelChoice(family, count)
        for count in range(1, 4)
        for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
    ]
    assert any(item.eligible for item in recommendation.assessments)
    assert all(item.fit_status == "fit_success" for item in recommendation.assessments)


@pytest.mark.parametrize("count", (3, 5, 12))
def test_n_component_parameter_layout_and_report_identity(count):
    parameters = np.array([[index + 1.0, 2.0 * index, 1.0, 0.5, 0.1]
                           for index in range(count)])
    x = np.linspace(-2, 2 * count, 101)
    actual = composite_pseudo_voigt(x, parameters.ravel(), family="asymmetric_pseudo_voigt", component_count=count)
    expected = sum(asymmetric_pseudo_voigt(x, *row) for row in parameters)
    np.testing.assert_allclose(actual, expected)
    assert len(component_parameter_names("asymmetric_pseudo_voigt", count)) == 5 * count
    assert _validate_model_choice_identity("pseudo_voigt", count, "choice") == f"pseudo_voigt_{count}"


@pytest.mark.parametrize("count", (0, -1, True, 1.5, "3"))
def test_invalid_component_counts_remain_rejected(count):
    with pytest.raises(ValueError, match="positive integer"):
        ModelChoice("pseudo_voigt", count)
    with pytest.raises(ValueError, match="positive integer"):
        component_parameter_names("pseudo_voigt", count)
    with pytest.raises(ValueError, match="component_count"):
        _validate_model_choice_identity("pseudo_voigt", count, "choice")


def test_n_peak_too_few_points_fails_with_actionable_reason():
    region, inputs, records, _ = n_peak_inputs(3, "pseudo_voigt")
    inputs = replace(inputs, fit_masks=tuple(np.arange(x.size) < 12 for x in inputs.x_values))
    results = StagedRegionFitter(region, built_in_acquisition_profile()).fit_voltage_sets(
        inputs, ModelChoice("pseudo_voigt", 3), records,
    )
    assert all(not result.success for result in results)
    assert all("enough active points" in (result.error or "").lower() for result in results)


@pytest.mark.parametrize("family", ("pseudo_voigt", "asymmetric_pseudo_voigt"))
def test_global_fit_can_recover_component_centers_beyond_biased_seed_midpoints(family):
    region, inputs, records, expected = n_peak_inputs(3, family)
    seed_centers = (2210.0, 2218.0, 2234.0)
    inputs = replace(inputs, selected_candidates=tuple(
        replace(candidate, center_cm1=seed_centers[int(candidate.candidate_id.split("-")[-1])],
                width_cm1=20.0)
        for candidate in inputs.selected_candidates
    ))
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), fit_attempts=2,
                                fit_maxfev=1200, fit_tolerance=1e-8, random_seed=7)
    results = fitter.fit_voltage_sets(inputs, ModelChoice(family, 3), records)

    assert all(result.success for result in results)
    np.testing.assert_allclose(
        [[component.center_cm1 for component in result.components] for result in results],
        expected, atol=0.02,
    )
    assert not fitter._last_voltage_fit_diagnostics["active_bounds"]
    assert not fitter._last_voltage_fit_diagnostics["component_identity_ambiguous"]
    assert not fitter._last_voltage_fit_diagnostics["hard_separation_failure"]
    assert max(fitter._last_voltage_fit_diagnostics["center_spans_cm1"]) < 0.02


@pytest.mark.parametrize("actual_count", (1, 2))
def test_three_candidate_pool_can_select_lower_count_and_replay_final_fit(actual_count):
    region, inputs, records, expected = n_peak_inputs(actual_count, "pseudo_voigt")
    extras = tuple(
        PeakCandidate(f"unused-{index}", region.bounds_cm1[1] - 5.0 * (index + 1),
                      0.01, 4.5, 3, 3, 1.0, ())
        for index in range(3 - actual_count)
    )
    region = replace(region, candidate_ids=region.candidate_ids + tuple(
        candidate.candidate_id for candidate in extras
    ))
    inputs = replace(inputs, selected_candidates=inputs.selected_candidates + extras)
    options = dict(fit_attempts=2, fit_maxfev=1200, fit_tolerance=1e-8, random_seed=7)
    progress = []
    recommendation = assess_region_models(
        inputs, region, built_in_acquisition_profile(), records_by_id=records,
        progress_callback=lambda completed, total: progress.append((completed, total)),
        **options,
    )
    choice = ModelChoice("pseudo_voigt", actual_count)
    assert recommendation.recommendation == choice
    assessment = next(item for item in recommendation.assessments if item.choice == choice)
    assert assessment.eligible
    assert progress == [(completed, 18) for completed in range(1, 19)]
    fitter = StagedRegionFitter(region, built_in_acquisition_profile(), **options)
    results = fitter.fit_voltage_sets(
        inputs, choice, records, assessment=assessment,
        assessment_input_sha256=recommendation.assessment_input_sha256,
        decision_status=recommendation.status,
    )
    np.testing.assert_allclose(
        [[component.center_cm1 for component in result.components] for result in results],
        expected, atol=0.02,
    )
    assert all(
        tuple(component.candidate_id for component in result.components)
        == tuple(f"peak-{index}" for index in range(actual_count))
        for result in results
    )
    assert fitter.last_voltage_matrices[0].selected_candidate_ids == region.candidate_ids
    assert fitter.last_matrix_fit_provenance[0].assessment_input_sha256 == recommendation.assessment_input_sha256


@pytest.mark.parametrize("saturated", (False, True))
def test_bounded_global_rounds_rescue_stability_but_not_scientific_rejection(saturated):
    region, inputs, records, _ = n_peak_inputs(1, "pseudo_voigt")
    if saturated:
        inputs = replace(inputs, selected_candidates=tuple(
            replace(candidate, flags=("possible_saturation",))
            for candidate in inputs.selected_candidates
        ))
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1,
        fit_maxfev=1200, fit_tolerance=1e-8, random_seed=7,
    )
    matrix = build_voltage_matrices(region, inputs, records)[0]
    choice = ModelChoice("pseudo_voigt", 1)
    results, provenance = fitter.fit_voltage_matrix(matrix, inputs, choice)
    diagnostics = fitter._last_voltage_fit_diagnostics
    assessment, _ = _pooled_global_assessment(
        inputs, region, fitter.profile, choice, ((matrix, results, provenance, diagnostics),),
    )
    assert all(result.success for result in results)
    assert assessment.eligible is not saturated
    assert diagnostics["optimization_rounds"] == (3 if saturated else 2)
    assert diagnostics["optimization_termination"] == ("round_limit" if saturated else "eligible")
    assert diagnostics["common_basin_start_count"] >= 2
    if saturated:
        assert "possible_saturation" in assessment.rejection_reasons
