from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
    GLOBAL_VOLTAGE_RECOVERY_MAX_ROUNDS,
    StagedRegionFitter,
    _pooled_global_assessment,
    assess_region_models,
    build_region_assessment_scope,
    build_voltage_matrices,
)
from sers_core.types import ModelChoice, is_numerically_recoverable

from iterative_fit_fixtures import (
    DEEP_MATRIX_ID,
    DEEP_COHORT_FILE_SHA256,
    DEEP_MATRIX_INPUT_SHA256,
    deep_underconvergence_fixture,
    saturated_one_peak_fixture,
    write_deep_cohort,
)
from test_fitters import _global_voltage_input


DEFAULT_ASSESSMENT_INPUT_SHA256 = (
    "690d878363730154a89d8b5c4c7790b25a29a0b67e4bbbece14368e03d59ea7e"
)


def _fit_deep(rounds: int):
    region, inputs, records = deep_underconvergence_fixture()
    matrix = build_voltage_matrices(region, inputs, records)[0]
    choice = ModelChoice("pseudo_voigt", 3)
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=1,
        fit_maxfev=1,
        fit_tolerance=1e-8,
        random_seed=7,
        assessment_max_rounds=rounds,
    )
    results, provenance = fitter.fit_voltage_matrix(matrix, inputs, choice)
    diagnostics = dict(fitter._last_voltage_fit_diagnostics)
    assessment, _ = _pooled_global_assessment(
        inputs,
        region,
        fitter.profile,
        choice,
        ((matrix, results, provenance, diagnostics),),
    )
    return region, inputs, records, matrix, results, provenance, diagnostics, assessment


def test_same_range_iterative_refit_recovers_frozen_pilot_fixture() -> None:
    assert GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS == 3
    assert GLOBAL_VOLTAGE_RECOVERY_MAX_ROUNDS == 6
    current = _fit_deep(3)
    recovered = _fit_deep(6)
    current_matrix, current_results, current_provenance = current[3:6]
    current_diagnostics, current_assessment = current[6:8]
    recovered_matrix, recovered_results, recovered_provenance = recovered[3:6]
    recovered_diagnostics, recovered_assessment = recovered[6:8]

    assert current_assessment.fit_status == "fit_failed"
    assert not current_assessment.eligible
    assert current_diagnostics["optimization_termination"] == "round_limit"
    assert {"matrix_fit_failed", "multi_start_no_common_basin"} <= set(
        current_assessment.rejection_reasons
    )
    assert is_numerically_recoverable(current_assessment)
    assert recovered_assessment.fit_status == "fit_success"
    assert recovered_assessment.eligible
    assert recovered_diagnostics["optimization_termination"] == "eligible"
    assert (
        recovered_diagnostics["optimization_round_history"][:3]
        == current_diagnostics["optimization_round_history"]
    )
    current_audit = current_diagnostics["optimization_audit"]
    recovered_audit = recovered_diagnostics["optimization_audit"]
    assert current_audit["schema"] == recovered_audit["schema"] == (
        "sers-a-optimization-audit/v1"
    )
    assert [item["round"] for item in recovered_audit["rounds"]][:3] == [1, 2, 3]
    assert recovered_audit["rounds"][:3] == current_audit["rounds"]
    assert all(item["eligibility"] is not None for item in recovered_audit["rounds"])
    assert all(
        item["requested_start_count"] == item["round"]
        and item["evaluation_budget"] == item["round"]
        for item in recovered_audit["rounds"]
    )
    assert any(
        event["start_kind"] == "continuation"
        and event["parent_event_id"] is not None
        for item in recovered_audit["rounds"][1:]
        for event in item["events"]
    )
    assert {
        phase
        for item in recovered_audit["rounds"]
        for event in item["events"]
        for phase in ("warm", "full")
        if event[phase] is not None
    } == {"warm", "full"}
    json.dumps(recovered_diagnostics["optimization_round_history"], allow_nan=False)

    assert current_matrix.matrix_id == recovered_matrix.matrix_id == DEEP_MATRIX_ID
    assert (
        current_matrix.matrix_input_sha256
        == recovered_matrix.matrix_input_sha256
        == DEEP_MATRIX_INPUT_SHA256
    )
    assert current_matrix.region_bounds_cm1 == recovered_matrix.region_bounds_cm1
    assert current_provenance.assessment_input_sha256 != recovered_provenance.assessment_input_sha256
    expected_centers = np.asarray(
        (
            (11.9, 23.8, 35.7),
            (12.0, 24.0, 36.0),
            (12.1, 24.2, 36.3),
        )
    )
    np.testing.assert_allclose(
        [[component.center_cm1 for component in result.components] for result in recovered_results],
        expected_centers,
        atol=0.05,
    )
    assert not all(result.success for result in current_results)

    region, inputs, records = current[:3]
    profile = built_in_acquisition_profile()
    digest_options = dict(
        random_seed=7,
        fit_attempts=1,
        fit_tolerance=1e-8,
        fit_maxfev=1,
    )
    default_digest = build_region_assessment_scope(
        region, inputs, profile, records, **digest_options
    )[2]
    explicit_default_digest = build_region_assessment_scope(
        region,
        inputs,
        profile,
        records,
        assessment_max_rounds=3,
        **digest_options,
    )[2]
    recovery_digest = build_region_assessment_scope(
        region,
        inputs,
        profile,
        records,
        assessment_max_rounds=6,
        **digest_options,
    )[2]
    assert default_digest == explicit_default_digest == DEFAULT_ASSESSMENT_INPUT_SHA256
    assert recovery_digest != default_digest

    default_audit: dict[str, dict[str, dict[str, object]]] = {}
    recovery_audit: dict[str, dict[str, dict[str, object]]] = {}
    default = assess_region_models(
        inputs,
        region,
        profile,
        records_by_id=records,
        optimization_audit=default_audit,
        **digest_options,
    )
    extended = assess_region_models(
        inputs,
        region,
        profile,
        records_by_id=records,
        assessment_max_rounds=6,
        optimization_audit=recovery_audit,
        **digest_options,
    )
    assert default.status == "no_eligible_model"
    assert default.recommendation is None
    assert len(default.assessments) == 6
    assert not any(item.eligible for item in default.assessments)
    assert extended.status == "ambiguous"
    assert extended.recommendation == ModelChoice("pseudo_voigt", 3)
    assert len(extended.assessments) == 6
    assert set(default_audit) == set(recovery_audit) == {
        "pseudo_voigt_1",
        "asymmetric_pseudo_voigt_1",
        "pseudo_voigt_2",
        "asymmetric_pseudo_voigt_2",
        "pseudo_voigt_3",
        "asymmetric_pseudo_voigt_3",
    }
    for choice_id in default_audit:
        default_entry = default_audit[choice_id][DEEP_MATRIX_ID]
        recovery_entry = recovery_audit[choice_id][DEEP_MATRIX_ID]
        assert (
            recovery_entry["optimization_round_history"][:3]
            == default_entry["optimization_round_history"]
        )
    json.dumps(recovery_audit, allow_nan=False)


def test_frozen_file_cohort_records_full_hashes_before_solver_use(tmp_path) -> None:
    source, hashes = write_deep_cohort(tmp_path)

    assert source.is_dir()
    assert hashes == DEEP_COHORT_FILE_SHA256
    assert len(tuple(source.glob("*.asc"))) == 3


def test_same_range_iterative_refit_unrecoverable_inputs_stop_honestly() -> None:
    region, inputs, records = saturated_one_peak_fixture()
    matrix = build_voltage_matrices(region, inputs, records)[0]
    choice = ModelChoice("pseudo_voigt", 1)
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=1,
        fit_maxfev=1200,
        fit_tolerance=1e-8,
        random_seed=7,
        assessment_max_rounds=6,
    )
    results, provenance = fitter.fit_voltage_matrix(matrix, inputs, choice)
    diagnostics = fitter._last_voltage_fit_diagnostics
    assessment, _ = _pooled_global_assessment(
        inputs,
        region,
        fitter.profile,
        choice,
        ((matrix, results, provenance, diagnostics),),
    )
    assert diagnostics["optimization_rounds"] == 3
    assert diagnostics["optimization_termination"] == "unrecoverable"
    assert assessment.rejection_reasons == ("possible_saturation",)
    assert not is_numerically_recoverable(assessment)
    assert not is_numerically_recoverable(
        replace(assessment, matrix_fit_provenance=())
    )
    assert not is_numerically_recoverable(
        replace(assessment, rejection_reasons=("unknown_numerical_reason",))
    )
    assert not is_numerically_recoverable(
        replace(
            assessment,
            fit_status="fit_success",
            rejection_reasons=("ill_conditioned_covariance",),
        )
    )

    with pytest.raises(ValueError, match="assessment_max_rounds"):
        StagedRegionFitter(region, fitter.profile, assessment_max_rounds=0)
    with pytest.raises(ValueError, match="assessment_max_rounds"):
        StagedRegionFitter(region, fitter.profile, assessment_max_rounds=7)


def test_recovery_retains_competitive_minima_through_round_six() -> None:
    region, inputs, records = _global_voltage_input()
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=3,
        random_seed=7,
        assessment_max_rounds=6,
    )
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
        jacobian[: solution.size] = np.eye(solution.size)
        return SimpleNamespace(
            success=True,
            x=solution,
            jac=jacobian,
            cost=(1.5 if competing else 1.0) / 2.0,
            message="local minimum",
        )

    with patch("sers_core.fitters.least_squares", competing_start):
        fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)

    diagnostics = fitter._last_voltage_fit_diagnostics
    assert diagnostics["optimization_rounds"] == 6
    assert diagnostics["optimization_termination"] == "round_limit"
    assert "multi_start_excess_center_spread" in diagnostics[
        "optimization_rejection_reasons"
    ]
    np.testing.assert_allclose(diagnostics["center_spans_cm1"], (5.0, 5.0))
    assert all(
        "multi_start_excess_center_spread" in item["rejection_reasons"]
        for item in diagnostics["optimization_round_history"]
    )
    audit = diagnostics["optimization_audit"]
    assert [item["round"] for item in audit["rounds"]] == list(range(1, 7))
    assert all(
        item["requested_start_count"] == 3 * item["round"]
        and item["evaluation_budget"] == fitter.fit_maxfev * item["round"]
        for item in audit["rounds"]
    )
    assert all(
        event["start_kind"] in {
            "independent_generated",
            "independent_generated_jitter",
            "continuation",
            "regenerated_start",
        }
        for item in audit["rounds"]
        for event in item["events"]
    )
