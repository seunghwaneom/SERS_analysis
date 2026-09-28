from __future__ import annotations

import copy
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
    LEGACY_FIT_POLICY,
    STAGED_FIT_POLICY,
    StagedRegionFitter,
    assess_region_models,
    build_voltage_matrices,
)
from sers_core.types import ModelChoice

from test_fitters import _global_voltage_input


def _solver_result(candidate: np.ndarray, *, status: int = 1) -> SimpleNamespace:
    size = int(candidate.size)
    return SimpleNamespace(
        success=True,
        status=status,
        message="mock-success",
        nfev=2,
        x=np.asarray(candidate, dtype=float).copy(),
        jac=np.eye(size),
        cost=0.5,
        fun=np.zeros(size),
        optimality=0.0,
    )


@pytest.mark.parametrize("policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_voltage_audit_captures_collective_starts_and_warm_reuse(policy) -> None:
    region, inputs, records = _global_voltage_input(points=61)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=2,
        fit_maxfev=3,
        random_seed=19,
        assessment_max_rounds=1,
        policy=policy,
    )
    calls: list[np.ndarray] = []

    def mocked_solver(residuals, candidate, **kwargs):
        del residuals
        calls.append(np.asarray(candidate, dtype=float).copy())
        return _solver_result(np.asarray(candidate, dtype=float))

    with patch("sers_core.fitters.least_squares", mocked_solver):
        fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))

    audit = fitter._last_voltage_fit_diagnostics["optimization_audit"]
    assert audit["schema"] == (
        "sers-a-optimization-audit/v1" if policy == LEGACY_FIT_POLICY
        else "sers-a-optimization-audit/v2"
    )
    assert audit["rng"]["kind"] == "collective_unit_stream"
    assert len(audit["rounds"]) == 1
    events = audit["rounds"][0]["events"]
    assert len(events) == 2
    assert len(calls) == 2
    assert audit["rounds"][0]["solver_call_count"] == 2
    assert audit["rounds"][0]["reused_warm_result_count"] == 2
    assert all(event["warm"]["max_nfev"] == 3 for event in events)
    assert all(event["full"]["reused"] for event in events)
    assert all(event["parent_event_id"] is None for event in events)
    json.dumps(audit, allow_nan=False)


def test_voltage_audit_preserves_exception_and_nonfinite_solver_outcomes() -> None:
    region, inputs, records = _global_voltage_input(points=61)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=2,
        fit_maxfev=1,
        random_seed=3,
        assessment_max_rounds=1,
    )
    calls = 0

    def mocked_solver(residuals, candidate, **kwargs):
        del residuals, kwargs
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("mock warm failure")
        return SimpleNamespace(
            success=False,
            status=0,
            message="nonfinite candidate",
            nfev=None,
            x=np.full_like(candidate, np.nan),
            jac=np.zeros((candidate.size, candidate.size)),
            cost=np.nan,
            fun=np.full(candidate.size, np.nan),
            optimality=np.inf,
        )

    with patch("sers_core.fitters.least_squares", mocked_solver):
        fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))
    events = fitter._last_voltage_fit_diagnostics["optimization_audit"]["rounds"][0]["events"]
    assert events[0]["warm"]["exception"]["type"] == "RuntimeError"
    assert events[0]["full"]["nonfinite_reason"] == "nonfinite_solver_output"
    assert events[0]["full"]["nfev"] is None
    assert events[0]["full"]["nfev_reason"] == "solver_nfev_unavailable"


def test_independent_assessment_audit_keeps_choice_and_record_outcomes() -> None:
    region, inputs, _ = _global_voltage_input(points=61)
    audit: dict[str, dict[str, object]] = {}

    def mocked_curve_fit(model, x, y, p0, **kwargs):
        del model, x, y, kwargs
        parameters = np.asarray(p0, dtype=float)
        return parameters, np.eye(parameters.size)

    with patch("sers_core.fitters.curve_fit", mocked_curve_fit):
        recommendation = assess_region_models(
            inputs,
            region,
            built_in_acquisition_profile(),
            fit_attempts=2,
            fit_maxfev=4,
            random_seed=11,
            optimization_audit=audit,
        )
    assert set(audit) == {
        "pseudo_voigt_1", "asymmetric_pseudo_voigt_1",
        "pseudo_voigt_2", "asymmetric_pseudo_voigt_2",
    }
    assert all(
        len(value["record_runs"]) == len(inputs.record_ids)
        for value in audit.values()
    )
    assert all(
        run["rng"]["kind"] == "collective_unit_stream"
        and len(run["rounds"][0]["events"]) == 2
        for value in audit.values()
        for run in value["record_runs"]
    )
    assert recommendation.assessment_operation == "ready"


@pytest.mark.parametrize("policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_audit_snapshots_do_not_change_after_continuation_rounds(policy) -> None:
    from sers_core.fitters import _VoltageOptimizationState

    region, inputs, records = _global_voltage_input(points=61)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region,
        built_in_acquisition_profile(),
        fit_attempts=1,
        fit_maxfev=1,
        random_seed=5,
        assessment_max_rounds=GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS,
        policy=policy,
    )
    state = _VoltageOptimizationState()

    def solve(residuals, candidate, **kwargs):
        del residuals, kwargs
        vector = np.asarray(candidate, dtype=float).copy()
        vector[0] += 0.01 * state.round_number
        result = _solver_result(vector)
        result.cost = {1: 1.0, 2: 10.0, 3: 5.0}[state.round_number]
        return result

    def run_round(number):
        state.round_number = number
        fitter._fit_voltage_set(
            inputs, ModelChoice("pseudo_voigt", 2), (0, 1, 2),
            matrix.matrix_id, cancel_check=None, optimization_state=state,
        )
        return fitter._last_voltage_fit_diagnostics["optimization_audit"]

    with patch("sers_core.fitters.least_squares", solve):
        first = run_round(1)
        before = copy.deepcopy(first)
        run_round(2)
        final = run_round(3)

    assert first == before
    assert final["rounds"][:1] == before["rounds"]
    first_event = first["rounds"][0]["events"][0]
    second_events = final["rounds"][1]["events"]
    third_event = final["rounds"][2]["events"][0]
    assert second_events[0]["start_kind"] == "continuation"
    assert second_events[1]["start_kind"] == "independent_generated"
    if policy == LEGACY_FIT_POLICY:
        assert third_event["parent_event_id"] == first_event["event_id"]
        assert third_event["parent_event_id"] != second_events[0]["event_id"]
        np.testing.assert_allclose(
            third_event["initial_parameters"]["values"],
            first_event["final_parameters"]["values"],
        )
    else:
        assert second_events[0]["retained_native_objective"] < first_event["retained_native_objective"]
        assert third_event["parent_event_id"] == second_events[0]["event_id"]
        np.testing.assert_allclose(
            third_event["initial_parameters"]["values"],
            second_events[0]["retained_parameters"]["values"],
        )
    first_event["initial_parameters"]["values"][0] = -999.0
    assert final["rounds"][:1] == before["rounds"]
    json.dumps(final, allow_nan=False)


@pytest.mark.parametrize("retain_native_initial", [True, False])
@pytest.mark.parametrize("policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_failed_solver_lineage_depends_on_actual_retained_iterate(
    retain_native_initial, policy,
) -> None:
    from sers_core.fitters import _VoltageOptimizationState

    region, inputs, records = _global_voltage_input(points=61)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1, fit_maxfev=1,
        policy=policy,
    )
    state = _VoltageOptimizationState()

    def solve(residuals, candidate, **kwargs):
        del residuals, kwargs
        result = _solver_result(np.asarray(candidate, dtype=float))
        if state.round_number == 1:
            result.success = False
            result.cost = np.nan
            result.x[:] = np.nan
        return result

    with patch("sers_core.fitters.least_squares", solve):
        for number in (1, 2):
            state.round_number = number
            def run_round():
                fitter._fit_voltage_set(
                    inputs, ModelChoice("pseudo_voigt", 2), (0, 1, 2),
                    matrix.matrix_id, cancel_check=None, optimization_state=state,
                )
            if number == 1 and not retain_native_initial:
                with patch(
                    "sers_core.fitters._VoltageFitEvaluation.residuals",
                    return_value=np.asarray([np.nan]),
                ):
                    run_round()
            else:
                run_round()
    audit = fitter._last_voltage_fit_diagnostics["optimization_audit"]
    regenerated, introduced = audit["rounds"][1]["events"]
    first = audit["rounds"][0]["events"][0]
    assert introduced["start_kind"] == "independent_generated"
    assert first["final_parameters"]["availability"] == "unavailable"
    if policy == LEGACY_FIT_POLICY:
        assert regenerated["start_kind"] == (
            "continuation" if retain_native_initial else "regenerated_start"
        )
        assert regenerated["parent_event_id"] == (
            first["event_id"] if retain_native_initial else None
        )
        assert first["retained_parameters"]["availability"] == (
            "available" if retain_native_initial else "unavailable"
        )
        if retain_native_initial:
            np.testing.assert_allclose(
                regenerated["initial_parameters"]["values"],
                first["retained_parameters"]["values"],
            )
    else:
        assert first["retained_parameters"]["availability"] == "unavailable"
        assert regenerated["start_kind"] == "regenerated_start"
        assert regenerated["parent_event_id"] is None
    assert introduced["parent_event_id"] is None


@pytest.mark.parametrize("reason", ["insufficient_active_points", "no_measurable_signal"])
def test_global_preflight_records_no_solver_execution(reason) -> None:
    region, inputs, records = _global_voltage_input(points=61)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    if reason == "insufficient_active_points":
        inputs = replace(
            inputs,
            fit_masks=tuple(np.arange(len(mask)) < 4 for mask in inputs.fit_masks),
        )
    else:
        inputs = replace(
            inputs,
            corrected_y_values=tuple(np.zeros_like(y) for y in inputs.corrected_y_values),
        )
    fitter = StagedRegionFitter(region, built_in_acquisition_profile())
    with patch("sers_core.fitters.least_squares") as solve:
        fitter._fit_voltage_set(
            inputs, ModelChoice("pseudo_voigt", 2), (0, 1, 2),
            matrix.matrix_id, cancel_check=None,
        )
    solve.assert_not_called()
    audit = fitter._last_voltage_fit_diagnostics["optimization_audit"]
    assert audit["execution"] == "not_executed"
    assert audit["nonexecution_reason"] == reason
    assert audit["rounds"][0]["solver_call_count"] == 0
    assert audit["rounds"][0]["events"] == []
