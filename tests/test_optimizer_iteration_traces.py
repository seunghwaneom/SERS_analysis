"""Optimizer iteration traces: provenance, finiteness, unchanged fits and Panel view.

Evidence here is synthetic (generated spectra); no experimental data is used.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import least_squares as real_least_squares

from random_refit_support import build_withheld_workflow
from sers_core.config import built_in_acquisition_profile
from sers_core.fitters import (
    StagedRegionFitter,
    build_voltage_matrices,
)
from sers_core.types import AnalysisResult, ModelChoice, OptimizerIterationTrace
from sers_panel.convergence_view import convergence_html

from test_fitters import _global_voltage_input

ROOT = Path(__file__).resolve().parents[1]


def _fit(*, strip_callback: bool):
    region, inputs, records = _global_voltage_input(points=61)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=2, fit_maxfev=40,
        random_seed=19, assessment_max_rounds=1,
    )

    def solver(*args, **kwargs):
        if strip_callback:
            kwargs.pop("callback", None)
        return real_least_squares(*args, **kwargs)

    with patch("sers_core.fitters.least_squares", solver):
        fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))
    return fitter, matrix


def test_traces_come_from_real_callbacks_with_provenance() -> None:
    fitter, matrix = _fit(strip_callback=False)
    traces = fitter._last_iteration_traces
    assert traces, "SciPy callbacks must populate traces"
    assert {t.matrix_id for t in traces} == {matrix.matrix_id}
    assert {t.region_id for t in traces} == {"region-global"}
    assert {t.phase for t in traces} <= {"warm", "full"}
    assert any(t.iterations for t in traces)
    for trace in traces:
        assert trace.objective_context in {"bounded_grid", "full_native_grid"}
        if trace.iterations:
            assert trace.iterations[0] == 1  # first actual callback; no synthetic point 0
            assert list(trace.iterations) == sorted(set(trace.iterations))
            assert all(np.isfinite(trace.objectives)) and min(trace.objectives) >= 0.0
            assert all(np.isfinite(trace.elapsed_seconds))
            assert list(trace.elapsed_seconds) == sorted(trace.elapsed_seconds)


def test_callback_does_not_change_fitted_results() -> None:
    with_callback, _ = _fit(strip_callback=False)
    without_callback, _ = _fit(strip_callback=True)
    a = with_callback._last_voltage_fit_diagnostics
    b = without_callback._last_voltage_fit_diagnostics
    assert np.array_equal(a["parameters"], b["parameters"])
    assert a["winning_full_grid_chi2"] == b["winning_full_grid_chi2"]
    assert a["optimizer_calls"] == b["optimizer_calls"]
    assert not any(t.iterations for t in without_callback._last_iteration_traces)


def test_solver_without_callbacks_yields_empty_samples_not_fabricated_ones() -> None:
    region, inputs, records = _global_voltage_input(points=61)
    matrix = build_voltage_matrices(region, inputs, records)[0]
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), fit_attempts=1, fit_maxfev=3,
        random_seed=19, assessment_max_rounds=1,
    )

    def mocked(residuals, candidate, **kwargs):
        size = int(np.asarray(candidate).size)
        return SimpleNamespace(
            success=True, status=1, message="m", nfev=2, x=np.asarray(candidate, float).copy(),
            jac=np.eye(size), cost=0.5, fun=np.zeros(size), optimality=0.0,
        )

    with patch("sers_core.fitters.least_squares", mocked):
        fitter.fit_voltage_matrix(matrix, inputs, ModelChoice("pseudo_voigt", 2))
    assert fitter._last_iteration_traces
    assert not any(t.iterations for t in fitter._last_iteration_traces)
    assert "data-convergence=\"empty\"" in convergence_html(fitter._last_iteration_traces)


def test_full_pipeline_records_traces_and_historical_default_is_unavailable(tmp_path) -> None:
    workflow = build_withheld_workflow(tmp_path)
    result = workflow.result
    assert result is not None
    assert result.optimizer_traces, "fresh final analysis must record traces"
    assert all(isinstance(t, OptimizerIterationTrace) for t in result.optimizer_traces)
    html = convergence_html(result.optimizer_traces, {result.region_results[0].region.region_id: "R1"})
    assert 'data-convergence="available"' in html
    assert 'data-phase="warm"' in html or 'data-phase="full"' in html
    # A result produced without traces (historical / loaded) states it explicitly.
    historical = replace(result, optimizer_traces=None)
    assert historical.optimizer_traces is None
    assert 'data-convergence="unavailable"' in convergence_html(historical.optimizer_traces)
    assert AnalysisResult.__dataclass_fields__["optimizer_traces"].default is None


def test_view_keeps_different_grid_objectives_in_separate_charts() -> None:
    def trace(phase, context, attempt, base):
        return OptimizerIterationTrace(
            "r", "m" * 16, 1, attempt, phase, context,
            (1, 2, 3), (base, base / 2, base / 4), (0.1, 0.2, 0.3),
        )

    html = convergence_html([
        trace("warm", "bounded_grid", 0, 8.0), trace("warm", "bounded_grid", 1, 9.0),
        trace("full", "full_native_grid", 0, 800.0), trace("full", "full_native_grid", 1, 900.0),
    ])
    figures = re.findall(r"<figure.*?</figure>", html, flags=re.S)
    assert len(figures) == 4  # (warm/bounded, full/native) x (iteration, elapsed)
    for figure in figures:
        grids = set(re.findall(r'data-grid="([^"]+)"', figure))
        assert len(grids) == 1
        # Two starts per chart, never the other grid's start overlaid.
        assert figure.count("<path") == 2
    assert "elapsed" in html and "iteration" in html.lower()


def test_scipy_minimum_version_supports_callback() -> None:
    assert "callback" in inspect.signature(real_least_squares).parameters
    requirement = next(
        line for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line.startswith("scipy")
    )
    match = re.fullmatch(r"scipy>=(\d+)\.(\d+)(?:\.\d+)?", requirement.strip())
    assert match, requirement
    assert (int(match[1]), int(match[2])) >= (1, 16)
    pin = re.search(r'"scipy==(\d+)\.(\d+)', (ROOT / "pyproject.toml").read_text())
    assert pin and (int(pin[1]), int(pin[2])) >= (1, 16)


def _step_five(monkeypatch, traces):
    from sers_core.session_workflow import SessionWorkflow
    from sers_core.staged_result_projection import StagedResultRow
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState

    rows = (
        StagedResultRow("r1", "r1", "spot/a.asc", "spot", 0.1, "PV", 1, "component-0",
                        2240.0, 12.0, 20.0, 4.0, 1.2, (), None),
    )
    monkeypatch.setattr(SessionWorkflow, "potential_summary_rows", property(lambda _s: rows))
    session = SessionState(SessionWorkflow())
    session.workflow._state.result = cast(AnalysisResult, SimpleNamespace(
        plan=object(), draft=None, optimizer_traces=traces,
        raw_records=(SimpleNamespace(filepath="spot/a.asc", metadata={}),),
    ))
    section = PotentialResponseSection(session)
    section.render()
    section.summary_layout()
    return session, section


def test_step_five_pane_shows_unavailable_then_recorded_traces(monkeypatch) -> None:
    session, section = _step_five(monkeypatch, None)
    try:
        assert 'data-convergence="unavailable"' in section.convergence_pane.object
        trace = OptimizerIterationTrace(
            "r1", "a" * 16, 1, 0, "full", "full_native_grid", (1, 2), (4.0, 2.0), (0.01, 0.02),
        )
        cast(SimpleNamespace, session.workflow._state.result).optimizer_traces = (trace,)
        section.render()
        assert 'data-convergence="available"' in section.convergence_pane.object
        assert "<svg" in section.convergence_pane.object
    finally:
        session.workflow.close()
