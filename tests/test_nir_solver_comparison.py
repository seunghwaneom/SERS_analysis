"""Synthetic fixtures for the frozen solver-comparison policy."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.nir_solver_comparison import (
    assert_unchanged,
    classify,
    cross_start,
    cross_start_required,
    match_components,
    protected_snapshot,
    reproduction,
    raw_quantities,
    slopes,
)


def solution(centers, objective=10.0):
    return {"centers": np.asarray(centers).tolist(), "objective": objective}


def test_slope_only_trigger():
    potentials = np.linspace(-0.6, 0, 7)
    left = np.full((7, 1), 2220.0)
    right = left + (potentials - potentials.mean())[:, None] * 0.2
    matched = match_components(left, right, potentials)
    assert matched["max_delta_center"] < 0.1
    assert matched["max_delta_slope"] > 0.1
    assert cross_start_required(0, matched["max_delta_center"], matched["max_delta_slope"])


def test_spot_wide_swap_applies_to_every_potential():
    potentials = np.linspace(-0.6, 0, 7)
    centers = np.column_stack((2220 + potentials, 2230 + 2 * potentials))
    matched = match_components(centers, centers[:, ::-1], potentials)
    assert matched["permutation"] == [1, 0]
    assert matched["max_delta_center"] == 0
    assert matched["max_delta_slope"] == pytest.approx(0, abs=1e-10)
    assert matched["best_cost"] == 0
    assert matched["second_cost"] > 0


def test_per_potential_swaps_cannot_be_stitched():
    potentials = np.linspace(-0.6, 0, 7)
    centers = np.tile([2220.0, 2230.0], (7, 1))
    mixed = centers.copy()
    mixed[::2] = mixed[::2, ::-1]
    matched = match_components(centers, mixed, potentials)
    assert matched["max_delta_center"] == 10
    assert matched["best_cost"] > 0
    assert cross_start_required(0, matched["max_delta_center"], matched["max_delta_slope"])


def test_retained_incumbent_is_not_solver_reproduction():
    potentials = np.linspace(-0.6, 0, 7)
    target = solution(np.full((7, 1), 2220.0), 10)
    worse = solution(np.full((7, 1), 2222.0), 12)
    restart = {"actual_solver_final": worse, "retained_best": target}
    assert not reproduction(restart["actual_solver_final"], target, potentials)
    left = solution(np.full((7, 1), 2222.0), 12)
    matching = match_components(left["centers"], target["centers"], potentials)
    restarts = {name: restart for name in ("L<-L0", "L<-D0", "D<-L0", "D<-D0")}
    assert classify(left, target, matching, restarts, potentials)["classification"] == "unstable"


def test_cross_start_extracts_actual_event_final_not_retained_incumbent():
    import sers_core.fitters as fitters
    from sers_core.models import composite_pseudo_voigt
    from sers_core.types import ModelChoice

    choice = ModelChoice("pseudo_voigt", 1)
    potentials = np.linspace(-0.6, 0, 7)
    x = np.linspace(2200, 2251.2197, 31)
    component = np.array([10.0, 2220.0, 2.0, 0.5])
    y = composite_pseudo_voigt(x, component, family=choice.family, component_count=1)
    names = tuple(f"/synthetic/SPOTD1/spec {v:.2f}V.asc" for v in potentials)
    inputs = fitters.RegionModelInput(
        record_ids=names, filepaths=names, x_values=(x,) * 7,
        corrected_y_values=(y,) * 7, fit_masks=(np.ones(x.size, dtype=bool),) * 7,
        sigma_values=(np.ones(x.size),) * 7, baseline_values=(np.zeros(x.size),) * 7,
        selected_candidates=(), baseline_provenance=(),
    )
    retained = np.array([10.0, 2220.0] * 7 + [2.0, 0.5])
    actual = retained.copy()
    actual[1:14:2] += 2.0
    frame = {"inputs": inputs, "choice": choice, "indices": tuple(range(7)),
             "key": "synthetic", "contract": {"residual_background": "none"}, "calls": []}
    observer = SimpleNamespace(fitters=fitters, frames=[], label="")

    class SyntheticFitter:
        fit_attempts = 2
        fit_maxfev = 1200
        width_parametrization = "sigma"

        def _fit_voltage_set(self, *args, optimization_state, **kwargs):
            optimization_state.audit_rounds.append({"events": [{
                "initial_parameters": {"values": retained.tolist()},
                "final_parameters": {"values": actual.tolist()},
            }]})
            self._last_voltage_fit_diagnostics = {
                "parameters": retained.copy(), "optimization_audit": {"synthetic": True},
            }
            observer.frames.append(frame)

    target = {**frame, "fitter": SyntheticFitter()}
    source = raw_quantities(frame, retained)
    outcome = cross_start(observer, source, target, "L<-D0")
    np.testing.assert_array_equal(outcome["retained_best_parameters"], retained)
    np.testing.assert_array_equal(outcome["actual_solver_final_parameters"], actual)
    assert outcome["actual_solver_final"]["objective"] > source["objective"]
    assert not reproduction(outcome["actual_solver_final"], source, potentials)


def test_unexecuted_restart_has_null_class():
    potentials = np.linspace(-0.6, 0, 7)
    left = solution(np.full((7, 1), 2220.0), 12)
    right = solution(np.full((7, 1), 2222.0), 10)
    matching = match_components(left["centers"], right["centers"], potentials)
    result = classify(left, right, matching, None, potentials)
    assert result["comparison_status"] == "cross_start_unavailable"
    assert result["classification"] is None


def test_production_byte_guard_uses_synthetic_files(tmp_path: Path):
    source = tmp_path / "engine.py"
    source.write_bytes(b"original\n")
    before = protected_snapshot(tmp_path, ["engine.py"])
    assert_unchanged(before, protected_snapshot(tmp_path, ["engine.py"]))
    source.write_bytes(b"changed\n")
    with pytest.raises(RuntimeError, match="Protected production files changed"):
        assert_unchanged(before, protected_snapshot(tmp_path, ["engine.py"]))


def test_ambiguous_matching_withholds_component_equivalence():
    potentials = np.linspace(-0.6, 0, 7)
    centers = np.tile([2220.0, 2220.01], (7, 1))
    matching = match_components(centers, centers, potentials)
    assert matching["matching_ambiguous"]
    left = solution(centers)
    result = classify(left, left, matching, None, potentials)
    assert result["comparison_status"] == "matching_unavailable"
    assert result["classification"] is None


def test_dense_better_and_third_lower_solution():
    potentials = np.linspace(-0.6, 0, 7)
    left = solution(np.full((7, 1), 2220.0), 12)
    right = solution(np.full((7, 1), 2222.0), 10)
    matching = match_components(left["centers"], right["centers"], potentials)
    restarts = {name: {"actual_solver_final": right}
                for name in ("L<-L0", "L<-D0", "D<-L0", "D<-D0")}
    result = classify(left, right, matching, restarts, potentials)
    assert result["classification"] == "dense_better"
    assert result["extra_budget_also_resolved_difference"]
    restarts["D<-L0"] = {"actual_solver_final": {**right, "objective": 9}}
    assert classify(left, right, matching, restarts, potentials)["classification"] == "unstable"


def test_identity_warning_and_metric_slopes():
    potentials = np.linspace(-0.6, 0, 7)
    centers = np.column_stack((2220 + potentials, 2230 - 3 * potentials))
    np.testing.assert_allclose(slopes(centers, potentials), [1, -3])
    assert match_components(centers, centers, potentials, True)["matching_ambiguous"]
