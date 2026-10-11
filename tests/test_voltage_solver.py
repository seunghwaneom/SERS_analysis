from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import json

import numpy as np
import pytest

from sers_core.config import built_in_acquisition_profile
import sers_core.fitters as fitters
from sers_core.fitters import (
    DEFAULT_VOLTAGE_SOLVER,
    LEGACY_FIT_POLICY,
    STAGED_FIT_POLICY,
    VOLTAGE_SOLVERS,
    StagedRegionFitter,
    _voltage_audit_payload,
    assess_region_models,
    build_region_assessment_scope,
)
from sers_core.reporting import _a_validate_optimization_audit
from sers_core.types import ModelChoice

from test_fit_performance_accuracy import _fixture


_OPTIONS = {
    "fit_attempts": 2,
    "fit_maxfev": 1200,
    "fit_tolerance": 1e-12,
    "random_seed": 7,
    "assessment_max_rounds": 1,
}


def _json_default(value):
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _serialized(value) -> bytes:
    return json.dumps(
        value, default=_json_default, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


@pytest.mark.parametrize("policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_default_and_explicit_lsmr_are_byte_identical(monkeypatch, policy) -> None:
    region, inputs, records, _ = _fixture(points=81)
    profile = built_in_acquisition_profile()
    monkeypatch.setattr(fitters, "perf_counter", lambda: 0.0)
    default = StagedRegionFitter(region, profile, policy=policy, **_OPTIONS)
    explicit = StagedRegionFitter(
        region, profile, policy=policy, voltage_solver="lsmr", **_OPTIONS,
    )
    choice = ModelChoice("pseudo_voigt", 2)
    observed = default.fit_voltage_sets(inputs, choice, records)
    expected = explicit.fit_voltage_sets(inputs, choice, records)

    assert VOLTAGE_SOLVERS == ("lsmr", "dense_exact")
    assert DEFAULT_VOLTAGE_SOLVER == "lsmr"
    assert all(result.success for result in observed + expected)
    assert _serialized(observed) == _serialized(expected)
    assert _serialized(default.last_voltage_audit) == _serialized(explicit.last_voltage_audit)
    assert _serialized(default._last_voltage_fit_diagnostics) == _serialized(
        explicit._last_voltage_fit_diagnostics
    )
    assert _serialized(default.last_matrix_fit_provenance) == _serialized(
        explicit.last_matrix_fit_provenance
    )
    assert all("voltage_solver" not in audit for audit in default.last_voltage_audit.values())
    assert default.last_matrix_fit_provenance[0].assessment_input_sha256 == (
        explicit.last_matrix_fit_provenance[0].assessment_input_sha256
    )


@pytest.mark.parametrize("policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_dense_exact_matches_or_improves_small_voltage_set_cost(policy) -> None:
    region, inputs, records, _ = _fixture(points=81)
    profile = built_in_acquisition_profile()
    sparse = StagedRegionFitter(region, profile, policy=policy, **_OPTIONS)
    dense = StagedRegionFitter(
        region, profile, policy=policy, voltage_solver="dense_exact", **_OPTIONS,
    )
    choice = ModelChoice("pseudo_voigt", 2)
    expected = sparse.fit_voltage_sets(inputs, choice, records)
    observed = dense.fit_voltage_sets(inputs, choice, records)

    assert all(result.success for result in observed + expected)
    assert dense._last_voltage_fit_diagnostics["winning_full_grid_chi2"] <= (
        sparse._last_voltage_fit_diagnostics["winning_full_grid_chi2"] * (1.0 + 1e-9)
    )
    assert dense._last_voltage_fit_diagnostics["optimization_audit"]["voltage_solver"] == {
        "requested": "dense_exact", "applied": "dense_exact", "reason": None,
    }
    assert dense.last_matrix_fit_provenance[0].assessment_input_sha256 != (
        sparse.last_matrix_fit_provenance[0].assessment_input_sha256
    )


def test_dense_exact_uses_dense_jacobians_for_warm_and_native_solves(monkeypatch) -> None:
    region, inputs, records, _ = _fixture(points=701)
    calls = []
    least_squares = fitters.least_squares

    def solve(residuals, candidate, **kwargs):
        assert kwargs["tr_solver"] == "exact"
        assert kwargs["x_scale"] == "jac"
        assert "jac_sparsity" not in kwargs
        assert "tr_options" not in kwargs
        jacobian = kwargs["jac"](candidate)
        assert isinstance(jacobian, np.ndarray)
        calls.append(jacobian.shape)
        return least_squares(residuals, candidate, **kwargs)

    monkeypatch.setattr(fitters, "least_squares", solve)
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), voltage_solver="dense_exact", **_OPTIONS,
    )
    results = fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)

    assert all(result.success for result in results)
    assert (3 * fitters.GLOBAL_VOLTAGE_FIT_MAX_POINTS_PER_RECORD, 16) in calls
    assert (3 * 701, 16) in calls


@pytest.mark.parametrize(
    "constant,limit,points",
    (
        ("GLOBAL_VOLTAGE_DENSE_SOLVER_PARAMETER_LIMIT", 15, 81),
        ("GLOBAL_VOLTAGE_DENSE_SOLVER_ELEMENT_LIMIT", 3 * 81 * 16 - 1, 81),
        ("GLOBAL_VOLTAGE_DENSE_SOLVER_ELEMENT_LIMIT", 3 * 601 * 16, 701),
    ),
)
def test_dense_exact_size_cutoff_falls_back_to_unchanged_lsmr(
    monkeypatch, constant, limit, points,
) -> None:
    region, inputs, records, _ = _fixture(points=points)
    profile = built_in_acquisition_profile()
    monkeypatch.setattr(fitters, constant, limit)
    sparse = StagedRegionFitter(region, profile, **_OPTIONS)
    fallback = StagedRegionFitter(
        region, profile, voltage_solver="dense_exact", **_OPTIONS,
    )
    choice = ModelChoice("pseudo_voigt", 2)
    expected = sparse.fit_voltage_sets(inputs, choice, records)
    observed = fallback.fit_voltage_sets(inputs, choice, records)
    audit = deepcopy(fallback.last_voltage_audit)

    assert all(result.success for result in observed + expected)
    assert _serialized(observed) == _serialized(expected)
    for run in audit.values():
        assert run.pop("voltage_solver") == {
            "requested": "dense_exact", "applied": "lsmr_fallback", "reason": "size_cutoff",
        }
    assert _serialized(audit) == _serialized(sparse.last_voltage_audit)


def test_dense_exact_size_cutoff_includes_equal_limits(monkeypatch) -> None:
    region, inputs, records, _ = _fixture(points=81)
    monkeypatch.setattr(fitters, "GLOBAL_VOLTAGE_DENSE_SOLVER_PARAMETER_LIMIT", 16)
    monkeypatch.setattr(fitters, "GLOBAL_VOLTAGE_DENSE_SOLVER_ELEMENT_LIMIT", 3 * 81 * 16)
    fitter = StagedRegionFitter(
        region, built_in_acquisition_profile(), voltage_solver="dense_exact", **_OPTIONS,
    )
    fitter.fit_voltage_sets(inputs, ModelChoice("pseudo_voigt", 2), records)
    assert fitter._last_voltage_fit_diagnostics["optimization_audit"]["voltage_solver"] == {
        "requested": "dense_exact", "applied": "dense_exact", "reason": None,
    }


@pytest.mark.parametrize("solver", ("exact", "dense", "", None))
def test_invalid_voltage_solver_raises(solver) -> None:
    region, _, _, _ = _fixture(points=61)
    with pytest.raises(ValueError, match="voltage_solver"):
        StagedRegionFitter(region, built_in_acquisition_profile(), voltage_solver=solver)


def test_assessment_wrapper_and_scope_bind_the_requested_solver() -> None:
    region, inputs, records, _ = _fixture(count=1, points=61)
    profile = built_in_acquisition_profile()
    audit = {}
    options = {**_OPTIONS, "fit_attempts": 1}
    recommendation = assess_region_models(
        inputs, region, profile, records_by_id=records,
        optimization_audit=audit, voltage_solver="dense_exact", **options,
    )
    _, _, dense_digest = build_region_assessment_scope(
        region, inputs, profile, records, voltage_solver="dense_exact", **options,
    )
    _, _, sparse_digest = build_region_assessment_scope(region, inputs, profile, records, **options)
    _, _, explicit_digest = build_region_assessment_scope(
        region, inputs, profile, records, voltage_solver="lsmr", **options,
    )

    assert recommendation.assessment_input_sha256 == dense_digest
    assert dense_digest != sparse_digest == explicit_digest
    for choice in audit.values():
        for entry in choice.values():
            assert entry["optimization_audit"]["voltage_solver"]["applied"] == "dense_exact"
    for assessment in recommendation.assessments:
        assert all(
            provenance.assessment_input_sha256 == dense_digest
            for provenance in assessment.matrix_fit_provenance
        )


def test_dense_exact_rejects_a_digest_bound_to_lsmr() -> None:
    region, inputs, records, _ = _fixture(points=61)
    profile = built_in_acquisition_profile()
    matrices, _, digest = build_region_assessment_scope(region, inputs, profile, records, **_OPTIONS)
    fitter = StagedRegionFitter(region, profile, voltage_solver="dense_exact", **_OPTIONS)
    with pytest.raises(ValueError, match="assessment input integrity mismatch: digest"):
        fitter.fit_voltage_matrix(
            matrices[0], inputs, ModelChoice("pseudo_voigt", 2),
            assessment_input_sha256=digest, expected_selected_choice_id="pseudo_voigt_2",
        )


def _audit_envelope(policy, solver):
    run = _voltage_audit_payload(
        matrix_id="a" * 64, region_id="region", choice=ModelChoice("pseudo_voigt", 2),
        fit_attempts=1, fit_maxfev=10, random_seed=0, rounds=[], policy=policy,
    )
    if solver is not None:
        run["voltage_solver"] = solver
    return {
        "schema": run["schema"], "stage": "final",
        "regions": [{
            "region_id": "region", "assessment_input_sha256": "b" * 64,
            "choice_id": "pseudo_voigt_2", "decision_status": "fit_success",
            "matrices": [run], "record_runs": [],
        }],
    }


@pytest.mark.parametrize("policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
@pytest.mark.parametrize(
    "solver",
    (
        None,
        {"requested": "dense_exact", "applied": "dense_exact", "reason": None},
        {"requested": "dense_exact", "applied": "lsmr_fallback", "reason": "size_cutoff"},
    ),
)
def test_strict_audit_reader_accepts_only_optional_solver_metadata(policy, solver) -> None:
    _a_validate_optimization_audit(_audit_envelope(policy, solver), "audit", "final")


@pytest.mark.parametrize(
    "solver",
    (
        {"requested": "lsmr", "applied": "dense_exact", "reason": None},
        {"requested": "dense_exact", "applied": "exact", "reason": None},
        {"requested": "dense_exact", "applied": "dense_exact", "reason": "size_cutoff"},
        {"requested": "dense_exact", "applied": "lsmr_fallback", "reason": None},
        {"requested": "dense_exact", "applied": "dense_exact", "reason": None, "unknown": 1},
        {"requested": "dense_exact", "applied": "dense_exact"},
    ),
)
def test_strict_audit_reader_rejects_invalid_solver_metadata(solver) -> None:
    with pytest.raises(ValueError):
        _a_validate_optimization_audit(_audit_envelope(STAGED_FIT_POLICY, solver), "audit", "final")


def test_strict_audit_reader_still_rejects_unknown_run_fields() -> None:
    envelope = _audit_envelope(
        STAGED_FIT_POLICY,
        {"requested": "dense_exact", "applied": "dense_exact", "reason": None},
    )
    envelope["regions"][0]["matrices"][0]["unknown"] = 1
    with pytest.raises(ValueError, match="unknown field"):
        _a_validate_optimization_audit(envelope, "audit", "final")
