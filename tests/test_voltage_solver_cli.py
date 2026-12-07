from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import sers_core.fitters as fitters
from sers_core import pipeline
from sers_core.candidate_discovery import record_content_digests
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
)
from sers_core.fitters import LEGACY_FIT_POLICY, STAGED_FIT_POLICY
from sers_core.preprocess import ProjectBaselineProvider
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import CandidateSet, FinalRegionDecision

from test_cli_staged import load_local_runner_module
from test_staged_pipeline import _task8_region_inputs
from test_voltage_solver import _serialized


def _pipeline_case(fit_policy=STAGED_FIT_POLICY):
    records, region, inputs = _task8_region_inputs()
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir="/synthetic",
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
        fit_attempts=2,
        fit_maxfev=1200,
        random_seed=7,
        verbose=False,
    )
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=profile,
        candidates=CandidateSet(
            profile.region_search.search_range_cm1,
            inputs.selected_candidates,
            profile.discovery,
            inputs.record_ids,
            record_content_digests(records),
        ),
        selected_regions=(region,),
        preprocessing_provenance=pipeline._staged_preprocessing_provenance(config),
        schema_version=1 if fit_policy == LEGACY_FIT_POLICY else 2,
    )
    return records, config, selected


def _resolved_assessment(result):
    draft = result.draft
    assert draft is not None
    recommendation = draft.recommendations[0]
    assert recommendation.recommendation is not None
    decided = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=draft.selected_regions,
        recommendations=draft.recommendations,
        partial_decisions=(
            FinalRegionDecision(
                recommendation.region_id,
                recommendation.recommendation,
                "analyst_accept",
                "Reviewed synthetic assessment.",
                "analyst",
                None,
            ),
        ),
        preprocessing_provenance=draft.preprocessing_provenance,
        schema_version=draft.schema_version,
    )
    return resolve_analysis_plan(decided)


def _assessment_audits(plan):
    payload: Any = analysis_plan_to_dict(plan)
    return [
        matrix["optimization"]
        for region in payload["preprocessing_provenance"]["optimization_audit"]["regions"]
        for choice in region["choices"]
        for matrix in choice["matrices"]
    ]


def test_voltage_solver_parser_defaults_and_external_choices() -> None:
    parser = load_local_runner_module().build_parser()
    defaults = parser.parse_args([])
    assert defaults.voltage_solver == "dense-exact"
    assert defaults.covariance_conditioning == "column-scaled"
    assert defaults.noise_model == "roi-first-diff-mad"
    assert parser.parse_args(["--voltage-solver", "lsmr"]).voltage_solver == "lsmr"
    assert parser.parse_args(["--voltage-solver", "dense-exact"]).voltage_solver == "dense-exact"
    assert parser.parse_args(["--noise-model", "flank-ar1-profile"]).noise_model == "flank-ar1-profile"
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--voltage-solver", "dense_exact"])
    assert error.value.code == 2


@pytest.mark.parametrize("solver", ("lsmr", "dense-exact"))
def test_cli_maps_solver_for_both_real_staged_calls(
    tmp_path, monkeypatch, capsys, solver,
) -> None:
    runner = load_local_runner_module()
    x = np.linspace(2200.0, 2280.0, 161)
    for index, voltage in enumerate((0.0, 0.2, 0.4)):
        y = 20.0 + 80.0 * np.exp(-0.5 * ((x - 2240.0 - 0.04 * index) / 1.25) ** 2)
        np.savetxt(tmp_path / f"synthetic_{voltage:.1f}V.asc", np.column_stack((x, y)))
    calls = []
    run_analysis = pipeline.run_analysis_on_records

    def observe_analysis(*args, **kwargs):
        calls.append((kwargs["voltage_solver"], capsys.readouterr().out))
        return run_analysis(*args, **kwargs)

    monkeypatch.setattr(pipeline, "run_analysis_on_records", observe_analysis)
    args = runner.build_parser().parse_args([
        "--base-dir", str(tmp_path),
        "--speed-profile", "fast",
        "--baseline-challengers", "",
        "--fit-attempts", "2",
        "--fit-maxfev", "1200",
        "--plot-scope", "none",
        "--voltage-solver", solver,
    ])
    outcome = runner.run_from_args(args, run_plots=False)
    internal_solver = solver.replace("-", "_")
    assert [choice for choice, _ in calls] == [internal_solver, internal_solver]
    output = "".join(text for _, text in calls) + capsys.readouterr().out
    audits = _assessment_audits(outcome.analysis_plan)
    assert audits
    if internal_solver == "dense_exact":
        assert calls[0][1].splitlines().count("STAGED_VOLTAGE_SOLVER: dense_exact") == 1
        assert output.splitlines().count("STAGED_VOLTAGE_SOLVER: dense_exact") == 1
        assert all(audit["voltage_solver"]["applied"] == internal_solver for audit in audits)
    else:
        assert "STAGED_VOLTAGE_SOLVER:" not in output
        assert all("voltage_solver" not in audit for audit in audits)


@pytest.mark.parametrize("fit_policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_pipeline_dense_solver_reaches_assessment_and_final_audits(fit_policy) -> None:
    records, config, selected = _pipeline_case(fit_policy)
    assessed = pipeline.run_analysis_on_records(
        records, config, selected, assessment_only=True,
        fit_policy=fit_policy, voltage_solver="dense_exact",
    )
    audits = _assessment_audits(assessed.draft)
    assert audits
    assert all(
        audit["voltage_solver"] == {
            "requested": "dense_exact", "applied": "dense_exact", "reason": None,
        }
        for audit in audits
    )
    resolved = _resolved_assessment(assessed)
    final = pipeline.run_analysis_on_records(
        records, config, resolved, fit_policy=fit_policy, voltage_solver="dense_exact",
    )
    assert final.plan is not None
    assert all(fit.success for region in final.region_results for fit in region.fits)
    final_audits = [
        matrix
        for region in final.diagnostics["final_optimization_audit"]["regions"]
        for matrix in region["matrices"]
    ]
    assert final_audits
    assert all(
        audit["voltage_solver"] == {
            "requested": "dense_exact", "applied": "dense_exact", "reason": None,
        }
        for audit in final_audits
    )


@pytest.mark.parametrize("fit_policy", (STAGED_FIT_POLICY, LEGACY_FIT_POLICY))
def test_pipeline_default_and_explicit_lsmr_are_byte_identical(monkeypatch, fit_policy) -> None:
    records, config, selected = _pipeline_case(fit_policy)
    monkeypatch.setattr(fitters, "perf_counter", lambda: 0.0)
    monkeypatch.setattr(pipeline, "perf_counter", lambda: 0.0)
    default = pipeline.run_analysis_on_records(
        records, config, selected, assessment_only=True, fit_policy=fit_policy,
    )
    explicit = pipeline.run_analysis_on_records(
        records, config, selected, assessment_only=True,
        fit_policy=fit_policy, voltage_solver="lsmr",
    )
    assert default.draft is not None and explicit.draft is not None
    assert _serialized(analysis_plan_to_dict(default.draft)) == _serialized(
        analysis_plan_to_dict(explicit.draft)
    )
    assert _serialized(dict(default.diagnostics)) == _serialized(dict(explicit.diagnostics))
    default_final = pipeline.run_analysis_on_records(
        records, config, _resolved_assessment(default), fit_policy=fit_policy,
    )
    explicit_final = pipeline.run_analysis_on_records(
        records, config, _resolved_assessment(explicit),
        fit_policy=fit_policy, voltage_solver="lsmr",
    )
    assert default_final.plan is not None and explicit_final.plan is not None
    assert _serialized(analysis_plan_to_dict(default_final.plan)) == _serialized(
        analysis_plan_to_dict(explicit_final.plan)
    )
    assert _serialized(dict(default_final.diagnostics)) == _serialized(dict(explicit_final.diagnostics))
    assert _serialized(default_final.region_results) == _serialized(explicit_final.region_results)
    assert b'"voltage_solver"' not in _serialized(dict(default_final.diagnostics))
    assert b'"voltage_solver"' not in _serialized(analysis_plan_to_dict(default_final.plan))


def test_pipeline_rejects_lsmr_assessment_for_dense_final_fit() -> None:
    records, config, selected = _pipeline_case()
    assessed = pipeline.run_analysis_on_records(
        records, config, selected, assessment_only=True, voltage_solver="lsmr",
    )
    resolved = _resolved_assessment(assessed)
    working = list(assessed.records)
    region_inputs = pipeline._build_staged_region_inputs(
        working,
        resolved,
        ProjectBaselineProvider(
            maximum_spacing_ratio=resolved.acquisition_profile.discovery.maximum_spacing_ratio,
        ),
        cancel_check=None,
    )
    assert pipeline._assessment_bundle_matches_current_inputs(
        resolved, region_inputs, working, config, voltage_solver="lsmr",
    )
    assert not pipeline._assessment_bundle_matches_current_inputs(
        resolved, region_inputs, working, config, voltage_solver="dense_exact",
    )
    with pytest.raises(ValueError, match="assessment reuse mismatch: screening inputs changed"):
        pipeline._run_staged_final_fits(
            records, working, config, resolved, region_inputs,
            progress_callback=None, cancel_check=None, voltage_solver="dense_exact",
        )
    rejected = pipeline.run_analysis_on_records(
        records, config, resolved, voltage_solver="dense_exact",
    )
    assert rejected.plan is None and not rejected.region_results
    assert rejected.draft is not None
    assert rejected.draft.lifecycle == "regions_selected"
    assert rejected.diagnostics["assessment_invalidation_reason"] == "assessment_input_mismatch"


def test_pipeline_rejects_external_solver_spelling_at_api_boundary() -> None:
    records, config, selected = _pipeline_case()
    with pytest.raises(ValueError, match="voltage_solver must be one of"):
        pipeline.run_analysis_on_records(records, config, selected, voltage_solver="dense-exact")
