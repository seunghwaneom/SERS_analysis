from __future__ import annotations

from dataclasses import replace
import json
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from tests.test_cli_staged import load_local_runner_module, _candidate_set, _peak_first_recommendation, _provenance, _write_plan
from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.types import PeakCandidate, SelectedRegion


@pytest.fixture
def runner():
    return load_local_runner_module()


def assessed(status="recommended", eligible=(True, True)):
    profile = built_in_acquisition_profile()
    candidates = replace(_candidate_set(profile), candidates=(
        PeakCandidate("peak-1", 2240.0, 20.0, 3.0, 1, 1, 1.0, ()),
    ))
    recommendation = _peak_first_recommendation(
        status=status,
        eligible=eligible,
        finite_aicc=status != "review_required_no_finite_aicc",
        warning_codes=("active_parameter_bound",) if all(eligible) else (),
    )
    return build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile, candidates=candidates,
        selected_regions=(SelectedRegion("peak-first-region", (2230.0, 2250.0),
                                         ("peak-1",), "manual", "fixture"),),
        recommendations=(recommendation,), preprocessing_provenance=_provenance(profile),
    )


def parse(runner, *argv):
    return runner.build_parser().parse_args(list(argv))


@pytest.mark.parametrize("mode", [("--gui",), ("--analysis-type", "uvvis"),
                                  ("--publication-phase", "diagnose")])
@pytest.mark.parametrize("option", [("--decide", "r", "pseudo_voigt", "1"),
                                    ("--decision-reason", "audit"), ("--decided-by", "name")])
def test_decision_modes_fail_before_side_effects(runner, mode, option):
    args = parse(runner, *mode, *option)
    with patch.object(runner, "run_gui") as gui, patch.object(runner, "ensure_project_on_path") as path:
        with pytest.raises(runner.CLIUsageError):
            runner.run_from_args(args)
        assert runner.main([*mode, *option]) == 2
    gui.assert_not_called()
    path.assert_not_called()


def test_decision_accept_override_and_identical_audit(runner):
    original = assessed()
    args = parse(runner, "--decide", "peak-first-region", "pseudo_voigt", "1", "--decided-by", "analyst")
    accepted = runner._apply_staged_decisions(args, original)
    decision = accepted.partial_decisions[0]
    assert decision.origin == "analyst_accept"
    assert decision.decided_by == "analyst" and decision.decided_at is None
    assert decision.override_reason.startswith("auto-v2;")
    assert runner._apply_staged_decisions(args, accepted) is accepted
    override_args = parse(runner, "--decide", "peak-first-region", "asymmetric_pseudo_voigt", "1",
                          "--decision-reason", "  physical justification  ")
    overridden = runner._apply_staged_decisions(override_args, original)
    assert overridden.partial_decisions[0].origin == "analyst_override"
    assert overridden.partial_decisions[0].override_reason == "  physical justification  "
    assert runner._apply_staged_decisions(override_args, overridden) is overridden
    with pytest.raises(runner.CLIUsageError):
        runner._apply_staged_decisions(override_args, accepted)
    assert original.partial_decisions == ()


@pytest.mark.parametrize("argv", [
    ["--decision-reason", "orphan"], ["--decided-by", "orphan"],
    ["--decide", "peak-first-region", "pseudo_voigt", "0"],
    ["--decide", "peak-first-region", "gaussian", "1"],
    ["--decide", "peak-first-region", "pseudo_voigt", "1.5"],
    ["--decide", "missing", "pseudo_voigt", "1"],
    ["--decide", "peak-first-region", "asymmetric_pseudo_voigt", "1"],
    ["--decide", "peak-first-region", "pseudo_voigt", "1", "--decision-reason", "unused"],
    ["--decide", "peak-first-region", "pseudo_voigt", "1", "--decided-by", " "],
    ["--decide", "peak-first-region", "pseudo_voigt", "1", "--discover-only"],
    ["--decide", "peak-first-region", "pseudo_voigt", "1", "--search-range", "2200", "2280"],
    ["--decide", "peak-first-region", "pseudo_voigt", "1", "--decide", "peak-first-region", "pseudo_voigt", "1"],
])
def test_invalid_decisions_are_atomic(runner, argv):
    original = assessed()
    with pytest.raises(runner.CLIUsageError):
        runner._apply_staged_decisions(parse(runner, *argv), original)
    assert original.partial_decisions == ()


def test_failed_and_unauthenticated_decisions_fail_before_load(runner, tmp_path):
    plan = assessed(eligible=(True, False))
    path = tmp_path / "assessed.json"
    _write_plan(path, plan)
    args = parse(runner, "--analysis-plan", str(path), "--base-dir", str(tmp_path),
                 "--decide", "peak-first-region", "asymmetric_pseudo_voigt", "1", "--decision-reason", "audit")
    with patch.object(runner, "load_records_from_dirs") as load, patch.object(runner, "_require_staged_profile_provider") as provider:
        with pytest.raises(runner.CLIUsageError):
            runner.run_from_args(args, run_plots=False)
    load.assert_not_called()
    provider.assert_not_called()
    with pytest.raises(runner.CLIUsageError):
        runner._apply_staged_decisions(args, None)


@pytest.mark.parametrize("existing", ["plan", "diagnostics", "report"])
def test_public_output_collision_prevents_all_companion_writes(runner, tmp_path, existing):
    targets = {"plan": tmp_path / "plan.json", "diagnostics": tmp_path / "diag.json", "report": tmp_path / "report"}
    targets[existing].write_bytes(b"keep me")
    args = parse(runner, "--base-dir", str(tmp_path), "--write-analysis-plan", str(targets["plan"]),
                 "--save-diagnostics", str(targets["diagnostics"]), "--report-output", str(targets["report"]))
    with patch.object(runner, "load_records_from_dirs") as load:
        with pytest.raises(runner.CLIUsageError, match="exist"):
            runner.run_from_args(args, run_plots=False)
    load.assert_not_called()
    assert targets[existing].read_bytes() == b"keep me"
    assert all(not path.exists() for key, path in targets.items() if key != existing)


def test_summary_has_all_fitted_choices_and_warning_payloads_without_nested_values(runner, capsys):
    plan = assessed()
    result = SimpleNamespace(draft=plan, plan=None, diagnostics={"large_array": list(range(10000))},
                             region_results=[])
    spec = SimpleNamespace(source_paths=("source",))
    outcome = runner.CLIOutcome(3, result, None, spec, plan)
    runner._print_staged_summary(parse(runner), outcome)
    lines = capsys.readouterr().out.splitlines()
    rows = [(line.split(": ", 1)[0], json.loads(line.split(": ", 1)[1])) for line in lines]
    assert all(not isinstance(value, (dict, list)) for _, row in rows for value in row.values())
    choices = [row for key, row in rows if key == "STAGED_REGION" and row["row_kind"] == "fitted_choice"]
    assert {(row["family"], row["component_count"]) for row in choices} == {
        ("pseudo_voigt", 1), ("asymmetric_pseudo_voigt", 1)}
    assert {row["warning_codes"] for row in choices} == {"active_parameter_bound"}
    assert all(row["warning_text"] for row in choices)
    assert any(row["action"] == "persist_assessment" for key, row in rows if key == "STAGED_NEXT_ACTION")
    assert "large_array" not in str(rows)


@pytest.mark.parametrize("endpoint", [{"enabled": True, "fraction": 0.03}, {"enabled": False}, None])
def test_report_requested_projection_preserves_endpoint_and_order(endpoint):
    from sers_core.reporting import _render_analysis_report
    requested: dict[str, object] = {"profile_id": "fixture", "normalization": "none", "fitting": {"fit_attempts": 2}}
    if endpoint is not None:
        requested.update(endpoint_leveling=endpoint, processing_order=["sort", "despike", "endpoint_leveling", "normalization"])
    report = _render_analysis_report({"plan": {"preprocessing_provenance": requested}, "records": [], "regions": []})
    blocks = [json.loads(block.split(chr(10) + chr(96) * 3, 1)[0]) for block in report.split(chr(96) * 3 + "json" + chr(10))[1:]]
    matches = [block for block in blocks if isinstance(block, dict) and all(key in block for key in ("profile_id", "normalization", "fitting"))]
    assert matches == [requested]


def two_regions():
    original = assessed()
    second = SelectedRegion(
        "region-2", (2250.0, 2270.0), ("peak-2",), "manual", "Second fixture"
    )
    candidates = replace(
        original.candidates,
        candidates=(
            *original.candidates.candidates,
            PeakCandidate("peak-2", 2260.0, 20.0, 3.0, 1, 1, 1.0, ()),
        ),
    )
    rec = replace(original.recommendations[0], region_id=second.region_id)
    return build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=original.acquisition_profile,
        candidates=candidates, selected_regions=(*original.selected_regions, second),
        recommendations=(*original.recommendations, rec),
        preprocessing_provenance=original.preprocessing_provenance,
    )


def test_partial_audit_survives_multi_region_completion(runner):
    original = two_regions()
    first = parse(runner, "--decide", "peak-first-region", "pseudo_voigt", "1", "--decided-by", "first analyst")
    partial = runner._apply_staged_decisions(first, original)
    assert partial.lifecycle == "awaiting_decisions"
    assert runner._apply_staged_decisions(first, partial) is partial
    complete = runner._apply_staged_decisions(
        parse(runner, "--decide", "region-2", "asymmetric_pseudo_voigt", "1",
              "--decision-reason", "second audit", "--decided-by", "second analyst"),
        partial,
    )
    assert complete.lifecycle == "assessed"
    assert complete.partial_decisions[0] is partial.partial_decisions[0]
    assert [d.decided_by for d in complete.partial_decisions] == ["first analyst", "second analyst"]


def test_decisions_apply_after_both_effective_request_resolutions(runner, tmp_path):
    original = assessed()
    path = tmp_path / "input.json"
    _write_plan(path, original)
    actual_dir = tmp_path / "actual"
    actual_dir.mkdir()
    args = parse(runner, "--base-dir", str(tmp_path), "--analysis-plan", str(path),
                 "--decide", "peak-first-region", "pseudo_voigt", "1")
    captured = []
    def pipeline(records, config, active, **kwargs):
        captured.append(active)
        return SimpleNamespace(plan=None, draft=active, region_results=[], diagnostics={})
    with patch.object(runner, "resolve_analysis_dirs", return_value=[actual_dir]), patch.object(
        runner, "load_records_from_dirs", return_value=([object()], {str(actual_dir): 1})
    ), patch.object(runner, "_require_staged_profile_provider"), patch(
        "sers_core.pipeline.run_analysis_on_records", side_effect=pipeline
    ), patch.object(runner, "_apply_staged_decisions", wraps=runner._apply_staged_decisions) as apply:
        runner.run_from_args(args, run_plots=False)
    assert apply.call_count == 2
    assert captured[0].partial_decisions[0].choice.family == "pseudo_voigt"


def test_summary_stale_reason_and_saved_override_are_not_runnable(runner, tmp_path, capsys):
    original = assessed()
    args = parse(runner, "--write-analysis-plan", str(tmp_path / "assessment.json"))
    result = SimpleNamespace(draft=original, plan=None, diagnostics={}, region_results=[])
    outcome = runner.CLIOutcome(3, result, None, SimpleNamespace(source_paths=("source",)), original)
    runner._print_staged_summary(args, outcome)
    lines = capsys.readouterr().out.splitlines()
    actions = [json.loads(line.split(": ", 1)[1]) for line in lines if line.startswith("STAGED_NEXT_ACTION:")]
    assert actions[0]["action"] == "decide" and actions[0]["runnable"]
    assert "--decide" in actions[0]["command"]
    stale = build_analysis_plan_draft(
        lifecycle="regions_selected", acquisition_profile=original.acquisition_profile,
        candidates=original.candidates, selected_regions=original.selected_regions,
        preprocessing_provenance=original.preprocessing_provenance,
    )
    result = SimpleNamespace(draft=stale, diagnostics={"assessment_invalidation_reason": "assessment_input_mismatch"})
    runner._print_staged_summary(args, runner.CLIOutcome(3, result, None, None, stale))
    lines = capsys.readouterr().out.splitlines()
    actions = [json.loads(line.split(": ", 1)[1]) for line in lines if line.startswith("STAGED_NEXT_ACTION:")]
    assert actions[0]["action"] == "refresh_assessment"
    assert actions[0]["reason_code"] == "assessment_input_mismatch"
    assert not actions[0]["runnable"]


def test_summary_previews_require_complete_saved_plan(runner, tmp_path, capsys):
    original = assessed()
    regions = tuple(replace(original.selected_regions[0], region_id=f"region-{i}") for i in range(11))
    recommendations = tuple(replace(original.recommendations[0], region_id=r.region_id) for r in regions)
    plan = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=original.acquisition_profile,
        candidates=original.candidates, selected_regions=regions, recommendations=recommendations,
        preprocessing_provenance=original.preprocessing_provenance,
    )
    result = SimpleNamespace(draft=plan, diagnostics={})
    outcome = runner.CLIOutcome(3, result, None, None, plan)
    for argv, expected in (((), 11), (("--write-analysis-plan", str(tmp_path / "complete.json")), 8)):
        runner._print_staged_summary(parse(runner, *argv), outcome)
        lines = capsys.readouterr().out.splitlines()
        summary = json.loads(next(line.split(": ", 1)[1] for line in lines if line.startswith("STAGED_SUMMARY:")))
        assert summary["shown_regions"] == expected
        assert summary["total_regions"] == 11 and summary["omitted_regions"] == 11 - expected
        region_rows = [json.loads(line.split(": ", 1)[1]) for line in lines if line.startswith("STAGED_REGION:")]
        assert len([r for r in region_rows if r["row_kind"] == "region"]) == expected
