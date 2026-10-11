from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.pipeline import (
    _advance_staged_decisions,
    auto_confirm_blocking_codes,
)
from sers_core.types import (
    AnalysisPlanDraft,
    PeakCandidate,
    ResolvedAnalysisPlan,
    SelectedRegion,
)
from tests.test_cli_staged import (
    _candidate_set,
    _peak_first_recommendation,
    _provenance,
    load_local_runner_module,
)


def _assessed_draft(
    *,
    chosen_warning_codes: tuple[str, ...] = (),
    recommendation_warning_codes: tuple[str, ...] = (),
) -> AnalysisPlanDraft:
    profile = built_in_acquisition_profile()
    region = SelectedRegion(
        "region-a",
        (2210.0, 2250.0),
        ("peak-1",),
        "cli_plan",
        "Auto-confirm gate fixture.",
    )
    candidates = replace(
        _candidate_set(profile),
        candidates=(
            PeakCandidate("peak-1", 2240.0, 20.0, 3.0, 1, 1, 1.0, ()),
        ),
    )
    recommendation = _peak_first_recommendation()
    choice = recommendation.recommendation
    assert choice is not None
    recommendation = replace(
        recommendation,
        region_id=region.region_id,
        warning_codes=recommendation_warning_codes,
        assessments=tuple(
            replace(assessment, warning_codes=chosen_warning_codes)
            if assessment.choice == choice
            else assessment
            for assessment in recommendation.assessments
        ),
    )
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=candidates,
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance=_provenance(profile),
    )


def _awaiting_summary_draft(
    *,
    chosen_warning_codes: tuple[str, ...] = (),
) -> AnalysisPlanDraft:
    assessed = _assessed_draft(chosen_warning_codes=chosen_warning_codes)
    return build_analysis_plan_draft(
        lifecycle="awaiting_decisions",
        acquisition_profile=assessed.acquisition_profile,
        candidates=assessed.candidates,
        selected_regions=assessed.selected_regions,
        recommendations=assessed.recommendations,
        preprocessing_provenance=assessed.preprocessing_provenance,
    )


def _summary_lines(plan: AnalysisPlanDraft, capsys) -> list[str]:
    runner = load_local_runner_module()
    runner._print_staged_summary(
        SimpleNamespace(
            write_analysis_plan=None,
            save_diagnostics=None,
            report_output=None,
        ),
        runner.CLIOutcome(
            exit_code=3,
            result=SimpleNamespace(diagnostics={"record_count": 1}, raw_records=()),
            config=None,
            run_spec=SimpleNamespace(source_paths=()),
            analysis_plan=plan,
        ),
    )
    return capsys.readouterr().out.splitlines()


def test_auto_confirm_blocks_recommended_assessment_warning() -> None:
    advanced = _advance_staged_decisions(
        _assessed_draft(chosen_warning_codes=("active_parameter_bound",))
    )

    assert isinstance(advanced, AnalysisPlanDraft)
    assert advanced.lifecycle == "awaiting_decisions"
    assert advanced.partial_decisions == ()


def test_auto_confirm_allows_nonblocking_recommended_warning() -> None:
    advanced = _advance_staged_decisions(
        _assessed_draft(chosen_warning_codes=("baseline_sensitive",))
    )

    assert isinstance(advanced, ResolvedAnalysisPlan)
    assert [decision.origin for decision in advanced.final_decisions] == [
        "cli_auto_unambiguous"
    ]


def test_auto_confirm_blocking_codes_are_sorted_across_warning_sources() -> None:
    recommendation = _assessed_draft(
        chosen_warning_codes=(
            "residual_flags",
            "multi_start_no_common_basin",
            "active_parameter_bound",
        ),
        recommendation_warning_codes=("near_crossing", "baseline_sensitive"),
    ).recommendations[0]

    assert auto_confirm_blocking_codes(recommendation) == (
        "active_parameter_bound",
        "multi_start_no_common_basin",
        "near_crossing",
    )


def test_staged_summary_prints_auto_confirm_blocking_region(capsys) -> None:
    lines = _summary_lines(
        _awaiting_summary_draft(chosen_warning_codes=("active_parameter_bound",)),
        capsys,
    )

    blocked = [
        line for line in lines
        if line.startswith("STAGED_AUTO_CONFIRM_BLOCKED: ")
    ]
    assert blocked == [
        (
            "STAGED_AUTO_CONFIRM_BLOCKED: "
            '{"region_id":"region-a","recommended_family":"pseudo_voigt",'
            '"recommended_component_count":1,'
            '"blocking_codes":["active_parameter_bound"]}'
        )
    ]
    next_action_index = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("STAGED_NEXT_ACTION: ")
    )
    assert lines.index(blocked[0]) < next_action_index


def test_staged_summary_omits_auto_confirm_line_for_unblocked_region(capsys) -> None:
    lines = _summary_lines(
        _awaiting_summary_draft(chosen_warning_codes=("baseline_sensitive",)),
        capsys,
    )

    assert not any(
        line.startswith("STAGED_AUTO_CONFIRM_BLOCKED: ")
        for line in lines
    )
