from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from types import SimpleNamespace
import gc
import subprocess
import sys
import tkinter as tk

import pytest

from sers_local_gui import app as app_module
from sers_core.config import (
    RegionSelectionConflict,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    candidate_region_bounds,
)
from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.types import (
    AnalysisPlanDraft,
    AnalysisResult,
    CandidateSet,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    MatrixFitProvenance,
    PeakCandidate,
    ResolvedAnalysisPlan,
    RegionAnalysisResult,
    SelectedRegion,
)
from sers_local_gui.app import (
    AnalysisController,
    SersGuiApp,
    _candidate_display_text,
    _candidate_id_from_display,
    _independent_rebuild_ready,
)
from sers_local_gui.state import create_gui_state
from sers_local_gui.frames import COLORS


@pytest.fixture(autouse=True)
def _collect_tcl_state_on_owner_thread():
    yield
    # Controller/variable callback cycles must be finalized on their Tcl owner
    # thread, not by a later notebook worker's automatic garbage collection.
    gc.collect()


def _run_native_tk_scenario(scenario: str, tmp_path: Path) -> None:
    # Native Tk standard-channel handles outlive pytest's FD capture phases on
    # Windows. Isolate Tk initialization from the controller tests' Tcl runtime.
    completed = subprocess.run(
        [sys.executable, "-c", (
            "import sys; from pathlib import Path; "
            f"from tests.test_local_gui_workflow import {scenario}; "
            f"{scenario}(Path(sys.argv[1]))"
        ), str(tmp_path)],
        capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _candidate_draft():
    profile = built_in_acquisition_profile()
    candidate = PeakCandidate(
        candidate_id="candidate-1",
        center_cm1=2230.0,
        prominence=10.0,
        width_cm1=None,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
        flags=("width_unavailable", "baseline_sensitive"),
    )
    candidates = CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=(candidate,),
        config=profile.discovery,
        record_ids=("sample.asc",),
    )
    return build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=candidates,
        preprocessing_provenance={},
    )


def _draft_result(draft: AnalysisPlanDraft) -> AnalysisResult:
    return AnalysisResult(
        records=(),
        raw_records=(),
        draft=draft,
        plan=None,
        region_results=(),
        diagnostics={},
    )


def _assessed_draft(*, candidate_pool_count: int = 1, recommended_count: int = 1):
    discovered = _candidate_draft()
    candidates = replace(
        discovered.candidates,
        candidates=tuple(
            replace(
                discovered.candidates.candidates[0],
                candidate_id=f"candidate-{index + 1}",
                center_cm1=2230.0 + 5.0 * index,
            )
            for index in range(candidate_pool_count)
        ),
    )
    region = SelectedRegion(
        region_id="region-1",
        bounds_cm1=(2210.0, 2250.0),
        candidate_ids=tuple(candidate.candidate_id for candidate in candidates.candidates),
        selection_origin="automatic",
        rationale="Visible Tk region.",
    )
    choices = tuple(
        ModelChoice(family, count)
        for count in range(1, candidate_pool_count + 1)
        for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
    )
    recommended = ModelChoice("pseudo_voigt", recommended_count)
    recommendation = ComponentRecommendation(
        region_id=region.region_id,
        status="recommended",
        recommendation=recommended,
        assessments=tuple(
            ModelAssessment(
                choice=choice,
                record_count=1,
                n_points=40,
                n_parameters=4,
                neg2_log_likelihood=10.0,
                aic=20.0 + index,
                aicc=21.0 + index,
                bic=22.0 + index,
                covariance_condition=10.0,
                eligible=choice == recommended,
                rejection_reasons=() if choice == recommended else ("fixture",),
                residuals=(),
                fit_status="fit_success" if choice == recommended else "fit_failed",
            )
            for index, choice in enumerate(choices)
        ),
        rationale="Unambiguous fixture evidence.",
        assessment_input_sha256="a" * 64,
    )
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=discovered.acquisition_profile,
        candidates=candidates,
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance=discovered.preprocessing_provenance,
    )


@pytest.mark.parametrize("scenario", ["recommended", "ambiguous", "recommended_override"])
def test_tk_save_decision_without_typed_reason_records_choice_and_status(
    monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    # Given a real controller with an explicitly selected eligible assessment.
    root = tk.Tcl()
    app = object.__new__(SersGuiApp)
    app.state = create_gui_state(root, "D:/data")
    app.state.workflow.draft = _assessed_draft() if scenario == "recommended" else _unresolved_assessed_draft(scenario)
    recommendation = app.state.workflow.draft.recommendations[0]
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    choice = next(item.choice for item in recommendation.assessments if item.eligible and (scenario != "recommended_override" or item.choice != recommendation.recommendation))
    app.state.workflow.decision_choice_var.set(f"{choice.family}/{choice.component_count}")
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(app_module.messagebox, "showerror", lambda title, message: errors.append((title, message)))
    # When saving without any typed rationale.
    app.save_decision()
    # Then the selected decision promotes with automatic evidence.
    assert errors == []
    plan = app.state.workflow.resolved_plan
    assert plan is not None
    saved = plan.final_decisions[0]
    assert saved.choice == choice
    assert saved.origin == ("analyst_accept" if scenario == "recommended" else "analyst_override")
    assert saved.override_reason is not None
    assert saved.override_reason.split("; ")[2] == f"chosen {choice.family}_{choice.component_count} ({recommendation.status})"


def test_tk_decision_preview_matches_saved_reason() -> None:
    # Given a selected ambiguous choice with a read-only evidence preview.
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")
    state.workflow.draft = _unresolved_assessed_draft("ambiguous")
    controller = AnalysisController(SimpleNamespace(state=state))
    controller.sync_decision_controls()
    preview = state.workflow.decision_evidence_var.get()
    # When saved.
    draft = controller.save_decision()
    # Then the preview ships unchanged as the saved reason.
    reason = draft.partial_decisions[0].override_reason
    assert reason is not None
    assert preview.endswith("\n" + reason)


def test_tk_workflow_omits_cpa_2000_comparison_button(tmp_path: Path) -> None:
    _run_native_tk_scenario("_desktop_cpa_absence_scenario", tmp_path)


def _desktop_cpa_absence_scenario(tmp_path: Path) -> None:
    # Given the real desktop entry point and controls.
    root = tk.Tk()
    app = SersGuiApp(SimpleNamespace(DEFAULT_DATA_ROOT=tmp_path, GUI_RECOVERY_PATH=tmp_path / "recovery.json"), root)
    try:
        controls = app.controls
        assert not hasattr(controls, "cpa_button")
        actions = controls.export_button.master
        # When each responsive width is delivered through the real Tk event surface.
        for width, export, cancel in ((280, (9, 0, 1), (10, 0, 1)), (500, (6, 0, 2), (7, 0, 2)), (900, (4, 1, 1), (4, 2, 1))):
            actions.event_generate("<Configure>", width=width)
            # Then export and cancel retain their distinct responsive positions.
            for button, expected in ((controls.export_button, export), (controls.cancel_button, cancel)):
                info = button.grid_info()
                assert tuple(int(info[key]) for key in ("row", "column", "columnspan")) == expected
        # Given ambiguous evidence on the real decision card with no editable reason.
        assert not hasattr(app.options, "decision_reason_entry")
        assert not hasattr(app.state.workflow, "decision_reason_var")
        app.state.workflow.draft = _unresolved_assessed_draft("ambiguous")
        app.controller.sync_decision_controls()
        app._refresh_workflow_controls()
        app._update_buttons()
        preview = app.state.workflow.decision_evidence_var.get()
        assert str(controls.decide_button["state"]) == "normal"
        # When the actual save control is invoked.
        controls.decide_button.invoke()
        # Then its explicit choice resolves with the exact displayed reason.
        plan = app.state.workflow.resolved_plan
        assert plan is not None
        reason = plan.final_decisions[0].override_reason
        assert reason is not None
        assert preview.endswith("\n" + reason)
    finally:
        app.shutdown()


def test_tk_candidate_pool_offers_lower_count_and_promotes_unchanged_pool() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _assessed_draft(candidate_pool_count=3, recommended_count=2)
    app = object.__new__(SersGuiApp)
    app.state = state
    controller = AnalysisController(app)
    controller.sync_decision_controls()

    assert tuple(state.workflow.decision_choices_var.get()) == ("pseudo_voigt/2",)
    assert state.workflow.decision_choice_var.get() == "pseudo_voigt/2"
    controller.save_decision()
    plan = controller.promote()

    assert controller.can_run
    assert plan.final_decisions[0].choice == ModelChoice("pseudo_voigt", 2)
    assert plan.selected_regions[0].candidate_ids == (
        "candidate-1", "candidate-2", "candidate-3",
    )


def _assessed_multi_region_draft():
    first = _assessed_draft()
    assert first.candidates is not None
    first_candidate = first.candidates.candidates[0]
    second_candidate = replace(
        first_candidate,
        candidate_id="candidate-2",
        center_cm1=2270.0,
    )
    candidates = replace(
        first.candidates,
        candidates=(*first.candidates.candidates, second_candidate),
    )
    second_region = replace(
        first.selected_regions[0],
        region_id="region-2",
        bounds_cm1=(2250.0, 2290.0),
        candidate_ids=("candidate-2",),
        rationale="Second visible Tk region.",
    )
    second_recommendation = replace(
        first.recommendations[0],
        region_id=second_region.region_id,
    )
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=first.acquisition_profile,
        candidates=candidates,
        selected_regions=(*first.selected_regions, second_region),
        recommendations=(*first.recommendations, second_recommendation),
        preprocessing_provenance=first.preprocessing_provenance,
    )


def _unresolved_assessed_draft(scenario: str):
    if scenario == "partial":
        draft = _assessed_multi_region_draft()
        choice = draft.recommendations[0].recommendation
        assert choice is not None
        decision = FinalRegionDecision(
            region_id=draft.selected_regions[0].region_id,
            choice=choice,
            origin="analyst_accept",
            override_reason=None,
            decided_by="Tk analyst",
            decided_at=None,
        )
        return build_analysis_plan_draft(
            lifecycle="awaiting_decisions",
            acquisition_profile=draft.acquisition_profile,
            candidates=draft.candidates,
            selected_regions=draft.selected_regions,
            recommendations=draft.recommendations,
            partial_decisions=(decision,),
            preprocessing_provenance=draft.preprocessing_provenance,
        )

    draft = _assessed_draft()
    recommendation = draft.recommendations[0]
    if scenario == "ambiguous":
        assessments = tuple(
            replace(
                assessment,
                eligible=True,
                rejection_reasons=(),
                fit_status="fit_success",
            )
            if index == 1
            else assessment
            for index, assessment in enumerate(recommendation.assessments)
        )
        recommendation = replace(
            recommendation,
            status="ambiguous",
            assessments=assessments,
            rationale="Two eligible alternatives require analyst review.",
        )
    elif scenario == "recommended_override":
        recommendation = replace(
            recommendation,
            assessments=tuple(
            replace(
                assessment,
                eligible=True,
                rejection_reasons=(),
                fit_status="fit_success",
            )
                if index == 1
                else assessment
                for index, assessment in enumerate(recommendation.assessments)
            ),
            rationale="Two eligible assessed choices with one recommendation.",
        )
    elif scenario == "no_eligible_model":
        recommendation = replace(
            recommendation,
            status="no_eligible_model",
            recommendation=None,
            assessments=tuple(
                replace(
                    assessment,
                    eligible=False,
                    rejection_reasons=("fixture",),
                )
                for assessment in recommendation.assessments
            ),
            rationale="No eligible model fixture.",
        )
    else:
        raise AssertionError(f"Unknown scenario: {scenario}")
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=draft.selected_regions,
        recommendations=(recommendation,),
        preprocessing_provenance=draft.preprocessing_provenance,
    )


def _numerically_recoverable_draft():
    draft = _unresolved_assessed_draft("no_eligible_model")
    recommendation = draft.recommendations[0]
    assessment = replace(
        recommendation.assessments[0],
        rejection_reasons=("matrix_fit_failed", "multi_start_no_common_basin"),
        fit_status="fit_failed",
        matrix_fit_provenance=(MatrixFitProvenance(
            matrix_id="1" * 64,
            matrix_input_sha256="2" * 64,
            assessment_input_sha256="a" * 64,
            choice_id="pseudo_voigt_1",
            fit_status="fit_failed",
            decision_status="no_eligible_model",
            objective_row_ids=(),
            center_covariance=None,
            covariance_method=None,
            covariance_source=None,
            used_all_active_native_points=True,
        ),),
    )
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=draft.selected_regions,
        recommendations=(replace(
            recommendation,
            assessments=(assessment, *recommendation.assessments[1:]),
        ),),
        preprocessing_provenance=draft.preprocessing_provenance,
    )


def test_basic_state_uses_visible_built_in_profile_without_scalar_controls() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    assert state.ui_mode_var.get() == "basic"
    assert state.workflow.profile.profile_id == "nir-cn-v1"
    assert "nir-cn-v1" in state.workflow.profile_display_var.get()
    assert not hasattr(state, "roi_mode_var")


@pytest.mark.parametrize("support, total, percent", ((1, 1, 100), (2, 3, 67), (2, 7, 29)))
def test_candidate_display_prioritizes_readable_evidence_and_preserves_identity(
    support: int, total: int, percent: int,
) -> None:
    candidate_id = "peak-de127031af7258c2ef7aad63c96fc5b60b6cde02f18bce5"
    draft = _candidate_draft()
    assert draft.candidates is not None
    candidate = replace(
        draft.candidates.candidates[0], candidate_id=candidate_id,
        support_record_count=support, total_record_count=total,
        support_fraction=support / total,
    )
    display = _candidate_display_text(
        candidate,
        included=True,
        ordinal=1,
    )

    assert display == f"[IN] P1 · 2230.0 cm⁻¹ · {support}/{total} spectra ({percent}%)"
    assert candidate.candidate_id == candidate_id


def test_candidate_selection_uses_visible_index_identity_mapping() -> None:
    class CandidateList:
        @staticmethod
        def curselection() -> tuple[int, ...]:
            return (1,)

    selected: list[tuple[str, ...]] = []
    app = object.__new__(SersGuiApp)
    app._visible_candidate_ids = ("candidate-1", "candidate-2")
    app.controller = SimpleNamespace(
        select_candidate_ids=lambda ids: selected.append(ids)
    )
    app.state = SimpleNamespace(
        status_var=SimpleNamespace(set=lambda _value: None)
    )
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None

    app.select_candidates(CandidateList())

    assert selected == [("candidate-2",)]


def test_tk_multi_peak_merge_uses_only_highlighted_candidate_rows() -> None:
    class CandidateList:
        @staticmethod
        def curselection() -> tuple[int, ...]:
            return (0, 2)

    merged: list[tuple[str, ...] | None] = []
    statuses: list[str] = []
    app = object.__new__(SersGuiApp)
    app._visible_candidate_ids = ("candidate-1", "candidate-2", "candidate-3")
    app.controller = SimpleNamespace(
        merge_selected_candidates=lambda ids: merged.append(ids)
    )
    app.state = SimpleNamespace(
        status_var=SimpleNamespace(set=lambda value: statuses.append(value))
    )
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None

    app.merge_selected_candidates(CandidateList())  # type: ignore[arg-type]

    assert merged == [("candidate-1", "candidate-3")]
    assert statuses == ["2 candidate(s) merged into one region"]


def test_tk_confirm_regions_commits_only_previously_included_candidates(
    monkeypatch,
) -> None:
    class CandidateList:
        @staticmethod
        def curselection() -> tuple[int, ...]:
            return (1,)

        @staticmethod
        def get(_index: int) -> str:
            return "P2 · 2270.0 cm⁻¹ · 100% support"

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    draft = _candidate_draft()
    assert draft.candidates is not None
    second_candidate = replace(
        draft.candidates.candidates[0],
        candidate_id="candidate-2",
        center_cm1=2270.0,
    )
    state.workflow.draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=draft.acquisition_profile,
        candidates=replace(
            draft.candidates,
            candidates=(*draft.candidates.candidates, second_candidate),
        ),
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controls = SimpleNamespace(candidate_listbox=CandidateList())
    app._visible_candidate_ids = ("candidate-1", "candidate-2")
    app.controller = AnalysisController(app)
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )
    assert state.workflow.selected_candidate_ids == set()

    app.select_regions()

    assert state.workflow.draft.lifecycle == "discovered"
    assert errors == [
        ("Region selection", "Select at least one discovered or manual region.")
    ]


def test_workflow_focus_order_matches_the_analysis_task_sequence() -> None:
    paths = SimpleNamespace(source_entry="source", browse_button="browse")
    options = SimpleNamespace(
        analysis_type_buttons=("nir", "uvvis"),
        mode_buttons=("guided", "advanced"),
        decision_region_combo="decision-region",
        decision_choice_check_frame="decision-checks",
    )
    controls = SimpleNamespace(
        candidate_listbox="candidate-list",
        select_candidate_button="include",
        deselect_candidate_button="exclude",
        merge_candidate_button="merge",
        clear_merge_button="unmerge",
        discover_button="discover",
        select_button="confirm",
        assess_button="assess",
        refit_button="iterative-refit",
        widen_button="widen-reassess",
        decide_button="save-decision",
        run_button="run",
        export_button="export",
        cancel_button="cancel",
    )

    focus_order = app_module._workflow_focus_order(paths, options, controls)

    assert focus_order == (
        "source",
        "browse",
        "nir",
        "uvvis",
        "guided",
        "advanced",
        "candidate-list",
        "include",
        "exclude",
        "merge",
        "unmerge",
        "discover",
        "confirm",
        "assess",
        "iterative-refit",
        "widen-reassess",
        "save-decision",
        "run",
        "export",
        "cancel",
        "decision-region",
        "decision-checks",
    )


def test_controller_preserves_width_and_sensitivity_evidence() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _candidate_draft()
    controller = AnalysisController(SimpleNamespace(state=state))
    text = controller._evidence_text(
        _draft_result(state.workflow.draft)
    )
    assert "width=unavailable" in text
    assert "baseline_sensitive" in text


def test_manual_region_selection_replaces_immutable_draft() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    original = _candidate_draft()
    state.workflow.draft = original
    state.workflow.manual_bounds_var.set("2210, 2250")
    controller = AnalysisController(SimpleNamespace(state=state))
    replacement = controller.select_regions()
    assert replacement is not original
    assert replacement.lifecycle == "regions_selected"
    assert replacement.selected_regions[-1].bounds_cm1 == (2210.0, 2250.0)


def test_tk_direct_region_selection_refuses_touching_regions() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    original = _candidate_draft()
    assert original.candidates is not None
    state.workflow.draft = original
    candidate = original.candidates.candidates[0]
    _, high = candidate_region_bounds(
        original.acquisition_profile,
        (candidate,),
        original.candidates.search_range_cm1,
    )
    state.workflow.selected_candidate_ids.add(candidate.candidate_id)
    state.workflow.manual_bounds_var.set(f"{high}, {high + 10.0}")
    controller = AnalysisController(SimpleNamespace(state=state))

    with pytest.raises(RegionSelectionConflict) as raised:
        controller.select_regions()

    assert raised.value.reason_code == "overlap"
    assert raised.value.region_ids[0] == "candidate-1"
    assert len(raised.value.region_ids) == 2
    assert state.workflow.draft is original
    assert state.workflow.selected_candidate_ids == {"candidate-1"}


def test_cancel_check_raises_without_publishing_partial_state() -> None:
    app = object.__new__(SersGuiApp)
    app.cancel_event = __import__("threading").Event()
    app.cancel_event.set()
    with pytest.raises(CancelledError):
        app._cancel_check()


def test_tk_config_uses_native_intensity_by_default() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.base_dir_var.set("D:/data")
    app = object.__new__(SersGuiApp)
    app.state = state

    config = app._config()

    provenance = dict(state.workflow.draft.preprocessing_provenance)
    despike = dict(provenance["despike"])

    assert config.despike_enabled is True
    assert config.despike_threshold == 8.0
    assert config.despike_max_passes == 3
    assert config.despike_max_width_cm1 == 2.0
    assert config.spectrum_normalization == "none"
    assert provenance["normalization"] == "none"
    assert despike["enabled"] is True
    assert despike["threshold"] == 8.0
    assert despike["max_passes"] == 3
    assert despike["max_width_cm1"] == 2.0


def test_tk_config_preserves_saved_explicit_despike_off_settings() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.base_dir_var.set("D:/data")
    profile = state.workflow.profile
    state.workflow.draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile,
        preprocessing_provenance={
            "normalization": "background_match",
            "despike": {
                "enabled": False,
                "threshold": 7.0,
                "max_passes": 2,
                "max_width_cm1": 0.8,
            },
        },
    )
    app = object.__new__(SersGuiApp)
    app.state = state

    config = app._config()

    assert config.spectrum_normalization == "background_match"
    assert config.despike_enabled is False
    assert config.despike_threshold == 7.0
    assert config.despike_max_passes == 2
    assert config.despike_max_width_cm1 == 0.8


def test_default_tk_draft_provenance_reaches_real_pipeline() -> None:
    from datetime import datetime
    from unittest.mock import patch

    import numpy as np

    from sers_core.candidate_discovery import record_content_digests
    from sers_core.pipeline import run_analysis_on_records
    from sers_core.types import SpectralRecord

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.base_dir_var.set("D:/data")
    app = object.__new__(SersGuiApp)
    app.state = state
    profile = state.workflow.profile
    config = app._config()
    x = np.linspace(2200.0, 2280.0, 81)
    record = SpectralRecord(
        filepath="D:/data/sample.asc",
        datetime=datetime(2026, 1, 1),
        voltage=0.0,
        suffix=0,
        spot_folder="SPOT A1",
        spot_letter="A",
        wavenumbers=x,
        intensities=np.linspace(1.0, 2.0, x.size),
        metadata={},
    )
    candidates = CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=(),
        config=profile.discovery,
        record_ids=(record.filepath,),
        record_digests=record_content_digests([record]),
    )

    with (
        patch(
            "sers_core.pipeline._prepare_staged_working_records",
            return_value=[record],
        ),
        patch(
            "sers_core.pipeline.discover_peak_candidates",
            return_value=candidates,
        ),
    ):
        result = run_analysis_on_records([record], config, state.workflow.draft)

    assert result.draft is not None
    assert result.draft.lifecycle == "discovered"
    provenance = dict(result.draft.preprocessing_provenance)
    despike = dict(provenance["despike"])
    assert provenance["normalization"] == "none"
    assert despike["enabled"] is True
    assert despike["threshold"] == 8.0
    assert despike["max_passes"] == 3
    assert despike["max_width_cm1"] == 2.0


def test_tk_advanced_overrides_replace_profile_and_invalidate_draft() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    controller = AnalysisController(SimpleNamespace(state=state))
    original = state.workflow.draft

    replacement = controller.apply_advanced_overrides(
        {"minimum_width_cm1": 0.75}
    )

    assert replacement.lifecycle == "needs_discovery"
    assert replacement.candidates is None
    assert replacement.acquisition_profile.profile_id.startswith("nir-cn-v1@")
    assert replacement.acquisition_profile.profile_id != original.acquisition_profile.profile_id
    assert state.workflow.profile_source_kind == "ui_override"


def test_tk_candidate_selection_and_merge_do_not_implicitly_select_every_suggestion() -> None:
    base_profile = built_in_acquisition_profile()
    profile = replace(
        base_profile,
        region_search=replace(
            base_profile.region_search,
            suggested_region_width_cm1=10.0,
        ),
    )
    candidates = CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=tuple(
            PeakCandidate(
                candidate_id=f"candidate-{index}",
                center_cm1=2210.0 + index * 20.0,
                prominence=10.0,
                width_cm1=4.0,
                support_record_count=1,
                total_record_count=1,
                support_fraction=1.0,
                observations=(),
            )
            for index in range(1, 4)
        ),
        config=profile.discovery,
        record_ids=("sample.asc",),
    )
    draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=candidates,
        suggested_regions=(),
        preprocessing_provenance={},
    )
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = draft
    controller = AnalysisController(SimpleNamespace(state=state))

    replacement = controller.select_regions(
        candidate_ids=("candidate-1",),
        merged_candidate_groups=(("candidate-2", "candidate-3"),),
    )

    assert tuple(region.candidate_ids for region in replacement.selected_regions) == (
        ("candidate-1",),
        ("candidate-2", "candidate-3"),
    )
    assert (
        replacement.selected_regions[0].bounds_cm1[1]
        < replacement.selected_regions[1].bounds_cm1[0]
    )


@pytest.mark.parametrize(
    ("flags", "width", "domain", "expected"),
    [
        (("suspected_overlap",), 22.0, (1700.0, 2600.0), (1960.0, 2060.0)),
        ((), 22.0, (1700.0, 2600.0), (1984.0, 2036.0)),
        (("suspected_overlap",), None, (1700.0, 2600.0), (1984.0, 2036.0)),
        (("suspected_overlap",), 22.0, (1990.0, 2040.0), (1990.0, 2040.0)),
    ],
)
def test_tk_and_explorer_use_observed_overlap_width(flags, width, domain, expected) -> None:
    from sers_core.explorer_redesign import StagedExplorerController

    base = _candidate_draft()
    candidates = replace(
        base.candidates,
        search_range_cm1=domain,
        candidates=tuple(
            replace(
                base.candidates.candidates[0],
                candidate_id=f"overlap-{index}",
                center_cm1=center,
                width_cm1=width,
                flags=flags,
            )
            for index, center in enumerate((2004.0, 2016.0))
        ),
    )
    draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=base.acquisition_profile,
        candidates=candidates,
        preprocessing_provenance={},
    )
    ids = tuple(candidate.candidate_id for candidate in candidates.candidates)
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")
    state.workflow.draft = draft
    tk_controller = AnalysisController(SimpleNamespace(state=state))
    tk_region = tk_controller.select_regions(
        candidate_ids=(), merged_candidate_groups=(ids,)
    ).selected_regions[0]
    explorer = StagedExplorerController(
        mode="basic",
        acquisition_profile=base.acquisition_profile,
        discover_candidates=lambda _records, _profile: candidates,
        assess_regions=lambda _records, _draft: (),
        profile_source_kind="built_in",
    )
    explorer.preview(("sample.asc",))
    notebook_region = explorer.select_regions(
        merged_candidate_groups=(ids,)
    ).selected_regions[0]
    assert tk_region.bounds_cm1 == notebook_region.bounds_cm1 == expected
    assert tk_region.candidate_ids == notebook_region.candidate_ids == ids


def test_broad_overlap_window_merges_all_intersecting_suggestions() -> None:
    from sers_core.pipeline import _suggest_staged_regions

    base = _candidate_draft()
    candidates = replace(
        base.candidates,
        search_range_cm1=(1700.0, 2600.0),
        candidates=tuple(
            replace(
                base.candidates.candidates[0],
                candidate_id=f"candidate-{index}",
                center_cm1=center,
                width_cm1=width,
                flags=flags,
            )
            for index, (center, width, flags) in enumerate(
                ((1990.0, 4.0, ()), (2040.0, 4.0, ()), (2060.0, 40.0, ("suspected_overlap",)))
            )
        ),
    )
    profile = replace(
        base.acquisition_profile,
        region_search=replace(
            base.acquisition_profile.region_search,
            search_range_cm1=(1700.0, 2600.0),
        ),
    )
    regions = _suggest_staged_regions(profile, candidates)
    assert len(regions) == 1
    assert regions[0].bounds_cm1 == (1970.0, 2140.0)
    assert regions[0].candidate_ids == ("candidate-0", "candidate-1", "candidate-2")


def test_tk_run_button_is_disabled_until_the_plan_is_resolved() -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controls = SimpleNamespace(
        discover_button=Button(),
        select_button=Button(),
        assess_button=Button(),
        decide_button=Button(),
        run_button=Button(),
        cancel_button=Button(),
    )

    app._update_buttons()
    assert app.controls.run_button.state == "disabled"

    state.workflow.resolved_plan = object()  # type: ignore[assignment]
    app._update_buttons()
    assert app.controls.run_button.state == "disabled"


def test_tk_run_button_is_enabled_after_unambiguous_model_assessment() -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _assessed_multi_region_draft()
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controls = SimpleNamespace(
        discover_button=Button(),
        select_button=Button(),
        assess_button=Button(),
        decide_button=Button(),
        run_button=Button(),
        cancel_button=Button(),
    )

    app._update_buttons()

    assert app.controls.run_button.state == "normal"


def test_tk_final_analysis_after_global_assessment_accepts_recommended_choices(
    monkeypatch,
) -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _assessed_multi_region_draft()
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    state.base_dir_var.set("D:/data")
    calls: list[object] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )

    def run_plan(plan, *, assessment_only: bool = False, **_snapshot):
        assert assessment_only is False
        calls.append(plan)
        return AnalysisResult(
            records=(),
            raw_records=(),
            draft=None,
            plan=plan,
            region_results=tuple(
                RegionAnalysisResult(
                    region=region,
                    recommendation=recommendation,
                    final_decision=decision,
                    fits=(),
                    summaries={},
                )
                for region, recommendation, decision in zip(
                    plan.selected_regions,
                    state.workflow.draft.recommendations,
                    plan.final_decisions,
                    strict=True,
                )
            ),
            diagnostics={},
        )

    app._run_plan = run_plan
    app._start = lambda _label, operation: operation()

    app.run_final()

    assert errors == []
    assert len(calls) == 1
    plan = calls[0]
    assert plan is state.workflow.resolved_plan
    assert isinstance(plan, ResolvedAnalysisPlan)
    assert tuple(decision.region_id for decision in plan.final_decisions) == (
        "region-1",
        "region-2",
    )
    assert {decision.origin for decision in plan.final_decisions} == {
        "analyst_accept"
    }


@pytest.mark.parametrize(
    "scenario",
    ("ambiguous", "no_eligible_model"),
)
def test_tk_final_analysis_remains_gated_for_unresolved_assessments(
    monkeypatch,
    scenario: str,
) -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft(scenario)
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    app.controls = SimpleNamespace(
        discover_button=Button(),
        select_button=Button(),
        assess_button=Button(),
        decide_button=Button(),
        run_button=Button(),
        cancel_button=Button(),
    )
    calls: list[object] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )
    app._run_plan = lambda plan, **_snapshot: calls.append(plan)
    app._start = lambda _label, operation: operation()

    app._update_buttons()
    app.run_final()

    assert app.controls.run_button.state == "disabled"
    assert app.controls.decide_button.state == ("normal" if scenario == "ambiguous" else "disabled")
    assert state.workflow.resolved_plan is None
    assert calls == []
    assert errors == [
        (
            "Plan resolution",
            "Save decisions for every selected region before running.",
        )
    ]


def test_tk_no_eligible_assessment_exposes_no_reason_gated_override() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft("no_eligible_model")
    controller = AnalysisController(SimpleNamespace(state=state))

    controller.sync_decision_controls()

    recommendation = state.workflow.draft.recommendations[0]
    assert recommendation.status == "no_eligible_model"
    assert tuple(state.workflow.decision_choices_var.get()) == ()
    assert state.workflow.decision_choice_var.get() == ""

    with pytest.raises(ValueError, match="eligible model"):
        controller.save_decision()
    assert state.workflow.draft.partial_decisions == ()


def test_tk_widen_button_only_enables_for_active_no_eligible_region() -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft("no_eligible_model")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    app.controls = SimpleNamespace(
        discover_button=Button(),
        select_button=Button(),
        assess_button=Button(),
        widen_button=Button(),
        decide_button=Button(),
        run_button=Button(),
        cancel_button=Button(),
    )

    app._update_buttons()
    assert app.controls.widen_button.state == "normal"

    no_eligible_draft = state.workflow.draft
    for bounds_cm1 in ((2200.0, 2230.0), (2230.0, 2280.0)):
        edge_region = replace(
            no_eligible_draft.selected_regions[0],
            bounds_cm1=bounds_cm1,
        )
        state.workflow.draft = build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=no_eligible_draft.acquisition_profile,
            candidates=no_eligible_draft.candidates,
            selected_regions=(edge_region,),
            recommendations=no_eligible_draft.recommendations,
            preprocessing_provenance=no_eligible_draft.preprocessing_provenance,
        )
        app.controller.sync_decision_controls()
        app._update_buttons()
        assert app.controls.widen_button.state == "disabled", bounds_cm1

    state.workflow.draft = _assessed_draft()
    app.controller.sync_decision_controls()
    app._update_buttons()
    assert app.controls.widen_button.state == "disabled"


def test_tk_widen_and_reassess_expands_range_and_runs_one_assessment(monkeypatch) -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft("no_eligible_model")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    state.base_dir_var.set("D:/data")
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    calls: list[tuple[object, bool]] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )

    def run_plan(plan, *, assessment_only: bool = False, **_snapshot):
        calls.append((plan, assessment_only))
        return _draft_result(plan)

    app._run_plan = run_plan
    app._start = lambda _label, operation: operation()

    app.widen_and_reassess()

    assert errors == []
    assert len(calls) == 1
    widened, assessment_only = calls[0]
    assert assessment_only is True
    assert widened is state.workflow.draft
    assert widened.lifecycle == "regions_selected"
    assert widened.selected_regions[0].bounds_cm1 == (2205.0, 2255.0)
    assert widened.recommendations == ()
    assert widened.partial_decisions == ()


def test_tk_iterative_refit_control_and_handler_keep_bounds_and_decisions_unresolved(
    monkeypatch,
) -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")
    state.workflow.draft = _unresolved_assessed_draft("no_eligible_model")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    state.base_dir_var.set("D:/data")
    app.controls = SimpleNamespace(
        discover_button=Button(), select_button=Button(), assess_button=Button(),
        refit_button=Button(), widen_button=Button(), decide_button=Button(),
        run_button=Button(), export_button=Button(), cancel_button=Button(),
    )
    app._refresh_workflow_controls = lambda: None
    calls: list[tuple[object, bool]] = []
    app._run_plan = lambda plan, *, assessment_only=False, **_snapshot: calls.append(
        (plan, assessment_only)
    )
    app._start = lambda _label, operation: operation()
    monkeypatch.setattr(app_module.messagebox, "showerror", pytest.fail)

    app._update_buttons()
    assert app.controls.refit_button.state == "disabled"

    state.workflow.draft = _numerically_recoverable_draft()
    app.controller.sync_decision_controls()
    app._update_buttons()
    assert app.controls.refit_button.state == "normal"
    original_bounds = state.workflow.draft.selected_regions[0].bounds_cm1
    app.refit_and_reassess()

    assert len(calls) == 1
    requested, assessment_only = calls[0]
    assert assessment_only is True
    assert requested is state.workflow.draft
    assert requested.lifecycle == "regions_selected"
    assert requested.selected_regions[0].bounds_cm1 == original_bounds
    assert requested.recommendations == ()
    assert requested.partial_decisions == ()
    assert state.workflow.resolved_plan is None
    assert state.workflow.last_valid_draft is requested
    assert app.controls.refit_button.state == "disabled"
    assert app.controls.run_button.state == "disabled"


def test_tk_recovered_refit_requires_explicit_saved_decision_before_final() -> None:
    requested = app_module.iterative_refit_region(
        _numerically_recoverable_draft(), "region-1"
    )
    provenance = analysis_plan_to_dict(requested)["preprocessing_provenance"]
    request = provenance["iterative_refit"]["regions"]["region-1"][0]
    request["attempts"].append({
        "attempt": 1,
        "assessment_input_sha256": "b" * 64,
        "status": "recommended",
        "outcome": "recovered",
        "alternatives": [],
    })
    recommended = _assessed_draft()
    recovered = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=requested.acquisition_profile,
        candidates=requested.candidates,
        selected_regions=requested.selected_regions,
        recommendations=recommended.recommendations,
        preprocessing_provenance=provenance,
    )
    state = create_gui_state(tk.Tcl(), "D:/data")
    state.workflow.draft = recovered
    controller = AnalysisController(SimpleNamespace(state=state))
    controller.sync_decision_controls()

    assert not app_module._can_accept_remaining_assessed_choices(recovered)
    assert not controller.can_run
    controller.save_decision()
    controller.promote()
    assert controller.can_run


@pytest.mark.parametrize("field", ["assessment_fit_attempts", "assessment_fit_maxfev"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, False, "2"])
def test_tk_screening_budget_overrides_require_positive_json_integers(field, value) -> None:
    state = create_gui_state(tk.Tcl(), "D:/data")
    controller = AnalysisController(SimpleNamespace(state=state))

    with pytest.raises(ValueError, match="positive integer"):
        controller.apply_advanced_overrides({field: value})


def test_tk_screening_budget_round_trips_through_reset_and_config() -> None:
    state = create_gui_state(tk.Tcl(), "D:/data")
    state.base_dir_var.set("D:/data")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)

    draft = app.controller.apply_advanced_overrides({
        "assessment_fit_attempts": 1,
        "assessment_fit_maxfev": 7,
    })
    fitting = dict(dict(draft.preprocessing_provenance)["fitting"])
    assert fitting["assessment_fit_attempts"] == 1
    assert fitting["assessment_fit_maxfev"] == 7
    config = app._config()
    assert config.assessment_fit_attempts == 1
    assert config.assessment_fit_maxfev == 7

    recoverable = _numerically_recoverable_draft()
    state.workflow.draft = build_analysis_plan_draft(
        lifecycle=recoverable.lifecycle,
        acquisition_profile=recoverable.acquisition_profile,
        candidates=recoverable.candidates,
        selected_regions=recoverable.selected_regions,
        recommendations=recoverable.recommendations,
        preprocessing_provenance=dict(draft.preprocessing_provenance),
    )
    state.workflow.draft = app_module.iterative_refit_region(
        state.workflow.draft, "region-1"
    )
    assert "iterative_refit" in dict(state.workflow.draft.preprocessing_provenance)

    reset = app.controller.invalidate_for_source_change("D:/other")
    assert dict(dict(reset.preprocessing_provenance)["fitting"]) == fitting
    assert "iterative_refit" not in dict(reset.preprocessing_provenance)


def test_tk_save_decision_handler_accepts_ambiguous_checked_choice_without_reason(
    monkeypatch,
) -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft("ambiguous")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    app.options = SimpleNamespace()
    refreshes: list[None] = []
    button_updates: list[None] = []
    app._refresh_workflow_controls = lambda: refreshes.append(None)
    app._update_buttons = lambda: button_updates.append(None)
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )

    app.save_decision()

    assert errors == []
    assert state.last_error_var.get() == ""
    assert refreshes == [None]
    assert button_updates == [None]
    assert state.workflow.resolved_plan is not None
    decision = state.workflow.resolved_plan.final_decisions[0]
    assert decision.origin == "analyst_override"
    assert decision.override_reason is not None
    assert decision.override_reason.split("; ")[0] == "auto-v1"


def test_tk_save_decision_handler_accepts_eligible_nonrecommended_choice_without_reason(
    monkeypatch,
) -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft("recommended_override")
    recommendation = state.workflow.draft.recommendations[0]
    assert recommendation.status == "recommended"
    assert recommendation.recommendation is not None
    eligible_choices = tuple(
        assessment.choice
        for assessment in recommendation.assessments
        if assessment.eligible
    )
    assert len(eligible_choices) >= 2
    override_choice = next(
        choice
        for choice in eligible_choices
        if choice != recommendation.recommendation
    )

    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    state.workflow.decision_choice_var.set(
        f"{override_choice.family}/{override_choice.component_count}"
    )
    app.options = SimpleNamespace()
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )

    app.save_decision()

    assert errors == []
    assert state.last_error_var.get() == ""
    assert state.workflow.resolved_plan is not None
    decision = state.workflow.resolved_plan.final_decisions[0]
    assert decision.choice == override_choice
    assert decision.origin == "analyst_override"
    assert decision.override_reason is not None
    assert decision.override_reason.split("; ")[0] == "auto-v1"


def test_tk_save_decision_handler_accepts_recommended_choice_without_rationale(
    monkeypatch,
) -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _assessed_draft()
    state.last_error_var.set("Stale error")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )

    app.save_decision()

    assert errors == []
    assert state.last_error_var.get() == ""
    resolved = state.workflow.resolved_plan
    assert resolved is not None
    assert resolved.final_decisions[0].origin == "analyst_accept"
    reason = resolved.final_decisions[0].override_reason
    assert reason is not None
    assert reason.split("; ")[0] == "auto-v1"


def test_tk_final_analysis_accepts_each_remaining_recommended_choice(
    monkeypatch,
) -> None:
    scenario = "partial"
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft(scenario)
    original_decisions = state.workflow.draft.partial_decisions
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    state.base_dir_var.set("D:/data")
    app.active_thread = None
    app.controls = SimpleNamespace(
        discover_button=Button(),
        select_button=Button(),
        assess_button=Button(),
        decide_button=Button(),
        run_button=Button(),
        cancel_button=Button(),
    )
    calls: list[ResolvedAnalysisPlan] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )
    app._run_plan = lambda plan, **_snapshot: calls.append(plan)
    app._start = lambda _label, operation: operation()

    app._update_buttons()
    app.run_final()

    assert app.controls.run_button.state == "normal"
    assert errors == []
    assert len(calls) == 1
    assert calls[0] is state.workflow.resolved_plan
    assert len(calls[0].final_decisions) == len(
        state.workflow.draft.selected_regions
    )
    decisions = {
        decision.region_id: decision for decision in calls[0].final_decisions
    }
    assert len(original_decisions) == 1
    original = original_decisions[0]
    assert decisions[original.region_id] == original
    added = next(
        decision
        for decision in decisions.values()
        if decision.region_id != original.region_id
    )
    assert added.origin == "analyst_accept"
    assert added.override_reason is not None
    assert added.override_reason.split("; ")[0] == "auto-v1"


def test_tk_source_change_invalidates_prior_draft_and_resolved_plan() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _candidate_draft()
    state.workflow.resolved_plan = object()  # type: ignore[assignment]
    controller = AnalysisController(SimpleNamespace(state=state))

    replacement = controller.invalidate_for_source_change("D:/different-data")

    assert replacement.lifecycle == "needs_discovery"
    assert replacement.candidates is None
    assert state.workflow.resolved_plan is None


def test_tk_assess_requests_assessment_only_without_final_fit() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    state.base_dir_var.set("D:/data")
    calls: list[tuple[object, bool]] = []

    def run_plan(plan, *, assessment_only: bool = False, **_snapshot):
        calls.append((plan, assessment_only))
        return _draft_result(plan)

    app._run_plan = run_plan
    app._start = lambda _label, operation: operation()

    app.assess()

    assert calls == [(state.workflow.draft, True)]


def test_tk_assessment_worker_publishes_progress_before_success() -> None:
    import queue

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    app.events = queue.SimpleQueue()
    app._cancel_check = lambda: None
    app._config = lambda: SimpleNamespace(
        base_dir="D:/data",
        io_workers=1,
    )
    result = _draft_result(_assessed_draft())

    def run_records(_records, _config, _plan, **kwargs):
        kwargs["progress_callback"]("assess", 1, 180)
        return result

    with (
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        monkeypatch.setattr(app_module, "load_spectral_data", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(app_module, "run_analysis_on_records", run_records)
        actual = app._plan_operation(state.workflow.draft, assessment_only=True)()

    assert actual.value is result
    assert app.events.get_nowait() == (
        "progress",
        state.workflow.generation,
        ("assess", 1, 180),
    )


def test_tk_worker_publication_reveals_only_final_analysis_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import queue

    class Notebook:
        def __init__(self, selected: object) -> None:
            self.selected = selected

        def select(self, tab: object | None = None) -> object:
            if tab is not None:
                self.selected = tab
            return self.selected

    class Visualization:
        def __init__(self) -> None:
            self.rendered: list[tuple[object, ...]] = []

        def render(self, *args: object) -> None:
            self.rendered.append(args)

    class Output:
        def __init__(self) -> None:
            self.events: list[tuple[object, ...]] = []

        def clear_output(self) -> None:
            self.events.append(("clear",))

        def append_figure_output(self, title: str, figure: object) -> None:
            self.events.append(("append", title, figure))

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    assessed = _assessed_draft()
    state.workflow.draft = assessed
    app = object.__new__(SersGuiApp)
    app.state = state
    app.active_thread = None
    app.events = queue.SimpleQueue()
    app.controller = AnalysisController(app)
    app.controller.accept_remaining_assessed_choices()
    resolved = app.controller.promote()
    analysis_host = object()
    decision_host = object()
    notebook = Notebook(decision_host)
    app.options = SimpleNamespace(
        analysis_host=analysis_host,
        workspace_notebook=notebook,
    )
    visualization = Visualization()
    app.analysis_visualization = visualization
    app._refresh_workflow_controls = app._refresh_analysis_visualization
    app._update_buttons = lambda: None
    app.output = Output()
    assessed_result = AnalysisResult(
        records=[],
        raw_records=[],
        draft=assessed,
        plan=None,
        region_results=[],
        diagnostics={},
    )
    final_result = AnalysisResult(
        records=[],
        raw_records=[],
        draft=None,
        plan=resolved,
        region_results=[
            RegionAnalysisResult(
                region=region,
                recommendation=recommendation,
                final_decision=decision,
                fits=[],
                summaries={},
            )
            for region, recommendation, decision in zip(
                resolved.selected_regions,
                assessed.recommendations,
                resolved.final_decisions,
                strict=True,
            )
        ],
        diagnostics={},
    )
    overlay_a = object()
    overlay_b = object()
    center_a = object()
    status_b = object()
    published: list[object] = []
    publish = app.controller.publish

    def publish_after_completion(value: object) -> None:
        published.append(value)
        publish(value)  # type: ignore[arg-type]

    app.controller.publish = publish_after_completion  # type: ignore[method-assign]
    gallery_keys = (
        ("region-1", "voltage-matrix-qc"),
        ("region-1", "global-model-evidence"),
        ("region-1", "spot-slope-small-multiples"),
        ("region-1", "aggregate-slope-forest"),
    )
    final_result.gallery_result = SimpleNamespace(  # type: ignore[assignment]
        figures=dict(zip(gallery_keys, (overlay_a, overlay_b, center_a, status_b), strict=True)),
        ordered_manifest=tuple(
            SimpleNamespace(region_id=region_id, figure_name=name, rendered=True)
            for region_id, name in gallery_keys
        ),
    )

    app.cancel_event = threading.Event()
    app.events.put(("success", state.workflow.generation, assessed_result))
    assert app.output.events == []
    app._drain()

    assert visualization.rendered[-1][0] is assessed_result
    assert notebook.selected is decision_host
    assert app.output.events == []

    app.events.put(("success", state.workflow.generation, final_result))
    assert app.output.events == []
    app._drain()

    assert state.last_result is final_result
    assert state.workflow.last_result is final_result
    assert visualization.rendered[-1][0] is final_result
    assert notebook.selected is analysis_host
    assert app.output.events == [
        ("clear",),
        ("append", "Analysis plot [region-1 / voltage-matrix-qc]", overlay_a),
        ("append", "Analysis plot [region-1 / global-model-evidence]", overlay_b),
        ("append", "Analysis plot [region-1 / spot-slope-small-multiples]", center_a),
        ("append", "Analysis plot [region-1 / aggregate-slope-forest]", status_b),
    ]


def test_tk_final_gallery_builds_missing_pipeline_gallery_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    published = []
    figure = object()
    gallery = SimpleNamespace(
        status="complete",
        figures={("region-1", "spot-slope-small-multiples"): figure},
        ordered_manifest=(SimpleNamespace(
            region_id="region-1", figure_name="spot-slope-small-multiples", rendered=True,
        ),),
    )
    result = SimpleNamespace(gallery_result=None)
    app = object.__new__(SersGuiApp)
    app.state = SimpleNamespace(last_config=SimpleNamespace(max_plots=7))
    app._cancel_check = lambda: None
    app.output = SimpleNamespace(
        clear_output=lambda: None,
        append_figure_output=lambda title, value: published.append((title, value)),
    )

    def build(value, **kwargs):
        calls.append((value, kwargs))
        return gallery

    monkeypatch.setattr(app_module, "build_analysis_gallery_result", build)
    app._publish_final_plot_gallery(result)
    app._publish_final_plot_gallery(result)

    assert result.gallery_result is gallery
    assert len(calls) == 1
    assert calls[0][0] is result
    assert calls[0][1]["max_fit_figures"] == 7
    assert calls[0][1]["max_figures"] == app_module.MAX_FINAL_GALLERY_FIGURES
    assert published == [("Analysis plot [region-1 / spot-slope-small-multiples]", figure)]


def test_tk_final_gallery_closes_failed_and_remaining_figures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = object.__new__(SersGuiApp)
    consumed = object()
    failed = object()
    remaining_center = object()
    remaining_status = object()
    appended: list[object] = []
    closed: list[object] = []

    class FailingOutput:
        def clear_output(self) -> None:
            return None

        def append_figure_output(self, _title: str, figure: object) -> None:
            appended.append(figure)
            if figure is failed:
                raise OSError("PNG save failed")

    app.output = FailingOutput()
    app.state = SimpleNamespace(last_config=None)
    keys = (
        ("region-1", "voltage-matrix-qc"),
        ("region-1", "global-model-evidence"),
        ("region-1", "spot-slope-small-multiples"),
        ("region-1", "aggregate-slope-forest"),
    )
    result = SimpleNamespace(
        gallery_result=SimpleNamespace(
            figures=dict(zip(keys, (consumed, failed, remaining_center, remaining_status), strict=True)),
            ordered_manifest=tuple(
                SimpleNamespace(region_id=region_id, figure_name=name, rendered=True)
                for region_id, name in keys
            ),
        )
    )
    monkeypatch.setattr(
        app_module,
        "build_analysis_gallery_figures",
        lambda *_args, **_kwargs: pytest.fail("shared gallery must not be rebuilt"),
    )
    monkeypatch.setattr(
        "matplotlib.pyplot.close",
        lambda figure: closed.append(figure),
    )

    with pytest.raises(OSError, match="PNG save failed"):
        app._publish_final_plot_gallery(result)  # type: ignore[arg-type]

    assert appended == [consumed, failed]
    assert closed == [failed, remaining_center, remaining_status]


def test_tk_final_gallery_requests_bounded_figure_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = object.__new__(SersGuiApp)
    appended: list[object] = []

    class Output:
        def clear_output(self) -> None:
            return None

        def append_figure_output(self, _title: str, figure: object) -> None:
            appended.append(figure)

    app.output = Output()
    app.state = SimpleNamespace(last_config=None)
    keys = tuple(("region-1", f"figure-{index}") for index in range(6))
    figures = {key: object() for key in keys}
    result = SimpleNamespace(
        gallery_result=SimpleNamespace(
            figures=figures,
            ordered_manifest=tuple(
                SimpleNamespace(region_id=region_id, figure_name=name, rendered=True)
                for region_id, name in keys
            ),
        )
    )
    monkeypatch.setattr(
        app_module,
        "build_analysis_gallery_figures",
        lambda *_args, **_kwargs: pytest.fail("shared gallery must not be rebuilt"),
    )

    app._publish_final_plot_gallery(result)  # type: ignore[arg-type]
    app._publish_final_plot_gallery(result)  # type: ignore[arg-type]

    assert appended == list(figures.values())


def test_tk_final_gallery_uses_completed_max_plots_and_reports_limited_overlays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = object.__new__(SersGuiApp)
    events: list[tuple[object, ...]] = []

    class Output:
        def clear_output(self) -> None:
            events.append(("clear",))

        def append_figure_output(self, title: str, figure: object) -> None:
            events.append(("figure", title, figure))

    detail = object()
    center_summary = object()
    voltage_summary = object()

    app.state = SimpleNamespace(last_config=SimpleNamespace(max_plots=1))
    app.output = Output()
    keys = (
        ("region-1", "voltage-matrix-qc"),
        ("region-1", "global-model-evidence"),
        ("region-1", "aggregate-slope-forest"),
    )
    result = SimpleNamespace(
        gallery_result=SimpleNamespace(
            figures=dict(zip(keys, (detail, center_summary, voltage_summary), strict=True)),
            ordered_manifest=tuple(
                SimpleNamespace(region_id=region_id, figure_name=name, rendered=True)
                for region_id, name in keys
            ),
        )
    )
    monkeypatch.setattr(
        app_module,
        "build_analysis_gallery_figures",
        lambda *_args, **_kwargs: pytest.fail("shared gallery must not be rebuilt"),
    )

    app._publish_final_plot_gallery(result)  # type: ignore[arg-type]

    assert events[0] == ("clear",)
    assert [event[2] for event in events[1:]] == [detail, center_summary, voltage_summary]


def test_tk_final_gallery_does_not_cap_voltage_summaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = object.__new__(SersGuiApp)
    appended: list[object] = []

    class Output:
        def clear_output(self) -> None:
            return None

        def append_figure_output(self, _title: str, figure: object) -> None:
            appended.append(figure)

    figures = {("region-1", "detail.asc"): object()}
    figures.update(
        {
            ("region-1", f"voltage-summary-{index}"): object()
            for index in range(app_module.MAX_FINAL_GALLERY_FIGURES + 1)
        }
    )

    app.state = SimpleNamespace(last_config=SimpleNamespace(max_plots=1))
    app.output = Output()
    result = SimpleNamespace(
        gallery_result=SimpleNamespace(
            figures=figures,
            ordered_manifest=tuple(
                SimpleNamespace(region_id=region_id, figure_name=name, rendered=True)
                for region_id, name in figures
            ),
        )
    )
    monkeypatch.setattr(
        app_module,
        "build_analysis_gallery_figures",
        lambda *_args, **_kwargs: pytest.fail("shared gallery must not be rebuilt"),
    )

    app._publish_final_plot_gallery(result)  # type: ignore[arg-type]

    assert len(appended) == app_module.MAX_FINAL_GALLERY_FIGURES + 2


def test_tk_nested_baseline_and_challenger_overrides_are_typed_or_rejected() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    controller = AnalysisController(SimpleNamespace(state=state))
    endpoint = {
        "method": "endpoint",
        "parameters": {},
        "context_pad_cm1": 25.0,
        "provider": "project_endpoint",
        "provider_version": "project-endpoint/v1",
        "irregular_grid_policy": "uniform_baseline_interpolation",
    }
    challengers = {
        "enabled": False,
        "methods": [],
        "center_drift_cm1": 1.0,
        "width_relative_drift": 0.25,
        "count_mismatch_is_sensitive": True,
    }

    replacement = controller.apply_advanced_overrides(
        {"baseline": endpoint, "challengers": challengers}
    )

    assert replacement.acquisition_profile.discovery.baseline.method == "endpoint"
    assert replacement.acquisition_profile.discovery.challengers.methods == ()
    with pytest.raises(ValueError):
        controller.apply_advanced_overrides(
            {"baseline": {"method": "endpoint"}, "challengers": challengers}
        )


def test_tk_source_invalidation_drops_app_results_and_stale_worker_output() -> None:
    import queue

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    app._last_source = "D:/old"
    app.controller = AnalysisController(app)
    app.events = queue.SimpleQueue()
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    state.last_result = object()
    state.last_config = object()
    state.workflow.last_result = object()
    state.workflow.resolved_plan = object()  # type: ignore[assignment]
    stale = AnalysisResult(
        records=[],
        raw_records=[],
        draft=state.workflow.draft,
        plan=None,
        region_results=[],
        diagnostics={},
    )
    app.events.put(("success", stale))
    state.base_dir_var.set("D:/new")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            "sers_local_gui.app.messagebox.askyesno", lambda *_args: True
        )
        app._on_source_changed()
        app._drain()

    assert state.last_result is None
    assert state.last_config is None
    assert state.workflow.last_result is None
    assert state.workflow.resolved_plan is None


def test_tk_assessment_evidence_lists_regions_four_aicc_values_and_eligibility() -> None:
    from sers_core.types import (
        ComponentRecommendation,
        ModelAssessment,
        ModelChoice,
        SelectedRegion,
    )

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    discovered = _candidate_draft()
    region = SelectedRegion(
        region_id="region-visible",
        bounds_cm1=(2210.0, 2250.0),
        candidate_ids=("candidate-1",),
        selection_origin="automatic",
        rationale="Visible Tk region.",
    )
    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
    )
    recommendation = ComponentRecommendation(
        region_id=region.region_id,
        status="recommended",
        recommendation=choices[0],
        assessments=tuple(
            ModelAssessment(
                choice=choice,
                record_count=1,
                n_points=40,
                n_parameters=4,
                neg2_log_likelihood=10.0,
                aic=20.0 + index,
                aicc=21.0 + index,
                bic=22.0 + index,
                covariance_condition=10.0,
                eligible=index == 0,
                rejection_reasons=() if index == 0 else ("fixture",),
                residuals=(),
                fit_status="fit_success" if index == 0 else "fit_failed",
            )
            for index, choice in enumerate(choices)
        ),
        rationale="Visible assessment evidence.",
        assessment_input_sha256="a" * 64,
    )
    assessed = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=discovered.acquisition_profile,
        candidates=discovered.candidates,
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance=discovered.preprocessing_provenance,
    )
    controller = AnalysisController(SimpleNamespace(state=state))

    controller.publish(_draft_result(assessed))
    text = state.workflow.evidence_var.get()

    assert "region-visible" in text
    assert text.count("AICc") == 2
    assert "eligible" in text
    assert state.workflow.decision_region_var.get() == "region-visible"


def test_tk_ineligible_multipeak_evidence_preserves_reasons_and_descriptive_chi2() -> None:
    draft = _assessed_multi_region_draft()
    region = replace(
        draft.selected_regions[0],
        bounds_cm1=(2210.0, 2290.0),
        candidate_ids=tuple(
            candidate_id
            for selected in draft.selected_regions
            for candidate_id in selected.candidate_ids
        ),
    )
    recommendation = replace(
        draft.recommendations[0],
        status="no_eligible_model",
        recommendation=None,
        assessments=tuple(
            replace(
                assessment,
                choice=ModelChoice(assessment.choice.family, count),
                eligible=False,
                rejection_reasons=(
                    "below_minimum_prominence",
                    "ill_conditioned_covariance",
                ),
                fit_status="fit_success",
                chi2=54.0,
                chi2_dof=36,
                reduced_chi2=1.5,
                chi2_p_value=None,
            )
            for count in (1, 2)
            for assessment in draft.recommendations[0].assessments
        ),
    )
    assessed = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    controller = AnalysisController(SimpleNamespace(state=state))

    controller.publish(_draft_result(assessed))

    evidence = state.workflow.evidence_var.get()
    for model_evidence in evidence.split(" | "):
        assert any(f"/{count}:" in model_evidence for count in (1, 2))
        assert "ineligible" in model_evidence
        assert "below_minimum_prominence" in model_evidence
        assert "ill_conditioned_covariance" in model_evidence
        assert "chi2=54; dof=36; reduced_chi2=1.5; p=unavailable" in model_evidence
        assert "chi2=unavailable" not in model_evidence
    decision_evidence = state.workflow.decision_evidence_var.get()
    assert "No eligible model" in decision_evidence
    assert "below_minimum_prominence" in decision_evidence
    assert "ill_conditioned_covariance" in decision_evidence
    # Catalogued codes carry their Korean label and a suggested action.
    assert "피크 높이 부족" in decision_evidence
    assert "공분산 불량" in decision_evidence
    assert "성분 수를 줄이" in decision_evidence
    assert tuple(state.workflow.decision_choices_var.get()) == ()
    assert state.workflow.decision_choice_var.get() == ""
    assert controller.can_run is False
    with pytest.raises(ValueError, match="eligible model"):
        controller.save_decision()


def test_tk_recovered_unsupported_group_retains_reason_and_correct_remedy(monkeypatch) -> None:
    draft = _unresolved_assessed_draft("no_eligible_model")
    assert draft.candidates is not None
    candidates = replace(
        draft.candidates,
        candidates=tuple(
            replace(
                draft.candidates.candidates[0],
                candidate_id=f"candidate-{index}",
                center_cm1=2210.0 + index * 10.0,
            )
            for index in range(1, 4)
        ),
    )
    rationale = "Selected peak count exceeds the supported maximum of two."
    unsupported = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=draft.acquisition_profile,
        candidates=candidates,
        selected_regions=(replace(
            draft.selected_regions[0],
            bounds_cm1=(2210.0, 2250.0),
            candidate_ids=tuple(candidate.candidate_id for candidate in candidates.candidates),
        ),),
        recommendations=(replace(
            draft.recommendations[0],
            assessments=(),
            assessment_operation="unsupported_selection",
            assessment_input_sha256=None,
            rationale=rationale,
        ),),
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.options = SimpleNamespace(
        decision_choice_check_frame=SimpleNamespace(winfo_children=lambda: ()),
    )
    labels = []

    def label(_frame, **kwargs):
        labels.append(kwargs["text"])
        return SimpleNamespace(grid=lambda **_kwargs: None)

    monkeypatch.setattr(app_module.ttk, "Label", label)
    app.controller.publish(_draft_result(unsupported))
    app._refresh_decision_choice_checks()

    assert state.workflow.draft is unsupported
    assert rationale in state.workflow.evidence_var.get()
    assert rationale in state.workflow.decision_evidence_var.get()
    assert tuple(state.workflow.decision_choices_var.get()) == ()
    assert state.workflow.decision_choice_var.get() == ""
    assert app.controller.can_run is False
    assert labels[-1] == (
        "This saved grouping needs a new assessment. Discover spectra again, "
        "select the peaks to fit together, and reassess."
    )
    assert app._workflow_hint(3) == (
        "1 region(s) need a new grouping assessment. "
        "Discover spectra again, select the peaks to fit together, and reassess."
    )
    app.controller.publish(_draft_result(draft))
    app._refresh_decision_choice_checks()
    assert "Widen range & reassess" in labels[-1]
    assert "Widen range & reassess" in app._workflow_hint(3)


def test_tk_assessment_selects_only_the_current_regions_eligible_models() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    draft = _assessed_draft()
    recommendation = draft.recommendations[0]
    preferred = recommendation.assessments[1].choice
    assessments = tuple(
        replace(
            assessment,
            eligible=assessment.choice == preferred,
            rejection_reasons=(
                () if assessment.choice == preferred else ("fixture",)
            ),
            fit_status=(
                "fit_success" if assessment.choice == preferred else "fit_failed"
            ),
        )
        for assessment in recommendation.assessments
    )
    assessed = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=draft.selected_regions,
        recommendations=(
            replace(
                recommendation,
                recommendation=preferred,
                assessments=assessments,
            ),
        ),
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    controller = AnalysisController(SimpleNamespace(state=state))

    controller.publish(_draft_result(assessed))

    expected = f"{preferred.family}/{preferred.component_count}"
    assert tuple(state.workflow.decision_choices_var.get()) == (expected,)
    assert state.workflow.decision_choice_var.get() == expected
    assert "recommended" in state.workflow.decision_evidence_var.get()
    assert "AICc" in state.workflow.decision_evidence_var.get()


def test_tk_saving_a_tied_choice_advances_to_the_next_unresolved_region() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    draft = _assessed_multi_region_draft()
    first = draft.recommendations[0]
    tied_assessments = tuple(
        replace(
            assessment,
            eligible=index < 2,
            rejection_reasons=() if index < 2 else ("fixture",),
            fit_status="fit_success" if index < 2 else "fit_failed",
        )
        for index, assessment in enumerate(first.assessments)
    )
    assessed = build_analysis_plan_draft(
        lifecycle="awaiting_decisions",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=draft.selected_regions,
        recommendations=(
            replace(
                first,
                status="ambiguous",
                recommendation=None,
                assessments=tied_assessments,
            ),
            draft.recommendations[1],
        ),
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    class Combo:
        def __init__(self) -> None:
            self.values: tuple[str, ...] = ()

        def configure(self, **kwargs) -> None:
            if "values" in kwargs:
                self.values = tuple(kwargs["values"])

    app = object.__new__(SersGuiApp)
    app.state = state
    app.cancel_event = __import__("threading").Event()
    app.controls = SimpleNamespace()
    region_combo = Combo()
    app.options = SimpleNamespace(
        decision_region_combo=region_combo,
    )
    app.workflow_header = None
    app._update_buttons = lambda: None
    app.controller = AnalysisController(app)
    app.controller.publish(_draft_result(assessed))

    app.save_decision()

    assert state.workflow.decision_region_var.get() == "region-2"
    second_choice = draft.recommendations[1].recommendation
    assert second_choice is not None
    assert state.workflow.decision_choice_var.get() == (
        f"{second_choice.family}/{second_choice.component_count}"
    )
    assert tuple(
        decision.region_id for decision in state.workflow.draft.partial_decisions
    ) == ("region-1",)
    assert app.controller.can_run is False

    assert state.workflow.resolved_plan is None


def test_tk_committed_candidate_has_persistent_visual_marker_not_cursor_selection() -> None:
    class Listbox:
        def __init__(self) -> None:
            self.items: list[str] = []
            self.selected: set[int] = set()
            self.styles: dict[int, dict[str, str]] = {}

        def configure(self, **_kwargs) -> None:
            return None

        def delete(self, _start, _end) -> None:
            self.items.clear()
            self.selected.clear()
            self.styles.clear()

        def insert(self, _end, value: str) -> None:
            self.items.append(value)

        def selection_set(self, index: int) -> None:
            self.selected.add(index)

        def itemconfigure(self, index: int, **kwargs: str) -> None:
            self.styles[index] = kwargs

    class Label:
        def configure(self, **_kwargs) -> None:
            return None

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _candidate_draft()
    state.workflow.selected_candidate_ids.add("candidate-1")
    listbox = Listbox()
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controls = SimpleNamespace(
        candidate_listbox=listbox,
        candidate_hint_label=Label(),
    )
    app.options = None
    app.workflow_header = None

    app._refresh_workflow_controls()

    assert listbox.items == ["[IN] P1 · 2230.0 cm⁻¹ · 1/1 spectra (100%)"]
    assert listbox.styles[0]["background"] == COLORS["accent_soft"]
    assert listbox.selected == set()


class _FocusListbox:
    """Fake listbox that reports a cursor selection, like the real Tk widget."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self.selected: set[int] = set()
        self.styles: dict[int, dict[str, str]] = {}
        self.seen: list[int] = []

    def configure(self, **_kwargs) -> None:
        return None

    def delete(self, _start, _end) -> None:
        self.items.clear()
        self.selected.clear()
        self.styles.clear()

    def insert(self, _end, value: str) -> None:
        self.items.append(value)

    def curselection(self) -> tuple[int, ...]:
        return tuple(sorted(self.selected))

    def selection_set(self, index: int) -> None:
        self.selected.add(index)

    def see(self, index: int) -> None:
        self.seen.append(index)

    def itemconfigure(self, index: int, **kwargs: str) -> None:
        self.styles[index] = kwargs


def _multi_candidate_draft(count: int):
    profile = built_in_acquisition_profile()
    candidates = CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=tuple(
            PeakCandidate(
                candidate_id=f"candidate-{index}",
                center_cm1=2200.0 + index * 10.0,
                prominence=10.0,
                width_cm1=None,
                support_record_count=1,
                total_record_count=1,
                support_fraction=1.0,
                observations=(),
                flags=(),
            )
            for index in range(1, count + 1)
        ),
        config=profile.discovery,
        record_ids=("sample.asc",),
    )
    return build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=candidates,
        preprocessing_provenance={},
    )


def _focus_app(draft, listbox):
    class Label:
        def configure(self, **_kwargs) -> None:
            return None

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = draft
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controls = SimpleNamespace(
        candidate_listbox=listbox,
        candidate_hint_label=Label(),
    )
    app.options = None
    app.workflow_header = None
    return app


def test_tk_candidate_highlight_survives_a_repaint() -> None:
    """Include/Exclude repaint the list; the analyst's highlight must not vanish.

    Every curation action rebuilds the rows, so losing the cursor selection
    forces the analyst to re-pick the same peaks before each next action.
    """
    listbox = _FocusListbox()
    app = _focus_app(_multi_candidate_draft(3), listbox)

    app._refresh_workflow_controls()
    assert len(listbox.items) == 3
    listbox.selected = {0, 2}

    app._refresh_workflow_controls()

    assert listbox.curselection() == (0, 2)
    assert app._visible_candidate_ids == (
        "candidate-1",
        "candidate-2",
        "candidate-3",
    )


def test_tk_candidate_highlight_follows_identity_not_row_number() -> None:
    """A highlighted peak that is merged away never hands its row to another peak."""
    listbox = _FocusListbox()
    app = _focus_app(_multi_candidate_draft(3), listbox)

    app._refresh_workflow_controls()
    listbox.selected = {0, 2}

    app.state.workflow.merged_candidate_groups[:] = [("candidate-1",)]
    app._refresh_workflow_controls()

    assert app._visible_candidate_ids == ("candidate-2", "candidate-3")
    assert listbox.curselection() == (1,)


def test_tk_merged_group_highlight_survives_a_repaint() -> None:
    """Undo targets the highlighted group, so a repaint must not move that target."""
    candidate_listbox = _FocusListbox()
    merged_listbox = _FocusListbox()
    app = _focus_app(_multi_candidate_draft(4), candidate_listbox)

    class Label:
        def configure(self, **_kwargs) -> None:
            return None

        def grid(self, **_kwargs) -> None:
            return None

        def grid_remove(self) -> None:
            return None

    merged_listbox.grid = lambda **_kwargs: None  # type: ignore[method-assign]
    merged_listbox.grid_remove = lambda: None  # type: ignore[method-assign]
    app.controls = SimpleNamespace(
        candidate_listbox=candidate_listbox,
        candidate_hint_label=Label(),
        merged_label=Label(),
        merged_listbox=merged_listbox,
    )
    app.state.workflow.merged_candidate_groups[:] = [
        ("candidate-1",),
        ("candidate-2",),
    ]

    app._refresh_workflow_controls()
    assert len(merged_listbox.items) == 2
    merged_listbox.selected = {1}

    app._refresh_workflow_controls()

    assert merged_listbox.curselection() == (1,)


@pytest.mark.parametrize("peak_count", (3, 5))
def test_tk_n_peak_group_preserves_existing_groups_and_confirms_one_joint_region(
    monkeypatch, peak_count,
) -> None:
    draft = _candidate_draft()
    assert draft.candidates is not None
    profile = replace(
        draft.acquisition_profile,
        region_search=replace(
            draft.acquisition_profile.region_search,
            suggested_region_width_cm1=4.0,
        ),
    )
    candidate_set = replace(
        draft.candidates,
        candidates=tuple(
            replace(
                draft.candidates.candidates[0],
                candidate_id=f"candidate-{index}",
                center_cm1=2200.0 + index * 10.0,
            )
            for index in range(1, peak_count + 3)
        ),
    )
    discovered = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=profile,
        candidates=candidate_set,
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = discovered
    group = tuple(f"candidate-{index}" for index in range(3, peak_count + 3))
    state.workflow.selected_candidate_ids.update(group)
    state.workflow.merged_candidate_groups.append(("candidate-1", "candidate-2"))
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app._visible_candidate_ids = group
    refreshes: list[str] = []
    app._refresh_workflow_controls = lambda: refreshes.append("controls")
    app._update_buttons = lambda: refreshes.append("buttons")
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox, "showerror",
        lambda title, message: errors.append((title, message)),
    )
    highlighted = tuple(range(peak_count))
    rows = SimpleNamespace(curselection=lambda: highlighted)

    app.merge_selected_candidates(rows)

    assert errors == []
    assert refreshes == ["controls", "buttons"]
    assert state.workflow.selected_candidate_ids == set()
    assert state.workflow.merged_candidate_groups == [
        ("candidate-1", "candidate-2"), group,
    ]
    assert state.workflow.draft is discovered

    with pytest.raises(ValueError, match="non-empty"):
        app.controller.select_regions(candidate_ids=(), merged_candidate_groups=((),))
    assert state.workflow.draft is discovered
    assert state.workflow.merged_candidate_groups == [
        ("candidate-1", "candidate-2"), group,
    ]

    selected = app.controller.select_regions()

    assert selected.lifecycle == "regions_selected"
    assert [region.candidate_ids for region in selected.selected_regions] == [
        ("candidate-1", "candidate-2"), group,
    ]
    assert selected.selected_regions[0].bounds_cm1[1] < selected.selected_regions[1].bounds_cm1[0]
    assert state.workflow.selected_candidate_ids == set()
    assert state.workflow.merged_candidate_groups == []
    assert state.workflow.resolved_plan is None


def test_tk_merge_refreshes_action_button_states_immediately() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    draft = _assessed_multi_region_draft()
    assert draft.candidates is not None
    state.workflow.draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        preprocessing_provenance=draft.preprocessing_provenance,
    )
    state.workflow.selected_candidate_ids.update(("candidate-1", "candidate-2"))
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app._refresh_workflow_controls = lambda: None
    updates: list[None] = []
    app._update_buttons = lambda: updates.append(None)

    app.merge_selected_candidates()

    assert updates == [None]
    assert state.workflow.selected_candidate_ids == set()
    assert state.workflow.merged_candidate_groups == [
        ("candidate-1", "candidate-2")
    ]


def test_tk_profile_invalidation_drops_app_result_config_and_export_state() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    state.last_result = object()
    state.last_config = object()
    state.workflow.last_result = object()
    state.workflow.resolved_plan = object()  # type: ignore[assignment]
    state.ui_mode_var.set("advanced")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            "sers_local_gui.app.messagebox.askyesno", lambda *_args: True
        )
        app._on_mode_changed()

    assert state.last_result is None
    assert state.last_config is None
    assert state.workflow.last_result is None
    assert state.workflow.resolved_plan is None


def test_tk_invalidation_keeps_worker_busy_until_stale_event_is_drained() -> None:
    import threading

    class ActiveThread:
        @staticmethod
        def is_alive() -> bool:
            return True

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    app.active_thread = ActiveThread()
    app.cancel_event = threading.Event()
    controller = AnalysisController(app)

    controller.invalidate_for_source_change("D:/new-data")

    assert state.running is True
    assert state.cancelling is True
    assert app.cancel_event.is_set()


def test_tk_context_reset_clears_output_status_and_manual_bounds() -> None:
    import threading

    class Output:
        def __init__(self) -> None:
            self.cleared = 0

        def clear_output(self) -> None:
            self.cleared += 1

    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.workflow.manual_bounds_var.set("2210, 2250")
    state.workflow.draft_status_var.set("Plan: resolved")
    state.last_result = object()
    app = object.__new__(SersGuiApp)
    app.state = state
    app.active_thread = None
    app.cancel_event = threading.Event()
    app.output = Output()

    AnalysisController(app).restart_discovery()

    assert state.workflow.manual_bounds_var.get() == ""
    assert state.workflow.manual_bounds_generation == state.workflow.generation
    assert state.workflow.draft_status_var.get() == "Draft: needs_discovery"
    assert app.output.cleared == 1


def test_tk_uvvis_cancellation_stops_before_loading_or_summarizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.base_dir_var.set("D:/data")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.cancel_event = threading.Event()
    app.cancel_event.set()
    app.core = SimpleNamespace(
        load_uvvis_records_from_paths=lambda *_args, **_kwargs: pytest.fail(
            "cancelled UV/Vis work must not load records"
        ),
    )

    with pytest.raises(CancelledError):
        app._run_uvvis("D:/data", normalize=False)


def test_tk_log_event_keeps_worker_event_pump_scheduled() -> None:
    import queue

    class ActiveThread:
        @staticmethod
        def is_alive() -> bool:
            return True

    class Root:
        def __init__(self) -> None:
            self.calls: list[tuple[int, object]] = []

        def after(self, delay: int, callback: object) -> None:
            self.calls.append((delay, callback))

    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.running = True
    app = object.__new__(SersGuiApp)
    app.state = state
    app.root = Root()
    app.active_thread = ActiveThread()
    app.events = queue.SimpleQueue()
    app.events.put(("log", state.workflow.generation, "working"))

    app._drain()

    assert app.root.calls == [(25, app._drain)]


def test_tk_uvvis_mode_exposes_only_the_review_action() -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.analysis_type_var.set("uvvis")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.active_thread = None
    app.controls = SimpleNamespace(
        discover_button=Button(),
        select_button=Button(),
        assess_button=Button(),
        decide_button=Button(),
        run_button=Button(),
        cancel_button=Button(),
    )

    app._update_buttons()

    assert app.controls.discover_button.state == "normal"
    assert app.controls.select_button.state == "disabled"
    assert app.controls.assess_button.state == "disabled"
    assert app.controls.decide_button.state == "disabled"
    assert app.controls.run_button.state == "disabled"


def test_tk_uvvis_worker_does_not_create_tkagg_figures(monkeypatch) -> None:
    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.base_dir_var.set("D:/data")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.cancel_event = __import__("threading").Event()
    app.core = SimpleNamespace(load_uvvis_records_from_paths=lambda *_a, **_k: ([], {}, []))
    monkeypatch.setattr(
        "sers_local_gui.app.summarize_uvvis_records",
        lambda records, **_kwargs: tuple(records),
    )
    monkeypatch.setattr(
        "sers_local_gui.app.plot_uvvis_summary",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("plotting must stay on the Tk main thread")
        ),
    )

    result = app._run_uvvis("D:/data", normalize=False)

    assert result.records == []
    assert result.summaries == ()


def test_tk_completed_workflow_restarts_with_a_fresh_discovery_draft() -> None:
    import threading

    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.base_dir_var.set("D:/data")
    state.workflow.draft = _assessed_draft()
    state.last_result = object()
    app = object.__new__(SersGuiApp)
    app.state = state
    app.active_thread = None
    app.cancel_event = threading.Event()
    app.controller = AnalysisController(app)
    app._refresh_workflow_controls = lambda: None
    app._start = lambda _label, _operation: None

    app.discover()

    assert state.workflow.draft.lifecycle == "needs_discovery"
    assert state.last_result is None
    assert state.workflow.resolved_plan is None


def test_tk_unmerge_restores_only_the_selected_group() -> None:
    class MergedListbox:
        @staticmethod
        def curselection() -> tuple[int, ...]:
            return (1,)

    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _candidate_draft()
    state.workflow.merged_candidate_groups[:] = [
        ("candidate-a", "candidate-b"),
        ("candidate-c", "candidate-d"),
    ]
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None

    app.unmerge_candidates(MergedListbox())  # type: ignore[arg-type]

    assert state.workflow.merged_candidate_groups == [
        ("candidate-a", "candidate-b")
    ]


def test_tk_candidate_edits_and_region_confirmation_lock_after_resolution() -> None:
    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _assessed_draft()
    controller = AnalysisController(SimpleNamespace(state=state))
    controller.accept_recommendations()
    resolved = controller.promote()
    original_draft_sha256 = state.workflow.draft.content_sha256
    original_selected_ids = set(state.workflow.selected_candidate_ids)
    original_merged_groups = list(state.workflow.merged_candidate_groups)

    actions = (
        lambda: controller.select_candidate_ids(("candidate-1",)),
        lambda: controller.deselect_candidate_ids(("candidate-1",)),
        lambda: controller.merge_selected_candidates(("candidate-1",)),
        lambda: controller.unmerge_candidate_groups((0,)),
        lambda: controller.select_regions(candidate_ids=("candidate-1",)),
    )
    for action in actions:
        with pytest.raises(ValueError, match="locked after regions are confirmed"):
            action()
        assert controller.can_run is True
        assert state.workflow.resolved_plan == resolved
        assert state.workflow.draft.content_sha256 == original_draft_sha256
        assert state.workflow.selected_candidate_ids == original_selected_ids
        assert state.workflow.merged_candidate_groups == original_merged_groups


def test_tk_resolved_plan_disables_candidate_edits_and_region_confirmation() -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _assessed_draft()
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.accept_recommendations()
    app.controller.promote()
    app.controls = SimpleNamespace(
        discover_button=Button(),
        select_button=Button(),
        assess_button=Button(),
        decide_button=Button(),
        run_button=Button(),
        cancel_button=Button(),
        select_candidate_button=Button(),
        deselect_candidate_button=Button(),
        merge_candidate_button=Button(),
        clear_merge_button=Button(),
    )

    app._update_buttons()

    assert app.controls.run_button.state == "normal"
    assert app.controls.select_button.state == "disabled"
    assert app.controls.select_candidate_button.state == "disabled"
    assert app.controls.deselect_candidate_button.state == "disabled"
    assert app.controls.merge_candidate_button.state == "disabled"
    assert app.controls.clear_merge_button.state == "disabled"


def test_staged_work_is_atomically_persisted_and_recovered(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recovery_path = tmp_path / "gui-recovery.json"
    draft = _assessed_draft()
    original = object.__new__(SersGuiApp)
    original.state = create_gui_state(tk.Tcl(), "D:/data")  # type: ignore[arg-type]
    original.state.workflow.draft = draft
    original._recovery_path = recovery_path
    original._recovery_signature = None

    original._persist_recovery_snapshot()

    assert recovery_path.is_file()
    assert not recovery_path.with_name(".gui-recovery.json.tmp").exists()

    restored = object.__new__(SersGuiApp)
    restored.state = create_gui_state(tk.Tcl(), "D:/other")  # type: ignore[arg-type]
    restored._recovery_path = recovery_path
    restored._recovery_signature = None
    restored._last_source = "D:/other"
    restored._last_mode = "basic"
    restored._last_analysis_type = "nir"
    restored.controller = AnalysisController(restored)
    monkeypatch.setattr(app_module.messagebox, "askyesno", lambda *_args, **_kwargs: True)

    restored._offer_recovery_snapshot()

    assert restored.state.workflow.draft == draft
    assert restored.state.workflow.last_valid_draft == draft
    assert restored.state.workflow.profile == draft.acquisition_profile
    assert (
        restored.state.workflow.profile_sha256
        == app_module.acquisition_profile_sha256(draft.acquisition_profile)
    )


def test_recovered_resolved_plan_restores_coherent_profile_and_readiness(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tk.Tcl()
    source_state = create_gui_state(source_root, "D:/data")
    source_app = SimpleNamespace(state=source_state)
    source_controller = AnalysisController(source_app)
    source_controller.apply_advanced_overrides(
        {
            "search_range_cm1": [2190.0, 2270.0],
            "fallback_region_cm1": [2180.0, 2280.0],
            "minimum_width_cm1": 1.0,
        }
    )
    profile = source_state.workflow.profile
    assessed = _assessed_draft()
    candidates = replace(
        assessed.candidates,
        search_range_cm1=profile.region_search.search_range_cm1,
        config=profile.discovery,
    )
    assessed = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=candidates,
        selected_regions=assessed.selected_regions,
        recommendations=assessed.recommendations,
        partial_decisions=assessed.partial_decisions,
        preprocessing_provenance=source_state.workflow.draft.preprocessing_provenance,
    )
    source_state.workflow.draft = assessed
    source_controller.accept_recommendations()
    resolved = source_controller.promote()
    recovery_path = tmp_path / "resolved-recovery.json"
    payload = {
        "schema_version": "sers-gui-recovery/v1",
        "source": "D:/data",
        "ui_mode": "advanced",
        "analysis_type": "nir",
        "analysis_plan": analysis_plan_to_dict(resolved),
    }
    recovery_path.write_text(__import__("json").dumps(payload), encoding="utf-8")

    restored = object.__new__(SersGuiApp)
    restored.state = create_gui_state(tk.Tcl(), "D:/other")
    restored._recovery_path = recovery_path
    restored._recovery_signature = None
    restored._last_source = "D:/other"
    restored._last_mode = "basic"
    restored._last_analysis_type = "nir"
    restored.controller = AnalysisController(restored)
    monkeypatch.setattr(app_module.messagebox, "askyesno", lambda *_args, **_kwargs: True)

    restored._offer_recovery_snapshot()

    workflow = restored.state.workflow
    assert workflow.resolved_plan == resolved
    assert workflow.draft.acquisition_profile == resolved.acquisition_profile
    assert workflow.draft.preprocessing_provenance == resolved.preprocessing_provenance
    assert workflow.profile == resolved.acquisition_profile
    assert workflow.resolved_generation == workflow.generation
    assert workflow.resolved_draft_sha256 == workflow.draft.content_sha256
    assert restored.controller.can_run is True
    assert restored._config().acquisition_profile == resolved.acquisition_profile
    workflow.generation += 1
    assert restored.controller.can_run is False


def test_integer_advanced_profile_overrides_round_trip_with_stable_hash() -> None:
    state = create_gui_state(tk.Tcl(), "D:/data")
    controller = AnalysisController(SimpleNamespace(state=state))

    draft = controller.apply_advanced_overrides(
        {
            "search_range_cm1": [2190, 2270],
            "fallback_region_cm1": [2180, 2280],
            "suggested_region_width_cm1": 40,
            "step_cm1": 5,
            "minimum_width_cm1": 1,
            "maximum_width_cm1": 40,
            "smoothing_window_cm1": 1,
        }
    )
    payload = analysis_plan_to_dict(draft)

    restored = analysis_plan_from_dict(payload)

    assert restored == draft
    assert restored.content_sha256 == draft.content_sha256
    assert restored.acquisition_profile.region_search.search_range_cm1 == (2190.0, 2270.0)
    assert isinstance(restored.acquisition_profile.region_search.step_cm1, float)
    assert isinstance(restored.acquisition_profile.discovery.minimum_width_cm1, float)


def test_advanced_profile_error_and_success_replace_stale_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = create_gui_state(tk.Tcl(), "D:/data")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app._confirm_reset = lambda _action: True
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox,
        "showerror",
        lambda title, message: errors.append((title, message)),
    )
    state.ui_mode_var.set("advanced")
    state.last_error_var.set("Unrelated old source error")
    state.status_var.set("Source changed; draft reset")
    state.workflow.advanced_overrides_var.set("{not-json")

    app.apply_advanced_overrides()

    assert errors
    assert state.status_var.get() == "Failed"
    assert state.last_error_var.get() == errors[-1][1]

    original_profile_id = state.workflow.profile.profile_id
    state.workflow.advanced_overrides_var.set('{"minimum_width_cm1": 1}')
    app.apply_advanced_overrides()

    assert state.last_error_var.get() == ""
    assert state.workflow.profile.profile_id != original_profile_id
    assert state.workflow.draft.lifecycle == "needs_discovery"


def test_real_tk_compact_to_supported_width_restores_viewport(tmp_path: Path) -> None:
    _run_native_tk_scenario("_viewport_resize_scenario", tmp_path)


def _viewport_resize_scenario(tmp_path: Path) -> None:
    root = tk.Tk()
    core = SimpleNamespace(
        DEFAULT_DATA_ROOT=tmp_path,
        GUI_RECOVERY_PATH=tmp_path / "no-recovery.json",
    )
    app = SersGuiApp(core, root)
    viewport = root.winfo_children()[0]
    completed = tk.BooleanVar(root, False)
    failure: list[str] = []
    timeout_id: str | None = None

    def wait_for_geometry(width: int, height: int, callback) -> None:
        root_ready = False
        viewport_ready = False
        fired = False

        def maybe_complete() -> None:
            nonlocal fired
            if root_ready and viewport_ready and not fired:
                fired = True
                root.after_idle(callback)

        def root_configured(event) -> None:
            nonlocal root_ready
            if event.widget is root and event.width == width and event.height == height:
                root_ready = True
                maybe_complete()

        def viewport_configured(event) -> None:
            nonlocal viewport_ready
            if event.widget is viewport and event.width == width and event.height == height:
                viewport_ready = True
                maybe_complete()

        root.bind("<Configure>", root_configured, add="+")
        viewport.bind("<Configure>", viewport_configured, add="+")
        root.geometry(f"{width}x{height}")

    def assert_restored() -> None:
        nonlocal timeout_id
        try:
            assert root.winfo_width() == 1040
            assert root.winfo_height() == 900
            assert viewport.winfo_width() == 1040
            assert viewport.winfo_height() == 900
            completed.set(True)
        except AssertionError as exc:
            failure.append(str(exc) or "viewport did not restore")
            completed.set(True)
        if timeout_id is not None:
            root.after_cancel(timeout_id)

    def compact_ready() -> None:
        assert viewport.winfo_width() == 390
        wait_for_geometry(1040, 900, assert_restored)

    def timed_out() -> None:
        failure.append("configure transition timed out")
        completed.set(True)

    try:
        root.after_idle(lambda: wait_for_geometry(390, 640, compact_ready))
        timeout_id = root.after(5000, timed_out)
        root.wait_variable(completed)
        assert failure == []
    finally:
        app.shutdown()


def test_tk_peak_first_global_happy_path_enables_final_only_after_allowed_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    state.workflow.draft = _unresolved_assessed_draft("ambiguous")
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.controller.sync_decision_controls()
    app.controls = SimpleNamespace(
        discover_button=Button(), select_button=Button(), assess_button=Button(),
        decide_button=Button(), run_button=Button(), cancel_button=Button(),
    )
    app._refresh_workflow_controls = lambda: None
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "sers_local_gui.app.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )
    app._update_buttons()
    assert app.controls.run_button.state == "disabled"
    assert app.controls.decide_button.state == "normal"
    app.save_decision()
    assert errors == []
    assert state.workflow.resolved_plan is not None
    assert app.controller.can_run is True
    reason = state.workflow.resolved_plan.final_decisions[0].override_reason
    assert reason is not None
    assert reason.split("; ")[0:2] == ["auto-v1", "analyst_override"]
    app._update_buttons()
    assert app.controls.run_button.state == "normal"


def test_recovered_independent_assessment_enables_rebuild_but_not_final() -> None:
    from tests.test_voltage_independent_ui import independent_result

    draft = _unresolved_assessed_draft("no_eligible_model")
    assert not _independent_rebuild_ready(draft, None)
    draft = independent_result().draft

    assert _independent_rebuild_ready(draft, None)
    assert not _independent_rebuild_ready(draft, _draft_result(draft))

    class Button:
        def __init__(self) -> None:
            self.state = ""
            self.text = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")
    state.workflow.draft = draft
    state.workflow.last_valid_draft = draft
    app = object.__new__(SersGuiApp)
    app.state = state
    app.active_thread = None
    app.controller = AnalysisController(app)
    app.workflow_header = None
    app.controls = SimpleNamespace(
        discover_button=Button(), select_button=Button(), assess_button=Button(),
        decide_button=Button(), run_button=Button(),
        export_button=Button(), cancel_button=Button(),
    )

    app._update_buttons()

    assert app.controls.assess_button.state == "normal"
    assert app.controls.run_button.state == "disabled"
    assert app._workflow_stage_index() == 2


def test_tk_global_states_disable_final_for_unsupported_no_eligible_failed_and_stale() -> None:
    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    controller = AnalysisController(SimpleNamespace(state=state))
    for operation in ("unsupported_selection", "failed"):
        assessed = _assessed_draft()
        recommendation = replace(
            assessed.recommendations[0],
            status="no_eligible_model",
            recommendation=None,
            assessments=(),
            assessment_operation=operation,
            assessment_input_sha256=None,
        )
        state.workflow.draft = build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=assessed.acquisition_profile,
            candidates=assessed.candidates,
            selected_regions=assessed.selected_regions,
            recommendations=(recommendation,),
            preprocessing_provenance=assessed.preprocessing_provenance,
        )
        state.workflow.resolved_plan = None
        assert controller.can_run is False, operation
    state.workflow.draft = _unresolved_assessed_draft("no_eligible_model")
    state.workflow.resolved_plan = None
    assert controller.can_run is False
    state.workflow.draft = _assessed_draft()
    controller.sync_decision_controls()
    controller.save_decision()
    controller.promote()
    assert controller.can_run is True
    state.workflow.generation += 1
    assert controller.can_run is False


def test_tk_global_cancel_restores_last_stable_controls_and_closes_figures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import queue

    class Button:
        def __init__(self) -> None:
            self.state = ""

        def configure(self, **options) -> None:
            self.__dict__.update(options)

    root = tk.Tcl()
    state = create_gui_state(root, "D:/data")  # type: ignore[arg-type]
    assessed = _assessed_draft()
    state.workflow.draft = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=assessed.acquisition_profile,
        candidates=assessed.candidates,
        selected_regions=assessed.selected_regions,
        preprocessing_provenance=assessed.preprocessing_provenance,
    )
    state.workflow.last_valid_draft = state.workflow.draft
    state.running = True
    state.cancelling = True
    app = object.__new__(SersGuiApp)
    app.state = state
    app.controller = AnalysisController(app)
    app.active_thread = None
    app.events = queue.SimpleQueue()
    app.controls = SimpleNamespace(
        discover_button=Button(), select_button=Button(), assess_button=Button(),
        decide_button=Button(), run_button=Button(), cancel_button=Button(),
    )
    partial = object()
    cancelled = CancelledError()
    cancelled.gallery_result = SimpleNamespace(  # type: ignore[attr-defined]
        figures={("region-1", "voltage-matrix-qc"): partial}
    )
    closed: list[object] = []
    monkeypatch.setattr("matplotlib.pyplot.close", lambda figure: closed.append(figure))
    app.events.put(("error", state.workflow.generation, cancelled))
    app._drain()
    assert state.status_var.get() == "Cancelled"
    assert state.workflow.draft is state.workflow.last_valid_draft
    assert app.controls.assess_button.state == "normal"
    assert app.controls.run_button.state == "disabled"
    assert closed == [partial]


# --- P0-B generic intake: profile/plan import, numeric controls, Source & QC ---

import copy
import importlib.util
import json
import queue as _queue
import sys
import threading
from pathlib import Path

from sers_core.config import acquisition_profile_sha256


def _intake_launcher_module():
    """Load the real launcher so the narrow public profile wrapper is exercised."""
    name = "sers_data_analysis_local_p0b_intake"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    module_path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location(name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _IntakeOutput:
    def __init__(self) -> None:
        self.cleared = 0

    def clear_output(self) -> None:
        self.cleared += 1


_INTAKE_TCL: list = []


def _intake_tcl_root():
    """Reuse one Tcl interpreter so intake tests add no bootstrap pressure."""
    if not _INTAKE_TCL:
        _INTAKE_TCL.append(tk.Tcl())
    return _INTAKE_TCL[0]


def _intake_app(data_root: str = "D:/data"):
    state = create_gui_state(_intake_tcl_root(), data_root)  # type: ignore[arg-type]
    app = object.__new__(SersGuiApp)
    app.state = state
    app.core = _intake_launcher_module()
    app.controller = AnalysisController(app)
    app.active_thread = None
    app.cancel_event = threading.Event()
    app.events = _queue.SimpleQueue()
    app.output = _IntakeOutput()
    app._refresh_workflow_controls = lambda: None
    app._update_buttons = lambda: None
    return app


def _profile_file(tmp_path: Path, *, search_range=(2190.0, 2270.0)) -> Path:
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=built_in_acquisition_profile(),
        preprocessing_provenance={},
    )
    payload = copy.deepcopy(analysis_plan_to_dict(draft)["acquisition_profile"])
    payload["region_search"]["search_range_cm1"] = list(search_range)
    payload["artifact_type"] = "acquisition_profile"
    path = tmp_path / "non-nir-profile.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _resolved_plan_for_intake():
    state = create_gui_state(_intake_tcl_root(), "D:/data")
    controller = AnalysisController(SimpleNamespace(state=state))
    controller.apply_advanced_overrides(
        {
            "search_range_cm1": [2190.0, 2270.0],
            "fallback_region_cm1": [2180.0, 2280.0],
            "minimum_width_cm1": 1.0,
        }
    )
    profile = state.workflow.profile
    assessed = _assessed_draft()
    candidates = replace(
        assessed.candidates,
        search_range_cm1=profile.region_search.search_range_cm1,
        config=profile.discovery,
    )
    state.workflow.draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=candidates,
        selected_regions=assessed.selected_regions,
        recommendations=assessed.recommendations,
        partial_decisions=assessed.partial_decisions,
        preprocessing_provenance=state.workflow.draft.preprocessing_provenance,
    )
    controller.accept_recommendations()
    return controller.promote()


def _plan_file(tmp_path: Path, plan, name: str = "saved-plan.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(analysis_plan_to_dict(plan)), encoding="utf-8")
    return path


def _intake_spectrum(offset: float, *, laser_power: int) -> str:
    rows = "\n".join(
        f"{2200.0 + index * 10.0:.1f}\t{100.0 + offset + index:.1f}"
        for index in range(6)
    )
    return (
        "Date and Time:   Mon Jan 06 10:00:00 2026\n"
        "Exposure Time: 5\n"
        "Accumulations: 3\n"
        f"Laser Power: {laser_power}\n"
        f"{rows}\n"
    )


def _intake_cohort(tmp_path: Path) -> Path:
    source = tmp_path / "cohort"
    source.mkdir()
    (source / "alpha.asc").write_text(
        _intake_spectrum(0.0, laser_power=10), encoding="utf-8"
    )
    (source / "beta.asc").write_text(
        _intake_spectrum(4.0, laser_power=12), encoding="utf-8"
    )
    (source / "broken.asc").write_text("2200.0\n", encoding="utf-8")
    return source


def test_tk_profile_import_replaces_profile_and_invalidates_draft(tmp_path) -> None:
    app = _intake_app()
    state = app.state
    state.last_result = object()
    state.last_config = object()
    state.last_export = object()
    generation = state.workflow.generation
    path = _profile_file(tmp_path)

    app.load_acquisition_profile(path)

    workflow = state.workflow
    assert workflow.profile.region_search.search_range_cm1 == (2190.0, 2270.0)
    assert workflow.profile_source_kind == "file"
    assert workflow.profile_sha256 == acquisition_profile_sha256(workflow.profile)
    assert "(file)" in workflow.profile_display_var.get()
    assert workflow.generation == generation + 1
    assert workflow.draft.lifecycle == "needs_discovery"
    assert workflow.draft.acquisition_profile == workflow.profile
    assert dict(workflow.draft.preprocessing_provenance)["profile_source_kind"] == "file"
    assert state.last_result is None
    assert state.last_config is None
    assert state.last_export is None
    assert workflow.despike_enabled_var.get() is True
    assert workflow.endpoint_leveling_enabled_var.get() is True


def test_tk_malformed_profile_import_never_partially_replaces_state(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _intake_app()
    state = app.state
    original_profile = state.workflow.profile
    original_draft = state.workflow.draft
    generation = state.workflow.generation
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox,
        "showerror",
        lambda title, message: errors.append((title, message)),
    )
    broken = tmp_path / "broken-profile.json"
    broken.write_text('{"region_search": {', encoding="utf-8")

    app.load_acquisition_profile(broken)

    assert errors
    assert state.workflow.profile is original_profile
    assert state.workflow.draft is original_draft
    assert state.workflow.generation == generation
    assert state.workflow.profile_source_kind == "built_in"
    assert state.status_var.get() == "Failed"
    assert state.last_error_var.get() == errors[-1][1]


@pytest.mark.parametrize("stored_reason", [None, "Historical analyst evidence", "generated"])
def test_tk_plan_import_preserves_resolved_lifecycle_decisions_and_identity(
    tmp_path: Path, stored_reason: str | None,
) -> None:
    resolved = _resolved_plan_for_intake()
    if stored_reason != "generated":
        from sers_core.config import analysis_plan_content_sha256

        resolved = replace(resolved, final_decisions=tuple(
            replace(decision, override_reason=stored_reason)
            for decision in resolved.final_decisions
        ))
        resolved = replace(resolved, content_sha256=analysis_plan_content_sha256(resolved))
    app = _intake_app()
    state = app.state
    generation = state.workflow.generation
    path = _plan_file(tmp_path, resolved)

    app.load_analysis_plan(path)

    workflow = state.workflow
    assert workflow.resolved_plan == resolved
    assert workflow.draft.lifecycle == "assessed"
    assert workflow.draft.partial_decisions == resolved.final_decisions
    assert workflow.draft.selected_regions == resolved.selected_regions
    assert workflow.draft.recommendations == resolved.recommendations
    assert workflow.draft.preprocessing_provenance == resolved.preprocessing_provenance
    assert workflow.profile == resolved.acquisition_profile
    assert workflow.generation == generation
    assert workflow.resolved_generation == workflow.generation
    assert workflow.resolved_draft_sha256 == workflow.draft.content_sha256
    assert app.controller.can_run is True
    assert workflow.loaded_plan_sha256 == resolved.content_sha256
    assert resolved.content_sha256[:12] in workflow.loaded_plan_var.get()
    assert path.name in workflow.loaded_plan_var.get()


def test_tk_plan_import_preserves_a_partial_assessed_draft(tmp_path) -> None:
    draft = _assessed_draft()
    app = _intake_app()
    state = app.state
    generation = state.workflow.generation
    path = _plan_file(tmp_path, draft, name="partial-plan.json")

    app.load_analysis_plan(path)

    workflow = state.workflow
    assert workflow.draft == draft
    assert workflow.last_valid_draft == draft
    assert workflow.resolved_plan is None
    assert workflow.generation == generation
    assert tuple(workflow.decision_regions_var.get()) == ("region-1",)
    assert workflow.loaded_plan_sha256 == draft.content_sha256
    assert workflow.despike_enabled_var.get() is True
    assert workflow.endpoint_leveling_enabled_var.get() is True


def test_tk_plan_import_with_invalid_preprocessing_numbers_changes_nothing(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _intake_app()
    state = app.state
    original_draft = state.workflow.draft
    original_profile = state.workflow.profile
    generation = state.workflow.generation
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox,
        "showerror",
        lambda title, message: errors.append((title, message)),
    )
    payload = analysis_plan_to_dict(_assessed_draft())
    payload["preprocessing_provenance"] = {
        "despike": {"enabled": True, "threshold": "not-a-number"}
    }
    path = tmp_path / "bad-preprocessing-plan.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    app.load_analysis_plan(path)

    assert errors
    assert state.workflow.draft is original_draft
    assert state.workflow.profile is original_profile
    assert state.workflow.generation == generation
    assert state.workflow.loaded_plan_sha256 is None
    assert state.workflow.despike_threshold == 8.0
    assert state.status_var.get() == "Failed"


def test_tk_malformed_plan_import_never_partially_replaces_state(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolved_plan_for_intake()
    app = _intake_app()
    state = app.state
    app.load_analysis_plan(_plan_file(tmp_path, resolved))
    good_draft = state.workflow.draft
    good_plan = state.workflow.resolved_plan
    generation = state.workflow.generation
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox,
        "showerror",
        lambda title, message: errors.append((title, message)),
    )
    duplicated = tmp_path / "duplicate-keys.json"
    payload = json.dumps(analysis_plan_to_dict(resolved))
    duplicated.write_text(
        payload[:1] + '"lifecycle": "resolved", "lifecycle": "resolved", ' + payload[1:],
        encoding="utf-8",
    )

    app.load_analysis_plan(duplicated)

    assert errors
    assert state.workflow.draft is good_draft
    assert state.workflow.resolved_plan is good_plan
    assert state.workflow.generation == generation
    assert state.status_var.get() == "Failed"


def test_tk_imported_plan_matches_the_recovered_plan_projection(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = _resolved_plan_for_intake()
    path = _plan_file(tmp_path, resolved)
    imported = _intake_app()

    imported.load_analysis_plan(path)

    recovery_path = tmp_path / "recovery.json"
    recovery_path.write_text(
        json.dumps(
            {
                "schema_version": "sers-gui-recovery/v1",
                "source": "D:/data",
                "ui_mode": "advanced",
                "analysis_type": "nir",
                "analysis_plan": analysis_plan_to_dict(resolved),
            }
        ),
        encoding="utf-8",
    )
    recovered = object.__new__(SersGuiApp)
    recovered.state = create_gui_state(_intake_tcl_root(), "D:/other")
    recovered._recovery_path = recovery_path
    recovered._recovery_signature = None
    recovered._last_source = "D:/other"
    recovered._last_mode = "basic"
    recovered._last_analysis_type = "nir"
    recovered.controller = AnalysisController(recovered)
    monkeypatch.setattr(app_module.messagebox, "askyesno", lambda *_a, **_k: True)
    recovered._offer_recovery_snapshot()

    def projection(app) -> tuple[object, ...]:
        workflow = app.state.workflow
        return (
            workflow.draft,
            workflow.resolved_plan,
            workflow.profile,
            workflow.profile_source_kind,
            workflow.profile_base_id,
            workflow.profile_sha256,
            workflow.resolved_draft_sha256,
            workflow.resolved_generation == workflow.generation,
            app.controller.can_run,
        )

    assert projection(imported) == projection(recovered)


def test_tk_preprocessing_width_change_writes_provenance_once_and_clears_results(
    tmp_path,
) -> None:
    app = _intake_app()
    state = app.state
    state.base_dir_var.set(str(tmp_path))
    state.last_result = object()
    state.last_config = object()
    state.last_export = object()
    generation = state.workflow.generation

    state.workflow.despike_max_width_var.set("6.0")
    app.apply_preprocessing_number("despike_max_width_cm1")

    despike = dict(dict(state.workflow.draft.preprocessing_provenance)["despike"])
    assert state.workflow.generation == generation + 1
    assert state.workflow.despike_max_width_cm1 == 6.0
    assert despike["max_width_cm1"] == 6.0
    assert despike["enabled"] is True
    assert app._config().despike_max_width_cm1 == 6.0
    assert state.last_result is None
    assert state.last_config is None
    assert state.last_export is None
    assert state.workflow.draft.lifecycle == "needs_discovery"
    assert state.workflow.endpoint_leveling_enabled_var.get() is True

    app.apply_preprocessing_number("despike_max_width_cm1")

    assert state.workflow.generation == generation + 1


@pytest.mark.parametrize(
    ("field", "variable", "rejected"),
    (
        ("despike_threshold", "despike_threshold_var", "0"),
        ("despike_max_passes", "despike_max_passes_var", "1.5"),
        ("despike_max_width_cm1", "despike_max_width_var", "abc"),
        ("endpoint_leveling_fraction", "endpoint_leveling_fraction_var", "0.4"),
    ),
)
def test_tk_rejected_preprocessing_number_restores_the_accepted_value(
    field: str,
    variable: str,
    rejected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _intake_app()
    state = app.state
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox,
        "showerror",
        lambda title, message: errors.append((title, message)),
    )
    generation = state.workflow.generation
    accepted = getattr(state.workflow, field)
    provenance = state.workflow.draft.preprocessing_provenance

    getattr(state.workflow, variable).set(rejected)
    app.apply_preprocessing_number(field)

    assert errors
    assert getattr(state.workflow, field) == accepted
    assert state.workflow.generation == generation
    assert state.workflow.draft.preprocessing_provenance == provenance
    assert getattr(state.workflow, variable).get() != rejected
    assert state.status_var.get() == "Failed"


def test_tk_source_qc_retains_every_admission_row_and_condition_after_modal(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _intake_app()
    state = app.state
    source = _intake_cohort(tmp_path)
    state.base_dir_var.set(str(source))
    config = app._config()

    with pytest.raises(app_module._AdmissionReviewRequired) as excinfo:
        app._load_current_spectral_records(
            config, generation=state.workflow.generation, admission_acknowledgement=None,
        )

    monkeypatch.setattr(app_module.messagebox, "askyesno", lambda *_a, **_k: True)
    app.events.put(("error", state.workflow.generation, excinfo.value))
    app._drain()

    quality = state.workflow.source_quality
    assert quality is not None
    assert state.workflow.admission_acknowledgement is not None
    assert {row.filename for row in quality.rows} == {
        "alpha.asc",
        "beta.asc",
        "broken.asc",
    }
    skipped = [row for row in quality.rows if not row.admitted]
    assert len(skipped) == 1
    assert skipped[0].filename == "broken.asc"
    assert "broken.asc" in (skipped[0].reason or "")
    assert all(row.sha256 is not None for row in quality.rows)
    values = {row.field: row.value_text for row in quality.conditions}
    assert len(quality.conditions) == 7
    assert values["exposure_time"] == "5 s"
    assert values["accumulation_count"] == "3"
    assert values["grating"] == "not recorded"
    assert values["objective"] == "not recorded"
    assert values["slit_width"] == "not recorded"
    assert "10 mW" in values["laser_power"]
    assert "12 mW" in values["laser_power"]
    assert "laser_power" in quality.conflicting_fields
    assert "grating" in quality.missing_fields
    assert "objective" in quality.missing_fields
    assert quality.source_snapshot.admission.discovered == excinfo.value.admission.discovered


def test_tk_source_qc_survives_acknowledged_rerun_and_clears_on_reset(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _intake_app()
    state = app.state
    source = _intake_cohort(tmp_path)
    state.base_dir_var.set(str(source))
    config = app._config()
    with pytest.raises(app_module._AdmissionReviewRequired) as excinfo:
        app._load_current_spectral_records(
            config, generation=state.workflow.generation, admission_acknowledgement=None,
        )
    monkeypatch.setattr(app_module.messagebox, "askyesno", lambda *_a, **_k: True)
    app.events.put(("error", state.workflow.generation, excinfo.value))
    app._drain()

    records, quality = app._load_current_spectral_records(
        config, generation=state.workflow.generation,
        admission_acknowledgement=state.workflow.admission_acknowledgement,
    )

    assert len(records) == 2
    assert state.workflow.source_quality is not None
    app.events.put(("success", state.workflow.generation, app_module._WorkerCompletion(
        _draft_result(state.workflow.draft), config, quality,
    )))
    app._drain()
    assert len(state.workflow.source_quality.rows) == 3

    app.controller.restart_discovery()

    assert state.workflow.source_quality is None


def test_tk_stale_generation_never_publishes_source_qc(tmp_path) -> None:
    app = _intake_app()
    state = app.state
    source = _intake_cohort(tmp_path)
    state.base_dir_var.set(str(source))
    config = app._config()
    stale_generation = state.workflow.generation
    with pytest.raises(app_module._AdmissionReviewRequired) as error:
        app._load_current_spectral_records(
            config, generation=stale_generation, admission_acknowledgement=None,
        )
    assert error.value.source_quality is not None
    assert state.workflow.source_quality is None

    state.workflow.generation += 1
    app.events.put(("error", stale_generation, error.value))
    app._drain()

    assert state.workflow.source_quality is None


# --- P1 GUI Final-to-publication-review integration ---


def _publication_final_result(plan: ResolvedAnalysisPlan) -> AnalysisResult:
    return AnalysisResult(
        records=(), raw_records=(), draft=None, plan=plan,
        region_results=tuple(
            RegionAnalysisResult(
                region=region, recommendation=recommendation,
                final_decision=decision, fits=(), summaries={},
            )
            for region, recommendation, decision in zip(
                plan.selected_regions, plan.recommendations,
                plan.final_decisions, strict=True,
            )
        ),
        diagnostics={},
    )


def test_final_worker_builds_evidence_from_exact_generation_snapshot(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sers_core.general_sers_publication_types import GeneralSersPublicationEvidence
    from nir_publication_plot_fixtures import build_plot_fixture

    app = _intake_app(str(tmp_path))
    app.state.base_dir_var.set(str(tmp_path))
    config = app._config()
    app._config = lambda: config
    plan = _resolved_plan_for_intake()
    result = _publication_final_result(plan)
    source_snapshot = object()
    quality = SimpleNamespace(source_snapshot=source_snapshot)
    app._load_current_spectral_records = lambda _config, **_snapshot: ([], quality)
    monkeypatch.setattr(app_module, "run_analysis_on_records", lambda *_a, **_k: result)
    evidence = GeneralSersPublicationEvidence(build_plot_fixture(), ())
    owner_thread = threading.get_ident()
    calls: list[tuple[object, ...]] = []

    def build(actual_result, config, snapshot, **paths):
        calls.append((threading.get_ident(), actual_result, config, snapshot, paths))
        return evidence

    monkeypatch.setattr(app_module, "build_general_sers_publication_evidence", build)
    completed = threading.Event()
    worker_result: list[app_module._WorkerCompletion] = []
    operation = app._plan_operation(plan)

    def worker() -> None:
        worker_result.append(operation())
        completed.set()

    thread = threading.Thread(target=worker)
    thread.start()
    assert completed.wait(30.0)
    thread.join(30.0)

    assert worker_result == [app_module._WorkerCompletion(result, config, quality, evidence)]
    assert calls and calls[0][0] != owner_thread
    assert calls[0][1] is result
    assert calls[0][3] is source_snapshot
    assert calls[0][4]["source_root"] == str(tmp_path)
    assert app.events.empty()
    assert app.state.last_publication_evidence is None


def test_typed_publication_failure_preserves_final_and_is_visible() -> None:
    from sers_core.general_sers_publication_types import GeneralSersPublicationError

    app = _intake_app()
    plan = _resolved_plan_for_intake()
    final = _publication_final_result(plan)
    app.state.last_result = final
    error = GeneralSersPublicationError(
        "artifact_unreadable", "Accepted support package is unavailable.",
    )
    app.events.put(("success", app.state.workflow.generation, app_module._WorkerCompletion(
        final, publication_evidence=error,
    )))
    app._publish_analysis_completion = lambda *_args: None

    app._drain()

    assert app.state.last_result is final
    assert app.state.last_publication_evidence is None
    assert app.state.last_publication_error is error
    visible = app.state.publication_review_status_var.get()
    assert "artifact_unreadable" in visible
    assert "Accepted support package is unavailable" in visible


def test_publication_queue_is_generation_owned_and_opens_exact_quantification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sers_core.general_sers_publication_types import GeneralSersPublicationEvidence
    from sers_core.nir_publication_result import PublicationQuantificationResult
    from nir_publication_plot_fixtures import build_plot_fixture

    app = _intake_app()
    evidence = GeneralSersPublicationEvidence(build_plot_fixture(), ())
    generation = app.state.workflow.generation
    completed = app_module._WorkerCompletion(
        _publication_final_result(_resolved_plan_for_intake()), publication_evidence=evidence,
    )
    app._publish_analysis_completion = lambda *_args: None
    app.events.put(("success", generation - 1, completed))
    app._drain()
    assert app.state.last_publication_evidence is None

    app.events.put(("success", generation, completed))
    app._drain()
    plan = _resolved_plan_for_intake()
    app.state.last_result = _publication_final_result(plan)
    opened: list[tuple[PublicationQuantificationResult, GeneralSersPublicationEvidence]] = []
    monkeypatch.setattr(
        app, "review_publication_result",
        lambda result, *, evidence: opened.append((result, evidence)),
    )
    app.review_completed_publication()

    assert app.state.last_publication_evidence is evidence
    assert app.state.last_publication_evidence_generation == generation
    assert "protocol aaaaaaaaaaaa" in app.state.publication_review_status_var.get()
    assert "corpus aaaaaaaaaaaa" in app.state.publication_review_status_var.get()
    assert len(opened) == 1
    assert opened[0][0] is evidence.quantification
    assert opened[0][1] is evidence

    app.state.workflow.generation += 1
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app_module.messagebox, "showerror",
        lambda title, detail: errors.append((title, detail)),
    )
    app.review_completed_publication()
    assert len(opened) == 1
    assert errors and "current" in errors[-1][1].lower()


@pytest.mark.parametrize(
    "invalidate",
    (
        lambda controller: controller.invalidate_for_source_change("D:/new"),
        lambda controller: controller.invalidate_for_preprocessing_change(),
        lambda controller: controller.invalidate_for_analysis_type_change(),
        lambda controller: controller.restart_discovery(),
    ),
)
def test_context_resets_clear_publication_evidence_and_close_reviews(
    invalidate,
) -> None:
    from sers_core.general_sers_publication_types import GeneralSersPublicationEvidence
    from nir_publication_plot_fixtures import build_plot_fixture

    app = _intake_app()
    evidence = GeneralSersPublicationEvidence(build_plot_fixture(), ())
    app.state.last_publication_evidence = evidence
    app.state.last_publication_evidence_generation = app.state.workflow.generation
    closed: list[bool] = []
    app._publication_reviews = [SimpleNamespace(close=lambda: closed.append(True))]

    invalidate(app.controller)

    assert app.state.last_publication_evidence is None
    assert app.state.last_publication_evidence_generation is None
    assert closed == [True]


def test_publication_state_preserves_legacy_positional_constructor() -> None:
    import inspect
    from sers_local_gui.state import GuiState

    legacy_fields = (
        "data_root_var", "base_dir_var", "analysis_type_var", "ui_mode_var",
        "plot_scope_var", "uvvis_normalize_var", "uvvis_start_var", "uvvis_end_var",
        "status_var", "last_error_var", "effective_settings_var", "workflow",
        "analysis_dirs", "last_result", "last_config", "last_export",
        "python_figures", "running", "cancelling",
    )
    values = tuple(object() for _ in legacy_fields)
    bound = inspect.signature(GuiState).bind(
        *values, publication_review_status_var=object(),
    )
    for name, value in zip(legacy_fields, values, strict=True):
        assert bound.arguments[name] is value


def test_tk_uvvis_partial_load_surfaces_warning_and_uses_captured_normalization(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from matplotlib import pyplot as plt

    good = tmp_path / "good.csv"
    good.write_text("400,0.1\n500,0.8\n600,0.2\n", encoding="utf-8")
    bad = tmp_path / "bad.csv"
    bad.write_text("not a spectrum\n", encoding="utf-8")
    app = _intake_app(str(tmp_path))
    app.state.base_dir_var.set(str(tmp_path))
    app.state.analysis_type_var.set("uvvis")
    app.state.uvvis_normalize_var.set(True)
    pending = []
    app._start = lambda _label, operation: pending.append(operation)
    warnings = []
    app.output = SimpleNamespace(append_output_now=warnings.append)
    presented = []
    app.show_python_figure = lambda title, figure: presented.append(figure)
    app.discover()
    app.state.base_dir_var.set(str(tmp_path / "not-the-source"))
    app.state.uvvis_normalize_var.set(False)
    outcomes = []
    worker = threading.Thread(target=lambda: outcomes.append(pending.pop()()))
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert [Path(record.filepath) for record in outcome.records] == [good]
    assert len(outcome.summaries) == 1
    assert outcome.normalize is True
    app.events.put(("success", app.state.workflow.generation, outcome))
    try:
        app._drain()
        assert any(str(bad) in warning for warning in warnings)
        assert len(presented) == 1
        curve = presented[0].axes[0].lines[0]
        assert max(curve.get_ydata()) == pytest.approx(1.0)
    finally:
        for figure in presented:
            plt.close(figure)
