"""Behavioral boundaries for shared preprocessing settings across local surfaces."""
from __future__ import annotations

from dataclasses import replace
import gc
import threading
import tkinter as tk
from types import SimpleNamespace

import pytest

from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.explorer_redesign import (
    _analysis_config, build_staged_explorer_controller,
)
from sers_core.preprocess import full_range_preprocessing_provenance
from sers_core.types import AnalysisResult, CandidateSet, PeakCandidate
from sers_local_gui.app import AnalysisController, SersGuiApp
from sers_local_gui.state import create_gui_state, staged_preprocessing_provenance


@pytest.fixture
def tk_app():
    root = tk.Tcl()
    app = object.__new__(SersGuiApp)
    app.state = create_gui_state(root, "D:/data")
    app.state.base_dir_var.set("D:/data")
    app.cancel_event = threading.Event()
    app._completed_configs = {}
    yield app
    del app, root
    gc.collect()  # Finalize Tcl variables on their owner thread.


def _candidates(profile):
    candidate = PeakCandidate(
        candidate_id="peak-a", center_cm1=2230.0, prominence=10.0,
        width_cm1=4.0, support_record_count=1, total_record_count=1,
        support_fraction=1.0, observations=(), flags=(),
    )
    return CandidateSet(
        search_range_cm1=profile.region_search.search_range_cm1,
        candidates=(candidate,), config=profile.discovery, record_ids=("record-a",),
    )


def _controller():
    return build_staged_explorer_controller(
        mode="advanced", acquisition_profile=built_in_acquisition_profile(),
        discover_candidates=lambda _paths, profile: _candidates(profile),
        assess_regions=lambda _paths, _draft: (),
    )


def test_new_tk_notebook_configs_share_versioned_enabled_defaults(tk_app):
    profile = tk_app.state.workflow.profile
    config = tk_app._config()
    notebook = _analysis_config("D:/data", profile, source_kind="built_in")
    expected = full_range_preprocessing_provenance(config)
    assert config.despike_enabled and config.endpoint_leveling_enabled
    assert config.endpoint_leveling_fraction == 0.02
    assert config.spectrum_normalization == "none"
    assert full_range_preprocessing_provenance(notebook) == expected
    for provenance in (
        staged_preprocessing_provenance(profile, "built_in"),
        dict(_controller().draft.preprocessing_provenance),
    ):
        for key, value in expected.items():
            # Drafts freeze nested sequences; compare through a runtime rebuild.
            if key not in {"despike", "endpoint_leveling", "processing_order"}:
                assert provenance[key] == value
        rebuilt = _analysis_config("D:/data", profile, source_kind="built_in", provenance=provenance)
        assert full_range_preprocessing_provenance(rebuilt) == expected


@pytest.mark.parametrize("despike,leveling", [(False, True), (True, False), (False, False)])
def test_tk_setting_change_cancels_and_clears_stale_discovery_fit_export(tk_app, despike, leveling):
    state = tk_app.state
    workflow = state.workflow
    previous = workflow.generation
    state.last_result = workflow.last_result = object()
    state.last_config = object()
    state.last_export = object()
    workflow.resolved_plan = object()
    workflow.resolved_generation = previous
    workflow.resolved_draft_sha256 = workflow.draft.content_sha256
    workflow.selected_candidate_ids.add("peak-a")
    workflow.merged_candidate_groups.append(("peak-a", "peak-b"))
    workflow.manual_bounds_var.set("2200,2250")
    tk_app._completed_configs[1] = object()
    cleared = []
    tk_app.output = SimpleNamespace(clear_output=lambda: cleared.append(True))
    tk_app.active_thread = SimpleNamespace(is_alive=lambda: True)
    workflow.despike_enabled_var.set(despike)
    workflow.endpoint_leveling_enabled_var.set(leveling)
    workflow.endpoint_leveling_fraction = 0.08

    draft = AnalysisController(tk_app).invalidate_for_preprocessing_change()

    assert draft.lifecycle == "needs_discovery"
    assert draft.candidates is None and not draft.selected_regions and not draft.recommendations
    assert workflow.generation == previous + 1
    assert workflow.resolved_plan is None and workflow.resolved_generation is None
    assert workflow.resolved_draft_sha256 is None and workflow.last_result is None
    assert not workflow.selected_candidate_ids and not workflow.merged_candidate_groups
    assert workflow.manual_bounds_var.get() == ""
    assert state.last_result is None and state.last_config is None and state.last_export is None
    assert not tk_app._completed_configs and cleared == [True]
    assert tk_app.cancel_event.is_set() and state.running and state.cancelling
    config = tk_app._config()
    assert config.despike_enabled is despike
    assert config.endpoint_leveling_enabled is leveling
    assert config.endpoint_leveling_fraction == 0.08
    assert not AnalysisController(tk_app).can_run


def test_tk_source_preserves_settings_and_basic_reset_restores_defaults(tk_app):
    workflow = tk_app.state.workflow
    workflow.despike_enabled_var.set(False)
    workflow.endpoint_leveling_enabled_var.set(False)
    workflow.endpoint_leveling_fraction = 0.08
    controller = AnalysisController(tk_app)
    controller.invalidate_for_source_change("D:/another")
    assert not tk_app._config().despike_enabled
    assert not tk_app._config().endpoint_leveling_enabled
    controller.reset_to_basic_profile()
    assert tk_app._config().despike_enabled and tk_app._config().endpoint_leveling_enabled
    assert tk_app._config().endpoint_leveling_fraction == 0.02


def test_notebook_setting_change_invalidates_selections_and_survives_source_profile_changes():
    controller = _controller()
    controller.preview(("record-a",))
    controller.select_regions(candidate_ids=("peak-a",))
    controller.result = object()
    controller.resolved_plan = object()
    draft = controller.invalidate_for_preprocessing_change(
        despike_enabled=False, endpoint_leveling_enabled=False,
    )
    assert draft.lifecycle == "needs_discovery"
    assert draft.candidates is None and not draft.selected_regions and not draft.recommendations
    assert controller.result is None and controller.resolved_plan is None
    assert controller.last_valid_draft is draft
    controller.invalidate_for_source_change(("record-b",))
    controller = controller.with_advanced_overrides({"smoothing_window_cm1": 12.0})
    controller.preview(("record-b",))
    config = _analysis_config("D:/data", controller.draft.acquisition_profile,
                              source_kind=controller.profile_source_kind,
                              provenance=controller.draft.preprocessing_provenance)
    assert not config.despike_enabled and not config.endpoint_leveling_enabled
    assert config.endpoint_leveling_fraction == 0.02


def test_old_nonempty_provenance_never_enables_new_leveling_implicitly(tk_app):
    profile = tk_app.state.workflow.profile
    old = {"normalization": "none", "despike": {"enabled": True}}
    notebook = _analysis_config("D:/data", profile, source_kind="workspace", provenance=old)
    tk_app.state.workflow.draft = build_analysis_plan_draft(
        lifecycle="needs_discovery", acquisition_profile=profile, preprocessing_provenance=old,
    )
    assert notebook.endpoint_leveling_enabled is False
    assert tk_app._config().endpoint_leveling_enabled is False


def test_discovery_label_uses_executed_leveling_and_reports_incomplete_records():
    from sers_local_gui.analysis_rendering import _discovery_preprocessing, _working_preprocessing
    provenance = {
        "endpoint_leveling": {"enabled": False},
        "discovery_execution": {
            "normalization": "none",
            "primary_records": [{"record_id": "record-a", "despike": {"enabled": True},
                                 "endpoint_leveling": {"enabled": True}}],
        },
    }
    actual = _discovery_preprocessing(provenance, ("record-a",))
    assert "full-range endpoints leveled" in _working_preprocessing(actual)
    assert "detector-count units (no scaling)" in _working_preprocessing(actual)
    incomplete = _discovery_preprocessing(provenance, ("record-a", "record-b"))
    assert "endpoint-leveling provenance unavailable" in _working_preprocessing(incomplete)


def test_new_discovery_execution_does_not_claim_saved_detection_smoothing():
    from sers_local_gui.analysis_rendering import _smoothing_policy
    profile = built_in_acquisition_profile()
    profile = replace(profile, discovery=replace(profile.discovery, smoothing_window_cm1=12.0))
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery", acquisition_profile=profile,
        preprocessing_provenance={"discovery_execution": {
            "signal_policy": "full_range_despike_endpoint_level_then_background/v2",
        }},
    )
    assert _smoothing_policy(draft) == "none"


def test_notebook_checkbox_events_reset_discovery_and_forward_settings(monkeypatch):
    import ipywidgets as widgets
    from sers_core import explorer_redesign
    calls = []

    def pipeline(records, config, _plan, **_kwargs):
        calls.append(config)
        return AnalysisResult(
            records=records, raw_records=records,
            draft=build_analysis_plan_draft(
                lifecycle="discovered", acquisition_profile=config.acquisition_profile,
                candidates=_candidates(config.acquisition_profile),
                preprocessing_provenance=full_range_preprocessing_provenance(config),
            ), plan=None, region_results=(), diagnostics={},
        )

    monkeypatch.setattr(explorer_redesign, "_records_for_sources", lambda *_args, **_kwargs: ())
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", pipeline)
    app = explorer_redesign.build_explorer_gui("D:/data")
    pending, descendants = [app], []
    while pending:
        widget = pending.pop()
        descendants.append(widget)
        pending.extend(getattr(widget, "children", ()))
    checks = {widget.description: widget for widget in descendants if isinstance(widget, widgets.Checkbox)}
    buttons = {widget.description: widget for widget in descendants if isinstance(widget, widgets.Button)}
    despike = checks["Remove sharp spikes"]
    leveling = checks["Level full-range endpoints"]
    assert despike.value and leveling.value
    buttons["Discover candidates"].click()
    app.manual_qa_wait_idle()
    assert app.manual_qa_snapshot()["draft_lifecycle"] == "discovered"
    leveling.value = False
    assert app.manual_qa_snapshot()["draft_lifecycle"] == "needs_discovery"
    assert buttons["Run final analysis"].disabled
    despike.value = False
    buttons["Discover candidates"].click()
    app.manual_qa_wait_idle()
    assert len(calls) == 2
    assert calls[0].despike_enabled and calls[0].endpoint_leveling_enabled
    assert not calls[1].despike_enabled and not calls[1].endpoint_leveling_enabled
    assert app.manual_qa_snapshot()["draft_lifecycle"] == "discovered"
    app.close()
