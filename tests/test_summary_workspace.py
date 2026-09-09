"""Deterministic contracts for the native descriptive SPOT-summary workspace."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.spot_combination import spot_record_id
from sers_core.types import CandidateSet, PeakCandidate, PeakObservation
from sers_local_gui.summary_workspace import (
    SpotSummaryWindow,
    apply_padded_selection,
)


class Variable:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class CanvasWidget:
    def __init__(self):
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


class Canvas:
    def __init__(self):
        self.widget = CanvasWidget()

    def get_tk_widget(self):
        return self.widget


def _handler_window():
    window = object.__new__(SpotSummaryWindow)
    window.summary = object()
    window.figure = SimpleNamespace(clear=lambda: None)
    window.canvas = Canvas()
    window.status = Variable("ready")
    return window


def test_input_change_immediately_invalidates_visible_summary_and_export():
    workspace = _handler_window()
    widget = workspace.canvas.get_tk_widget()

    workspace.invalidate_result()

    assert workspace.summary is None
    assert workspace.figure is None
    assert workspace.canvas is None
    assert widget.destroyed


def test_export_guard_rejects_summary_after_generation_change(monkeypatch, tmp_path):
    workspace = _handler_window()
    workspace.generation = 4
    workspace.app = SimpleNamespace(
        _is_busy=lambda: False,
        state=SimpleNamespace(workflow=SimpleNamespace(generation=5)),
    )
    exported = []
    monkeypatch.setattr(
        "sers_local_gui.summary_workspace.export_spot_summary",
        lambda summary, destination: exported.append((summary, destination)),
    )

    with pytest.raises(ValueError, match="context changed"):
        workspace.export_to(tmp_path / "stale")

    assert exported == []
    assert workspace.summary is None


def test_display_controls_do_not_mutate_fit_state(monkeypatch):
    fit_draft = object()
    workflow = SimpleNamespace(generation=2, draft=fit_draft)
    workspace = _handler_window()
    workspace.app = SimpleNamespace(
        _is_busy=lambda: False,
        state=SimpleNamespace(workflow=workflow),
    )
    workspace.generation = 2
    workspace.members = (object(),)
    workspace.selections = {"spot-a": Variable(True), "spot-b": Variable(False)}
    workspace.mode = Variable("endpoint")
    workspace.low_target = Variable("300")
    workspace.high_target = Variable("150")
    workspace.edge = Variable("5")
    seen = {}

    def summarize(records, spot_ids, **options):
        seen.update(records=records, spot_ids=spot_ids, options=options)
        return "summary"

    monkeypatch.setattr("sers_local_gui.summary_workspace.summarize_spots", summarize)

    assert workspace.build_summary() == "summary"
    assert seen == {
        "records": workspace.members,
        "spot_ids": ("spot-a",),
        "options": {
            "baseline": None,
            "endpoint_targets": (300.0, 150.0),
            "endpoint_window_cm1": 5.0,
        },
    }
    assert workflow.draft is fit_draft


def _candidates():
    profile = built_in_acquisition_profile()
    observations = (
        PeakObservation("first", 0, 1000.0, 10.0, 20.0, None, None, None),
        PeakObservation("second", 0, 1010.0, 10.0, 40.0, None, None, None),
    )
    peaks = (
        PeakCandidate("selected", 1005.0, 10.0, 30.0, 2, 2, 1.0, observations),
        PeakCandidate("neighbor", 1200.0, 10.0, 10.0, 2, 2, 1.0, ()),
    )
    return CandidateSet(
        (700.0, 1600.0),
        peaks,
        profile.discovery,
        ("first", "second"),
    )


def test_handler_builds_real_core_subset_without_touching_fit_draft(tmp_path):
    from tests.test_spot_gui_controls import records

    fit_draft = object()
    source = tuple(records(tmp_path))
    workspace = _handler_window()
    workspace.clear_plot()
    workspace.app = SimpleNamespace(
        _is_busy=lambda: False,
        state=SimpleNamespace(
            workflow=SimpleNamespace(generation=3, draft=fit_draft)
        ),
    )
    workspace.generation = 3
    workspace.members = source
    identifiers = sorted({spot_record_id(record) for record in source})
    workspace.selections = {
        key: Variable(key in identifiers[:2]) for key in identifiers
    }
    workspace.mode = Variable("raw")
    workspace.low_target = Variable("300")
    workspace.high_target = Variable("150")
    workspace.edge = Variable("5")

    summary = workspace.build_summary()

    assert summary.provenance["n_spots"] == 2
    assert tuple(summary.provenance["selected_spot_ids"]) == tuple(identifiers[:2])
    assert workspace.app.state.workflow.draft is fit_draft


def test_padded_action_advances_generation_and_resets_stale_assessment(tmp_path):
    from tests.test_spot_gui_controls import loaded_app

    app = loaded_app(tmp_path)
    app._close_spot_reviews = lambda: None
    workflow = app.state.workflow
    records_before = workflow.spot_records
    workflow.draft = build_analysis_plan_draft(
        lifecycle="discovered",
        acquisition_profile=built_in_acquisition_profile(),
        candidates=_candidates(),
        preprocessing_provenance=workflow.draft.preprocessing_provenance,
    )
    workflow.selected_candidate_ids.add("selected")
    app.state.last_result = object()
    app.state.last_export = object()
    workflow.last_result = object()

    audit = apply_padded_selection(app)

    assert workflow.generation == 1
    assert workflow.draft.lifecycle == "regions_selected"
    assert workflow.draft.selected_regions[0].candidate_ids == (
        "selected",
        "neighbor",
    )
    review = dict(dict(workflow.draft.preprocessing_provenance)["fit_window_review"])
    assert review["actual_bounds_cm1"] == tuple(audit["actual_bounds_cm1"])
    assert review["selected_candidate_ids"] == tuple(audit["selected_candidate_ids"])
    assert workflow.spot_records is records_before
    assert app.state.last_result is None
    assert app.state.last_export is None
    assert workflow.last_result is None


def test_padded_action_rejects_synthetic_spot_combination(tmp_path):
    from tests.test_spot_gui_controls import loaded_app

    app = loaded_app(tmp_path)
    workflow = app.state.workflow
    workflow.pending_spot_ids = set(
        sorted({spot_record_id(record) for record in workflow.spot_records})[:2]
    )
    app.combine_selected_spots()
    generation = workflow.generation

    with pytest.raises(ValueError, match="Clear the raw SPOT combination"):
        apply_padded_selection(app)

    assert workflow.generation == generation
