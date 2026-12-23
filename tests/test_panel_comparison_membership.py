"""Panel comparison membership."""

from __future__ import annotations

import re
from dataclasses import replace
from html import escape
from pathlib import Path
import pytest
from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_panel.app import build_app
from sers_panel.sections.comparison import ComparisonSection
from sers_panel.sections.comparison_intake import ComparisonIntake, IntakeItem, display_label
from sers_panel.state import SessionState
from test_multicohort_types import _cohort, _request_fixture
from panel_comparison_fixtures import state, saved


class _NoThread:
    """A worker thread the platform refuses to start."""

    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        raise RuntimeError("can't start new thread")


def _forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A refused run must not reach the fitting runner")

    monkeypatch.setattr(lifecycle, "run_comparison", forbidden)


def _shown(state):
    return state.stored, state.request, state.root, state.workflow


def test_existing_output_refusal_keeps_the_shown_result_and_path(state, saved, monkeypatch, tmp_path):
    _forbid_fitting(monkeypatch)
    request = ComparisonRequest("test", "profile", (_cohort(),))
    section = ComparisonSection(state, request_builder=lambda: request)
    state.load(str(saved))
    shown = _shown(state)
    empty = tmp_path / "empty"
    empty.mkdir()
    for folder in (saved, empty):
        with pytest.raises(ValueError, match=re.escape(str(folder))):
            state.run(request, str(folder))
        section.output.value = str(folder)
        section.form.submit()
        assert all(now is before for now, before in zip(_shown(state), shown, strict=True))
        assert not state.busy
        assert section.output.value == str(folder)
        assert 'role="alert"' in section.notice.object
        assert escape(str(folder)) in section.notice.object
        assert len(section.cohort_table.object.split("data-cohort-id=")) - 1 == 2


def test_failed_workflow_start_restores_the_shown_result(state, saved, monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle, "Thread", _NoThread)
    state.load(str(saved))
    shown = _shown(state)
    with pytest.raises(RuntimeError, match="can't start"):
        state.run(ComparisonRequest("test", "profile", (_cohort(),)), str(tmp_path / "new"))
    assert all(now is before for now, before in zip(_shown(state), shown, strict=True))
    assert not state.busy
    assert state.statuses == shown[0].statuses


def test_worker_refusal_keeps_the_analysts_output_path(state, monkeypatch, tmp_path):
    def refuse(req, output_root, **kwargs):
        # Another writer took the folder after the preflight.
        Path(output_root).mkdir()
        raise FileExistsError(f"[WinError 183] {output_root}")

    monkeypatch.setattr(lifecycle, "run_comparison", refuse)
    request = ComparisonRequest("test", "profile", (_cohort(),))
    section = ComparisonSection(state, request_builder=lambda: request)
    folder = str(tmp_path / "taken")
    section.output.value = folder
    section.form.submit()
    assert state.workflow.completion.wait(10)
    state.refresh()
    assert not state.busy
    assert "FileExistsError" in section.notice.object
    assert section.output.value == folder


def test_existing_output_refusal_keeps_step_five_open(saved, monkeypatch):
    _forbid_fitting(monkeypatch)
    request = ComparisonRequest("test", "profile", (_cohort(),))
    session = SessionState()
    app = build_app(session)
    intake, comparison, navigator = app.comparison_intake, app.comparison, app.navigator
    try:
        intake.mode.value = "multiple"
        comparison.load_path.value = str(saved)
        comparison.load_button.clicks += 1
        stored = comparison.state.stored
        assert navigator.current == "potential"
        comparison.request_builder = lambda: request
        comparison.output.value = str(saved)
        comparison.form.submit()
        assert comparison.state.stored is stored
        assert navigator.is_open("potential")
        assert app.shell.error.visible
        assert escape(str(saved)) in app.shell.error.object
        assert comparison.output.value == str(saved)
    finally:
        intake.close()
        comparison.state.close()
        session.close()


def test_run_results_are_marked_stale_after_a_reviewed_plan_change(state, saved, monkeypatch, tmp_path):
    request = ComparisonRequest("test", "profile", (_cohort(),))
    cohort = request.cohorts[0]
    status = ItemStatus(cohort.cohort_id, "cohort", "failed", ("fit_failed",))
    result = ComparisonRun(StoredComparison(request, (status,), {}, {}), ())
    monkeypatch.setattr(lifecycle, "run_comparison", lambda *a, **kw: result)
    digests = {cohort.cohort_id: cohort.plan_sha256}
    section = ComparisonSection(state, request_builder=lambda: request,
                                current_plan_digests=lambda: dict(digests))
    assert section.stale_banner in section.results_layout().objects
    section.output.value = str(tmp_path / "out")
    section.form.submit()
    assert state.workflow.completion.wait(10)
    state.refresh()
    assert state.stored is result.stored
    assert not section.results_stale
    assert section.stale_banner.object == ""
    digests["new <cohort>"] = None  # added in step 1, no resolved plan yet
    section.render()
    assert section.results_stale
    assert 'role="alert"' in section.stale_banner.object
    assert "new <cohort>" not in section.stale_banner.object
    del digests["new <cohort>"]
    assert not section.results_stale
    digests[cohort.cohort_id] = "b" * 64  # a changed model, region or setting
    section.render()
    assert section.results_stale
    assert 'role="alert"' in section.stale_banner.object
    assert escape(display_label(cohort)) in section.stale_banner.object
    digests[cohort.cohort_id] = None  # the reviewed plan no longer resolves
    section.render()
    assert section.results_stale
    # A saved load is never stale-marked, even though its cohort's plan differs.
    digests[cohort.cohort_id] = "c" * 64
    state.load(str(saved))
    assert state.stored.request.cohorts[0].cohort_id == cohort.cohort_id
    assert not section.results_stale
    assert section.stale_banner.object == ""


def test_confirmed_comparison_membership_invalidates_only_the_live_run(
    monkeypatch, tmp_path, saved,
):
    original = _request_fixture()
    cohort, other = original.cohorts
    reference = original.references[1]
    request = replace(original, cohorts=(cohort,), references=(reference,))
    result = ComparisonRun(StoredComparison(request, (), {}, {}), ())
    monkeypatch.setattr(lifecycle, "run_comparison", lambda *a, **kw: result)
    # Isolate membership from plan edits so a changed file set cannot hide behind a plan hash.
    monkeypatch.setattr(ComparisonIntake, "plan_digests", lambda self: {cohort.cohort_id: cohort.plan_sha256})
    session = SessionState()
    app = build_app(session)
    intake, section = app.comparison_intake, app.comparison
    try:
        intake.mode.value = "multiple"
        items = tuple(IntakeItem(entry, entry.source_dir) for entry in (cohort, reference, other))
        original_items = {item.item_id: item for item in items[:2]}
        intake._confirmed_items = original_items
        section.request_builder = lambda: request
        section.output.value = str(tmp_path / "out")
        section.form.submit()
        assert section.state.workflow.completion.wait(10)
        section.state.refresh()
        assert section.state.stored is result.stored
        assert not section.results_stale
        changed = replace(reference, member_paths=("SPOTA2/other.asc",))
        for selected in (
            {cohort.cohort_id: items[0]},
            {**original_items, other.cohort_id: items[2]},
            {**original_items, reference.reference_id: replace(items[1], entry=changed)},
        ):
            intake._confirmed_items = selected
            intake._notify()
            assert section.results_stale
            assert 'role="alert"' in section.stale_banner.object
            assert not app.navigator.flags[4]
            intake._confirmed_items = original_items
            intake._notify()
            assert not section.results_stale
            assert app.navigator.flags[4]
        intake._confirmed_items = {}
        assert section.results_stale
        replacement = ComparisonSection(
            section.state, current_plan_digests=intake.plan_digests,
            current_membership=intake.confirmed_membership,
        )
        assert replacement.results_stale
        assert 'role="alert"' in replacement.stale_banner.object
        section.state.load(str(saved))
        assert not replacement.results_stale
        assert not section.results_stale
        assert section.stale_banner.object == ""
    finally:
        intake.close()
        section.state.close()
        session.close()
