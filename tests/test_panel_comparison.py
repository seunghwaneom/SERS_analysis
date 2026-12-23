"""Panel comparison."""

from __future__ import annotations

from dataclasses import replace
from threading import Event
import panel as pn
import pytest
from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_panel.sections.comparison import ComparisonSection
from test_multicohort_types import _cohort, _request_fixture
from panel_comparison_fixtures import state, saved


def test_worker_result_and_error_only_reach_view_after_poll(state, monkeypatch, tmp_path):
    request = ComparisonRequest("test", "profile", (_cohort(),))
    status = ItemStatus(request.cohorts[0].cohort_id, "cohort", "failed", ("fit_failed",))
    result = ComparisonRun(StoredComparison(request, (status,), {}, {}), ())
    monkeypatch.setattr(lifecycle, "run_comparison", lambda *a, **kw: result)
    section = ComparisonSection(state)
    state.run(request, str(tmp_path / "out"))
    assert state.workflow.completion.wait(10)
    assert state.stored is None
    assert state.busy
    assert section.cancel_button.disabled is False
    assert section.workers.disabled
    assert section.notice.object in section.run_reason.object
    state.refresh()
    assert state.stored is result.stored
    assert state.statuses == (status,)
    assert section.cancel_button.disabled
    assert not section.workers.disabled

    def fail(*args, **kwargs):
        raise ValueError("bad <source>")

    monkeypatch.setattr(lifecycle, "run_comparison", fail)
    state.run(request, str(tmp_path / "out2"))
    assert state.workflow.completion.wait(10)
    assert state.notice == ""
    state.refresh()
    assert "bad &lt;source&gt;" in section.notice.object


def test_stale_generation_cannot_replace_current_view(state, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    request = ComparisonRequest("old", "profile", (_cohort(),))

    def run(req, *args, **kwargs):
        if req.comparison_id == "old":
            entered.set()
            assert release.wait(10)
        return ComparisonRun(StoredComparison(req, (), {}, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", run)
    state.run(request, str(tmp_path / "old"))
    completed = state.workflow.completion
    assert entered.wait(10)
    try:
        new_request = replace(request, comparison_id="new")
        state.run(new_request, str(tmp_path / "new"))
        assert state.workflow.completion.wait(10)
        state.refresh()
        assert state.stored.request == new_request
    finally:
        release.set()
        assert completed.wait(10)
    assert not state.refresh()
    assert state.stored.request == new_request


def test_load_replays_without_fitting_and_leaves_current_workflow_alone(
    state, saved, monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not invoke a fitting runner")

    monkeypatch.setattr(lifecycle, "run_comparison", forbidden)
    section = ComparisonSection(state)
    section.load_path.value = str(saved)
    section.load_button.clicks += 1
    assert state.stored is not None
    assert not state.busy
    assert len(section.cohort_table.object.split("data-cohort-id=")) - 1 == 2
    assert 'data-reference-kind="ocv"' in section.references.object
    assert "0 V" not in section.references.object
    assert len(section.drafts) == 2
    download = section.drafts[1]
    assert isinstance(download, pn.widgets.FileDownload)
    assert callable(download.callback)
    assert download.callback().read() == b'{"saved_decision":null}'
    assert state.workflow.snapshot.result is None


def test_load_retires_late_worker_events(state, saved, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    request = ComparisonRequest("old", "profile", (_cohort(),))

    def run(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return ComparisonRun(StoredComparison(request, (), {}, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", run)
    state.run(request, str(tmp_path / "out"))
    old = state.workflow
    completed = old.completion
    assert entered.wait(10)
    try:
        state.load(str(saved))
    finally:
        release.set()
        assert completed.wait(10)
    assert not old.poll()
    assert not state.refresh()
    assert state.stored.request.comparison_id == "demo-D"


def test_run_builds_reviewed_request_and_uses_submitted_settings(state, monkeypatch, tmp_path):
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append((request, output)))
    request = _request_fixture()
    section = ComparisonSection(state, request_builder=lambda: request)
    section.output.value = str(tmp_path / "first")
    section.workers.value = 1
    section.form.submit()
    section.output.value = str(tmp_path / "edited")
    section.workers.value = 4
    submitted = section.form.value
    assert submitted is not None
    section._run(submitted)
    assert received == [(replace(request, workers=1), str(tmp_path / "first"))] * 2


def test_run_automatically_parallelizes_reviewed_cohorts(state, monkeypatch, tmp_path):
    from sers_core import multicohort

    monkeypatch.setattr(multicohort.os, "process_cpu_count", lambda: 8)
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append(request))
    request = _request_fixture()
    section = ComparisonSection(state, request_builder=lambda: request)
    section.output.value = str(tmp_path / "parallel")
    section.form.submit()
    assert received == [replace(request, workers=len(request.cohorts))]


@pytest.mark.parametrize("workers", [1, 3])
def test_older_core_keeps_existing_execution_settings(state, monkeypatch, tmp_path, workers):
    from sers_core import multicohort

    monkeypatch.delattr(multicohort, "comparison_worker_count")
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append((request, output)))
    request = replace(_request_fixture(), workers=workers)
    section = ComparisonSection(state, request_builder=lambda: request)
    section.output.value = str(tmp_path / "existing-policy")

    assert not section.workers.visible
    section.form.submit()
    assert len(received) == 1
    assert received[0][0] is request
    assert received[0][1] == section.output.value


def test_cancel_subscribes_before_trigger_and_finishes_on_poll(state, monkeypatch, tmp_path):
    entered, cancelled = Event(), Event()
    request = ComparisonRequest("test", "profile", (_cohort(),))

    def run(*args, cancel, **kwargs):
        cancel.subscribe(cancelled.set)
        entered.set()
        assert cancelled.wait(10)
        status = ItemStatus(request.cohorts[0].cohort_id, "cohort", "cancelled", ("cancelled",))
        return ComparisonRun(StoredComparison(request, (status,), {}, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", run)
    section = ComparisonSection(state)
    state.run(request, str(tmp_path / "out"))
    assert entered.wait(10)
    section.cancel_button.clicks += 1
    assert state.workflow.completion.wait(10)
    assert state.busy
    state.refresh()
    assert state.statuses[0].state == "cancelled"
    assert not state.busy
