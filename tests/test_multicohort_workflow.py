"""Worker completion signals, owner-thread polling and stale generations."""

from dataclasses import replace
from threading import Event, Thread

import pytest

from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort import window_compatibility
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from test_multicohort_types import _cohort, _projection


def _request():
    return ComparisonRequest("test", "profile", (_cohort(),))


def _run(request, status):
    return ComparisonRun(StoredComparison(request, (status,), {}, {}), ())


def test_worker_cannot_publish_until_owner_polls(tmp_path, monkeypatch):
    request = _request()
    status = ItemStatus(request.cohorts[0].cohort_id, "cohort", "cancelled", ("cancelled",))

    def runner(*args, progress, **kwargs):
        progress(status)
        return _run(request, status)

    monkeypatch.setattr(lifecycle, "run_comparison", runner)
    workflow = lifecycle.MultiCohortWorkflow()
    workflow.start(request, tmp_path / "out")
    assert workflow.completion.wait(10), "worker did not finish"
    assert workflow.busy
    assert workflow.snapshot.result is None
    assert workflow.snapshot.statuses[0].state == "pending"
    assert workflow.poll()
    assert not workflow.busy
    assert workflow.snapshot.statuses == (status,)


def test_stale_completion_does_not_replace_new_generation(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    request = _request()

    def runner(req, *args, compatibility, **kwargs):
        if req.comparison_id == "test":
            entered.set()
            assert release.wait(10), "old worker was not released"
            first = _projection()
            second = replace(first, cohort_id="old-extra", regions=(
                replace(first.regions[0], window_cm1=(2201.0, 2248.0)),
            ))
            compatibility(window_compatibility({p.cohort_id: p for p in (first, second)}))
        status = ItemStatus(req.cohorts[0].cohort_id, "cohort", "failed", (req.comparison_id,))
        return _run(req, status)

    monkeypatch.setattr(lifecycle, "run_comparison", runner)
    workflow = lifecycle.MultiCohortWorkflow()
    workflow.start(request, tmp_path / "old")
    old_complete = workflow.completion
    assert entered.wait(10)
    new_request = replace(request, comparison_id="new")
    workflow.start(new_request, tmp_path / "new")
    assert workflow.completion.wait(10)
    workflow.poll()
    assert workflow.snapshot.result is not None
    assert workflow.snapshot.result.stored.request == new_request
    assert not workflow.snapshot.compatibility.window_conflicts
    release.set()
    assert old_complete.wait(10)
    assert not workflow.poll()
    assert workflow.snapshot.result is not None
    assert workflow.snapshot.result.stored.request == new_request


def test_cancel_subscribes_before_worker_action(tmp_path, monkeypatch):
    entered, cancelled = Event(), Event()
    request = _request()

    def runner(req, *args, cancel, **kwargs):
        cancel.subscribe(cancelled.set)
        entered.set()
        assert cancelled.wait(10)
        status = ItemStatus(req.cohorts[0].cohort_id, "cohort", "cancelled", ("cancelled",))
        return _run(req, status)

    monkeypatch.setattr(lifecycle, "run_comparison", runner)
    workflow = lifecycle.MultiCohortWorkflow()
    workflow.start(request, tmp_path / "out")
    assert entered.wait(10)
    workflow.cancel()
    assert workflow.completion.wait(10)
    workflow.poll()
    assert workflow.snapshot.statuses[0].state == "cancelled"


def test_errors_only_publish_on_poll_and_close_retires_events(tmp_path, monkeypatch):
    def runner(*args, **kwargs):
        raise ValueError("broken")

    monkeypatch.setattr(lifecycle, "run_comparison", runner)
    workflow = lifecycle.MultiCohortWorkflow()
    workflow.start(_request(), tmp_path / "out")
    assert workflow.completion.wait(10)
    assert workflow.snapshot.error is None
    workflow.poll()
    assert workflow.snapshot.error == "ValueError: broken"
    workflow.close()
    assert not workflow.poll()
    with pytest.raises(RuntimeError, match="closed"):
        workflow.start(_request(), tmp_path / "other")


def test_poll_rejects_nonowner_thread():
    workflow = lifecycle.MultiCohortWorkflow()
    errors = []

    def foreign():
        try:
            workflow.poll()
        except RuntimeError as exc:
            errors.append(str(exc))

    thread = Thread(target=foreign)
    thread.start()
    thread.join(10)
    assert errors == ["MultiCohortWorkflow must be driven by its owner thread."]


def test_window_gate_only_publishes_on_owner_poll(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    projection = _projection()
    other = replace(projection, cohort_id="other", regions=(
        replace(projection.regions[0], window_cm1=(2201.0, 2248.0)),
    ))
    gate = window_compatibility({p.cohort_id: p for p in (projection, other)})
    request = _request()

    def runner(*args, compatibility, **kwargs):
        compatibility(gate)
        entered.set()
        assert release.wait(10)
        status = ItemStatus(request.cohorts[0].cohort_id, "cohort", "resolved")
        return ComparisonRun(StoredComparison(request, (status,), {
            p.cohort_id: p for p in (projection, other)
        }, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", runner)
    workflow = lifecycle.MultiCohortWorkflow()
    workflow.start(request, tmp_path / "out")
    assert entered.wait(10)
    assert not workflow.snapshot.compatibility.window_conflicts
    workflow.poll()
    assert workflow.busy
    assert workflow.snapshot.compatibility == gate
    release.set()
    assert workflow.completion.wait(10)
    workflow.poll()
    assert workflow.snapshot.compatibility == gate


def test_shared_window_policy_and_audit_publish_with_completed_generation(tmp_path, monkeypatch):
    from sers_core import multicohort as batch
    from test_multicohort import _config, _request as request_for, _synthetic_outcome
    from test_multicohort_summary import comparison_fixture
    entry = comparison_fixture()[1]
    request = request_for(entry)
    monkeypatch.setattr(batch, "run_item", lambda item, *args: _synthetic_outcome(item))
    workflow = lifecycle.MultiCohortWorkflow()
    workflow.start(request, tmp_path / "out", config=_config())
    assert workflow.completion.wait(10)
    assert workflow.snapshot.result is None
    assert not workflow.snapshot.compatibility.comparison_windows
    workflow.poll()
    assert not workflow.busy and workflow.snapshot.error is None
    gate = workflow.snapshot.compatibility
    assert gate.policy == "molecule_selected_region_intersection"
    assert gate.comparison_windows["first"]["common_bounds_cm1"] == (2200, 2280)
    assert not gate.window_conflicts
