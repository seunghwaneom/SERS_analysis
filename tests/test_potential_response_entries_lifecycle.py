"""Potential response entries lifecycle."""

from __future__ import annotations

from concurrent.futures import CancelledError
from threading import Event
from types import SimpleNamespace
import numpy as np
import pytest
from sers_core.session_workflow import SessionWorkflow
from sers_core.models import pseudo_voigt
from potential_response_entries_fixtures import _review, _file_review


def test_potential_workflow_configuration_invalidates_task_local_state(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    workflow._state.potential_review = _review()
    workflow._state.potential_result = object()  # type: ignore[assignment]
    workflow._state.potential_last_export = tmp_path / "old"
    workflow.configure_potential_response(str(source))
    assert workflow.potential_review is None
    assert workflow.potential_result is None
    assert workflow.potential_last_export is None


def test_applied_configuration_binds_metadata_bytes_before_review(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(b'{"metal":"Au"}')
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source), metadata_overrides=metadata_path)
    assert len(workflow.potential_ancillary_bindings) == 1
    metadata_path.write_bytes(b'{"metal":"Ag"}')
    with pytest.raises(ValueError, match="changed since capture"):
        workflow.review_potential_response()
    assert workflow.potential_review is None
    assert workflow.potential_result is None


def test_busy_form_submission_retires_generation_and_potential_result(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    workflow._state.potential_result = object()  # type: ignore[assignment]
    workflow.busy = True
    generation = workflow._generation
    workflow.block_form_submission_while_busy()
    assert workflow._generation == generation + 1
    assert workflow._cancel.is_set()
    assert workflow.potential_result is None
    assert workflow.potential_form_blocked


def test_potential_workflow_cancelled_generation_does_not_publish(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    original = workflow.potential_source
    entered, release = Event(), Event()

    def operation():
        workflow.configure_potential_response(str(source))
        entered.set()
        release.wait(5)
        raise CancelledError()

    workflow.start(operation, "potential review")
    assert entered.wait(5)
    workflow.cancel()
    release.set()
    workflow._worker.join(5)
    workflow.poll()
    assert workflow.potential_source == original
    assert not workflow.busy
    assert "cancelled" in workflow.status.lower()


def test_stale_potential_evidence_does_not_discard_staged_worker_state(tmp_path):
    potential_source = tmp_path / "potential-A.asc"
    potential_source.write_bytes(b"original potential source")
    old_staged_source = tmp_path / "old-staged.asc"
    new_staged_source = tmp_path / "new-staged.asc"
    x = np.linspace(2160, 2320, 321)
    y = 80 + pseudo_voigt(x, 160, 2240, 4, 0.45)
    np.savetxt(old_staged_source, np.c_[x, y])
    np.savetxt(new_staged_source, np.c_[x, y])

    workflow = SessionWorkflow()
    workflow.configure(str(old_staged_source), 2200, 2280)
    workflow.configure_potential_response(str(potential_source))
    workflow._state.potential_review = _file_review(potential_source)
    workflow._state.potential_records = (object(),)  # type: ignore[assignment]
    workflow._state.potential_result = object()  # type: ignore[assignment]
    potential_source.write_bytes(b"changed potential source")

    def configure_and_discover():
        workflow.configure(str(new_staged_source), 2200, 2280)
        workflow.discover()

    workflow.start(configure_and_discover, "Configure and discover")
    worker = workflow._worker
    assert worker is not None
    worker.join(20)
    assert not worker.is_alive()
    assert workflow._state.source == str(old_staged_source.resolve())
    assert not workflow.records

    assert workflow.poll()
    assert workflow._state.source == str(new_staged_source.resolve())
    assert [record.filepath for record in workflow.records] == [
        str(new_staged_source.resolve())
    ]
    assert workflow.draft.lifecycle == "discovered"
    assert workflow.potential_review is None
    assert workflow.potential_result is None
    assert workflow.error is not None and "changed since review" in workflow.error


def test_stale_potential_worker_result_is_not_published(tmp_path, monkeypatch):
    source = tmp_path / "potential-A.asc"
    source.write_bytes(b"original potential source")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    workflow._state.potential_review = _file_review(source)
    workflow._state.potential_records = (object(),)  # type: ignore[assignment]
    workflow._state.potential_settings = SimpleNamespace(
        review_input_sha256="a" * 64
    )
    previous_result = object()
    workflow._state.potential_result = previous_result  # type: ignore[assignment]
    completed_result = SimpleNamespace(
        to_payload=lambda: {"status": "complete"}
    )
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: completed_result,
    )

    workflow.start(workflow.run_potential_response, "Potential-response fitting")
    worker = workflow._worker
    assert worker is not None
    worker.join(5)
    assert not worker.is_alive()
    assert workflow.potential_result is previous_result
    source.write_bytes(b"changed potential source")

    assert workflow.poll()
    assert workflow.potential_review is None
    assert workflow.potential_result is None
    assert workflow.error is not None and "changed since review" in workflow.error
