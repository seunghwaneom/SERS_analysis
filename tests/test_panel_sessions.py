"""Independent browser sessions keep workers and lifecycle controls separate."""
from __future__ import annotations

from pathlib import Path
from threading import Event
from unittest.mock import Mock
import weakref

from bokeh.document import Document
import panel as pn
from panel.io.state import set_curdoc
import pytest

from sers_panel.app import build_app
from sers_panel.state import SessionState
from test_panel_qa_source import write_spot


@pytest.fixture
def sessions():
    states = (SessionState(), SessionState())
    yield states
    for state in states:
        state.close()


def test_app_factory_keeps_inputs_modes_and_workflows_per_window():
    first, second = build_app(), build_app()
    try:
        original_source = second.sections["source"].form.widgets["source"].value
        assert first.session.workflow is not second.session.workflow
        assert first.comparison.state.workflow is not second.comparison.state.workflow
        assert (first.comparison_intake.loader.workflow
                is not second.comparison_intake.loader.workflow)
        first.sections["source"].form.widgets["source"].value = "first-window"
        first.comparison_intake.mode.value = "multiple"
        assert second.sections["source"].form.widgets["source"].value == original_source
        assert second.comparison_intake.mode.value == "single"
        assert first.shell.new_window_button is not second.shell.new_window_button
        assert not first.shell.new_window_button.disabled
    finally:
        for app in (first, second):
            app.comparison_intake.close()
            app.comparison.state.close()
            app.session.close()


@pytest.mark.parametrize("retire_first", ["cancel", "close"])
def test_parallel_intake_survives_other_window_cancellation_or_close(
    sessions, tmp_path, retire_first
):
    first, second = sessions
    roots = (tmp_path / "20260106" / "Ag", tmp_path / "20260106" / "Au")
    entered = (Event(), Event())
    release = Event()
    workers = []

    def load(state, root, ready):
        state.workflow.configure(str(root), 2200.0, 2280.0)
        state.workflow.load_native_records()
        ready.set()
        assert release.wait(20)

    try:
        for state, root, ready in zip(sessions, roots, entered):
            write_spot(root)
            state.execute(lambda s=state, r=root, e=ready: load(s, r, e),
                          "Load synthetic input", background=True)
            workers.append(state.workflow._worker)
        # Both workers have loaded their own input before either is released.
        assert all(event.wait(20) for event in entered)
        assert first.busy and second.busy
        assert first.workflow.native_admission is second.workflow.native_admission is None
        if retire_first == "cancel":
            first.workflow.cancel()
        else:
            first.close()
        assert first.workflow._cancel.is_set()
        assert not second.workflow._cancel.is_set()
        assert not second._closed
        release.set()
        for worker in workers:
            worker.join(20)
            assert not worker.is_alive()
        # Finishing a thread cannot publish into either document by itself.
        assert second.workflow.native_admission is None
        second.refresh()
        first.refresh()
        assert second.workflow.error is None
        admission = second.workflow.native_admission
        assert admission is not None
        assert len(admission.records) == 3
        assert all(Path(record.filepath).is_relative_to(roots[1])
                   for record in admission.records)
        assert first.workflow.native_admission is None
    finally:
        release.set()
        for worker in workers:
            if worker is not None:
                worker.join(20)


def test_destroying_one_document_closes_only_its_owned_workflow(monkeypatch, sessions):
    documents = (Document(), Document())
    contexts = (Mock(), Mock())
    periodic = (Mock(), Mock())
    monkeypatch.setattr(pn.state, "add_periodic_callback", Mock(side_effect=periodic))
    try:
        for document, context, state, callback in zip(
            documents, contexts, sessions, periodic
        ):
            document._session_context = weakref.ref(context)
            with set_curdoc(document):
                assert state.start_polling() is callback
                assert state.start_polling() is callback
            assert len(document.session_destroyed_callbacks) == 1

        for callback in documents[0].session_destroyed_callbacks:
            callback(contexts[0])
        assert sessions[0]._closed and sessions[0].workflow._closed
        assert not sessions[1]._closed and not sessions[1].workflow._closed
        periodic[0].stop.assert_called_once()
        periodic[1].stop.assert_not_called()
        sessions[0].close()
        periodic[0].stop.assert_called_once()
        with set_curdoc(documents[0]):
            assert sessions[0].start_polling() is None
    finally:
        for state in sessions:
            state.close()


def test_unserved_document_does_not_register_polling_or_cleanup(monkeypatch, sessions):
    start = Mock()
    monkeypatch.setattr(pn.state, "add_periodic_callback", start)
    document = Document()
    with set_curdoc(document):
        assert sessions[0].start_polling() is None
    start.assert_not_called()
    assert not document.session_destroyed_callbacks


def test_deferred_action_cannot_run_after_its_window_closes(monkeypatch, sessions):
    state = sessions[0]
    document, action = Mock(), Mock()
    monkeypatch.setattr(state, "_served_document", lambda: document)
    state.execute(action, "Deferred action", background=False, defer=True)
    callback = document.add_timeout_callback.call_args.args[0]
    assert state.pending_label
    state.close()
    callback()
    action.assert_not_called()
    assert state.pending_label == ""
    assert state.refresh(force=True) is False
