"""Readiness must reflect published worker and deferred-action state."""

from types import SimpleNamespace

import pytest

from sers_core import ui_text
from sers_core.session_workflow import SessionWorkflow
from sers_panel.state import SessionState
from tests.test_panel_staged import _assessed_model_section


@pytest.mark.parametrize("busy_source", ["worker", "pending_action"])
def test_readiness_waits_for_active_task_then_shows_final_result(
    tmp_path, monkeypatch, busy_source,
):
    monkeypatch.setattr(ui_text, "_language", "en")
    state = SessionState(SessionWorkflow())
    try:
        section = _assessed_model_section(state, tmp_path)
        section.accept_button.clicks += 1
        assert 'data-readiness="ready"' in section.readiness.object

        if busy_source == "worker":
            monkeypatch.setattr(state.workflow, "busy", True)
        else:
            state.pending_label = "Final analysis"
        section.render()
        assert 'data-readiness="busy"' in section.readiness.object
        assert section.accept_button.disabled
        # A previous completed result must not override the active task.
        state.workflow._state.result = SimpleNamespace(plan=object(), draft=None)
        section.render()
        assert 'data-readiness="busy"' in section.readiness.object

        if busy_source == "worker":
            monkeypatch.setattr(state.workflow, "busy", False)
        else:
            state.pending_label = ""
        section.render()
        assert 'data-readiness="fitted"' in section.readiness.object
    finally:
        state.workflow.close()
