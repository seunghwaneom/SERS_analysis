"""Status-line regression coverage for analyst action refusals."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.display import format_status_text
from sers_panel.app import build_app
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def test_failed_action_status_names_the_failed_action_then_clears(session):
    app = build_app(session)
    previous_status = session.workflow.status

    session.execute(
        lambda: (_ for _ in ()).throw(ValueError("boom")),
        "테스트 작업",
        background=False,
    )

    assert "테스트 작업" not in app.shell.status.object
    assert "테스트 작업" in app.shell.error.object
    assert '<span class="sers-state-word">Error</span>' not in app.shell.status.object
    assert format_status_text(previous_status) in app.shell.status.object
    assert "boom" not in app.shell.status.object
    assert "<details>" in app.shell.error.object
    assert "boom" in app.shell.error.object
    assert session.notice_label == "테스트 작업"

    session.execute(lambda: None, "성공 작업", background=False)

    assert session.notice == ""
    assert session.notice_label == ""
    assert "테스트 작업" not in app.shell.status.object
    assert app.shell.error.visible is False
    assert format_status_text(previous_status) in app.shell.status.object


def test_saved_cpa_export_does_not_hide_unsaved_bound_result_lanes(session, tmp_path):
    workflow = session.workflow
    a_result = SimpleNamespace(plan=object(), draft=None)
    c_result = SimpleNamespace()
    workflow._state.result = a_result
    workflow._state.joint_role_proposals = (SimpleNamespace(),)
    workflow._state.potential_result = c_result
    workflow._state.cpa_batch = replace(
        workflow.cpa_batch, last_export=tmp_path / "legacy-cpa-export"
    )
    notice = session.register_discard_notice(SimpleNamespace(object=""))

    assert session.unsaved_result_lanes == ("a_result", "joint_fit_c_result")
    assert not session.confirm_discard(("source", "replacement"), notice)
    assert 'role="alert"' in notice.object
    assert "A final result" not in notice.object
    assert "step 4 final result" in notice.object
    assert "joint-fit C" not in notice.object
    assert workflow.result is a_result
    assert workflow.potential_result is c_result
