"""Status-line regression coverage for analyst action refusals."""
from __future__ import annotations

import pytest

from sers_core.session_workflow import SessionWorkflow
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

    assert "테스트 작업" in app.shell.status.object
    assert previous_status not in app.shell.status.object
    assert session.notice_label == "테스트 작업"

    session.execute(lambda: None, "성공 작업", background=False)

    assert session.notice == ""
    assert session.notice_label == ""
    assert "테스트 작업" not in app.shell.status.object
    assert previous_status in app.shell.status.object
