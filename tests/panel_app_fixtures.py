"""Panel app fixtures."""

from __future__ import annotations

from types import SimpleNamespace
import pytest
from sers_core.session_workflow import SessionWorkflow
from sers_panel.app import ConsoleShell
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


@pytest.fixture
def shell(session):
    return ConsoleShell(session)


@pytest.fixture(
    params=[("a_result",), ("joint_fit_c_result",), ("a_result", "joint_fit_c_result")]
)
def unsaved_results(session, tmp_path, request):
    workflow = session.workflow
    workflow.configure(str(tmp_path), 2200.0, 2280.0)
    if "a_result" in request.param:
        workflow._state.result = SimpleNamespace(plan=object(), draft=None)
    if "joint_fit_c_result" in request.param:
        workflow._state.joint_role_proposals = (SimpleNamespace(),)
        workflow._state.potential_result = SimpleNamespace()
    assert session.unsaved_result_lanes == request.param
    return workflow._published


def _same(objects, expected):
    return [id(item) for item in objects] == [id(item) for item in expected]


def _publish(state):
    worker = state.workflow._worker
    if worker is not None:
        worker.join(20)
        assert not worker.is_alive()
    state.refresh(force=True)


def _rail(navigator):
    return {step["key"]: step for step in navigator.selector.steps}
