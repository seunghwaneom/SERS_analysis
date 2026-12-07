"""Entry points leave callback ownership on the document event loop."""
from __future__ import annotations

from pathlib import Path
import runpy
from types import SimpleNamespace

import panel as pn
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.state import SessionState


@pytest.mark.parametrize("entry", ["root", "package"])
def test_panel_entries_do_not_create_a_callback_thread_pool(monkeypatch, entry):
    import sers_panel.app as app

    previous = pn.config.nthreads
    previous_reuse = pn.config.reuse_sessions
    pn.config.nthreads = None
    pn.config.reuse_sessions = True
    served = []
    monkeypatch.setattr(pn, "extension", lambda **_kwargs: None)
    monkeypatch.setattr(pn, "serve", lambda app, **_kwargs: served.append(app))
    monkeypatch.setattr(
        app, "build_app",
        lambda: SimpleNamespace(servable=lambda **_kwargs: None),
    )
    try:
        if entry == "root":
            namespace = runpy.run_path(
                str(Path(__file__).parents[1] / "SERS data analysis panel.py"),
            )
            assert namespace["main"](["--no-show"]) == 0
            assert served == [app.build_app]
        else:
            app.serve()
        # Panel zero means an automatically sized executor, not no executor.
        # Check the installed runtime effect, not just the assigned integer.
        assert pn.state._thread_pool is None
        assert pn.config.reuse_sessions is False
    finally:
        pn.config.nthreads = None
        pn.config.nthreads = previous
        pn.config.reuse_sessions = previous_reuse


def test_bound_discard_confirmation_rearms_when_c_result_changes():
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        a_result = SimpleNamespace(plan=object(), draft=None)
        c_result = SimpleNamespace()
        workflow._state.result = a_result
        workflow._state.joint_role_proposals = (SimpleNamespace(),)
        workflow._state.potential_result = c_result
        notice = state.register_discard_notice(SimpleNamespace(object=""))

        assert state.unsaved_result_lanes == ("a_result", "joint_fit_c_result")
        assert not state.confirm_discard(("cohort", "next"), notice)
        assert workflow.result is a_result
        assert workflow.potential_result is c_result

        workflow._state.potential_result = replacement = SimpleNamespace()
        assert not state.confirm_discard(("cohort", "next"), notice)
        assert state.confirm_discard(("cohort", "next"), notice)
        assert workflow.result is a_result
        assert workflow.potential_result is replacement
        assert notice.object == ""
    finally:
        workflow.close()
