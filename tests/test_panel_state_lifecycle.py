import gc
import weakref

from types import SimpleNamespace

from sers_panel.comparison_state import ComparisonState
from sers_panel.state import BUSY_POLL_PERIOD_MS, POLL_PERIOD_MS, SessionState


def test_closed_owned_state_is_garbage_collectable():
    state = SessionState()
    state_ref = weakref.ref(state)
    state.close()
    del state
    gc.collect()

    assert state_ref() is None


def test_session_state_syncs_poll_period_between_idle_and_busy(monkeypatch):
    state = SessionState()
    try:
        periodic = SimpleNamespace(period=POLL_PERIOD_MS, stop=lambda: None)
        state._periodic = periodic
        monkeypatch.setattr(state.workflow, "busy", True)
        state._sync_poll_period()
        assert periodic.period == BUSY_POLL_PERIOD_MS
        monkeypatch.setattr(state.workflow, "busy", False)
        state._sync_poll_period()
        assert periodic.period == POLL_PERIOD_MS
    finally:
        state.close()


def test_closed_owned_comparison_state_is_garbage_collectable():
    state = ComparisonState()
    state_ref = weakref.ref(state)
    state.close()
    del state
    gc.collect()

    assert state_ref() is None


def test_comparison_state_syncs_poll_period_and_holds_websocket_events(monkeypatch):
    import panel as pn

    state = ComparisonState()
    try:
        periodic = SimpleNamespace(period=POLL_PERIOD_MS, stop=lambda: None)
        state._periodic = periodic
        monkeypatch.setattr(state.workflow, "poll", lambda: False)
        monkeypatch.setattr(
            state.workflow,
            "_snapshot",
            SimpleNamespace(busy=True, statuses=(), error="", result=None),
            raising=False,
        )
        # Verify busy property drive via monkeypatched property on type/instance
        monkeypatch.setattr(type(state), "busy", property(lambda self: self._test_busy))
        state._test_busy = True
        state._sync_poll_period()
        assert periodic.period == BUSY_POLL_PERIOD_MS
        state._test_busy = False
        state._sync_poll_period()
        assert periodic.period == POLL_PERIOD_MS

        holds: list[str] = []

        class _HoldContext:
            def __enter__(self):
                holds.append("enter")

            def __exit__(self, exc_type, exc, tb):
                holds.append("exit")

        refreshed: list[bool] = []
        monkeypatch.setattr(pn.io, "hold", lambda: _HoldContext())
        monkeypatch.setattr(state, "refresh", lambda: refreshed.append(True) or False)
        state._tick()
        assert holds == ["enter", "exit"]
        assert refreshed == [True]
    finally:
        state.close()
