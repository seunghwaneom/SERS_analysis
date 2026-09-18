"""Session state for the browser surface.

The surface owns no analysis state of its own.  It holds one
:class:`~sers_core.session_workflow.SessionWorkflow` and re-reads it on a
tick.  ``SessionWorkflow.poll`` is the only call that may publish a background
result, so this module must never read a worker's private snapshot, and must
never render from anything but the published attributes.
"""

from __future__ import annotations

import atexit
from typing import Any, Callable

from sers_core.session_workflow import SessionWorkflow

#: DESIGN.md section 6 requires redraws only after main-thread state
#: publication.  One second matches the notebook surface this replaces.
POLL_PERIOD_MS = 1000


class SessionState:
    """One analyst session plus the tick that publishes its worker results."""

    def __init__(self, workflow: SessionWorkflow | None = None) -> None:
        self.workflow = workflow if workflow is not None else SessionWorkflow()
        self._owns_workflow = workflow is None
        self._subscribers: list[Callable[[], None]] = []
        self._periodic: Any = None
        self._last_revision = -1
        if self._owns_workflow:
            atexit.register(self.close)

    # -- rendering -----------------------------------------------------

    def subscribe(self, callback: Callable[[], None]) -> None:
        """Register a view refresh, called only when published state changed."""
        self._subscribers.append(callback)

    def refresh(self, *, force: bool = False) -> bool:
        """Poll once and notify subscribers when the published state moved.

        Returns whether anything was published.  Separating this from the
        periodic callback is what lets the whole contract be tested without a
        browser or a server.
        """
        changed = bool(self.workflow.poll())
        if not (changed or force or self.workflow.revision != self._last_revision):
            return False
        self._last_revision = self.workflow.revision
        for callback in self._subscribers:
            callback()
        return changed

    # -- lifecycle -----------------------------------------------------

    def start_polling(self) -> Any:
        """Attach the tick to a live Panel document, if there is one.

        Returns the ``PeriodicCallback`` or ``None`` when called outside a
        served session, so importing and building the app stays side-effect
        free for tests.
        """
        import panel as pn

        if self._periodic is not None or pn.state.curdoc is None:
            return self._periodic
        self._periodic = pn.state.add_periodic_callback(
            self._tick, period=POLL_PERIOD_MS
        )
        return self._periodic

    def _tick(self) -> None:
        import panel as pn

        # One websocket message per tick rather than one per widget touched.
        with pn.io.hold():
            self.refresh()

    def stop_polling(self) -> None:
        if self._periodic is not None:
            self._periodic.stop()
            self._periodic = None

    def close(self) -> None:
        self.stop_polling()
        if self._owns_workflow:
            try:
                self.workflow.close()
            except Exception:
                # Interpreter shutdown must not fail on a closed workflow.
                pass
