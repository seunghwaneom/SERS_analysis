"""Panel document polling shared by single and comparison sessions."""
from __future__ import annotations

from typing import Any

#: Idle poll cadence matching the notebook surface; busy cadence tightens
#: updates during background runs without starving the UI thread.
POLL_PERIOD_MS = 1000
BUSY_POLL_PERIOD_MS = 200


def sync_periodic_callback(
    periodic: Any, period_ms: int, saved_doc: Any = None
) -> None:
    """Update a Panel ``PeriodicCallback`` period safely without losing its document."""
    if periodic is None:
        return
    from bokeh.document import Document

    doc = getattr(periodic, "_doc", None) or saved_doc
    if not isinstance(doc, Document):
        if getattr(periodic, "period", None) != period_ms:
            periodic.period = period_ms
        return
    import panel as pn
    from panel.io.state import set_curdoc

    with set_curdoc(doc):
        if periodic.period != period_ms:
            periodic.period = period_ms
        if (
            getattr(periodic, "running", False)
            and getattr(periodic, "_cb", None) is None
            and hasattr(periodic, "start")
            and pn.state._unblocked(doc)
        ):
            periodic._doc = doc
            periodic.start()


class _DocumentPoller:
    """Shared Panel document PeriodicCallback lifecycle for owner-thread state."""

    _closed: bool
    _periodic: Any
    _doc: Any

    @property
    def busy(self) -> bool:
        raise NotImplementedError

    def refresh(self) -> Any:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def _sync_poll_period(self) -> None:
        sync_periodic_callback(
            self._periodic,
            BUSY_POLL_PERIOD_MS if self.busy else POLL_PERIOD_MS,
            self._doc,
        )

    def start_polling(self) -> Any:
        """Attach the tick to a live Panel document, if there is one.

        Returns the ``PeriodicCallback`` or ``None`` when called outside a
        served session, so importing and building the app stays side-effect
        free for tests.
        """
        import panel as pn

        document = pn.state.curdoc
        if (self._closed or self._periodic is not None or document is None
                or document.session_context is None):
            return self._periodic
        self._doc = document
        self._periodic = pn.state.add_periodic_callback(
            self._tick, period=BUSY_POLL_PERIOD_MS if self.busy else POLL_PERIOD_MS
        )
        if isinstance(self._periodic, pn.io.callbacks.PeriodicCallback) and hasattr(pn.state, "onload"):
            try:
                pn.state.onload(self._sync_poll_period, threaded=False)
            except Exception:
                pass
        pn.state.on_session_destroyed(lambda _context: self.close())
        return self._periodic

    def _tick(self) -> None:
        import panel as pn

        # One websocket message per tick rather than one per widget touched.
        with pn.io.hold():
            self.refresh()
        self._sync_poll_period()

    def stop_polling(self) -> None:
        if self._periodic is not None:
            self._periodic.stop()
            self._periodic = None
        self._doc = None
