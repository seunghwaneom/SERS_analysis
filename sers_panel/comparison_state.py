"""Separate, owner-thread comparison state for the Step-4 descriptive view."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from sers_core.multicohort_store import StoredComparison, load_comparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_core.multicohort_workflow import MultiCohortWorkflow
from sers_core.ui_text import tr

from .state import POLL_PERIOD_MS


class ComparisonState:
    """Consume only published snapshots; replay never calls the analysis runner."""

    def __init__(self, workflow: MultiCohortWorkflow | None = None) -> None:
        self.workflow = workflow if workflow is not None else MultiCohortWorkflow()
        self.request: ComparisonRequest | None = None
        self.stored: StoredComparison | None = None
        self.root: Path | None = None
        #: The shown result was loaded from disk, not produced by a run here.
        self.saved = False
        self.notice = ""
        self._subscribers: list[Callable[[], None]] = []
        self._periodic: Any = None

    @property
    def busy(self) -> bool:
        return self.workflow.snapshot.busy

    @property
    def statuses(self) -> tuple[ItemStatus, ...]:
        return self.stored.statuses if self.stored is not None else self.workflow.snapshot.statuses

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._subscribers.append(callback)

    def _notify(self) -> None:
        for callback in self._subscribers:
            callback()

    def run(self, request: ComparisonRequest, output: str) -> None:
        # The store never replaces a destination (mkdir exist_ok=False), so a
        # refused folder must not retire the currently shown result either.
        if os.path.lexists(output):
            raise ValueError(tr(
                f"The comparison output folder already exists: {output}. Choose a new folder.",
                f"비교 저장 폴더가 이미 있습니다: {output}. 새 폴더를 고르세요.",
            ))
        # A fresh workflow keeps the current one, and what it published, intact
        # if starting fails; only a started run retires them.
        workflow = MultiCohortWorkflow()
        try:
            workflow.start(request, output)
        except Exception:
            workflow.close()
            raise
        self.workflow.close()
        self.workflow = workflow
        self.request, self.root = request, Path(output)
        self.stored = None
        self.saved = False
        self.notice = ""
        self._notify()

    def load(self, root: str) -> None:
        # Validate first: a corrupt replay must not retire the currently shown run.
        stored = load_comparison(root)
        self.workflow.close()
        self.workflow = MultiCohortWorkflow()
        self.stored, self.request, self.root = stored, stored.request, Path(root)
        self.saved = True
        self.notice = ""
        self._notify()

    def cancel(self) -> None:
        self.workflow.cancel()

    def refresh(self) -> bool:
        changed = self.workflow.poll()
        if changed:
            snapshot = self.workflow.snapshot
            if snapshot.result is not None:
                self.stored = snapshot.result.stored
            self.notice = snapshot.error or ""
            self._notify()
        return changed

    def start_polling(self) -> None:
        import panel as pn

        document = pn.state.curdoc
        if self._periodic is None and document is not None and document.session_context is not None:
            def tick() -> None:
                self.refresh()

            self._periodic = pn.state.add_periodic_callback(tick, POLL_PERIOD_MS)
            pn.state.on_session_destroyed(lambda _context: self.close())

    def close(self) -> None:
        if self._periodic is not None:
            self._periodic.stop()
            self._periodic = None
        self.workflow.close()
