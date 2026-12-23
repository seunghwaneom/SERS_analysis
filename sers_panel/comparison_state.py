"""Separate, owner-thread comparison state for the Step-4 descriptive view."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from sers_core.multicohort_store import StoredComparison, load_comparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_core.multicohort_workflow import MultiCohortWorkflow
from sers_core.ui_text import tr

from .state import _DocumentPoller

if TYPE_CHECKING:
    from .sections.comparison_intake import IntakeItem


class ComparisonState(_DocumentPoller):
    """Consume only published snapshots; replay never calls the analysis runner."""

    def __init__(self, workflow: MultiCohortWorkflow | None = None) -> None:
        self.workflow = workflow if workflow is not None else MultiCohortWorkflow()
        self._owns_workflow = workflow is None
        self._closed = False
        self._atexit_registered = False
        self.request: ComparisonRequest | None = None
        # Keep the submitted selection through presentation-only view reloads.
        self.run_membership: dict[str, IntakeItem] | None = None
        self.stored: StoredComparison | None = None
        self.root: Path | None = None
        self.saved_fit_paths: tuple[str, ...] = ()
        #: The shown result was loaded from disk, not produced by a run here.
        self.saved = False
        self.notice = ""
        self._subscribers: list[Callable[[], None]] = []
        self._periodic: Any = None
        self._doc: Any = None
        if self._owns_workflow:
            self._register_atexit()

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True

    @property
    def busy(self) -> bool:
        return self.workflow.snapshot.busy

    @property
    def statuses(self) -> tuple[ItemStatus, ...]:
        return self.stored.statuses if self.stored is not None else self.workflow.snapshot.statuses

    @property
    def folder_results(self) -> dict[str, Any]:
        """Use checked stored gallery evidence, or the matching live run."""
        if self.stored is not None and self.stored.folder_results:
            return dict(self.stored.folder_results)
        run = self.workflow.snapshot.result
        if run is None or self.saved or self.stored is not run.stored:
            return {}
        return {
            outcome.status.item_id: outcome.result for outcome in run.outcomes
            if outcome.status.state == "resolved" and outcome.result is not None
            and outcome.result.plan is not None and outcome.result.draft is None
        }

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
        self._owns_workflow = True
        self._closed = False
        self._register_atexit()
        self.request, self.root = request, Path(output)
        self.run_membership = None
        self.stored = None
        self.saved = False
        self.saved_fit_paths = ()
        self.notice = ""
        self._notify()
        self._sync_poll_period()

    def load(self, root: str) -> None:
        # Validate first: a corrupt replay must not retire the currently shown run.
        self._adopt_saved(load_comparison(root), root=Path(root), paths=())

    def adopt_saved_fits(self, stored: StoredComparison, paths: tuple[str, ...]) -> None:
        """Adopt saved single/comparison archives as a read-only comparison."""
        self._adopt_saved(stored, root=None, paths=tuple(paths))

    def _adopt_saved(
        self, stored: StoredComparison, *, root: Path | None, paths: tuple[str, ...]
    ) -> None:
        self.workflow.close()
        self.workflow = MultiCohortWorkflow()
        self._owns_workflow = True
        self._closed = False
        self._register_atexit()
        self.stored = stored
        self.request = stored.request
        self.run_membership = None
        self.root = root
        self.saved = True
        self.notice = ""
        self.saved_fit_paths = paths
        self._notify()
        self._sync_poll_period()

    def cancel(self) -> None:
        self.workflow.cancel()
        self._sync_poll_period()

    def refresh(self) -> bool:
        if self._closed:
            return False
        changed = self.workflow.poll()
        if changed:
            snapshot = self.workflow.snapshot
            if snapshot.result is not None:
                self.stored = snapshot.result.stored
            self.notice = snapshot.error or ""
            self._notify()
        self._sync_poll_period()
        return changed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._atexit_registered:
            atexit.unregister(self.close)
            self._atexit_registered = False
        self.stop_polling()
        if self._owns_workflow:
            try:
                self.workflow.close()
            except Exception:
                # Interpreter shutdown must not fail on a closed workflow.
                pass
