"""Own session actions, unsaved-result confirmation and publication on poll."""
from __future__ import annotations

import atexit
from typing import Any, Callable

from sers_core.config import RegionSelectionConflict
from sers_core.session_workflow import SessionWorkflow
from sers_core.ui_text import tr

from .discard_notice import A_RESULT_LANE, JOINT_FIT_C_RESULT_LANE, discard_warning
from .document_polling import BUSY_POLL_PERIOD_MS, POLL_PERIOD_MS, _DocumentPoller, sync_periodic_callback
from .submitted_forms import SelectionTracker, SubmitForm

_Results = tuple[Any | None, Any | None]


def _same_results(current: _Results, armed: _Results) -> bool:
    return current[0] is armed[0] and current[1] is armed[1]



#: How long a deferred owner-thread action waits after publishing its busy
#: state, so the browser receives that state before the action blocks.
DEFER_DELAY_MS = 150


class SessionState(_DocumentPoller):
    """One analyst session plus the tick that publishes its worker results."""

    _A_RESULT_LANE = A_RESULT_LANE
    _JOINT_FIT_C_RESULT_LANE = JOINT_FIT_C_RESULT_LANE

    def __init__(self, workflow: SessionWorkflow | None = None) -> None:
        self.workflow = workflow if workflow is not None else SessionWorkflow()
        self._owns_workflow = workflow is None
        self._closed = False
        self._subscribers: list[Callable[[], None]] = []
        self._periodic: Any = None
        self._doc: Any = None
        self._last_revision = -1
        self._last_draft = self.workflow.draft
        self.last_conflict: RegionSelectionConflict | None = None
        self._conflict_draft: Any = None
        #: A refusal from the last action, shown until the next one succeeds.
        self.notice: str = ""
        #: The analyst action label paired with the displayed refusal.
        self.notice_label: str = ""
        #: The action armed by an unsaved-result warning: (key, lane result objects).
        self._discard_armed: tuple[tuple[Any, ...], _Results] | None = None
        self._discard_notices: list[Any] = []
        #: The label of a deferred action that has been accepted but not run.
        self.pending_label: str = ""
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
        if self._closed:
            return False
        changed = bool(self.workflow.poll())
        draft = self.workflow.draft
        if draft is not self._last_draft:
            self.last_conflict = None
            self._conflict_draft = None
            self._last_draft = draft
        if self._discard_armed is not None:
            key, armed = self._discard_armed
            current = self._unsaved_lane_result_objects(self._discard_lanes(key))
            if not _same_results(current, armed):
                self.clear_discard()
        if not (changed or force or self.workflow.revision != self._last_revision):
            return False
        self._last_revision = self.workflow.revision
        for callback in self._subscribers:
            callback()
        return changed

    @property
    def overlap_conflict(self) -> RegionSelectionConflict | None:
        """Only a still-current overlap proposal can be submitted for merging."""
        conflict = self.last_conflict
        if (
            conflict is not None
            and conflict.reason_code == "overlap"
            and conflict.proposal is not None
            and self.workflow.draft is self._conflict_draft
        ):
            return conflict
        return None

    @property
    def unsaved_result_lanes(self) -> tuple[str, ...]:
        """Machine lane ids that an upstream action would retire unsaved."""
        workflow = self.workflow
        result = workflow.result
        lanes: list[str] = []
        # Assessment also publishes a draft-bearing result; only a resolved
        # final result (a plan and no draft, the export condition) is at stake.
        if (
            result is not None
            and getattr(result, "plan", None) is not None
            and getattr(result, "draft", None) is None
            and workflow.last_export is None
            and workflow.publication_package is None
            and workflow.a_reviewed_export is None
        ):
            lanes.append(self._A_RESULT_LANE)
        if (
            workflow.joint_role_proposals
            and workflow.potential_result is not None
            and workflow.potential_last_export is None
            and workflow.potential_reviewed_export is None
        ):
            lanes.append(self._JOINT_FIT_C_RESULT_LANE)
        return tuple(lanes)

    def _discard_lanes(self, key: tuple[Any, ...] | None) -> tuple[str, ...]:
        lanes = self.unsaved_result_lanes
        if key and key[0] == "joint_fit":
            return tuple(lane for lane in lanes if lane == self._JOINT_FIT_C_RESULT_LANE)
        return lanes

    def unsaved_result_warning(
        self, *, action_key: tuple[Any, ...] | None = None
    ) -> str | None:
        """Why the next input change would retire unsaved unified result lanes."""
        lanes = self._discard_lanes(action_key)
        return discard_warning(lanes, action_key)

    def _unsaved_lane_result_objects(
        self, lanes: tuple[str, ...]
    ) -> _Results:
        workflow = self.workflow
        return (
            workflow.result if self._A_RESULT_LANE in lanes else None,
            workflow.potential_result
            if self._JOINT_FIT_C_RESULT_LANE in lanes
            else None,
        )

    def register_discard_notice(self, notice: Any) -> Any:
        """Track a pane that may show the warning, so any confirm clears it."""
        self._discard_notices.append(notice)
        return notice

    def confirm_discard(self, key: tuple[Any, ...], notice: Any) -> bool:
        """True when the action may proceed.

        With unsaved result lanes, the first press only warns in ``notice``;
        the same action with the same inputs and lane result objects confirms.
        """
        from html import escape

        warning = self.unsaved_result_warning(action_key=key)
        if warning is None:
            self.clear_discard()
            return True
        lane_results = self._unsaved_lane_result_objects(self._discard_lanes(key))
        # Compare result objects themselves: an id() can be reused by a rerun.
        if (
            self._discard_armed is not None
            and self._discard_armed[0] == key
            and _same_results(self._discard_armed[1], lane_results)
        ):
            self.clear_discard()
            return True
        self.clear_discard()
        self._discard_armed = (key, lane_results)
        notice.object = f'<div class="sers-error" role="alert">{escape(warning)}</div>'
        return False

    def clear_discard(self) -> None:
        self._discard_armed = None
        for notice in self._discard_notices:
            notice.object = ""

    @property
    def busy(self) -> bool:
        """The worker runs, or a deferred owner-thread action is still pending."""
        return bool(self.workflow.busy or self.pending_label)

    def _served_document(self) -> Any:
        """The live document a deferred action is scheduled on, if any."""
        import panel as pn

        return pn.state.curdoc

    def execute(
        self,
        action: Callable[[], Any],
        label: str,
        *,
        background: bool = True,
        defer: bool = False,
    ) -> None:
        """Run an analyst action and surface its refusal rather than raising.

        The workflow refuses invalid requests by raising, and those refusals are
        information the analyst needs, not crashes. They land in ``notice`` and
        are rendered beside the workflow's own error.

        ``defer`` is for slow actions that must stay on the owner thread, such
        as approvals that rebuild their references. The busy state is published
        first and the action runs on a later tick of the same document, so the
        page shows that work is under way instead of looking unresponsive.
        Without a served document the action runs at once.
        """
        if self._closed:
            return
        if self.pending_label:
            import panel as pn

            self.notice = tr(
                f"Try again after {self.pending_label} has finished.",
                f"{self.pending_label} 처리가 끝난 뒤 다시 시도하세요.",
            )
            self.notice_label = label
            with pn.io.hold():
                self.refresh(force=True)
            return
        if defer and not background:
            document = self._served_document()
            if document is not None:
                import panel as pn

                self.pending_label = label
                with pn.io.hold():
                    self.refresh(force=True)

                def run() -> None:
                    self.pending_label = ""
                    self.execute(action, label, background=False)

                # A short timeout, not a next-tick callback: the busy patch has
                # to reach the browser before the blocking call starts.
                document.add_timeout_callback(run, DEFER_DELAY_MS)
                return
        import panel as pn

        try:
            if background:
                self.workflow.start(action, label)
            else:
                action()
            self.notice = ""
            self.notice_label = ""
            self.last_conflict = None
            self._conflict_draft = None
        except (ValueError, RuntimeError, OSError) as error:
            self.notice = str(error)
            self.notice_label = label
            self.last_conflict = error if isinstance(error, RegionSelectionConflict) else None
            self._conflict_draft = self.workflow.draft if self.last_conflict is not None else None
        with pn.io.hold():
            self.refresh(force=True)
        self._sync_poll_period()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        self.stop_polling()
        self.pending_label = ""
        if self._owns_workflow:
            try:
                self.workflow.close()
            except Exception:
                # Interpreter shutdown must not fail on a closed workflow.
                pass
