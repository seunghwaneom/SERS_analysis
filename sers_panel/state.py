"""Session state for the browser surface.

The surface owns no analysis state of its own.  It holds one
:class:`~sers_core.session_workflow.SessionWorkflow` and re-reads it on a
tick.  ``SessionWorkflow.poll`` is the only call that may publish a background
result, so this module must never read a worker's private snapshot, and must
never render from anything but the published attributes.
"""

from __future__ import annotations

import atexit
from typing import Any, Callable, Mapping, Sequence

from sers_core.config import RegionSelectionConflict
from sers_core.session_workflow import SessionWorkflow
from sers_core.ui_text import is_korean, tr

#: Idle poll cadence matching the notebook surface; busy cadence tightens
#: updates during background runs without starving the UI thread.
POLL_PERIOD_MS = 1000
BUSY_POLL_PERIOD_MS = 200

#: How long a deferred owner-thread action waits after publishing its busy
#: state, so the browser receives that state before the action blocks.
DEFER_DELAY_MS = 150


class SessionState:
    """One analyst session plus the tick that publishes its worker results."""

    _A_RESULT_LANE = "a_result"
    _JOINT_FIT_C_RESULT_LANE = "joint_fit_c_result"

    def __init__(self, workflow: SessionWorkflow | None = None) -> None:
        self.workflow = workflow if workflow is not None else SessionWorkflow()
        self._owns_workflow = workflow is None
        self._closed = False
        self._subscribers: list[Callable[[], None]] = []
        self._periodic: Any = None
        self._last_revision = -1
        self._last_draft = self.workflow.draft
        self.last_conflict: RegionSelectionConflict | None = None
        self._conflict_draft: Any = None
        #: A refusal from the last action, shown until the next one succeeds.
        self.notice: str = ""
        #: The analyst action label paired with the displayed refusal.
        self.notice_label: str = ""
        #: The action armed by an unsaved-result warning: (key, lane result objects).
        self._discard_armed: tuple[Any, tuple[Any | None, Any | None]] | None = None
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
        if self._discard_armed is not None and self.unsaved_result_warning() is None:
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

    # -- discarding unsaved unified results ----------------------------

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

    def unsaved_result_warning(self) -> str | None:
        """Why the next input change would retire unsaved unified result lanes."""
        lanes = self.unsaved_result_lanes
        if not lanes:
            return None
        if is_korean():
            lane_names = {
                self._A_RESULT_LANE: "4단계 최종 결과",
                self._JOINT_FIT_C_RESULT_LANE: "4단계에 연결된 5단계 추가 피팅 결과",
            }
            retirement_names = {
                self._A_RESULT_LANE: "4단계 최종 결과·모델 결정·피팅 영역",
                self._JOINT_FIT_C_RESULT_LANE: "5단계 추가 피팅 결과·검토·그림·저장 승인",
            }
            return (
                f"저장하지 않은 {'와 '.join(lane_names[lane] for lane in lanes)}가 있습니다. "
                f"계속하면 {' 및 '.join(retirement_names[lane] for lane in lanes)}이(가) "
                "모두 폐기됩니다. 먼저 6단계에서 저장하거나, 그대로 진행하려면 이 버튼을 "
                "한 번 더 누르세요."
            )
        lane_names = {
            self._A_RESULT_LANE: "the step 4 final result",
            self._JOINT_FIT_C_RESULT_LANE: "the step 5 joint-fit result linked to step 4",
        }
        retirement_names = {
            self._A_RESULT_LANE: "the step 4 final result, model decisions and fitting regions",
            self._JOINT_FIT_C_RESULT_LANE: (
                "the step 5 joint-fit result, its review, figure and save approvals"
            ),
        }
        return (
            f"{' and '.join(lane_names[lane] for lane in lanes).capitalize()} "
            f"{'is' if len(lanes) == 1 else 'are'} not saved. Continuing discards "
            f"{' and '.join(retirement_names[lane] for lane in lanes)}. Save in step 6 "
            "first, or press this button once more to continue anyway."
        )

    def _unsaved_lane_result_objects(
        self, lanes: tuple[str, ...]
    ) -> tuple[Any | None, Any | None]:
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

        warning = self.unsaved_result_warning()
        lane_results = self._unsaved_lane_result_objects(self.unsaved_result_lanes)
        if warning is None:
            self.clear_discard()
            return True
        # Compare result objects themselves: an id() can be reused by a rerun.
        if (
            self._discard_armed is not None
            and self._discard_armed[0] == key
            and self._discard_armed[1][0] is lane_results[0]
            and self._discard_armed[1][1] is lane_results[1]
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

    # -- running an action ---------------------------------------------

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
            self.notice = tr(
                f"Try again after {self.pending_label} has finished.",
                f"{self.pending_label} 처리가 끝난 뒤 다시 시도하세요.",
            )
            self.notice_label = label
            self.refresh(force=True)
            return
        if defer and not background:
            document = self._served_document()
            if document is not None:
                self.pending_label = label
                self.refresh(force=True)

                def run() -> None:
                    self.pending_label = ""
                    self.execute(action, label, background=False)

                # A short timeout, not a next-tick callback: the busy patch has
                # to reach the browser before the blocking call starts.
                document.add_timeout_callback(run, DEFER_DELAY_MS)
                return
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
        self.refresh(force=True)
        self._sync_poll_period()

    # -- lifecycle -----------------------------------------------------

    def _sync_poll_period(self) -> None:
        if self._periodic is not None:
            self._periodic.period = BUSY_POLL_PERIOD_MS if self.busy else POLL_PERIOD_MS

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
        self._periodic = pn.state.add_periodic_callback(
            self._tick, period=BUSY_POLL_PERIOD_MS if self.busy else POLL_PERIOD_MS
        )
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

class SubmitForm:
    """Widget values reach an action only when the analyst submits them.

    The surface this replaces used a form whose value stayed ``None`` until
    submitted, and three scientific gates depend on that: an action must act on
    what was reviewed and submitted, never on whatever a widget happens to hold
    at the moment the button is pressed.  Panel widgets are live, so the
    snapshot has to be taken explicitly.

    Read ``form.value`` in an action handler.  Never read ``widget.value``.
    """

    def __init__(
        self,
        widgets: dict[str, Any],
        *,
        submit_label: str,
        on_submit: Callable[[dict[str, Any]], None] | None = None,
        before_submit: Callable[[dict[str, Any]], bool] | None = None,
        stylesheets: list[str] | None = None,
    ) -> None:
        import panel as pn

        self._widgets = dict(widgets)
        self._value: dict[str, Any] | None = None
        self._subscribers: list[Callable[[], None]] = []
        self._on_submit = on_submit
        # A veto keeps the previous snapshot: a declined submit was never applied.
        self._before_submit = before_submit
        self.submit_button = pn.widgets.Button(
            label=submit_label, color="primary",
            stylesheets=stylesheets or [],
        )
        self.submit_button.on_click(self._submit)

    @property
    def value(self) -> dict[str, Any] | None:
        """The submitted snapshot, or ``None`` before the first submit."""
        return None if self._value is None else dict(self._value)

    @property
    def widgets(self) -> dict[str, Any]:
        return dict(self._widgets)

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._subscribers.append(callback)

    def _submit(self, _event: Any = None) -> None:
        snapshot = {name: widget.value for name, widget in self._widgets.items()}
        if self._before_submit is not None and not self._before_submit(dict(snapshot)):
            return
        self._value = snapshot
        if self._on_submit is not None:
            self._on_submit(dict(self._value))
        for callback in self._subscribers:
            callback()

    def submit(self) -> None:
        """Take the snapshot now, exactly as pressing the submit button does."""
        self._submit()

    def adopt(self, values: dict[str, Any]) -> None:
        """Record values an action applied on the analyst's behalf.

        Both the widgets and the submitted snapshot take them, so what the form
        reports as submitted stays equal to what the workflow actually used.
        """
        for name, value in values.items():
            self._widgets[name].value = value
        if self._value is not None:
            self._value.update(values)

    def invalidate(self) -> None:
        """Drop the snapshot, so a dependent action is gated again."""
        self._value = None
        for callback in self._subscribers:
            callback()


class SelectionTracker:
    """Table selection that survives a rebuild, because it travels as ids.

    A table is rebuilt whenever published state moves, and a row-index
    selection then points at whatever now occupies that position.  The desktop
    surface carried the same defect in its candidate list until it was fixed by
    keying the highlight on candidate id; this keeps the browser surface from
    repeating it.  An id that disappears is simply dropped rather than handed
    to a different row.
    """

    def __init__(self, id_column: str = "candidate_id") -> None:
        self.id_column = id_column
        self._ids: tuple[str, ...] = ()

    def remember(self, rows: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> None:
        self._ids = tuple(
            str(rows[index][self.id_column])
            for index in indices
            if 0 <= index < len(rows)
        )

    def indices_for(self, rows: Sequence[Mapping[str, Any]]) -> list[int]:
        wanted = set(self._ids)
        return [
            index for index, row in enumerate(rows)
            if str(row[self.id_column]) in wanted
        ]

    def selected_ids(self, rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
        """Only the ids still present, in the table's current order."""
        wanted = set(self._ids)
        return tuple(
            str(row[self.id_column]) for row in rows
            if str(row[self.id_column]) in wanted
        )

    def discard(self, ids: Sequence[str]) -> None:
        blocked = set(ids)
        self._ids = tuple(candidate_id for candidate_id in self._ids if candidate_id not in blocked)

    def clear(self) -> None:
        self._ids = ()
