"""The browser console shell: header, status, and the lifecycle controls.

Phase 1 deliberately wires no analysis.  It carries the whole busy, cancel,
reset and error contract, which is the part that is hard to get right and the
part every later section depends on.

Accessibility notes, from DESIGN.md section 8 and a WCAG 2.2 AA review:

* The status line is the single polite live region.  Async status belongs in
  one atomic message rather than several competing regions, so nothing else on
  this surface announces itself.
* Errors use ``role="alert"`` so a failure is announced rather than only
  shown, and the text is never truncated.
* Colour never carries state alone: the status dot is paired with a text state
  word, matching the Tk status footer contract.
* Cancel is enabled only during an uncancelled operation; Reset is disabled
  while busy.  A disabled control states why in its tooltip.
"""

from __future__ import annotations

from typing import Any

import panel as pn

from . import theme
from .state import SessionState

#: DESIGN.md section 6: no decorative animation, deterministic redraws.
#: ``Native`` is the only bundled design without transitions of its own.
DESIGN = pn.theme.Native

_STATE_WORDS = {
    "busy": "BUSY",
    "failed": "FAILED",
    "ready": "READY",
}


def _state_word(workflow: Any, notice: str = "") -> str:
    if workflow.error or notice:
        return _STATE_WORDS["failed"]
    return _STATE_WORDS["busy"] if workflow.busy else _STATE_WORDS["ready"]


def _dot_color(workflow: Any, notice: str = "") -> str:
    if workflow.error or notice:
        return theme.COLORS["danger"]
    return theme.COLORS["signal"] if workflow.busy else theme.COLORS["accent"]


class ConsoleShell:
    """Header, status line, error alert and the lifecycle buttons."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]

        self.header = pn.pane.HTML(
            '<div class="sers-title">SERS Lab Console</div>'
            '<div class="sers-overline">'
            "STAGED &nbsp;/&nbsp; REPRODUCIBLE &nbsp;/&nbsp; REVIEWABLE</div>",
            stylesheets=css,
            sizing_mode="stretch_width",
        )

        # One polite live region for the whole surface.
        self.status = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")

        # Assertive, and only present when there is something to report.
        self.error = pn.pane.HTML(
            stylesheets=css, sizing_mode="stretch_width", visible=False
        )

        self.cancel_button = pn.widgets.Button(
            label="Cancel", color="default", disabled=True,
            description="Enabled while an operation is running.",
            stylesheets=css,
        )
        self.cancel_button.on_click(self._on_cancel)

        self.reset_button = pn.widgets.Button(
            label="Reset", color="default",
            description="Clears the draft and every unpublished result.",
            stylesheets=css,
        )
        self.reset_button.on_click(self._on_reset)

        self.state.subscribe(self.render)
        self.render()

    # -- handlers ------------------------------------------------------

    def _on_cancel(self, _event: Any) -> None:
        self.state.workflow.cancel()
        self.state.refresh(force=True)

    def _on_reset(self, _event: Any) -> None:
        self.state.workflow.reset()
        self.state.refresh(force=True)

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        workflow = self.state.workflow
        notice = self.state.notice
        word = _state_word(workflow, notice)
        status_text = (
            f"{self.state.notice_label} 실패 - 상세 내용은 아래 경고"
            if notice
            else workflow.status
        )
        self.status.object = (
            '<div class="sers-status" role="status" aria-live="polite" '
            'aria-atomic="true">'
            '<span class="sers-status-dot" aria-hidden="true" '
            f'style="background:{_dot_color(workflow, notice)};"></span>'
            f'<span class="sers-state-word">{word}</span>'
            f"<span>{status_text}</span></div>"
        )

        message = self.state.notice or workflow.error
        self.error.visible = bool(message)
        if message:
            self.error.object = (
                f'<div class="sers-error" role="alert">{message}</div>'
            )

        self.cancel_button.disabled = not workflow.busy
        self.reset_button.disabled = bool(workflow.busy)

    # -- layout --------------------------------------------------------

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        header_band = pn.Column(
            self.header,
            styles={
                "background": theme.COLORS["header"],
                "padding": theme.SPACE["space-4"],
                "border-bottom": f"2px solid {theme.COLORS['header_accent']}",
            },
            sizing_mode="stretch_width",
            stylesheets=css,
        )
        action_strip = pn.Row(
            self.cancel_button, self.reset_button,
            sizing_mode="stretch_width", stylesheets=css,
        )
        return pn.Column(
            header_band,
            pn.Column(
                self.status,
                self.error,
                action_strip,
                styles={"padding": theme.SPACE["space-4"]},
                sizing_mode="stretch_width",
                stylesheets=css,
            ),
            sizing_mode="stretch_width",
            stylesheets=css,
        )


WORKSPACES = {
    "A · 피크 분석": "A",
    "B · SPOT 요약": "B",
    "C · 관측 전위 응답": "C",
}

_STEPS = {
    "A": ("자료·실험 집단 선택", "후보·영역 지정", "모델 검토·확정",
          "최종 분석 실행", "결과 검토·저장"),
    "B": ("자료·실험 집단 선택", "SPOT 선택·평균 만들기·저장"),
    "C": ("자료·실험 집단 선택", "원자료·후보 검토",
          "역할·모델 확인·현재 검토본 승인", "observed-profile 분석 실행",
          "결과 검토·저장"),
}


def workspace_phase(workflow: Any, workspace: str) -> int:
    """The 1-based step the analyst is at, derived from published state only."""
    if workspace == "A":
        draft, result = workflow.draft, workflow.result
        if result is not None and result.plan is not None and result.draft is None:
            return 5
        if draft is not None and draft.selected_regions:
            return 4 if len(draft.partial_decisions) == len(draft.selected_regions) else 3
        if draft is not None and draft.candidates is not None:
            return 2
        return 1
    if workspace == "B":
        return 2 if workflow.records else 1
    if workflow.potential_result is not None:
        return 5
    if workflow.potential_approved:
        return 4
    if workflow.potential_review is not None:
        return 3
    if workflow.potential_records:
        return 2
    return 1


class WorkspaceNav:
    """A/B/C selection and the stage callout.

    Presentation only: the selected workspace never enters a workflow call, a
    hash or a form snapshot, so switching preserves entered forms, results and
    approval. It toggles visibility of columns that were built once.
    """

    def __init__(self, state: SessionState, columns: dict[str, pn.Column]) -> None:
        from sers_core.spot_combination import spot_record_id

        self.state = state
        self.columns = columns
        self._spot_record_id = spot_record_id
        css = [theme.component_css()]
        self.selector = pn.widgets.RadioButtonGroup(
            label="작업 공간", options=WORKSPACES, value="A", color="default",
            stylesheets=css,
        )
        self.selector.param.watch(lambda _e: self.render(), "value")
        self.phase = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.state.subscribe(self.render)
        self.render()

    @property
    def workspace(self) -> str:
        return str(self.selector.value)

    def render(self) -> None:
        workflow = self.state.workflow
        workspace = self.workspace
        for name, column in self.columns.items():
            column.visible = name in _VISIBLE[workspace]
        records = workflow.potential_records if workspace == "C" else workflow.records
        spots = len({self._spot_record_id(record) for record in records})
        phase = workspace_phase(workflow, workspace)
        steps = _STEPS[workspace]
        self.phase.object = (
            f'<p class="sers-evidence">현재 단계: {phase} · {steps[phase - 1]} | '
            f"선택 기록 {len(records)}개 · SPOT 경로 {spots}개 (독립 전극 수가 아님). "
            "작업 공간 전환은 표시 동작이며 입력·결과·승인을 바꾸지 않습니다.</p>"
        )

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(self.selector, self.phase, sizing_mode="stretch_width",
                         stylesheets=css)


#: Which built columns each workspace shows. Intake is shared by A and B.
_VISIBLE = {
    "A": {"intake", "staged"},
    "B": {"intake", "summary"},
    "C": {"potential"},
}


def build_app(state: SessionState | None = None) -> pn.Column:
    """Build the console. Pass a state to drive it from a test."""
    from .sections.candidates import CandidateSection
    from .sections.models import ModelSection
    from .sections.potential import PotentialResponseSection
    from .sections.results import ResultSection
    from .sections.source import SourceSection
    from .sections.summary import SummarySection

    pn.config.raw_css = [*pn.config.raw_css, theme.root_css()]
    session = state if state is not None else SessionState()
    shell = ConsoleShell(session)

    # Analyst order. Each section subscribes itself to the session, so a poll
    # that publishes new state re-renders all of them from one tick.
    sections = {
        "source": SourceSection(session),
        "candidates": CandidateSection(session),
        "models": ModelSection(session),
        "results": ResultSection(session),
        # Descriptive only: shares intake and cohort with A, never a fit.
        "summary": SummarySection(session),
        # Opt-in and last: it shares only the worker lifecycle with the staged
        # path, never its records, review, result or exporter.
        "potential": PotentialResponseSection(session),
    }
    theme.bind_disabled_descriptions(shell, *sections.values())
    css = [theme.component_css()]
    columns = {
        "intake": pn.Column(sections["source"].layout(), sizing_mode="stretch_width",
                            stylesheets=css),
        "staged": pn.Column(
            sections["source"].discovery_layout(),
            sections["candidates"].layout(),
            sections["models"].layout(),
            sections["results"].layout(),
            sizing_mode="stretch_width", stylesheets=css,
        ),
        "summary": pn.Column(sections["summary"].layout(), sizing_mode="stretch_width",
                             stylesheets=css),
        "potential": pn.Column(sections["potential"].layout(),
                               sizing_mode="stretch_width", stylesheets=css),
    }
    nav = WorkspaceNav(session, columns)

    layout = shell.layout()
    body = pn.Column(
        nav.layout(),
        *columns.values(),
        styles={"padding": theme.SPACE["space-4"]},
        sizing_mode="stretch_width",
        stylesheets=css,
    )
    layout.append(body)
    layout.min_width = theme.MIN_VIEWPORT[0]
    session.start_polling()
    # Kept so a caller and the tests can reach the parts without rebuilding.
    layout.shell = shell  # type: ignore[attr-defined]
    layout.session = session  # type: ignore[attr-defined]
    layout.sections = sections  # type: ignore[attr-defined]
    layout.nav = nav  # type: ignore[attr-defined]
    layout.columns = columns  # type: ignore[attr-defined]
    return layout


def serve() -> None:
    """Entry point for ``panel serve`` and for the Windows launcher."""
    # The workflow owns its own worker thread and the shared matplotlib lock is
    # not re-entrant across threads, so the server stays single-threaded.
    pn.config.nthreads = None
    pn.extension(design=DESIGN)
    build_app().servable(title="SERS Lab Console")
