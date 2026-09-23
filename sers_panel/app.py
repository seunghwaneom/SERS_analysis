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


_FLOW_STEPS = (
    ("source", "1 · 자료·코호트"),
    ("background", "2 · 배경 제거·SPOT 평균"),
    ("discovery", "3 · 후보·영역"),
    ("review", "4 · 모델 피팅·결과 검토"),
    ("potential", "5 · 전위별 정리 (+ 선택 joint 피팅)"),
    ("save", "6 · 그림·데이터 승인·저장"),
)


def unified_progress_flags(workflow: Any) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Project published workflow state onto the six visible steps.

    This reads state only. It deliberately does not navigate, configure, fit,
    approve, or otherwise change the workflow.
    """
    source_ready = bool(
        getattr(workflow, "records", ()) and getattr(workflow, "native_cohort_id", None)
    )
    background_ready = source_ready and getattr(workflow, "background", None) is not None
    draft = getattr(workflow, "draft", None)
    regions_ready = bool(
        background_ready
        and draft is not None
        and getattr(draft, "candidates", None) is not None
        and getattr(draft, "selected_regions", ())
    )
    result = getattr(workflow, "result", None)
    resolved = bool(
        result is not None
        and getattr(result, "plan", None) is not None
        and getattr(result, "draft", None) is None
    )
    review_ready = resolved and getattr(workflow, "a_result_review", None) is not None
    potential_ready = resolved
    save_ready = (
        getattr(workflow, "a_figure_review", None) is not None
        or getattr(workflow, "a_reviewed_export", None) is not None
    )
    return (
        source_ready,
        background_ready,
        regions_ready,
        review_ready,
        potential_ready,
        save_ready,
    )


class UnifiedProgress:
    """Passive six-step progress line backed only by published state."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.flags = unified_progress_flags(state.workflow)
        self.pane = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=[theme.component_css()]
        )
        self.state.subscribe(self.render)
        self.render()

    def render(self) -> None:
        self.flags = unified_progress_flags(self.state.workflow)
        items = " · ".join(
            f'<span data-step="{key}" data-complete="{str(complete).lower()}">'
            f"{label} {'완료' if complete else '대기'}</span>"
            for (key, label), complete in zip(_FLOW_STEPS, self.flags, strict=True)
        )
        self.pane.object = f'<p class="sers-evidence">진행 상태: {items}</p>'

    def layout(self) -> pn.pane.HTML:
        return self.pane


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

    def heading(label: str) -> pn.pane.HTML:
        return pn.pane.HTML(
            f'<h2 class="sers-heading">{label}</h2>', stylesheets=css
        )

    # The section entry points are composed once in analyst order. Every step
    # stays in the document; no presentation control changes workflow state.
    steps = {
        "source": pn.Column(
            sections["source"].layout(), sizing_mode="stretch_width", stylesheets=css,
        ),
        "background": pn.Column(
            sections["summary"].layout(), sizing_mode="stretch_width", stylesheets=css,
        ),
        "discovery": pn.Column(
            heading("3 · 후보·영역"),
            sections["source"].discovery_layout(),
            sections["candidates"].layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "review": pn.Column(
            heading("4 · 모델 피팅·결과 검토"),
            sections["models"].layout(),
            sections["results"].review_layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "potential": pn.Column(
            sections["potential"].summary_layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "save": pn.Column(
            heading("6 · 그림·데이터 승인·저장"),
            sections["results"].save_layout(),
            sections["potential"].save_layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
    }
    progress = UnifiedProgress(session)

    layout = shell.layout()
    body = pn.Column(
        progress.layout(),
        *steps.values(),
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
    layout.steps = steps  # type: ignore[attr-defined]
    layout.progress = progress  # type: ignore[attr-defined]
    return layout


def serve() -> None:
    """Entry point for ``panel serve`` and for the Windows launcher."""
    # The workflow owns its own worker thread and the shared matplotlib lock is
    # not re-entrant across threads, so the server stays single-threaded.
    pn.config.nthreads = None
    pn.extension(design=DESIGN)
    build_app().servable(title="SERS Lab Console")
