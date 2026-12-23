"""The browser console shell: header band, step list and the step frame.

The shell carries the busy, cancel, reset and error contract every section
depends on, and frames one analysis step at a time: a dark header band with
the status and lifecycle controls, a step list on the left, and the current
step with its title, purpose and previous/next controls on the right.

Accessibility notes, from DESIGN.md section 8 and a WCAG 2.2 AA review:

* The status line is the single polite live region.  Async status belongs in
  one atomic message rather than several competing regions, so nothing else on
  this surface announces itself.
* Errors use ``role="alert"`` so a failure is announced rather than only
  shown, and the text is never truncated.
* Colour never carries state alone: the status dot is paired with a text state
  word, and every step in the step list names its state in words.
* The step list is a ``<nav>`` of real buttons; the viewed step carries
  ``aria-current="step"``.
* Cancel is enabled only during an uncancelled operation; Reset is disabled
  while busy.  A disabled control states why in its tooltip, and a locked next
  step states why in visible text beside the button.
"""
from __future__ import annotations

from typing import Any, Protocol, TYPE_CHECKING, cast

import panel as pn
from panel.theme import Native

from sers_core.ui_text import tr

from . import theme
from .console_advanced import _advanced_title, attach_advanced_settings
from .console_comparison import bind_comparison_views
from .console_header import ComparisonHeader
from .console_navigation import StepNavigator, _AUTO_ADVANCE_FROM
from .console_progress import (
    ReviewProgress, STEP_KEYS, SaveLanes, UnifiedProgress, review_substeps, step_label,
    step_purposes, step_ready_note, step_titles, unified_progress_flags,
)
from .console_rail import StepRail, _RAIL_ESM
from .console_shell import ConsoleShell, _dot_color, _error_summary, _session_text, _state_word
from .console_status import _STEP_PREREQUISITE
from .state import SessionState

if TYPE_CHECKING:
    from .live_update import LiveUpdate, ViewBindings


#: DESIGN.md section 6: no decorative animation, deterministic redraws.
#: ``Native`` is the only bundled design without transitions of its own.
DESIGN = Native


class _ConsoleParts(Protocol):
    """Additional attributes on the ordinary Panel column returned by build_app."""

    shell: ConsoleShell
    session: SessionState
    sections: dict[str, Any]
    steps: dict[str, pn.Column]
    progress: UnifiedProgress
    review_progress: ReviewProgress
    save_lanes: SaveLanes
    navigator: StepNavigator
    advanced_rows: list[dict[str, Any]]
    advanced: dict[str, Any]
    comparison: Any
    comparison_intake: Any
    review_tabs: pn.Tabs
    comparison_host: pn.Column
    view_bindings: ViewBindings
    live_update: LiveUpdate


def build_app(
    state: SessionState | None = None, *, comparison_intake: Any = None,
    live_update: bool = True,
) -> pn.Column:
    """Build views around retained workflows; updates never create new analyses."""
    from .comparison_state import ComparisonState
    from .sections.comparison_intake import ComparisonIntake
    from .live_update import LiveUpdate, ViewBindings

    session = state if state is not None else SessionState()
    intake = comparison_intake if comparison_intake is not None else ComparisonIntake(ComparisonState())
    bindings = ViewBindings(session, intake)
    completed = False
    try:
        layout = _build_app(session, intake, start_polling=live_update)
        completed = True
    finally:
        bindings.capture()
        if not completed:
            bindings.detach()
    parts = cast(_ConsoleParts, layout)
    parts.view_bindings = bindings
    if live_update:
        parts.live_update = LiveUpdate(layout)
    return layout


def _build_app(session: SessionState, comparison_intake: Any, *, start_polling: bool) -> pn.Column:
    from .sections.candidates import CandidateSection
    from .sections.comparison import ComparisonSection
    from .sections.models import ModelSection
    from .sections.potential import PotentialResponseSection
    from .sections.results import ResultSection
    from .sections.saved_fits import SavedFitsSection
    from .sections.source import SourceSection
    from .sections.summary import SummarySection

    root_css = theme.root_css()
    if root_css not in pn.config.raw_css:
        pn.config.raw_css = [*pn.config.raw_css, root_css]
    shell = ConsoleShell(session)

    saved_fits = SavedFitsSection(session, comparison_intake.comparison)
    # Analyst order. Each section subscribes itself to the session, so a poll
    # that publishes new state re-renders all of them from one tick.
    sections = {
        "source": SourceSection(session),
        "candidates": CandidateSection(session),
        "models": ModelSection(session),
        "results": ResultSection(session),
        "saved_fits": saved_fits,
        # Descriptive only: shares intake and cohort with A, never a fit.
        "summary": SummarySection(session),
        # Opt-in and last: it shares only the worker lifecycle with the staged
        # path, never its records, review, result or exporter.
        "potential": PotentialResponseSection(session),
    }
    theme.bind_disabled_descriptions(shell, *sections.values())
    css = [theme.component_css()]

    review_progress = ReviewProgress(session)
    save_lanes = SaveLanes(session, sections["results"].save_layout(),
                           sections["potential"].save_layout())
    comparison = ComparisonSection(
        comparison_intake.comparison, request_builder=comparison_intake.build_request,
        blocked_reason=comparison_intake.blocked_reason, model_reviews=comparison_intake.models,
        current_plan_digests=comparison_intake.plan_digests,
        # Older servers keep their original intake object through a view update.
        current_membership=getattr(comparison_intake, "confirmed_membership", None),
    )
    current_review = sections["results"].review_layout()
    current_review.insert(4, saved_fits.save_layout())
    # Dynamic: only the shown tab is rendered. Bokeh keeps every tab in one grid
    # cell, so the tall hidden comparison otherwise left an empty band under the
    # short current-cohort review.
    review_tabs = pn.Tabs(
        (tr("Current cohort", "현재 코호트"), current_review),
        (tr("Compare cohorts", "코호트 비교"), comparison.layout()),
        dynamic=True, sizing_mode="stretch_width", stylesheets=css,
    )

    # The section entry points are composed once in analyst order. Every step
    # stays in the document; no presentation control changes workflow state.
    # The shell prints each step's title, so sections bring sub-headings only.
    step_css = [*css, theme.CONTAINER_SHRINK_CSS]
    steps = {
        "source": pn.Column(
            comparison_intake.mode, sections["source"].layout(), comparison_intake.layout(),
            saved_fits.load_layout(),
            sizing_mode="stretch_width", stylesheets=step_css,
        ),
        "background": pn.Column(
            sections["summary"].layout(), comparison_intake.background,
            sizing_mode="stretch_width", stylesheets=step_css,
        ),
        "discovery": pn.Column(
            sections["source"].discovery_layout(),
            sections["candidates"].layout(),
            comparison_intake.discovery,
            sizing_mode="stretch_width",
            stylesheets=step_css,
        ),
        "review": pn.Column(
            review_progress.layout(),
            sections["models"].layout(),
            review_tabs,
            sizing_mode="stretch_width",
            stylesheets=step_css,
        ),
        "potential": pn.Column(
            sections["potential"].summary_layout(),
            sizing_mode="stretch_width",
            stylesheets=step_css,
        ),
        "save": pn.Column(
            save_lanes.layout(),
            sizing_mode="stretch_width",
            stylesheets=step_css,
        ),
    }

    def review_context(_event: Any = None) -> None:
        single = not comparison_intake.multiple
        for item in steps["review"].objects[:2]:
            item.visible = single and review_tabs.active == 0

    review_tabs.param.watch(review_context, "active")
    advanced_rows, advanced = attach_advanced_settings(sections, steps, css)
    progress = UnifiedProgress(session)
    navigator = StepNavigator(session, steps, comparison_intake, comparison=comparison)
    comparison_host = bind_comparison_views(
        navigator, shell, saved_fits, review_tabs, current_review, review_context, advanced, css,
    )

    layout = shell.layout()
    rail = navigator.layout()
    rail.styles = {"flex": "1 1 240px", "max-width": "320px"}
    rail.css_classes = ["sers-rail-host"]
    main = pn.Column(
        navigator.header,
        navigator.locked_notice,
        *steps.values(),
        comparison_host,
        navigator.footer(),
        styles={"flex": "999 1 640px", "min-width": "0"},
        stylesheets=[*css, theme.CONTAINER_SHRINK_CSS],
    )
    body = pn.FlexBox(
        rail, main,
        flex_wrap="wrap",
        align_items="flex-start",
        gap=theme.SPACE["space-6"],
        styles={"padding": theme.SPACE["space-6"], "box-sizing": "border-box"},
        sizing_mode="stretch_width",
        stylesheets=[*css, theme.RESPONSIVE_CSS, theme.CONTAINER_SHRINK_CSS],
    )
    layout.append(body)
    layout.min_width = theme.MIN_VIEWPORT[0]
    if start_polling:
        session.start_polling()
        comparison.state.start_polling()
    document = pn.state.curdoc
    if start_polling and document is not None and document.session_context is not None:
        pn.state.on_session_destroyed(lambda _context: comparison_intake.close())
    # Kept so a caller and the tests can reach the parts without rebuilding.
    parts = cast(_ConsoleParts, layout)
    parts.shell = shell
    parts.session = session
    parts.sections = sections
    parts.steps = steps
    parts.progress = progress
    parts.review_progress = review_progress
    parts.save_lanes = save_lanes
    parts.navigator = navigator
    parts.advanced_rows = advanced_rows
    parts.advanced = advanced
    parts.comparison = comparison
    parts.comparison_intake = comparison_intake
    parts.review_tabs = review_tabs
    parts.comparison_host = comparison_host
    return layout


def serve() -> None:
    """Entry point for ``panel serve`` and for the Windows launcher."""
    # Callbacks stay on the document owner thread. Each session's workflow
    # runs analysis in its own worker; Matplotlib rendering keeps its lock.
    setattr(pn.config, "nthreads", None)
    pn.config.reuse_sessions = False
    pn.extension(design=DESIGN)
    build_app().servable(title="SERS Lab Console")
