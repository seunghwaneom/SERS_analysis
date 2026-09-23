"""Headless contract tests for the Panel console shell.

No browser and no server: the shell is built against a real SessionWorkflow
and driven through the same refresh path a served session uses. That keeps
these tests as cheap as the rest of the suite.
"""
from __future__ import annotations

from threading import Event

import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel import theme
from sers_panel.app import ConsoleShell, build_app
from sers_panel.state import POLL_PERIOD_MS, SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


@pytest.fixture
def shell(session):
    return ConsoleShell(session)


# -- the publish-only-from-poll contract -------------------------------


def test_worker_result_reaches_the_view_only_through_a_poll(session, shell):
    """A background operation must not appear before the tick publishes it."""
    entered, release = Event(), Event()

    def operation():
        entered.set()
        assert release.wait(5)

    session.workflow.start(operation, "Working")
    assert entered.wait(5)
    session.refresh(force=True)
    assert '<span class="sers-state-word">계산 중</span>' in shell.status.object
    assert shell.cancel_button.disabled is False
    assert shell.reset_button.disabled is True

    release.set()
    session.workflow._worker.join(5)
    # The thread has finished, but nothing may be shown until poll() runs.
    assert '<span class="sers-state-word">계산 중</span>' in shell.status.object
    session.refresh()
    assert '<span class="sers-state-word">준비됨</span>' in shell.status.object


def test_refresh_reports_whether_anything_was_published(session):
    assert session.refresh() is False


def test_poll_period_matches_the_surface_it_replaces(session):
    assert POLL_PERIOD_MS == 1000


def test_polling_is_not_started_outside_a_served_document(session):
    """Building the app must stay side-effect free for tests and imports."""
    assert session.start_polling() is None


# -- lifecycle controls ------------------------------------------------


def test_cancel_is_offered_only_while_an_operation_runs(session, shell):
    assert shell.cancel_button.disabled is True
    entered, release = Event(), Event()

    def operation():
        entered.set()
        assert release.wait(5)

    session.workflow.start(operation, "Working")
    assert entered.wait(5)
    session.refresh(force=True)
    assert shell.cancel_button.disabled is False
    release.set()
    session.workflow._worker.join(5)
    session.refresh()
    assert shell.cancel_button.disabled is True


def test_reset_restores_the_opening_status(session, shell):
    session.workflow.status = "Something happened"
    shell.render()
    assert "Something happened" in shell.status.object
    shell._on_reset(None)
    assert "Configure a source" in shell.status.object


# -- accessibility contracts from DESIGN.md section 8 ------------------


def test_status_is_the_single_polite_live_region(session, shell):
    assert 'role="status"' in shell.status.object
    assert 'aria-live="polite"' in shell.status.object
    assert 'aria-atomic="true"' in shell.status.object
    # A second competing region would fight the first for announcements.
    assert "aria-live" not in (shell.header.object or "")


def test_an_error_is_announced_not_merely_coloured(session, shell):
    assert shell.error.visible is False
    session.workflow.error = "Loader rejected the cohort"
    shell.render()
    assert shell.error.visible is True
    assert 'role="alert"' in shell.error.object
    assert "Loader rejected the cohort" in shell.error.object
    assert "<details>" in shell.error.object
    assert "<summary>상세</summary>" in shell.error.object
    assert 'open=' not in shell.error.object
    assert "Loader rejected the cohort" not in shell.status.object


def test_error_text_is_never_truncated(session, shell):
    """DESIGN.md keeps the exact reason readable; errors must not be clamped."""
    message = "reason " * 60
    session.workflow.error = message
    shell.render()
    # The whole message is carried, not an ellipsis of it.
    assert message in shell.error.object
    styles = theme.component_css()
    assert "white-space: pre-wrap" in styles
    assert "text-overflow" not in styles
    assert "-webkit-line-clamp" not in styles


def test_state_is_carried_by_text_as_well_as_colour(session, shell):
    """Colour is never the sole carrier of a state."""
    for setter, word in (
        (lambda: None, "준비됨"),
        (lambda: setattr(session.workflow, "busy", True), "계산 중"),
        (lambda: setattr(session.workflow, "error", "failed"), "오류"),
    ):
        setter()
        shell.render()
        assert word in shell.status.object
    # The coloured dot is decorative; the word carries the meaning.
    assert 'aria-hidden="true"' in shell.status.object


def test_disabled_controls_say_why(session, shell):
    assert shell.cancel_button.description
    assert shell.reset_button.description


# -- DESIGN.md section 6: no decorative animation ----------------------


def test_no_animation_rules_are_applied_inside_shadow_roots(session, shell):
    """Panel renders into shadow DOM, so document CSS alone does not reach in."""
    for component in (shell.status, shell.error, shell.cancel_button, shell.header):
        joined = "".join(component.stylesheets)
        assert "animation: none !important" in joined
        assert "transition: none !important" in joined


def test_reduced_motion_preference_is_honoured():
    assert "prefers-reduced-motion" in theme.component_css()


def test_focus_is_visible_on_interactive_controls():
    assert ":focus-visible" in theme.root_css()
    assert "outline" in theme.root_css()


# -- assembly ----------------------------------------------------------


def test_build_app_keeps_the_supported_minimum_width(session):
    app = build_app(session)
    assert app.min_width == theme.MIN_VIEWPORT[0] == 1160


def test_build_app_keeps_one_session_and_exposes_the_passive_flow_state(session):
    app = build_app(session)

    assert app.session is session
    assert tuple(app.steps) == (
        "source", "background", "discovery", "review", "potential", "save",
    )
    assert app.progress.state is session


def test_markup_never_inlines_a_font_stack(session, shell):
    """A quoted font stack inside style="..." truncates the attribute.

    The data font stack contains double quotes, so inlining it drops every
    declaration after it and the element silently loses its colour. Styling
    goes through classes instead; this keeps it that way.
    """
    for component in (shell.header, shell.status, shell.error):
        markup = component.object or ""
        assert "font-family" not in markup, markup[:120]


def test_header_uses_the_design_classes(session, shell):
    assert 'class="sers-title"' in shell.header.object
    assert 'class="sers-overline"' in shell.header.object


def test_cancel_does_not_borrow_the_reserved_signal_colour(session, shell):
    """DESIGN.md reserves amber for the current step and the recommended model."""
    assert shell.cancel_button.color != "warning"
