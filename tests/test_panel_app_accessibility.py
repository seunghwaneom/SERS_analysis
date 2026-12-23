"""Panel app accessibility."""

from __future__ import annotations

import re
import panel as pn
from sers_panel import theme
from sers_panel.app import build_app
from panel_app_fixtures import session, shell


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
    assert "<summary>Details</summary>" in shell.error.object
    assert "open=" not in shell.error.object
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
    words = []
    for setter in (
        lambda: None,
        lambda: setattr(session.workflow, "busy", True),
        lambda: setattr(session.workflow, "error", "failed"),
    ):
        setter()
        shell.render()
        match = re.search(r'sers-state-word">([^<]+)<', shell.status.object)
        assert match, shell.status.object
        words.append(match.group(1))
    # Idle, running and failed each read differently, in text and not only in colour.
    assert len(set(words)) == 3
    # The coloured dot is decorative; the word carries the meaning.
    assert 'aria-hidden="true"' in shell.status.object


def test_disabled_controls_say_why(session, shell):
    assert shell.cancel_button.description
    assert shell.reset_button.description


def test_no_animation_rules_are_applied_inside_shadow_roots(session, shell):
    """Panel renders into shadow DOM, so document CSS alone does not reach in."""
    for component in (shell.status, shell.error, shell.cancel_button, shell.header):
        joined = "".join(component.stylesheets)
        assert "animation: none !important" in joined
        assert "transition: none !important" in joined


def test_reduced_motion_preference_is_honoured():
    assert "prefers-reduced-motion" in theme.component_css()


def test_tables_in_hidden_tabs_stay_hidden():
    assert theme.TABLE_VISIBILITY_CSS in theme.component_css()


def test_focus_is_visible_on_interactive_controls():
    assert ":focus-visible" in theme.root_css()
    assert "outline" in theme.root_css()


def test_build_app_reflows_down_to_a_phone_width(session):
    app = build_app(session)
    assert app.min_width == theme.MIN_VIEWPORT[0] == 360


def test_build_app_keeps_one_session_and_exposes_the_passive_flow_state(session):
    app = build_app(session)

    assert app.session is session
    assert tuple(app.steps) == (
        "source",
        "background",
        "discovery",
        "review",
        "potential",
        "save",
    )
    assert app.progress.state is session


def test_comparison_wraps_the_original_review_without_changing_current_controls(session, monkeypatch):
    from sers_panel.sections.results import ResultSection

    captured = []
    original = ResultSection.review_layout

    def review(section):
        layout = original(section)
        captured.append(layout)
        return layout

    monkeypatch.setattr(ResultSection, "review_layout", review)
    app = build_app(session)
    tabs = getattr(app, "review_tabs")
    comparison = getattr(app, "comparison")
    steps = getattr(app, "steps")
    sections = getattr(app, "sections")
    navigator = getattr(app, "navigator")
    try:
        assert tabs[0] is captured[0]
        assert tabs[1] is comparison.layout()
        assert steps["review"][2] is tabs
        assert sections["results"].final_button in tabs[0].select(pn.widgets.Button)
        assert comparison.state.workflow is not session.workflow
        assert getattr(app, "save_lanes").state is session
        navigator.show("review")
        assert not navigator.is_open("review")
        assert not steps["review"].visible
        assert getattr(app, "comparison_host").visible
        assert tabs not in steps["review"].objects
        assert sections["results"].final_button.disabled
        assert not navigator.is_open("save")
        tabs.active = 1
        assert not steps["review"][0].visible
        assert not steps["review"][1].visible
        tabs.active = 0
        assert steps["review"][0].visible
        assert steps["review"][1].visible
        navigator.show("source")
        assert tabs in steps["review"].objects
        assert not getattr(app, "comparison_host").visible
    finally:
        comparison.state.close()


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
