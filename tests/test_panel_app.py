"""Headless contract tests for the Panel console shell.

No browser and no server: the shell is built against a real SessionWorkflow
and driven through the same refresh path a served session uses. That keeps
these tests as cheap as the rest of the suite.
"""

from __future__ import annotations

from html import escape
from threading import Event
from types import SimpleNamespace

import panel as pn
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel import theme
from sers_panel.display import format_status_text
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


@pytest.fixture(
    params=[("a_result",), ("joint_fit_c_result",), ("a_result", "joint_fit_c_result")]
)
def unsaved_results(session, tmp_path, request):
    workflow = session.workflow
    workflow.configure(str(tmp_path), 2200.0, 2280.0)
    if "a_result" in request.param:
        workflow._state.result = SimpleNamespace(plan=object(), draft=None)
    if "joint_fit_c_result" in request.param:
        workflow._state.joint_role_proposals = (SimpleNamespace(),)
        workflow._state.potential_result = SimpleNamespace()
    assert session.unsaved_result_lanes == request.param
    return workflow._published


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
    assert '<span class="sers-state-word">Busy</span>' in shell.status.object
    assert shell.cancel_button.disabled is False
    assert shell.reset_button.disabled is True

    release.set()
    session.workflow._worker.join(5)
    # The thread has finished, but nothing may be shown until poll() runs.
    assert '<span class="sers-state-word">Busy</span>' in shell.status.object
    session.refresh()
    assert '<span class="sers-state-word">Ready</span>' in shell.status.object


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
    assert "Workflow reset" in shell.status.object


def test_reset_requires_two_matching_clicks_for_current_unsaved_results(
    session, shell, unsaved_results
):
    # Given an unsaved result and its retained source/draft.
    revision = session.workflow.revision

    # When Reset is clicked once, nothing is retired.
    shell.reset_button.clicks += 1

    # Then the warning is visible on the shell's real surface.
    assert session.workflow._published is unsaved_results
    assert session.workflow.revision == revision
    assert 'role="alert"' in shell.reset_discard_notice.object
    assert shell.reset_discard_notice in shell.layout().select(pn.pane.HTML)

    # A second identical confirmation resets both result lanes and setup.
    shell.reset_button.clicks += 1
    assert session.workflow.config is None
    assert session.workflow.draft is None
    assert session.workflow.result is None
    assert session.workflow.potential_result is None
    assert session.workflow.joint_role_proposals == ()
    assert shell.reset_discard_notice.object == ""
    assert session._discard_armed is None


def test_another_armed_action_cannot_authorize_reset(session, shell, unsaved_results):
    # Given a source action armed against these exact same result objects.
    notice = session.register_discard_notice(pn.pane.HTML())
    assert session.confirm_discard(("load", "replacement"), notice) is False

    # When the user switches to Reset, it needs its own first warning.
    shell.reset_button.clicks += 1

    # Then the source consent has not authorized Reset.
    assert session.workflow._published is unsaved_results
    assert notice.object == ""
    assert 'role="alert"' in shell.reset_discard_notice.object


def test_replaced_result_requires_fresh_reset_confirmation(
    session, shell, unsaved_results
):
    # Given Reset armed against a result that has since been replaced.
    shell.reset_button.clicks += 1
    if session.workflow.result is not None:
        replacement = SimpleNamespace(plan=object(), draft=None)
        session.workflow._state.result = replacement
    else:
        replacement = SimpleNamespace()
        session.workflow._state.potential_result = replacement

    # When Reset is clicked again, old result consent is no longer current.
    shell.reset_button.clicks += 1

    # Then the replacement remains and requires another confirmation.
    assert session.workflow._published is unsaved_results
    assert any(
        result is replacement
        for result in (session.workflow.result, session.workflow.potential_result)
    )
    assert 'role="alert"' in shell.reset_discard_notice.object
    shell.reset_button.clicks += 1
    assert session.workflow.result is None
    assert session.workflow.potential_result is None


@pytest.mark.parametrize("fails", [False, True])
def test_refused_submit_does_not_mask_progress_or_worker_outcome(
    session, shell, tmp_path, fails
):
    from sers_panel.sections.source import SourceSection

    # Given an accepted arPLS job with event-controlled progress/completion.
    workflow = session.workflow
    workflow.configure(str(tmp_path), 2200.0, 2280.0)
    applied_config = workflow.config
    source = SourceSection(session)
    entered, advance, progressed, release = Event(), Event(), Event(), Event()

    def operation():
        workflow._progress("prepare <job>", 1, 2)
        entered.set()
        assert advance.wait(5)
        workflow._progress("prepare <job>", 2, 2)
        progressed.set()
        assert release.wait(5)
        if fails:
            raise ValueError("worker <failure>")
        workflow._changed("published <job> complete")

    session.execute(operation, "accepted <job>")
    worker = workflow._worker
    assert worker is not None
    try:
        assert entered.wait(5)
        session.refresh()
        running_status = shell.status.object
        widgets = source.form.widgets
        widgets["source"].value = str(tmp_path)
        widgets["baseline"].value = "endpoint"
        accepted_snapshot = source.form.value

        # When an Endpoint load is submitted while that worker is active.
        source.form.submit_button.clicks += 1

        # Then refusal detail stays separate from the actual running job.
        refusal = session.notice
        assert refusal
        assert shell.status.object == running_status
        assert escape(refusal) in shell.error.object
        assert escape(session.notice_label) in shell.error.object
        assert workflow.config is applied_config
        assert workflow.draft.acquisition_profile.discovery.baseline.method == "arpls"
        assert widgets["baseline"].value == "endpoint"
        assert source.form.value == accepted_snapshot
        assert 'data-settings-state="pending"' in source.intake_state.object
        assert 'data-applied-baseline="arpls"' in source.intake_state.object
        assert shell.cancel_button.disabled is False
        assert shell.reset_button.disabled is True

        advance.set()
        assert progressed.wait(5)
        session.refresh()
        assert escape(format_status_text(workflow.status)) in shell.status.object
        assert shell.status.object != running_status
        assert session.notice == refusal

        release.set()
        worker.join(5)
        assert not worker.is_alive()
        # Finished worker state still cannot appear before poll publication.
        assert workflow.busy is True
        session.refresh()
        assert workflow.busy is False
        assert workflow.config is applied_config
        assert workflow.draft.acquisition_profile.discovery.baseline.method == "arpls"
        assert session.notice == refusal
        assert escape(refusal) in shell.error.object
        assert shell.cancel_button.disabled is True
        assert shell.reset_button.disabled is False
        if fails:
            assert workflow.error
            assert escape(workflow.error) in shell.error.object
        else:
            assert workflow.error is None
            assert escape(format_status_text(workflow.status)) in shell.status.object
    finally:
        advance.set()
        release.set()
        worker.join(5)
        assert not worker.is_alive()


def test_reset_clears_a_previous_action_refusal(session, shell):
    # Given an idle session with a separately reported refusal.
    session.execute(
        lambda: session.workflow.select_candidates(("missing",)),
        "refused <action>",
        background=False,
    )
    assert session.notice

    # When a safe Reset succeeds in one click.
    shell.reset_button.clicks += 1

    # Then the old refusal cannot mask the reset state or remain as an alert.
    assert session.notice == ""
    assert session.notice_label == ""
    assert shell.error.visible is False
    assert escape(format_status_text(session.workflow.status)) in shell.status.object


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
    for setter, word in (
        (lambda: None, "Ready"),
        (lambda: setattr(session.workflow, "busy", True), "Busy"),
        (lambda: setattr(session.workflow, "error", "failed"), "Error"),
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


# -- interface language -------------------------------------------------


def test_interface_defaults_to_english(session, shell):
    from sers_core.ui_text import language

    assert language() == "en"
    assert '<span class="sers-state-word">Ready</span>' in shell.status.object
    assert shell.cancel_button.label == "Cancel"
    assert shell.reset_button.label == "Reset…"


def test_korean_interface_keeps_the_korean_wording(korean_interface, session):
    shell = ConsoleShell(session)
    assert '<span class="sers-state-word">준비됨</span>' in shell.status.object
    assert shell.reset_button.label == "초기화…"
    assert format_status_text("Workflow reset. Configure a source to begin again.") == (
        "초기화했습니다. 자료 경로를 정하고 다시 시작하세요."
    )
    app = build_app(session)
    assert "자료·코호트" in app.navigator.header.object
    assert "1단계 / 6" in app.navigator.header.object


def test_english_status_passes_through_unchanged():
    message = "Assessment complete; confirm a fitted model for each region."
    assert format_status_text(message) == message
    assert format_status_text("publication_original_fit: 3/35") == (
        "Publication original fit: 3/35"
    )


def test_language_codes_are_normalized_and_unknown_ones_refused():
    from sers_core import ui_text

    assert ui_text.set_language("KO-kr") == "ko"
    assert ui_text.tr("Ready", "준비됨") == "준비됨"
    assert ui_text.set_language("en_US") == "en"
    with pytest.raises(ValueError, match="Unsupported interface language"):
        ui_text.set_language("fr")
    assert ui_text.language() == "en"


def test_launcher_refuses_an_unknown_language_before_serving(capsys):
    from sers_panel.launcher import main

    assert main(["--lang", "fr", "--no-show"]) == 2
    assert "Unsupported interface language" in capsys.readouterr().err


# -- shell frame: header, step list, step header, footer ---------------


def test_header_names_what_the_session_holds(session, shell):
    assert "No data loaded" in shell.session_info.object
    session.workflow._state.records = (object(),)
    session.workflow._state.native_cohort_id = "D:/data/20260826/Ag/CPA"
    shell.render()
    assert "Cohort · CPA · 1 record" in shell.session_info.object
    assert "aria-live" not in shell.session_info.object


def test_step_list_names_every_state_in_words(session):
    app = build_app(session)
    steps = {step["key"]: step for step in app.navigator.selector.steps}

    assert [step["number"] for step in app.navigator.selector.steps] == [1, 2, 3, 4, 5, 6]
    assert steps["source"]["note"] == "Current step"
    assert steps["source"]["status"] == "open"
    assert steps["background"]["status"] == "locked"
    assert steps["background"]["note"] == "Locked · after step 1"
    # Steps 5 and 6 open with the final analysis of step 4.
    assert steps["save"]["note"] == "Locked · after step 4"
    assert app.navigator.selector.progress_text == "0 of 6 done"
    assert app.navigator.selector.value == "source"


def test_step_list_summarizes_a_finished_step_from_published_state(session):
    app = build_app(session)
    workflow = session.workflow
    workflow._state.records = (object(),)
    workflow._state.native_cohort_id = "cohort"
    workflow._state.background = object()
    app.navigator.render()
    steps = {step["key"]: step for step in app.navigator.selector.steps}

    # Placeholder records cannot be counted, so the note stays the plain word.
    assert steps["source"]["status"] == "done"
    assert steps["source"]["note"] == "Done"
    assert steps["background"]["note"].startswith("Current step")
    assert app.navigator.selector.progress_text == "2 of 6 done"


def test_step_header_and_footer_explain_where_the_analyst_is(session):
    app = build_app(session)
    navigator = app.navigator

    assert "Step 1 of 6" in navigator.header.object
    assert "Data &amp; cohort" in navigator.header.object
    assert "never merged automatically" in navigator.header.object
    assert navigator.next_button.disabled
    assert navigator.next_button.label == "Next: 2 · Background & SPOT mean →"
    assert "Finish this step to open 2 · Background &amp; SPOT mean." in (
        navigator.gate_note.object
    )

    navigator.show("discovery")
    assert "Step 3 of 6" in navigator.header.object
    assert "Finish 2 · Background &amp; SPOT mean first." in navigator.locked_notice.object
    assert navigator.previous_button.label == "← 2 · Background & SPOT mean"


def test_advanced_settings_title_counts_changed_values(session):
    app = build_app(session)
    card = app.advanced["source"]
    widget = app.sections["source"].form.widgets["endpoint_leveling"]

    assert card.title == "Advanced settings · all defaults"
    assert card.collapsed is True
    widget.value = True
    assert card.title == "Advanced settings · 1 changed from default"
    widget.value = False
    assert card.title == "Advanced settings · all defaults"
