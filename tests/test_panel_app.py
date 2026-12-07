"""Headless contract tests for the Panel console shell.

No browser and no server: the shell is built against a real SessionWorkflow
and driven through the same refresh path a served session uses. That keeps
these tests as cheap as the rest of the suite.
"""

from __future__ import annotations

import re
from html import escape
from threading import Event
from types import SimpleNamespace

import panel as pn
import pytest

from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_core.session_workflow import SessionWorkflow
from sers_panel import theme
from sers_panel.display import format_status_text
from sers_panel.app import STEP_KEYS, ConsoleShell, StepNavigator, build_app
from sers_panel.sections.comparison_intake import ComparisonIntake
from sers_panel.state import POLL_PERIOD_MS, SessionState
from test_multicohort_types import _cohort
from test_panel_qa_source import write_spot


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
    assert '<span class="sers-state-word">Busy</span>' not in shell.status.object
    assert 'class="sers-state-word"' in shell.status.object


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


# -- DESIGN.md section 6: no decorative animation ----------------------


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


# -- assembly ----------------------------------------------------------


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


# -- interface language -------------------------------------------------


def test_interface_defaults_to_english(session, shell):
    from sers_core.ui_text import language

    assert language() == "en"
    assert re.search(r'sers-state-word">[A-Za-z]', shell.status.object)
    assert shell.cancel_button.label == "Cancel"
    assert shell.reset_button.label == "Reset…"


def test_korean_interface_keeps_the_korean_wording(korean_interface, session):
    shell = ConsoleShell(session)
    assert re.search(r'sers-state-word">[가-힣]', shell.status.object)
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
        "Publication original fit: 8% (3/35)"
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
    assert re.findall(r"\d+", app.navigator.selector.progress_text) == ["0", "6"]
    assert app.navigator.selector.value == "source"


def test_step_list_summarizes_a_finished_step_from_published_state(session):
    app = build_app(session)
    workflow = session.workflow
    workflow._state.records = (object(),)
    workflow._state.native_cohort_id = "cohort"
    workflow._state.background = object()
    app.navigator.render()
    steps = {step["key"]: step for step in app.navigator.selector.steps}

    # Placeholder records cannot be counted, so the note carries no counts.
    assert steps["source"]["status"] == "done"
    assert not any(char.isdigit() for char in steps["source"]["note"])
    assert steps["background"]["note"].startswith("Current step")
    assert re.findall(r"\d+", app.navigator.selector.progress_text) == ["2", "6"]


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


# -- multi-dataset comparison steps ------------------------------------


def _same(objects, expected):
    return [id(item) for item in objects] == [id(item) for item in expected]


def test_single_mode_keeps_the_comparison_together_in_the_compare_tab(session):
    app = build_app(session)
    comparison, steps, intake = app.comparison, app.steps, app.comparison_intake
    potential_summary = steps["potential"][0]
    combined = [comparison.load_path, comparison.load_button,
                comparison.run_layout(), comparison.results_layout()]

    def assert_single_layout():
        assert app.review_tabs[1] is comparison.layout()
        assert _same(comparison.layout().objects, combined)
        assert len(steps["review"]) == 3
        assert steps["review"][2] is app.review_tabs
        assert app.review_tabs.visible
        assert steps["potential"][0] is potential_summary
        assert potential_summary.visible
        assert app.advanced["potential"].visible
        assert comparison.results_layout() not in steps["potential"].objects
        assert comparison.load_path not in steps["source"].objects
        assert comparison.load_button not in steps["source"].objects
        assert app.shell.delegate is None
        assert app.shell.cancel_button.visible
        assert app.shell.reset_button.visible
        app.navigator.show("potential")
        assert "Potential summary (+ optional joint fit)" in app.navigator.header.object
        assert "Comparison results" not in app.navigator.header.object
        app.navigator.show("source")

    try:
        assert_single_layout()
        intake.mode.value = "multiple"
        intake.mode.value = "single"
        assert_single_layout()
    finally:
        intake.close()
        comparison.state.close()


def test_multiple_mode_runs_in_step_four_and_shows_results_in_step_five(session):
    app = build_app(session)
    comparison, steps, intake = app.comparison, app.steps, app.comparison_intake
    navigator = app.navigator
    potential_summary = steps["potential"][0]
    try:
        intake.mode.value = "multiple"
        assert comparison.run_layout() in steps["review"].objects
        assert intake.models in comparison.run_layout().objects
        assert comparison.form.submit_button in comparison.run_layout().objects
        assert comparison.figure_tabs not in steps["review"].select(pn.Tabs)
        assert comparison.cohort_table not in steps["review"].select(pn.pane.HTML)
        assert not app.review_tabs.visible
        assert steps["potential"][0] is comparison.results_layout()
        assert comparison.figure_tabs in steps["potential"].select(pn.Tabs)
        assert not potential_summary.visible
        assert not app.advanced["potential"].visible
        assert comparison.load_path in steps["source"].objects
        assert comparison.load_button in steps["source"].objects
        assert comparison.layout().objects == []
        # Nothing is reviewed yet, so neither the run nor the results open.
        assert not navigator.is_open("review")
        assert not navigator.is_open("potential")
        assert not navigator.is_open("save")
        navigator.show("review")
        assert not steps["review"].visible
        assert not app.comparison_host.visible
        assert "Finish 3 · Candidates &amp; regions first." in navigator.locked_notice.object
        navigator.show("potential")
        assert "Comparison results" in navigator.header.object
        assert "Run the comparison in step 4" in navigator.locked_notice.object
        navigator.show("save")
        assert "Comparison packages are saved in step 4" in navigator.locked_notice.object
    finally:
        intake.close()
        comparison.state.close()


def test_multiple_mode_step_four_waits_for_step_three_and_results_open_step_five(session):
    workflow = SimpleNamespace(background=object(), draft=SimpleNamespace(selected_regions=()))
    comparison = SimpleNamespace(stored=None, saved=False)
    intake = SimpleNamespace(
        multiple=True, membership_current=True, confirmed=("cohort",),
        reviews={"cohort": SimpleNamespace(state=SimpleNamespace(workflow=workflow))},
        comparison=comparison,
    )
    steps = {key: pn.Column() for key in STEP_KEYS}
    navigator = StepNavigator(session, steps, intake)

    assert navigator.is_open("discovery")
    assert not navigator.is_open("review")
    navigator.show("review")
    assert not steps["review"].visible
    assert "Finish 3 · Candidates &amp; regions first." in navigator.locked_notice.object

    workflow.draft = SimpleNamespace(
        selected_regions=(SimpleNamespace(region_id="R1"),), partial_decisions=())
    navigator.render()
    assert navigator.is_open("review")
    assert steps["review"].visible
    assert not navigator.is_open("potential")

    comparison.stored = SimpleNamespace(statuses=())
    navigator.render()
    assert navigator.current == "potential"
    assert steps["potential"].visible
    assert "Comparison results" in navigator.header.object
    assert not navigator.is_open("save")

    # A new run retires the shown result, which closes step 5 again.
    comparison.stored = None
    navigator.render()
    assert navigator.current == "review"

    # A saved comparison opens step 5 without any reviewed cohort.
    intake.reviews = {}
    intake.membership_current = False
    navigator.show("source")
    comparison.stored = SimpleNamespace(statuses=())
    navigator.render()
    assert navigator.current == "potential"
    assert not navigator.is_open("review")


def test_multiple_mode_header_cancels_only_the_comparison_and_cohort_reviews(session, monkeypatch):
    app = build_app(session)
    intake, comparison, shell = app.comparison_intake, app.comparison, app.shell
    cancelled = []
    review = SimpleNamespace(
        state=SimpleNamespace(busy=True, workflow=SimpleNamespace(
            background=None, draft=None, cancel=lambda: cancelled.append("review"),
            status="final_fit: 1/2",
        )),
        close=lambda: None,
    )
    monkeypatch.setattr(comparison.state, "cancel", lambda: cancelled.append("comparison"))
    monkeypatch.setattr(session.workflow, "cancel", lambda: cancelled.append("single"))
    try:
        intake.reviews["cohort"] = review
        intake.mode.value = "multiple"
        assert "Final fitting: 50% (1/2)" in shell.status.object
        assert shell.cancel_button.visible
        assert not shell.cancel_button.disabled
        assert not shell.reset_button.visible
        shell.cancel_button.clicks += 1
        assert cancelled == ["comparison", "review"]
        review.state.busy = False
        shell.render()
        assert shell.cancel_button.disabled
        intake.mode.value = "single"
        assert shell.reset_button.visible
        shell.cancel_button.clicks += 1
        assert cancelled == ["comparison", "review", "single"]
    finally:
        intake.reviews.clear()
        intake.close()
        comparison.state.close()


def _publish(state):
    worker = state.workflow._worker
    if worker is not None:
        worker.join(20)
        assert not worker.is_alive()
    state.refresh(force=True)


def _rail(navigator):
    return {step["key"]: step for step in navigator.selector.steps}


def test_returning_to_single_mode_keeps_the_step_and_opens_the_current_cohort_review(session):
    app = build_app(session)
    intake, navigator, tabs, steps = app.comparison_intake, app.navigator, app.review_tabs, app.steps
    workflow = session.workflow
    workflow._state.records = (object(),)
    workflow._state.native_cohort_id = "cohort"
    try:
        navigator.render()
        # Applying a cohort still moves the view on by itself.
        assert navigator.current == "background"
        navigator.show("source")
        intake.mode.value = "multiple"
        assert tabs.active == 1
        assert navigator.current == "source"
        intake.mode.value = "single"
        # The switch back is not a finished step 1, and step 4 shows this cohort.
        assert navigator.current == "source"
        assert navigator.selector.value == "source"
        assert tabs.active == 0
        assert steps["review"][0].visible
        assert steps["review"][1].visible
    finally:
        intake.close()
        app.comparison.state.close()


def test_multiple_mode_header_says_when_membership_is_not_confirmed(session, tmp_path):
    first, second = tmp_path / "20260804" / "Au", tmp_path / "20260805" / "Au"
    for root in (first, second):
        write_spot(root)
    app = build_app(session)
    intake, shell = app.comparison_intake, app.shell
    try:
        intake.mode.value = "multiple"
        for root in (first, second):
            intake.folder.value = str(root)
            intake.add_button.clicks += 1
            _publish(intake.loader)
        keys = list(intake.items)
        assert len(keys) == 2
        assert "Comparison · membership not confirmed (2 selected)" in shell.session_info.object
        intake.item_checks[keys[1]].value = False
        intake.confirm_button.clicks += 1
        for review in intake.reviews.values():
            _publish(review.state)
        assert intake.membership_current
        assert "Comparison · 1 confirmed items" in shell.session_info.object
        # Re-checking an item retires the confirmation; the header must not keep it.
        intake.item_checks[keys[1]].value = True
        assert not intake.membership_current
        assert "Comparison · membership not confirmed (2 selected)" in shell.session_info.object
        assert "confirmed items" not in shell.session_info.object
    finally:
        intake.close()
        app.comparison.state.close()


def test_multiple_mode_header_cancel_stops_a_folder_load_and_its_queue(session, tmp_path):
    first, second = tmp_path / "20260804" / "Au", tmp_path / "20260805" / "Au"
    for root in (first, second):
        write_spot(root)
    app = build_app(session)
    intake, shell = app.comparison_intake, app.shell
    try:
        intake.mode.value = "multiple"
        assert shell.cancel_button.disabled
        intake.browser.value = [str(first), str(second)]
        intake.add_selected_button.clicks += 1
        # Only the folder intake runs, and the header offers Cancel for it.
        assert intake.intake_busy
        assert not intake.comparison.busy
        assert not intake.reviews
        assert "Load dataset folder" in shell.status.object
        assert not shell.cancel_button.disabled
        shell.cancel_button.clicks += 1
        _publish(intake.loader)
        assert not intake.intake_busy
        assert intake.items == {}
        assert intake.folders == set()
        assert "Folder loading cancelled; 1 queued folders were not added." in intake.notice.object
        assert shell.cancel_button.disabled
        assert "Load dataset folder" not in shell.status.object
    finally:
        intake.close()
        app.comparison.state.close()


def test_multiple_mode_step_five_is_stale_not_done_after_a_reviewed_plan_change(
    session, monkeypatch, tmp_path,
):
    request = ComparisonRequest("test", "profile", (_cohort(),))
    cohort = request.cohorts[0]
    status = ItemStatus(cohort.cohort_id, "cohort", "failed", ("fit_failed",))
    result = ComparisonRun(StoredComparison(request, (status,), {}, {}), ())
    monkeypatch.setattr(lifecycle, "run_comparison", lambda *a, **kw: result)
    digests = {cohort.cohort_id: cohort.plan_sha256}
    # The console must ask the intake for each cohort's current plan digest.
    monkeypatch.setattr(ComparisonIntake, "plan_digests", lambda _self: dict(digests))
    app = build_app(session)
    intake, comparison, navigator = app.comparison_intake, app.comparison, app.navigator
    try:
        intake.mode.value = "multiple"
        comparison.request_builder = lambda: request
        comparison.output.value = str(tmp_path / "out")
        comparison.form.submit()
        assert comparison.state.workflow.completion.wait(10)
        comparison.state.refresh()
        assert navigator.current == "potential"
        assert _rail(navigator)["potential"]["status"] == "done"
        done_note = _rail(navigator)["potential"]["note"]
        digests[cohort.cohort_id] = "b" * 64  # a confirmed model changed in step 4
        intake._notify()  # what a cohort review's published change calls
        assert comparison.results_stale
        assert 'role="alert"' in comparison.stale_banner.object
        assert navigator.is_open("potential")
        assert _rail(navigator)["potential"]["status"] == "open"
        assert _rail(navigator)["potential"]["note"] == "Current step · stale · fit again"
        assert _rail(navigator)["potential"]["note"] != done_note
        navigator.show("source")
        assert _rail(navigator)["potential"]["note"] == "Stale · fit again"
        digests[cohort.cohort_id] = cohort.plan_sha256  # the change was undone
        intake._notify()
        assert _rail(navigator)["potential"]["status"] == "done"
    finally:
        intake.close()
        comparison.state.close()


def test_step_footer_next_is_secondary_so_the_step_action_is_the_one_primary(session):
    app = build_app(session)
    assert app.navigator.next_button.color == "default"
