"""Panel app modes."""

from __future__ import annotations

from types import SimpleNamespace
import panel as pn
from sers_panel.app import STEP_KEYS, StepNavigator, build_app
from panel_app_fixtures import session, shell, _same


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
