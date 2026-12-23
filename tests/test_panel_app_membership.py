"""Panel app membership."""

from __future__ import annotations

from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_panel.app import build_app
from sers_panel.sections.comparison_intake import ComparisonIntake
from test_multicohort_types import _cohort
from test_panel_qa_source import write_spot
from panel_app_fixtures import session, shell, _publish, _rail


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
