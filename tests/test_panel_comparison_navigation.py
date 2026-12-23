"""Panel comparison navigation."""

from __future__ import annotations

from types import SimpleNamespace
from datetime import datetime
from pathlib import Path
from threading import Event
import panel as pn
from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_panel.app import build_app
from sers_panel.sections import comparison as comparison_module
from sers_panel.sections.comparison import ComparisonSection
from sers_panel.state import SessionState
from test_multicohort_types import _cohort
from panel_comparison_fixtures import state, saved


def test_run_and_results_layouts_split_while_layout_keeps_both(state):
    reviews = pn.Column()
    section = ComparisonSection(state, model_reviews=reviews)
    run, results = section.run_layout(), section.results_layout()
    for item in (reviews, section.output, section.form.submit_button, section.run_reason,
                 section.cancel_button):
        assert item in run.objects
    for item in (section.notice, section.summary, section.cohort_table, section.window_summary,
                 section.window_details, section.record_card, section.references,
                 section.overview_controls, section.overview, section.detail_card, section.folder_plots):
        assert item in results.objects
    assert section.figure_tabs in results.select(pn.Tabs)
    assert section.window_note in section.window_details.objects
    assert section.drafts in section.record_card.objects
    assert section.metal in results.select(pn.widgets.Select)
    assert section.molecule in results.select(pn.widgets.Select)
    assert section.output not in results.select(pn.widgets.TextInput)
    assert section.figure_tabs not in run.select(pn.Tabs)
    assert [id(item) for item in section.layout().objects] == [
        id(section.load_path), id(section.load_button), id(run), id(results),
    ]


def test_default_output_folder_is_new_and_unique(state, monkeypatch, tmp_path):
    monkeypatch.setattr(comparison_module, "default_folder", lambda: str(tmp_path))
    base = tmp_path / "output" / "comparisons"
    now = datetime(2026, 10, 15, 9, 30, 5)
    first = Path(comparison_module.default_output_folder(now))
    assert first == base / "comparison-20261015-093005"
    assert not first.exists()
    first.mkdir(parents=True)
    second = Path(comparison_module.default_output_folder(now))
    assert second == base / "comparison-20261015-093005-2"
    assert not second.exists()
    prefilled = Path(ComparisonSection(state).output.value)
    assert prefilled.parent == base
    assert prefilled.name.startswith("comparison-")
    assert not prefilled.exists()


def test_multiple_mode_header_cancel_and_finished_run_open_step_five(monkeypatch, tmp_path):
    entered, cancelled = Event(), Event()
    request = ComparisonRequest("test", "profile", (_cohort(),))

    def run(req, output_root, *, cancel, **kwargs):
        Path(output_root).mkdir(parents=True)
        cancel.subscribe(cancelled.set)
        entered.set()
        assert cancelled.wait(10)
        status = ItemStatus(request.cohorts[0].cohort_id, "cohort", "cancelled", ("cancelled",))
        return ComparisonRun(StoredComparison(request, (status,), {}, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", run)
    monkeypatch.setattr(comparison_module, "default_folder", lambda: str(tmp_path))
    session = SessionState()
    app = build_app(session)
    intake, comparison, shell, navigator = (
        app.comparison_intake, app.comparison, app.shell, app.navigator,
    )
    try:
        intake.mode.value = "multiple"
        assert shell.cancel_button.disabled
        comparison.request_builder = lambda: request
        used = comparison.output.value
        comparison.form.submit()
        assert entered.wait(10)
        assert comparison.state.busy
        assert not shell.cancel_button.disabled
        assert not navigator.is_open("potential")
        shell.cancel_button.clicks += 1
        assert comparison.state.workflow.completion.wait(10)
        comparison.state.refresh()
        assert comparison.state.statuses[0].state == "cancelled"
        assert shell.cancel_button.disabled
        assert navigator.current == "potential"
        assert app.steps["potential"].visible
        assert comparison.output.value != used
        assert Path(comparison.output.value).parent == Path(used).parent
        assert not Path(comparison.output.value).exists()
    finally:
        intake.close()
        comparison.state.close()
        session.close()


def test_saved_comparison_loads_from_step_one_and_opens_step_five(saved, tmp_path):
    session = SessionState()
    app = build_app(session)
    intake, comparison, navigator = app.comparison_intake, app.comparison, app.navigator
    try:
        intake.mode.value = "multiple"
        assert comparison.load_path in app.steps["source"].objects
        comparison.load_path.value = str(tmp_path / "missing")
        comparison.load_button.clicks += 1
        assert navigator.current == "source"
        assert app.shell.error.visible
        assert 'role="alert"' in app.shell.error.object
        comparison.load_path.value = str(saved)
        comparison.load_button.clicks += 1
        assert not app.shell.error.visible
        assert navigator.current == "potential"
        assert app.steps["potential"].visible
        assert not navigator.is_open("review")
        assert "Comparison results" in navigator.header.object
        assert len(comparison.cohort_table.object.split("data-cohort-id=")) - 1 == 2
        # The loaded result is marked as a read-only saved view everywhere.
        assert comparison.state.saved and navigator.showing_saved
        assert saved.name in app.shell.session_info.object
        assert 'role="status"' in comparison.saved_banner.object
    finally:
        intake.close()
        comparison.state.close()
        session.close()


def test_rail_counts_cohorts_that_finished_each_per_cohort_step():
    session = SessionState()
    app = build_app(session)
    intake, navigator = app.comparison_intake, app.navigator
    region = SimpleNamespace(region_id="R1")

    def review(background, regions, decided):
        draft = None if regions is None else SimpleNamespace(
            selected_regions=regions,
            partial_decisions=tuple(SimpleNamespace(region_id=r.region_id) for r in decided),
        )
        return SimpleNamespace(state=SimpleNamespace(
            workflow=SimpleNamespace(background=background, draft=draft)))

    try:
        intake.mode.value = "multiple"
        intake.reviews = {
            "a": review(object(), (region,), (region,)),
            "b": review(object(), (region,), ()),
            "c": review(None, None, ()),
        }
        assert navigator.cohort_progress("background") == (2, 3)
        assert navigator.cohort_progress("discovery") == (2, 3)
        assert navigator.cohort_progress("review") == (1, 3)
        assert navigator.cohort_progress("potential") is None
    finally:
        intake.reviews = {}
        intake.close()
        app.comparison.state.close()
        session.close()
