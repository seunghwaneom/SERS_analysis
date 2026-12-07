"""Independent comparison publication, replay, submitted forms and lazy figures."""

import base64
import re
import struct
from types import SimpleNamespace
from dataclasses import replace
from datetime import datetime
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from threading import Event

import panel as pn
import pytest

from sers_core import multicohort_workflow as lifecycle
from sers_core.comparison_plotting import build_dataset_comparison_figure, comparison_peak_options
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort_store import ComparisonStore, StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_panel import theme
from sers_panel.app import build_app
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections import comparison as comparison_module
from sers_panel.sections.comparison import ComparisonSection
from sers_panel.sections.comparison_intake import display_label
from sers_panel.state import SessionState
from test_comparison_plotting import _overview_fixture
from test_multicohort_types import _cohort, _projection, _reference_row, _request_fixture


@pytest.fixture
def state():
    state = ComparisonState()
    yield state
    state.close()


@pytest.fixture
def saved(tmp_path):
    request = _request_fixture()
    projection = _projection()
    request = replace(request, cohorts=(
        replace(request.cohorts[0], member_paths=projection.source_record_ids),
        request.cohorts[1],
    ), references=(
        replace(request.references[0], member_paths=("r3",)),
        request.references[1],
    ))
    store = ComparisonStore(tmp_path / "saved", request)
    store.write_cohort(projection)
    store.write_status(ItemStatus(
        request.cohorts[1].cohort_id, "cohort", "needs_analyst_decision", ("ambiguous",),
    ), draft={"saved_decision": None})
    store.write_references(request.references[0].reference_id, (_reference_row(record_id="r3"),))
    store.write_references(request.references[1].reference_id, ())
    return store.root


def test_worker_result_and_error_only_reach_view_after_poll(state, monkeypatch, tmp_path):
    request = ComparisonRequest("test", "profile", (_cohort(),))
    status = ItemStatus(request.cohorts[0].cohort_id, "cohort", "failed", ("fit_failed",))
    result = ComparisonRun(StoredComparison(request, (status,), {}, {}), ())
    monkeypatch.setattr(lifecycle, "run_comparison", lambda *a, **kw: result)
    section = ComparisonSection(state)
    state.run(request, str(tmp_path / "out"))
    assert state.workflow.completion.wait(10)
    assert state.stored is None
    assert state.busy
    assert section.cancel_button.disabled is False
    assert section.workers.disabled
    assert section.notice.object in section.run_reason.object
    state.refresh()
    assert state.stored is result.stored
    assert state.statuses == (status,)
    assert section.cancel_button.disabled
    assert not section.workers.disabled

    def fail(*args, **kwargs):
        raise ValueError("bad <source>")

    monkeypatch.setattr(lifecycle, "run_comparison", fail)
    state.run(request, str(tmp_path / "out2"))
    assert state.workflow.completion.wait(10)
    assert state.notice == ""
    state.refresh()
    assert "bad &lt;source&gt;" in section.notice.object


def test_stale_generation_cannot_replace_current_view(state, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    request = ComparisonRequest("old", "profile", (_cohort(),))

    def run(req, *args, **kwargs):
        if req.comparison_id == "old":
            entered.set()
            assert release.wait(10)
        return ComparisonRun(StoredComparison(req, (), {}, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", run)
    state.run(request, str(tmp_path / "old"))
    completed = state.workflow.completion
    assert entered.wait(10)
    try:
        new_request = replace(request, comparison_id="new")
        state.run(new_request, str(tmp_path / "new"))
        assert state.workflow.completion.wait(10)
        state.refresh()
        assert state.stored.request == new_request
    finally:
        release.set()
        assert completed.wait(10)
    assert not state.refresh()
    assert state.stored.request == new_request


def test_load_replays_without_fitting_and_leaves_current_workflow_alone(
    state, saved, monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not invoke a fitting runner")

    monkeypatch.setattr(lifecycle, "run_comparison", forbidden)
    section = ComparisonSection(state)
    section.load_path.value = str(saved)
    section.load_button.clicks += 1
    assert state.stored is not None
    assert not state.busy
    assert len(section.cohort_table.object.split("data-cohort-id=")) - 1 == 2
    assert 'data-reference-kind="ocv"' in section.references.object
    assert "0 V" not in section.references.object
    assert len(section.drafts) == 2
    download = section.drafts[1]
    assert isinstance(download, pn.widgets.FileDownload)
    assert callable(download.callback)
    assert download.callback().read() == b'{"saved_decision":null}'
    assert state.workflow.snapshot.result is None


def test_load_retires_late_worker_events(state, saved, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    request = ComparisonRequest("old", "profile", (_cohort(),))

    def run(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return ComparisonRun(StoredComparison(request, (), {}, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", run)
    state.run(request, str(tmp_path / "out"))
    old = state.workflow
    completed = old.completion
    assert entered.wait(10)
    try:
        state.load(str(saved))
    finally:
        release.set()
        assert completed.wait(10)
    assert not old.poll()
    assert not state.refresh()
    assert state.stored.request.comparison_id == "demo-D"


def test_run_builds_reviewed_request_and_uses_submitted_settings(state, monkeypatch, tmp_path):
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append((request, output)))
    request = _request_fixture()
    section = ComparisonSection(state, request_builder=lambda: request)
    section.output.value = str(tmp_path / "first")
    section.workers.value = 1
    section.form.submit()
    section.output.value = str(tmp_path / "edited")
    section.workers.value = 4
    submitted = section.form.value
    assert submitted is not None
    section._run(submitted)
    assert received == [(replace(request, workers=1), str(tmp_path / "first"))] * 2


def test_run_automatically_parallelizes_reviewed_cohorts(state, monkeypatch, tmp_path):
    from sers_core import multicohort

    monkeypatch.setattr(multicohort.os, "process_cpu_count", lambda: 8)
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append(request))
    request = _request_fixture()
    section = ComparisonSection(state, request_builder=lambda: request)
    section.output.value = str(tmp_path / "parallel")
    section.form.submit()
    assert received == [replace(request, workers=len(request.cohorts))]


@pytest.mark.parametrize("workers", [1, 3])
def test_older_core_keeps_existing_execution_settings(state, monkeypatch, tmp_path, workers):
    from sers_core import multicohort

    monkeypatch.delattr(multicohort, "comparison_worker_count")
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append((request, output)))
    request = replace(_request_fixture(), workers=workers)
    section = ComparisonSection(state, request_builder=lambda: request)
    section.output.value = str(tmp_path / "existing-policy")

    assert not section.workers.visible
    section.form.submit()
    assert len(received) == 1
    assert received[0][0] is request
    assert received[0][1] == section.output.value


def test_cancel_subscribes_before_trigger_and_finishes_on_poll(state, monkeypatch, tmp_path):
    entered, cancelled = Event(), Event()
    request = ComparisonRequest("test", "profile", (_cohort(),))

    def run(*args, cancel, **kwargs):
        cancel.subscribe(cancelled.set)
        entered.set()
        assert cancelled.wait(10)
        status = ItemStatus(request.cohorts[0].cohort_id, "cohort", "cancelled", ("cancelled",))
        return ComparisonRun(StoredComparison(request, (status,), {}, {}), ())

    monkeypatch.setattr(lifecycle, "run_comparison", run)
    section = ComparisonSection(state)
    state.run(request, str(tmp_path / "out"))
    assert entered.wait(10)
    section.cancel_button.clicks += 1
    assert state.workflow.completion.wait(10)
    assert state.busy
    state.refresh()
    assert state.statuses[0].state == "cancelled"
    assert not state.busy


def test_all_quantity_tabs_render_lazily_and_keep_metal_groups(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    assert section.metal.options == ["Au", "Ag", "no metal folder"]
    for index in range(4):
        section.figure_tabs.active = index
        assert len(_figures(section.figure_columns[index])) == 1
        assert all(len(column) == 0 for i, column in enumerate(section.figure_columns) if i != index)
    section.metal.value = "Ag"
    assert len(_figures(section.figure_columns[3])) == 1


def _figures(column):
    return [pane for pane in column.select(pn.pane.HTML)
            if 'data-comparison-figure="1"' in str(pane.object)]


def test_comparison_headings_use_the_shared_heading_class(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    for pane in (
        section.run_layout()[0], section.summary, section.cohort_table,
        section.references, section.window_summary,
    ):
        assert pane.object.startswith('<h3 class="sers-heading">')
        assert theme.component_css() in pane.stylesheets


def test_comparison_prose_uses_ui_face_and_keeps_draft_paths_monospace(state, saved):
    reason = ["<blocked>"]
    section = ComparisonSection(state, blocked_reason=lambda: reason[0])
    for pane in (section.run_reason, section.run_layout()[2], section.figure_columns[0][0]):
        assert isinstance(pane, pn.pane.HTML)
        assert not isinstance(pane, pn.pane.Str)
        assert theme.PROSE_WRAP_CSS in pane.stylesheets
        assert theme.component_css() in pane.stylesheets
    assert section.run_reason.object == theme.prose_html(reason[0])
    reason[0] = ""
    section.render()
    assert section.run_reason.object == ""
    state.load(str(saved))
    assert isinstance(section.drafts[0], pn.pane.Str)


def test_comparison_figure_tabs_wrap_only_below_the_shared_breakpoint(state):
    section = ComparisonSection(state)
    css = comparison_module.FIGURE_TABS_WRAP_CSS
    assert css in section.figure_tabs.stylesheets
    assert f"@media (max-width: {theme.NARROW_BREAKPOINT_PX - 1}px)" in css
    assert ":host(.bk-above) .bk-headers-wrapper" in css
    assert "flex-wrap: wrap" in css
    assert "white-space: normal" in css
    assert section.figure_tabs.active == 0
    assert len(section.figure_tabs) == 4
    assert section.molecule in section.figure_tabs[3].select(pn.widgets.Select)


def test_failed_load_preserves_published_store(state, saved, tmp_path):
    section = ComparisonSection(state)
    state.load(str(saved))
    stored = state.stored
    section.load_path.value = str(tmp_path / "missing")
    section.load_button.clicks += 1
    assert state.stored is stored
    assert 'role="alert"' in section.notice.object


def test_building_state_does_not_start_polling_without_document(state):
    state.start_polling()
    assert state._periodic is None


class _WindowAttributes(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.items = {}
        self.policy = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "data-window-policy" in values:
            self.policy = values["data-window-policy"]
        if "data-window-item-id" in values:
            self.items[values["data-window-item-id"]] = values


def test_legacy_store_is_never_relabelled_as_shared_window(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    rendered = _WindowAttributes(section.window_note.object)
    assert rendered.policy == "cohort_selected_region"
    assert rendered.items == {}


def test_new_store_displays_actual_common_bounds_from_immutable_audit(state, tmp_path):
    from test_multicohort_store import _shared_store

    store = _shared_store(tmp_path)
    section = ComparisonSection(state)
    state.load(str(store.root))
    rendered = _WindowAttributes(section.window_note.object)
    assert rendered.policy == "molecule_selected_region_intersection"
    assert set(rendered.items) == {"first", "second"}
    for item in rendered.items.values():
        assert float(item["data-common-lower"]) == 2220.0
        assert float(item["data-common-upper"]) == 2270.0
    assert state.stored is not None
    assert state.stored.comparison_windows["first"]["contributors"] == ("first", "second")


def test_unavailable_intersection_and_reference_remain_explicit(state):
    from types import MappingProxyType

    request = _request_fixture()
    reference = replace(_reference_row(), c_cm1=None, c_se_cm1=None, a=None, a_se=None,
                        reason="unsupported_native_coverage")
    audit = MappingProxyType({
        "molecule": "BN EG", "common_bounds_cm1": None, "unavailable_reason": "empty_intersection",
        "contributors": ("resolved",), "excluded_items": (
            MappingProxyType({"item_id": "blocked", "state": "needs_analyst_decision",
                              "reason": "needs_analyst_decision"}),
        ),
    })
    state.request = request
    state.stored = StoredComparison(request, (), {}, {"ref-bn-ocv": (reference,)},
                                    MappingProxyType({"ref-bn-ocv": audit}))
    section = ComparisonSection(state)
    rendered = _WindowAttributes(section.window_note.object)
    assert rendered.items["ref-bn-ocv"]["data-unavailable-reason"] == "empty_intersection"
    assert "data-common-lower" not in rendered.items["ref-bn-ocv"]
    assert "unsupported_native_coverage" in section.references.object
    assert "blocked" in section.window_note.object
    assert "needs_analyst_decision" in section.window_note.object


class _TableText(HTMLParser):
    """Text a reader sees inside tables, and the title attributes kept for tracing."""

    def __init__(self, html):
        super().__init__()
        self.depth, self.text, self.titles = 0, [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.depth += tag == "table"
        title = dict(attrs).get("title")
        if title is not None:
            self.titles.append(title)

    def handle_endtag(self, tag):
        self.depth -= tag == "table"

    def handle_data(self, data):
        if self.depth:
            self.text.append(data)

    @property
    def visible(self):
        return " ".join(self.text)


def test_results_tables_show_friendly_labels_and_keep_raw_ids_traceable(state):
    from types import MappingProxyType

    shown, held = "0123456789abcdef", "fedcba9876543210"
    cohort = _cohort(cohort_id=f"20260804|Au|BN EG|{shown}")
    blocked = _cohort(cohort_id=f"20260805|Au|BN EG|{held}", date="20260805",
                      member_paths=("SPOTB1/bn -0.1V.asc",))
    request = ComparisonRequest("panel-test", "profile", (cohort, blocked))
    audit = MappingProxyType({
        "molecule": "BN EG", "common_bounds_cm1": (2220.0, 2270.0), "unavailable_reason": None,
        "contributors": (cohort.cohort_id,), "excluded_items": (
            MappingProxyType({"item_id": blocked.cohort_id, "state": "needs_analyst_decision",
                              "reason": "needs_analyst_decision"}),
        ),
    })
    state.request = request
    state.stored = StoredComparison(request, (), {}, {},
                                    MappingProxyType({cohort.cohort_id: audit}))
    section = ComparisonSection(state)
    table = _TableText(section.cohort_table.object)
    window = _TableText(section.window_note.object)
    for rendered in (table, window):
        assert display_label(cohort) in rendered.visible
        assert display_label(blocked) in rendered.visible
        assert shown not in rendered.visible
        assert held not in rendered.visible
        assert cohort.cohort_id in rendered.titles
        assert blocked.cohort_id in rendered.titles
    # Machine-readable ids are unchanged.
    assert f'data-cohort-id="{escape(cohort.cohort_id, quote=True)}"' in section.cohort_table.object
    assert set(_WindowAttributes(section.window_note.object).items) == {cohort.cohort_id}


def test_legacy_saved_ids_render_with_friendly_labels(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    request = state.stored.request
    table = _TableText(section.cohort_table.object)
    for entry in request.cohorts:
        assert entry.cohort_id.endswith("|NO_SERIES_FOLDER")
        assert display_label(entry) in table.visible
        assert entry.cohort_id not in table.visible
        assert entry.cohort_id in table.titles
    reference = request.references[0]
    assert display_label(reference) in section.references.object
    assert f'title="{escape(reference.reference_id, quote=True)}"' in section.references.object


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


class _NoThread:
    """A worker thread the platform refuses to start."""

    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        raise RuntimeError("can't start new thread")


def _forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A refused run must not reach the fitting runner")

    monkeypatch.setattr(lifecycle, "run_comparison", forbidden)


def _shown(state):
    return state.stored, state.request, state.root, state.workflow


def test_existing_output_refusal_keeps_the_shown_result_and_path(state, saved, monkeypatch, tmp_path):
    _forbid_fitting(monkeypatch)
    request = ComparisonRequest("test", "profile", (_cohort(),))
    section = ComparisonSection(state, request_builder=lambda: request)
    state.load(str(saved))
    shown = _shown(state)
    empty = tmp_path / "empty"
    empty.mkdir()
    for folder in (saved, empty):
        with pytest.raises(ValueError, match=re.escape(str(folder))):
            state.run(request, str(folder))
        section.output.value = str(folder)
        section.form.submit()
        assert all(now is before for now, before in zip(_shown(state), shown, strict=True))
        assert not state.busy
        assert section.output.value == str(folder)
        assert 'role="alert"' in section.notice.object
        assert escape(str(folder)) in section.notice.object
        assert len(section.cohort_table.object.split("data-cohort-id=")) - 1 == 2


def test_failed_workflow_start_restores_the_shown_result(state, saved, monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle, "Thread", _NoThread)
    state.load(str(saved))
    shown = _shown(state)
    with pytest.raises(RuntimeError, match="can't start"):
        state.run(ComparisonRequest("test", "profile", (_cohort(),)), str(tmp_path / "new"))
    assert all(now is before for now, before in zip(_shown(state), shown, strict=True))
    assert not state.busy
    assert state.statuses == shown[0].statuses


def test_worker_refusal_keeps_the_analysts_output_path(state, monkeypatch, tmp_path):
    def refuse(req, output_root, **kwargs):
        # Another writer took the folder after the preflight.
        Path(output_root).mkdir()
        raise FileExistsError(f"[WinError 183] {output_root}")

    monkeypatch.setattr(lifecycle, "run_comparison", refuse)
    request = ComparisonRequest("test", "profile", (_cohort(),))
    section = ComparisonSection(state, request_builder=lambda: request)
    folder = str(tmp_path / "taken")
    section.output.value = folder
    section.form.submit()
    assert state.workflow.completion.wait(10)
    state.refresh()
    assert not state.busy
    assert "FileExistsError" in section.notice.object
    assert section.output.value == folder


def test_existing_output_refusal_keeps_step_five_open(saved, monkeypatch):
    _forbid_fitting(monkeypatch)
    request = ComparisonRequest("test", "profile", (_cohort(),))
    session = SessionState()
    app = build_app(session)
    intake, comparison, navigator = app.comparison_intake, app.comparison, app.navigator
    try:
        intake.mode.value = "multiple"
        comparison.load_path.value = str(saved)
        comparison.load_button.clicks += 1
        stored = comparison.state.stored
        assert navigator.current == "potential"
        comparison.request_builder = lambda: request
        comparison.output.value = str(saved)
        comparison.form.submit()
        assert comparison.state.stored is stored
        assert navigator.is_open("potential")
        assert app.shell.error.visible
        assert escape(str(saved)) in app.shell.error.object
        assert comparison.output.value == str(saved)
    finally:
        intake.close()
        comparison.state.close()
        session.close()


def test_run_results_are_marked_stale_after_a_reviewed_plan_change(state, saved, monkeypatch, tmp_path):
    request = ComparisonRequest("test", "profile", (_cohort(),))
    cohort = request.cohorts[0]
    status = ItemStatus(cohort.cohort_id, "cohort", "failed", ("fit_failed",))
    result = ComparisonRun(StoredComparison(request, (status,), {}, {}), ())
    monkeypatch.setattr(lifecycle, "run_comparison", lambda *a, **kw: result)
    digests = {cohort.cohort_id: cohort.plan_sha256}
    section = ComparisonSection(state, request_builder=lambda: request,
                                current_plan_digests=lambda: dict(digests))
    assert section.stale_banner in section.results_layout().objects
    section.output.value = str(tmp_path / "out")
    section.form.submit()
    assert state.workflow.completion.wait(10)
    state.refresh()
    assert state.stored is result.stored
    assert not section.results_stale
    assert section.stale_banner.object == ""
    digests[cohort.cohort_id] = "b" * 64  # a changed model, region or setting
    section.render()
    assert section.results_stale
    assert 'role="alert"' in section.stale_banner.object
    assert escape(display_label(cohort)) in section.stale_banner.object
    digests[cohort.cohort_id] = None  # the reviewed plan no longer resolves
    section.render()
    assert section.results_stale
    # A saved load is never stale-marked, even though its cohort's plan differs.
    digests[cohort.cohort_id] = "c" * 64
    state.load(str(saved))
    assert state.stored.request.cohorts[0].cohort_id == cohort.cohort_id
    assert not section.results_stale
    assert section.stale_banner.object == ""


class _Attributes(HTMLParser):
    """Start-tag attributes of every element carrying ``key``, in document order."""

    def __init__(self, html, key):
        super().__init__()
        self.key, self.found = key, []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if self.key in values:
            self.found.append(values)


def _caption(column):
    """The scope caption shown with a rendered figure."""
    panes = [pane for pane in column.select(pn.pane.HTML) if "data-figure-scope" in str(pane.object)]
    assert len(panes) == 1
    return _Attributes(panes[0].object, "data-figure-scope").found[0]


def test_results_come_before_folded_audit_and_counts_match_the_store(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    results = section.results_layout()
    assert [id(item) for item in results.objects] == [id(item) for item in (
        section.saved_banner, section.stale_banner, section.notice, section.summary,
        section.overview_controls, section.overview, section.response_card,
        section.cn_local.card,
        section.detail_card, section.named_peak_card,
        section.cohort_table, section.references,
        section.window_summary, section.window_details, section.record_card,
        section.folder_plots,
    )]
    # The overview is the open result surface; the per-metal views, the named-peak
    # figure and the single-folder plots stay present but folded below it.
    assert not section.response_card.collapsed
    assert section.detail_card.collapsed and section.named_peak_card.collapsed
    assert section.folder_plots.collapsed
    assert [id(item) for item in section.detail_card.objects] == [id(section.view_controls), id(section.figure_tabs)]
    # Long audit content stays present, folded, and the banner stays on top.
    assert section.window_details.collapsed and section.record_card.collapsed
    assert [id(item) for item in section.window_details.objects] == [id(section.window_note)]
    assert [id(item) for item in section.record_card.objects] == [id(section.full_record), id(section.drafts)]
    assert len(section.drafts) == 2
    assert 'role="status"' in section.saved_banner.object
    stored = state.stored
    counts, = _Attributes(section.summary.object, "data-shown").found
    shown = sum(entry.cohort_id in stored.cohorts for entry in stored.request.cohorts)
    assert (int(counts["data-shown"]), int(counts["data-not-shown"]), int(counts["data-reference-rows"])) == (
        shown, len(stored.request.cohorts) - shown, sum(len(rows) for rows in stored.references.values()),
    ) == (1, 1, 1)


def test_common_window_summary_is_per_molecule_with_exact_bounds_and_ids_folded(state):
    from types import MappingProxyType

    first = _cohort(cohort_id="20260804|Au|BN EG|0123456789abcdef")
    second = _cohort(cohort_id="20260806|Au|BN EG|fedcba9876543210", date="20260806",
                     member_paths=("SPOTC1/bn -0.1V.asc",))
    blocked = _cohort(cohort_id="20260805|Au|BN EG|00112233aabbccdd", date="20260805",
                      member_paths=("SPOTB1/bn -0.1V.asc",))
    lower, upper = 2220.123456789, 2270.5
    audit = MappingProxyType({
        "molecule": "BN EG", "common_bounds_cm1": (lower, upper), "unavailable_reason": None,
        "contributors": (first.cohort_id, second.cohort_id), "excluded_items": (
            MappingProxyType({"item_id": blocked.cohort_id, "state": "needs_analyst_decision",
                              "reason": "needs_analyst_decision"}),
        ),
    })
    request = ComparisonRequest("panel-test", "profile", (first, second, blocked))
    state.request = request
    state.stored = StoredComparison(request, (), {}, {}, MappingProxyType({
        first.cohort_id: audit, second.cohort_id: audit,
    }))
    section = ComparisonSection(state)
    row, = _Attributes(section.window_summary.object, "data-molecule").found
    assert (row["data-molecule"], row["data-participant-count"], row["data-excluded-count"]) == ("BN EG", "2", "1")
    # The summary shows the stored bounds at full precision and carries no item ids.
    assert str(lower) in _TableText(section.window_summary.object).visible
    detail = _TableText(section.window_note.object)
    for item in (first, second, blocked):
        assert item.cohort_id not in section.window_summary.object
        assert any(item.cohort_id in title for title in detail.titles)
    assert {float(item["data-common-lower"]) for item in
            _WindowAttributes(section.window_note.object).items.values()} == {lower}
    assert str(lower) in section.full_record.object


def test_molecule_choice_is_scoped_to_side_by_side_and_never_changes_membership(state, saved):
    section = ComparisonSection(state)
    state.load(str(saved))
    stored = state.stored
    assert section.metal in section.view_controls.select(pn.widgets.Select)
    assert section.molecule not in section.view_controls.select(pn.widgets.Select)
    assert section.molecule in section.figure_tabs[3].select(pn.widgets.Select)
    assert all(section.molecule not in section.figure_tabs[index].select(pn.widgets.Select)
               for index in range(3))
    quantities = []
    for index in range(3):
        section.figure_tabs.active = index
        caption = _caption(section.figure_columns[index])
        assert (caption["data-figure-scope"], caption["data-metal"]) == ("all-molecules", section.metal.value)
        quantities.append(caption["data-quantity"])
    # C and the model centre stay separately labelled quantities.
    assert len(set(quantities)) == 3
    records = (section.summary.object, section.cohort_table.object, section.window_summary.object,
               section.window_note.object, section.full_record.object)
    section.figure_tabs.active = 3
    assert len(section.molecule.options) == 2
    for molecule in section.molecule.options:
        section.molecule.value = molecule
        caption = _caption(section.figure_columns[3])
        assert (caption["data-figure-scope"], caption["data-molecule"]) == ("selected-molecule", molecule)
        assert state.stored is stored
        assert (section.summary.object, section.cohort_table.object, section.window_summary.object,
                section.window_note.object, section.full_record.object) == records
    section.figure_tabs.active = 0
    assert _caption(section.figure_columns[0])["data-figure-scope"] == "all-molecules"


def test_missing_references_are_stated_instead_of_left_blank(state):
    request = ComparisonRequest("test", "profile", (_cohort(),))
    state.request = request
    state.stored = StoredComparison(request, (), {}, {})
    section = ComparisonSection(state)
    assert section.figure_tabs.active == 0
    assert _caption(section.figure_columns[0])["data-reference-rows"] == "0"
    marker, = _Attributes(section.references.object, "data-reference-rows").found
    assert marker["data-reference-rows"] == "0"
    assert "<li" not in section.references.object
    counts, = _Attributes(section.summary.object, "data-shown").found
    assert (counts["data-shown"], counts["data-not-shown"], counts["data-reference-rows"]) == ("0", "1", "0")


def _overview_section(state, count=3):
    """A section over synthetic stored fits only: no runner, no refit, no disk."""
    comparison, results = _overview_fixture(count)
    state.request, state.stored = comparison.request, comparison
    return ComparisonSection(state), comparison, results


def _overview_pane(section, marker):
    """The one overview pane carrying ``marker``."""
    panes = [pane for pane in section.overview.select()
        if isinstance(pane, (pn.pane.HTML, comparison_module.ResponsiveOverview))
             and marker in str(pane.object)]
    assert len(panes) == 1, marker
    return panes[0].object


def _overview_caption(section):
    return _Attributes(_overview_pane(section, "data-overview-caption"), "data-overview-caption").found[0]


def _overview_spy(monkeypatch):
    """Record every overview draw while still drawing it for real; forbid any worker."""
    calls = []
    real = comparison_module.build_dataset_comparison_panel

    def spy(comparison, folder_results, panel, **kwargs):
        assert kwargs["caption"] == "brief" and kwargs["tick_pt"] == 10.8
        # One completed redraw consists of the three currently displayed panels.
        if panel == "spectrum":
            calls.append((comparison, dict(folder_results),
                          {k: v for k, v in kwargs.items()
                           if k not in ("width_in", "height_in", "caption", "tick_pt")}))
        return real(comparison, folder_results, panel, **kwargs)

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", spy)
    monkeypatch.setattr(lifecycle, "run_comparison",
                        lambda *args, **kwargs: pytest.fail("display choices must never start a worker"))
    return calls


def test_overview_is_the_default_surface_with_every_dataset_and_all_local_components(state, monkeypatch):
    calls = _overview_spy(monkeypatch)
    section, comparison, results = _overview_section(state)
    objects = [id(item) for item in section.results_layout().objects]
    assert objects.index(id(section.summary)) < objects.index(id(section.overview_controls)) \
        < objects.index(id(section.overview)) < objects.index(id(section.detail_card)) \
        < objects.index(id(section.cohort_table)) < objects.index(id(section.folder_plots)) == len(objects) - 1
    assert section.detail_card.collapsed and section.named_peak_card.collapsed and section.folder_plots.collapsed
    assert section.figure_tabs in section.detail_card.select(pn.Tabs)
    assert section.view_controls in section.detail_card.objects
    # Three metal folder groups gate the per-metal figure; the overview shows every dataset.
    assert len(section.metal.options) == 3
    assert section.overview_controls.visible and section.peak_card.collapsed
    assert not section.dataset_checks.inline and not section.reference_checks.inline
    assert list(section.dataset_checks.options.values()) == list(section.dataset_checks.value) \
        == ["dataset-0", "dataset-1", "dataset-2"]
    assert section.reference_checks.visible is False and section.reference_checks.value == []
    assert 'data-overview-references="0"' in section.reference_note.object
    assert set(section.peak_selects) == set(results)
    options = comparison_peak_options(comparison, results)
    for cohort_id, select in section.peak_selects.items():
        assert select.value is None
        assert list(select.options.values()) == [None, *[key for key, _label in options[cohort_id]]]
    assert len(calls) == 1 and calls[0][0] is comparison and calls[0][1] == results
    assert calls[0][2] == {"visible_cohort_ids": ("dataset-0", "dataset-1", "dataset-2"),
                           "selected_peaks": {}, "visible_reference_ids": (), "show_spots": False,
                           "baseline_cohort_id": None, "baseline_peak": None,
                           "voltage_domain": (0.0, 2.0)}
    caption = _overview_caption(section)
    assert (caption["data-visible"], caption["data-total"], caption["data-references"]) == ("3", "3", "0")
    assert 'data-overview-figure="1"' in _overview_pane(section, "data-overview-figure")
    # Every withheld series reason reaches the page, keyed to its dataset and panel.
    _figure, rows = build_dataset_comparison_figure(comparison, results)
    expected = {(row["cohort"], row["panel"], row["reason"]) for row in rows if row["kind"] == "unavailable"}
    found = _Attributes(_overview_pane(section, "data-overview-reasons"), "data-reason").found
    assert {(item["data-cohort-id"], item["data-panel"], item["data-reason"]) for item in found} == expected


def test_overview_choices_change_only_the_display_and_survive_an_ordinary_refresh(state, monkeypatch):
    calls = _overview_spy(monkeypatch)
    section, comparison, _results = _overview_section(state)
    untouched = (section.summary.object, section.cohort_table.object, section.metal.value,
                 section.figure_tabs.active)
    select = section.peak_selects["dataset-1"]
    key = list(select.options.values())[1]
    select.value = key
    assert len(calls) == 2 and calls[-1][2]["selected_peaks"] == {"dataset-1": key}
    assert calls[-1][2]["visible_cohort_ids"] == ("dataset-0", "dataset-1", "dataset-2")
    # Hiding a dataset keeps its choice; the redraw never reselects it.
    section.dataset_checks.value = ["dataset-2", "dataset-0"]
    assert len(calls) == 3 and calls[-1][2]["visible_cohort_ids"] == ("dataset-0", "dataset-2")
    assert select.value == key and calls[-1][2]["selected_peaks"] == {"dataset-1": key}
    assert _overview_caption(section)["data-visible"] == "2"
    # Explicit empty is a choice, not a fallback to all.
    section.dataset_checks.value = []
    assert len(calls) == 4 and calls[-1][2]["visible_cohort_ids"] == ()
    assert _overview_caption(section)["data-visible"] == "0"
    assert 'data-overview-figure="1"' in _overview_pane(section, "data-overview-figure")
    # An ordinary refresh keeps every widget and choice and draws nothing again.
    section.render()
    assert len(calls) == 4
    assert section.dataset_checks.value == [] and section.peak_selects["dataset-1"] is select
    assert select.value == key
    section.dataset_checks.value = ["dataset-0", "dataset-1", "dataset-2"]
    assert len(calls) == 4  # This exact evidence was already drawn before hiding datasets.
    assert section._selected_overview_peaks() == {"dataset-1": key}
    assert _overview_caption(section)["data-visible"] == "3"
    section.dataset_checks.value = []
    assert state.stored is comparison and not state.busy
    assert (section.summary.object, section.cohort_table.object, section.metal.value,
            section.figure_tabs.active) == untouched
    # A genuinely new comparison resets to every dataset and all local components.
    other, _other_results = _overview_fixture(2)
    state.request, state.stored = other.request, other
    section.render()
    assert calls[-1][0] is other
    assert section.dataset_checks.value == ["dataset-0", "dataset-1"]
    assert set(section.peak_selects) == {"dataset-0", "dataset-1"}
    assert all(item.value is None for item in section.peak_selects.values())


def test_reference_visibility_is_independent_and_missing_stored_evidence_is_readable(
    state, saved, monkeypatch,
):
    calls = _overview_spy(monkeypatch)
    section = ComparisonSection(state)
    assert section.overview_controls.visible is False and calls == []
    assert [pane for pane in section.overview.select(pn.pane.HTML)
            if "data-overview-figure" in str(pane.object)] == []
    state.load(str(saved))
    stored = state.stored
    cohorts = [entry.cohort_id for entry in stored.request.cohorts]
    references = [entry.reference_id for entry in stored.request.references]
    assert section.overview_controls.visible and section.reference_checks.visible
    assert list(section.reference_checks.options.values()) == list(section.reference_checks.value) == references
    assert calls[-1][2] == {"visible_cohort_ids": tuple(cohorts), "selected_peaks": {},
                            "visible_reference_ids": tuple(references), "show_spots": False,
                            "baseline_cohort_id": None, "baseline_peak": None,
                            "voltage_domain": None}
    caption = _overview_caption(section)
    assert (caption["data-visible"], caption["data-total"], caption["data-references"],
            caption["data-reference-rows"]) == ("2", "2", "2", "1")
    section.reference_checks.value = [references[1]]
    assert calls[-1][2]["visible_reference_ids"] == (references[1],)
    assert calls[-1][2]["visible_cohort_ids"] == tuple(cohorts)
    assert _overview_caption(section)["data-reference-rows"] == "0"
    section.dataset_checks.value = [cohorts[0]]
    assert calls[-1][2]["visible_cohort_ids"] == (cohorts[0],)
    assert calls[-1][2]["visible_reference_ids"] == (references[1],)
    # Without stored fitted centres there is no empty control: each dataset says why.
    assert section.peak_selects == {}
    notes = _Attributes("".join(str(pane.object) for pane in section.peak_controls.objects),
                        "data-peak-control").found
    assert [note["data-cohort-id"] for note in notes] == cohorts
    assert all(note["data-peak-control"] == "unavailable" for note in notes)
    reasons = _Attributes(_overview_pane(section, "data-overview-reasons"), "data-reason").found
    assert any(item["data-cohort-id"] == cohorts[0] and item["data-reason"].startswith("unpaired:")
               for item in reasons)
    assert any(item["data-cohort-id"] == references[1]
               and item["data-reason"].startswith("missing_reference_rows") for item in reasons)


def test_overview_cache_tracks_published_results_full_peak_identity_and_language(state, monkeypatch):
    from sers_core.ui_text import language, set_language

    calls = _overview_spy(monkeypatch)
    section, comparison, results = _overview_section(state)
    published = dict(results)
    monkeypatch.setattr(ComparisonState, "folder_results", property(lambda _self: dict(published)))
    select = section.peak_selects["dataset-1"]
    key = list(select.options.values())[1]
    select.value = key
    section.dataset_checks.value = ["dataset-0"]
    before = len(calls)
    section.render()
    assert len(calls) == before
    # Replacing a published result redraws without resetting visibility or local choice.
    published["dataset-0"] = replace(published["dataset-0"])
    section.render()
    assert len(calls) == before + 1
    assert section.dataset_checks.value == ["dataset-0"]
    assert section.peak_selects["dataset-1"].value == key
    original_language = language()
    try:
        set_language("ko" if original_language == "en" else "en")
        section.render()
        assert len(calls) == before + 2
        assert calls[-1][2]["selected_peaks"] == {"dataset-1": key}
    finally:
        set_language(original_language)
    assert state.stored is comparison


def test_stale_local_peak_is_preserved_and_explained_instead_of_selecting_all(state, monkeypatch):
    section, comparison, results = _overview_section(state)
    select = section.peak_selects["dataset-1"]
    key = list(select.options.values())[1]
    select.value = key
    options = comparison_peak_options(comparison, results)
    # The stored option list changed while this same comparison remains displayed.
    options["dataset-1"] = ((("region", "other-candidate", "other-component"), "Other stored peak"),)
    monkeypatch.setattr(comparison_module, "comparison_peak_options", lambda *_args: options)
    section.render()
    assert section.peak_selects["dataset-1"].value == key
    assert key in section.peak_selects["dataset-1"].options.values()
    assert section._overview_key[5] == (("dataset-1", key),)
    options["dataset-1"] = ()
    section.render()
    assert section.peak_selects["dataset-1"].value == key
    assert section._overview_key[5] == (("dataset-1", key),)


def test_overview_cards_render_only_the_requested_width_profiles(state, monkeypatch):
    calls = []
    real = comparison_module.build_dataset_comparison_panel

    def spy(comparison, results, panel, **kwargs):
        calls.append((panel, kwargs))
        return real(comparison, results, panel, **kwargs)

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", spy)
    section, _comparison, _results = _overview_section(state)
    html = _overview_pane(section, "data-overview-figure")
    assert [item["data-overview-panel"] for item in _Attributes(html, "data-overview-panel").found] \
        == ["position", "shift", "spectrum"]
    assert "min-width" not in html and "overflow-x:auto" not in html
    assert "<picture" not in html and "<source " not in html
    profiles = comparison_module.OVERVIEW_PROFILE_WIDTHS
    assert html.count("<img ") == 3
    assert 'grid-column:1 / -1' in html
    assert "repeat(auto-fit, minmax(min(440px, 100%), 1fr))" in comparison_module.OVERVIEW_GRID_CSS
    assert "repeat(2, minmax(0, 1fr))" in comparison_module.OVERVIEW_GRID_CSS
    assert [(panel, options["width_in"]) for panel, options in calls] == [
        (panel, width) for panel in ("position", "shift", "spectrum")
        for width in (profiles[0] / 80,)
    ]
    assert all(options["show_spots"] is False for _panel, options in calls)
    assert all(options["caption"] == "brief" and options["tick_pt"] == 10.8
               for _panel, options in calls)
    images = _Attributes(html, "data-overview-width").found
    assert [int(image["data-overview-width"]) for image in images] == [profiles[0]] * 3
    for image in images:
        png = base64.b64decode(image["src"].split(",", 1)[1])
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">I", png[16:20])[0] == round(
            int(image["data-overview-width"]) / 80 * comparison_module.OVERVIEW_DPI)
    css = comparison_module.OVERVIEW_GRID_CSS
    assert "container: sers-overview-card / inline-size" in css
    assert "display:none" not in css
    # A browser width update draws only changed bins; returning reuses exact PNGs.
    section.overview_picture.widths = {"position": 962, "shift": 962, "spectrum": 442}
    assert [(panel, options["width_in"]) for panel, options in calls[-3:]] == [
        ("position", 962 / 80), ("shift", 962 / 80), ("spectrum", 442 / 80)]
    section.overview_picture.widths = {"position": 844, "shift": 962, "spectrum": 442}
    assert len(calls) == 7 and calls[-1][0] == "position"
    section.overview_picture.widths = {}
    assert len(calls) == 7 and section.overview_picture.object == html
    # Definitions precede their images; there is one native method fold, closed by default.
    for panel in ("position", "shift", "spectrum"):
        card = html.split(f'data-overview-panel="{panel}"', 1)[1].split("</section>", 1)[0]
        assert card.index(f'data-overview-definition="{panel}"') < card.index("<img ")
    methods, = _Attributes(_overview_pane(section, "data-overview-caption"), "data-overview-methods").found
    assert "open" not in methods
    reasons = _overview_pane(section, "data-overview-reasons")
    if '<details' in reasons:
        assert "open" in _Attributes(reasons, "data-overview-reasons").found[0]
    assert len(section.overview.select(pn.widgets.FileDownload)) == 1


def test_overview_ladder_tick_minimum_and_transitions_include_grid_reflow():
    profiles = comparison_module.OVERVIEW_PROFILE_WIDTHS

    def ticks(card_width):
        lower = max(lower for lower in profiles if lower <= card_width)
        return comparison_module.OVERVIEW_TICK_PT * card_width / (72 * lower / 80)

    # Astra's supported card range, including both sides of every profile boundary.
    for width in range(300, 1093):
        assert 12 - 1e-12 <= ticks(width) <= 13.68 + 1e-12
    for lower in profiles[1:]:
        before, after = ticks(lower - 1), ticks(lower + 1)
        assert abs(before - after) / min(before, after) <= 0.15
    # 1059/1060/1061 viewport estimates from the existing chrome/grid geometry.
    # A reflow may skip profiles; the same size-change criterion still applies.
    for before, after in ((711, 712), (712, 348.5), (712, 713)):
        assert abs(ticks(before) - ticks(after)) / min(ticks(before), ticks(after)) <= 0.15


@pytest.fixture
def markup_renderer(monkeypatch):
    """Cheap images for markup/cache tests only; scientific tests above draw real panels."""
    from matplotlib.figure import Figure

    calls = []

    def draw(_stored, _results, panel, **options):
        calls.append((panel, options))
        return Figure(figsize=(options["width_in"], 0.1)), []

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", draw)
    return calls


def test_overview_profile_settings_invalidate_existing_cache(state, monkeypatch, markup_renderer):
    section, _comparison, _results = _overview_section(state, count=1)
    assert len(markup_renderer) == 3
    section.render()
    assert len(markup_renderer) == 3
    for name, value in (
        ("OVERVIEW_PROFILE_WIDTHS", (*comparison_module.OVERVIEW_PROFILE_WIDTHS, 1096)),
        ("OVERVIEW_TICK_PT", 11.0), ("OVERVIEW_CAPTION", "full"),
        ("OVERVIEW_DPI", 100), ("OVERVIEW_HEIGHT_IN", 4.6),
    ):
        before = len(markup_renderer)
        monkeypatch.setattr(comparison_module, name, value)
        section.render()
        assert len(markup_renderer) == before + 3
        section.render()
        assert len(markup_renderer) == before + 3
    # One visible Shift remains a half card on the wide grid, with the same ladder.
    html = _overview_pane(section, "data-overview-figure")
    shift = html.split('data-overview-panel="shift"', 1)[1].split("</section>", 1)[0]
    assert "grid-column" not in shift
    assert len(_Attributes(shift, "data-overview-width").found) == 1


def test_overview_key_has_six_associated_fields_and_retains_hidden_state(state, markup_renderer):
    section, comparison, _results = _overview_section(state, count=6)
    fields = ("d", "marker", "molecule", "metal", "date", "state")

    def key_contract(hidden):
        html = section.dataset_key.object
        rows = _Attributes(html, "data-overview-dataset").found
        assert [row["data-overview-dataset"] for row in rows] == [
            entry.cohort_id for entry in comparison.request.cohorts]
        assert [row["aria-disabled"] for row in rows] == [
            str(entry.cohort_id in hidden).lower() for entry in comparison.request.cohorts]
        headers = _Attributes(html, "scope").found
        assert [header["id"] for header in headers] == [f"sers-key-{field}" for field in fields]
        cells = _Attributes(html, "headers").found
        assert len(cells) == 36
        for index, cell in enumerate(cells):
            field = fields[index % 6]
            assert cell["class"] == f"sers-key__{field}" and cell["headers"] == f"sers-key-{field}"
            assert cell["data-label"] and cell["role"] == "cell"
        return html

    original = key_contract(set())
    select = section.peak_selects["dataset-0"]
    choice = list(select.options.values())[1]
    select.value = choice
    section.dataset_checks.value = [f"dataset-{index}" for index in range(1, 6)]
    hidden = key_contract({"dataset-0"})
    assert 'style="color:#666;background:#eee;"' in hidden
    assert section.peak_selects["dataset-0"] is select and select.value == choice
    section.render()
    assert section.dataset_checks.value == [f"dataset-{index}" for index in range(1, 6)]
    section.dataset_checks.value = [f"dataset-{index}" for index in range(6)]
    assert key_contract(set()) == original
    assert section.peak_selects["dataset-0"] is select and select.value == choice
    assert comparison_module.OVERVIEW_KEY_CSS in section.dataset_key.stylesheets


def test_overview_key_discloses_unconfirmed_folder_metal(state, markup_renderer):
    from sers_core.comparison_plotting import UNCONFIRMED_METAL_FOOTNOTE
    from sers_core.ui_text import language, set_language

    previous = language()
    try:
        set_language("en")
        section, comparison, _results = _overview_section(state)
        html = section.dataset_key.object
        for entry in comparison.request.cohorts:
            if entry.metal_folder_label is not None:
                assert entry.metal_confirmed is False
                assert escape(entry.metal_folder_label + "\u2020") in html
        # Use the shared disclosure value rather than freezing its English prose.
        assert escape(UNCONFIRMED_METAL_FOOTNOTE) in html
        assert html.index(escape(UNCONFIRMED_METAL_FOOTNOTE)) > html.index("</table>")
        before = section.dataset_key.object
        section.dataset_checks.value = ["dataset-0"]
        assert escape(UNCONFIRMED_METAL_FOOTNOTE) in section.dataset_key.object
        assert section.dataset_key.object != before
    finally:
        set_language(previous)


def test_overview_spot_toggle_key_rows_and_notice_are_accessible(state, monkeypatch):
    calls = _overview_spy(monkeypatch)
    section, comparison, _results = _overview_section(state)
    assert section.show_spots.value is False
    before = section._overview_key
    section.show_spots.value = True
    assert section._overview_key != before and len(calls) == 2
    assert calls[-1][2]["show_spots"] is True
    assert 'data-overview-spots="true"' in section.spot_state.object
    assert 'data-overview-notice="1"' in section.overview_notice.object
    assert 'data-overview-methods="1"' in _overview_pane(section, "data-overview-caption")
    original = _Attributes(section.dataset_key.object, "data-overview-dataset").found
    assert [row["data-overview-dataset"] for row in original] == [
        entry.cohort_id for entry in comparison.request.cohorts]
    section.dataset_checks.value = ["dataset-0", "dataset-2"]
    hidden = _Attributes(section.dataset_key.object, "data-overview-dataset").found
    assert len(hidden) == len(original)
    assert [row["aria-disabled"] for row in hidden] == ["false", "true", "false"]


def test_manual_mapping_and_independent_au_baseline_survive_refresh_and_visibility(
    state, markup_renderer,
):
    section, comparison, results = _overview_section(state, count=6)
    options = comparison_peak_options(comparison, results)
    baseline_widget = section.baseline_select
    assert baseline_widget.value is None
    assert set(value[0] for value in baseline_widget.options.values() if value) == {
        "dataset-1", "dataset-4"}
    # Same-metal selections are explicit, then an Ag member is added.
    for cohort in ("dataset-1", "dataset-4", "dataset-0"):
        section.peak_selects[cohort].value = options[cohort][0][0]
    chosen = {key: widget.value for key, widget in section.peak_selects.items() if widget.value}
    baseline = ("dataset-4", options["dataset-4"][0][0])
    before = len(markup_renderer)
    baseline_widget.value = baseline
    assert len(markup_renderer) > before
    latest = markup_renderer[-1][1]
    assert latest["selected_peaks"] == chosen
    assert (latest["baseline_cohort_id"], latest["baseline_peak"]) == baseline
    widgets = dict(section.peak_selects)
    section.dataset_checks.value = ["dataset-0"]
    section.reference_checks.value = []
    assert baseline_widget.value == baseline
    assert markup_renderer[-1][1]["baseline_cohort_id"] == "dataset-4"
    assert markup_renderer[-1][1]["voltage_domain"] == (0.0, 2.0)
    before = len(markup_renderer)
    section.render()
    assert len(markup_renderer) == before
    assert section.baseline_select is baseline_widget and baseline_widget.value == baseline
    assert all(section.peak_selects[key] is widget for key, widget in widgets.items())
    assert {key: widget.value for key, widget in section.peak_selects.items() if widget.value} == chosen
    assert state.stored is comparison and not state.busy


def test_overview_cache_includes_domain_and_preserves_stale_baseline(
    state, monkeypatch, markup_renderer,
):
    from sers_core.ui_text import language, set_language

    section, comparison, results = _overview_section(state)
    baseline_widget = section.baseline_select
    baseline = next(value for value in baseline_widget.options.values() if value)
    baseline_widget.value = baseline
    old_key = section._overview_key
    # Change the full-domain input in place; identity alone cannot detect this.
    results["dataset-2"].region_results[0].fits[-2].voltage = -0.6
    region = results["dataset-2"].region_results[0]
    region.fits = (*region.fits, replace(
        region.fits[0], filepath="non-applied-reference.asc",
        voltage=-0.9, is_voltage_applied=False,
    ))
    before = len(markup_renderer)
    section.render()
    assert len(markup_renderer) > before and section._overview_key != old_key
    assert markup_renderer[-1][1]["voltage_domain"] == (-0.6, 2.0)
    before = len(markup_renderer)
    section.render()
    assert len(markup_renderer) == before
    original_language = language()
    try:
        set_language("ko" if original_language == "en" else "en")
        section.render()
        assert len(markup_renderer) > before
        assert section.baseline_select is baseline_widget and baseline_widget.value == baseline
    finally:
        set_language(original_language)
    options = comparison_peak_options(comparison, results)
    options[baseline[0]] = ()
    monkeypatch.setattr(comparison_module, "comparison_peak_options", lambda *_args: options)
    section.render()
    assert baseline_widget.value == baseline and baseline in baseline_widget.options.values()
    assert all(not any(part in label for part in baseline[1])
               for label, value in baseline_widget.options.items() if value == baseline)


def test_readable_peak_controls_keep_full_values_through_rename_and_missing_evidence(
    state, markup_renderer,
):
    from test_comparison_peak_labels import labelled_fixture

    comparison, results = labelled_fixture()
    state.request, state.stored = comparison.request, comparison
    section = ComparisonSection(state)
    options = comparison_peak_options(comparison, results)
    selected = options["dataset-0"][1][0]
    baseline = ("dataset-1", options["dataset-1"][0][0])
    section.peak_selects["dataset-0"].value = selected
    section.baseline_select.value = baseline
    for widget in [*section.peak_selects.values(), section.baseline_select]:
        assert len(widget.options) == 5
        assert all("candidate-" not in label and "component-" not in label
                   and "region-" not in label for label in widget.options)
    # Names can change without changing the selected identity or merging duplicate names.
    source = results["dataset-0"].region_results[0]
    source.final_decision = replace(source.final_decision, peak_names=("renamed", "renamed"))
    section.render()
    assert section.peak_selects["dataset-0"].value == selected
    assert any("renamed" in label for label in section.peak_selects["dataset-0"].options)
    assert section.baseline_select.value == baseline
    # Unavailable choices stay explicit, with full IDs retained as values only.
    for result in results.values():
        result.region_results = ()
    section._sync_overview_controls({})
    assert section.peak_selects["dataset-0"].value == selected
    assert section.baseline_select.value == baseline
    for widget in [section.peak_selects["dataset-0"], section.baseline_select]:
        assert all("candidate-" not in label and "region-" not in label for label in widget.options)


def test_compared_folder_gallery_receives_full_union_domain(state, monkeypatch, markup_renderer):
    import sers_core.preview_views as previews

    selections = []
    monkeypatch.setattr(previews, "gallery_preview",
                        lambda registry, selection: (selections.append(selection) or b"png", ""))
    section, _comparison, results = _overview_section(state)
    section.folder_plots.collapsed = False
    results["dataset-2"].region_results[0].fits[-2].voltage = -0.6
    section.render()
    gallery = section.folder_gallery
    for cohort in ("dataset-0", "dataset-1"):
        gallery.folder_select.value = cohort
        # The available category key comes from the existing result-tab registry.
        for category in gallery.category_select.options.values():
            gallery.category_select.value = category
            target = next((value for value in gallery.figure_select.options.values()
                           if value.endswith("|voltage-set-mean")), None)
            if target:
                gallery.figure_select.value = target
                break
        assert target is not None
        assert selections[-1].voltage_domain == (-0.6, 2.0)
        assert all(label.endswith("mV") for label, value in gallery.voltage_select.options.items()
                   if value is not None)
    section.dataset_checks.value = ["dataset-0"]
    assert gallery.voltage_domain == (-0.6, 2.0)
    assert markup_renderer[-1][1]["voltage_domain"] == selections[-1].voltage_domain


def test_build_app_saved_multiregion_controls_and_download_use_identical_inputs(
    monkeypatch, tmp_path,
):
    from test_comparison_plot_evidence import _fixture, _store

    result, entry = _fixture(multiple=True)
    # Synthetic archived voltage-set fits exercise actual native overlay curves.
    result.region_results = tuple(replace(
        region, fits=tuple(replace(fit, fit_strategy="global_voltage_set")
                           if fit.is_voltage_applied else fit for fit in region.fits))
        for region in result.region_results)
    store, _result, entry = _store(tmp_path / "saved-gallery", result, entry)
    monkeypatch.setattr(comparison_module, "OVERVIEW_PROFILE_WIDTHS", (300, 844))
    monkeypatch.setattr(lifecycle, "run_comparison",
                        lambda *_a, **_k: pytest.fail("Saved controls must not fit"))
    panel_calls, download_calls = [], []
    real_panel = comparison_module.build_dataset_comparison_panel
    real_download = comparison_module.build_dataset_comparison_figure

    def panel(stored, results, name, **options):
        figure, rows = real_panel(stored, results, name, **options)
        if name == "spectrum" and options["selected_peaks"]:
            facets = [axis for axis in figure.axes if axis.get_label() == "spectrum"]
            assert facets and all(axis.get_ylim() == (0.0, 1.0) for axis in facets)
            assert all(any(line.get_linestyle() == "-" for line in axis.lines)
                       and any(line.get_linestyle() == "--" for line in axis.lines)
                       for axis in facets)
        panel_calls.append((name, options, rows))
        return figure, rows

    def download(stored, results, **options):
        download_calls.append(options)
        return real_download(stored, results, **options)

    monkeypatch.setattr(comparison_module, "build_dataset_comparison_panel", panel)
    monkeypatch.setattr(comparison_module, "build_dataset_comparison_figure", download)
    session = SessionState()
    app = build_app(session)
    section = app.comparison
    try:
        app.comparison_intake.mode.value = "multiple"
        section.load_path.value = str(store.root)
        section.load_button.clicks += 1
        assert app.navigator.current == "potential" and section.state.saved
        select = section.peak_selects[entry.cohort_id]
        keys = [value for value in select.options.values() if value]
        assert len({key[0] for key in keys}) == 2
        select.value = keys[-1]
        section.baseline_select.value = (entry.cohort_id, keys[0])
        section.show_spots.value = True
        section.render()
        final = panel_calls[-1][1]
        assert final["selected_peaks"] == {entry.cohort_id: keys[-1]}
        assert final["baseline_peak"] == keys[0]
        assert final["voltage_domain"] == (0.0, 2.0)
        assert section.peak_selects[entry.cohort_id] is select
        downloads = section.overview.select(pn.widgets.FileDownload)
        assert len(downloads) == 1
        assert downloads[0].callback().read().startswith(b"\x89PNG\r\n\x1a\n")
        assert download_calls[-1] == {key: final[key] for key in (
            "visible_cohort_ids", "selected_peaks", "visible_reference_ids", "show_spots",
            "baseline_cohort_id", "baseline_peak", "voltage_domain")}
        assert {name for name, _options, _rows in panel_calls} == {"position", "shift", "spectrum"}
        assert len(section.figure_tabs) == 4
    finally:
        app.comparison_intake.close()
        section.state.close()
        session.close()
