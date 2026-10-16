"""Independent comparison publication, replay, submitted forms and lazy figures."""

import re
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
    state.refresh()
    assert state.stored is result.stored
    assert state.statuses == (status,)
    assert section.cancel_button.disabled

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


def test_run_builds_reviewed_request_and_uses_submitted_output(state, monkeypatch, tmp_path):
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append((request, output)))
    request = _request_fixture()
    section = ComparisonSection(state, request_builder=lambda: request)
    section.output.value = str(tmp_path / "first")
    section.form.submit()
    section.output.value = str(tmp_path / "edited")
    submitted = section.form.value
    assert submitted is not None
    section._run(submitted)
    assert received == [(request, str(tmp_path / "first"))] * 2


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
    for index in range(5):
        section.figure_tabs.active = index
        assert len(_figures(section.figure_columns[index])) == 1
        assert all(len(column) == 0 for i, column in enumerate(section.figure_columns) if i != index)
    section.metal.value = "Ag"
    assert len(_figures(section.figure_columns[4])) == 1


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
    assert len(section.figure_tabs) == 5
    assert section.molecule in section.figure_tabs[4].select(pn.widgets.Select)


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
                 section.window_details, section.record_card, section.figure_tabs, section.references):
        assert item in results.objects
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
    monkeypatch.setattr(comparison_module, "workspace_root", lambda: tmp_path)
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
    monkeypatch.setattr(comparison_module, "workspace_root", lambda: tmp_path)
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
        section.view_controls, section.figure_tabs, section.cohort_table, section.references,
        section.window_summary, section.window_details, section.record_card,
    )]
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
    assert section.molecule in section.figure_tabs[4].select(pn.widgets.Select)
    assert all(section.molecule not in section.figure_tabs[index].select(pn.widgets.Select)
               for index in range(4))
    quantities = []
    for index in range(4):
        section.figure_tabs.active = index
        caption = _caption(section.figure_columns[index])
        assert (caption["data-figure-scope"], caption["data-metal"]) == ("all-molecules", section.metal.value)
        quantities.append(caption["data-quantity"])
    # C and the model centre stay separately labelled quantities.
    assert len(set(quantities)) == 4
    records = (section.summary.object, section.cohort_table.object, section.window_summary.object,
               section.window_note.object, section.full_record.object)
    section.figure_tabs.active = 4
    assert len(section.molecule.options) == 2
    for molecule in section.molecule.options:
        section.molecule.value = molecule
        caption = _caption(section.figure_columns[4])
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
