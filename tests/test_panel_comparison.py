"""Independent comparison publication, replay, submitted forms and lazy figures."""

from dataclasses import replace
from html.parser import HTMLParser
from threading import Event

import panel as pn
import pytest

from sers_core import multicohort_workflow as lifecycle
from sers_core.multicohort import ComparisonRun
from sers_core.multicohort_store import ComparisonStore, StoredComparison
from sers_core.multicohort_types import ComparisonRequest, ItemStatus
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections.comparison import ComparisonSection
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


def test_run_uses_submitted_request_not_later_widget_values(state, monkeypatch, tmp_path):
    received = []
    monkeypatch.setattr(state, "run", lambda request, output: received.append((request, output)))
    section = ComparisonSection(state)
    request = _request_fixture()
    path = tmp_path / "request.json"
    path.write_bytes(request.canonical_json())
    section.request_path.value = str(path)
    section.output.value = str(tmp_path / "first")
    section.form.submit()
    section.request_path.value = str(tmp_path / "not-submitted.json")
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
        assert len(section.figure_columns[index].select(pn.pane.PNG)) == 1
        assert all(len(column) == 0 for i, column in enumerate(section.figure_columns) if i != index)
    section.metal.value = "Ag"
    assert len(section.figure_columns[4].select(pn.pane.PNG)) == 1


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
