"""Click callbacks queue bounded drawing work without publishing stale selections."""

import asyncio
from concurrent.futures import Future
from queue import Queue
from threading import Event, get_ident
from types import SimpleNamespace

from bokeh.document import Document
import panel as pn
from panel.io.state import set_curdoc
import pytest
from param.parameterized import discard_events

from sers_panel import plot_cache
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections.comparison import ComparisonSection
from test_comparison_plotting import _selected_overview
from test_comparison_response_plotting import response_fixture


class RenderDocument(Document):
    def __init__(self):
        super().__init__()
        self.ready = Queue()

    @property
    def session_context(self):
        return SimpleNamespace(id="plot-responsiveness", request=SimpleNamespace(arguments={}))

    def add_next_tick_callback(self, callback):
        self.ready.put(callback)


class ManualExecutor:
    instances = []

    def __init__(self, **kwargs):
        self.jobs = []
        self.closed = False
        self.instances.append(self)

    def submit(self, build):
        future = Future()
        self.jobs.append((future, build))
        return future

    def finish(self):
        future, build = self.jobs.pop(0)
        try:
            result = build()
        except Exception as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    def shutdown(self, **kwargs):
        self.closed = True


@pytest.fixture
def manual_executor(monkeypatch):
    ManualExecutor.instances = []
    monkeypatch.setattr(plot_cache, "ThreadPoolExecutor", ManualExecutor)
    return ManualExecutor.instances


def test_latest_selection_coalesces_and_publishes_only_on_owner_thread(manual_executor):
    document = RenderDocument()
    queue = plot_cache.LatestPlot(document, lambda: True)
    built, published = [], []

    def request(key):
        queue.request(key, lambda: built.append(key) or key, published.append, pytest.fail)

    request("a")
    request("b")
    request("c")
    executor, = manual_executor
    assert len(executor.jobs) == 1 and not built and not published
    executor.finish()
    assert built == ["a"] and not published
    document.ready.get_nowait()()
    assert len(executor.jobs) == 1
    executor.finish()
    assert built == ["a", "c"] and not published
    document.ready.get_nowait()()
    assert published == ["c"] and executor.closed


@pytest.mark.parametrize("retired", [False, True])
def test_cache_hit_or_retired_view_discards_inflight_result(manual_executor, retired):
    document = RenderDocument()
    active = True
    queue = plot_cache.LatestPlot(document, lambda: active)
    published = []
    queue.request("old", lambda: b"old", published.append, pytest.fail)
    if retired:
        active = False
    else:
        queue.invalidate()
    executor, = manual_executor
    executor.finish()
    document.ready.get_nowait()()
    assert not published and executor.closed


def test_failure_recovers_and_session_close_drops_work(manual_executor):
    document = RenderDocument()
    queue = plot_cache.LatestPlot(document, lambda: True)
    errors, published = [], []

    def broken():
        raise ValueError("render failed")

    queue.request("broken", broken, published.append, errors.append)
    manual_executor[-1].finish()
    document.ready.get_nowait()()
    assert len(errors) == 1 and isinstance(errors[0], ValueError)
    queue.request("new", lambda: b"new", published.append, errors.append)
    queue.close()
    manual_executor[-1].finish()
    assert document.ready.empty() and not published


def test_actual_worker_only_schedules_document_publication():
    document = RenderDocument()
    queue = plot_cache.LatestPlot(document, lambda: True)
    owner = get_ident()
    published = []
    try:
        queue.request("plot", get_ident,
                      lambda worker: published.append((worker, get_ident())), pytest.fail)
        callback = document.ready.get(timeout=10)
        assert not published
        callback()
        assert published[0][0] != owner and published[0][1] == owner
    finally:
        queue.close()


def test_repeated_key_does_not_publish_an_older_input_snapshot(manual_executor):
    document = RenderDocument()
    queue = plot_cache.LatestPlot(document, lambda: True)
    published = []
    queue.request("same-selection", lambda: "old-source", published.append, pytest.fail)
    queue.invalidate()
    queue.request("same-selection", lambda: "new-source", published.append, pytest.fail)
    executor, = manual_executor
    executor.finish()
    document.ready.get_nowait()()
    assert not published
    executor.finish()
    document.ready.get_nowait()()
    assert published == ["new-source"] and executor.closed


def test_publication_failure_reports_error_and_releases_executor(manual_executor):
    document = RenderDocument()
    queue = plot_cache.LatestPlot(document, lambda: True)
    errors = []

    def publish(_result):
        raise ValueError("publication failed")

    queue.request("plot", lambda: b"png", publish, errors.append)
    executor, = manual_executor
    executor.finish()
    document.ready.get_nowait()()
    assert len(errors) == 1 and str(errors[0]) == "publication failed"
    assert executor.closed and queue._executor is None


def test_reentrant_publication_keeps_only_one_running_job(manual_executor):
    document = RenderDocument()
    queue = plot_cache.LatestPlot(document, lambda: True)
    published = []

    def publish(_result):
        queue.request("b", lambda: "b", published.append, pytest.fail)
        queue.request("c", lambda: "c", published.append, pytest.fail)

    queue.request("a", lambda: "a", publish, pytest.fail)
    executor, = manual_executor
    executor.finish()
    document.ready.get_nowait()()
    assert len(executor.jobs) == 1
    executor.finish()
    document.ready.get_nowait()()
    assert len(executor.jobs) == 1 and not published
    executor.finish()
    document.ready.get_nowait()()
    assert published == ["c"] and executor.closed


def _html(column):
    return "".join(str(pane.object) for pane in column.select(pn.pane.HTML))


def test_live_overview_and_response_keep_identical_pixels_and_downloads(manual_executor):
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        stored, results = response_fixture()
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        for key, peak in _selected_overview(stored, results)["selected_peaks"].items():
            section.peak_selects[key].value = peak
        section._rendering = False
        section._render_overview()
        expected = _html(section.overview), _html(section.response_plot)
        download, = section.response_plot.select(pn.widgets.FileDownload)
        expected_download = download.callback().getvalue()
        section._overview_key = section._response_key = None
        section._overview_cache.clear()
        section._response_cache.clear()
        # Oversized entries must still publish once, rather than resubmitting forever.
        section._overview_cache.max_bytes = section._response_cache.max_bytes = 1
        document = RenderDocument()
        with set_curdoc(document):
            section._render_overview()
            assert len(manual_executor) == 2
            assert "data-plot-pending" in _html(section.overview)
            assert "data-plot-pending" in _html(section.response_plot)
            for executor in list(manual_executor):
                executor.finish()
                document.ready.get_nowait()()
        assert len(manual_executor) == 2
        assert (_html(section.overview), _html(section.response_plot)) == expected
        download, = section.response_plot.select(pn.widgets.FileDownload)
        assert download.callback().getvalue() == expected_download
    finally:
        state.close()


@pytest.mark.parametrize("change_selection", [False, True])
def test_detail_tab_pending_reuses_request_and_publishes_latest(manual_executor, change_selection):
    state = ComparisonState()
    try:
        stored, _results = response_fixture()
        state.stored, state.request = stored, stored.request
        section = ComparisonSection(state)
        expected = _html(section.figure_columns[0])
        with discard_events(section.detail_card):
            section.detail_card.collapsed = False
        section._figure_key = None
        document = RenderDocument()
        with set_curdoc(document):
            section._render_figure()
            if change_selection:
                section.figure_tabs.active = 1
                section.figure_tabs.active = 0
            for _ in range(3):
                section._render_figure()
            executor, = manual_executor
            assert len(executor.jobs) == 1
            executor.finish()
            document.ready.get_nowait()()
            if change_selection:
                assert 'data-comparison-figure="1"' not in _html(section.figure_columns[0])
                executor.finish()
                document.ready.get_nowait()()
        assert _html(section.figure_columns[0]) == expected
        assert not section._pending_plots and not section.figure_columns[0].loading
        assert all(not column.objects for column in section.figure_columns[1:])
    finally:
        state.close()


def test_live_named_peaks_defer_until_open_and_preserve_pixels(manual_executor):
    state = ComparisonState()
    try:
        stored, results = response_fixture()
        state.stored, state.request = stored, stored.request
        section = ComparisonSection(state)
        section._render_named_peak_shifts(results, {})
        expected = _html(section.named_peak_shifts)
        section._named_peak_key = None
        document = RenderDocument()
        with set_curdoc(document):
            section._render_named_peak_shifts(results, {})
            assert not manual_executor
            with discard_events(section.named_peak_card):
                section.named_peak_card.collapsed = False
            section._render_named_peak_shifts(results, {})
            for _ in range(3):
                section._render_named_peak_shifts(results, {})
            executor, = manual_executor
            assert section.named_peak_shifts.loading
            executor.finish()
            document.ready.get_nowait()()
        assert _html(section.named_peak_shifts) == expected
        assert not section.named_peak_shifts.loading and not section._pending_plots
    finally:
        state.close()


def test_composed_download_keeps_event_loop_free_and_coalesces_clicks(monkeypatch):
    from sers_panel.sections import comparison

    state = ComparisonState()
    gate = Event()
    try:
        stored, _results = response_fixture()
        state.stored, state.request = stored, stored.request
        section = ComparisonSection(state)
        download, = section.overview.select(pn.widgets.FileDownload)
        expected = download.callback().getvalue()
        section._overview_key = None
        with set_curdoc(RenderDocument()):
            section._render_overview()  # cached images; live async export callback
        download, = section.overview.select(pn.widgets.FileDownload)
        builder = comparison.build_dataset_comparison_figure
        workers = []
        owner = get_ident()

        async def exercise():
            entered = asyncio.Event()
            loop = asyncio.get_running_loop()

            def held(*args, **kwargs):
                workers.append(get_ident())
                loop.call_soon_threadsafe(entered.set)
                assert gate.wait(10)
                return builder(*args, **kwargs)

            monkeypatch.setattr(comparison, "build_dataset_comparison_figure", held)
            first = asyncio.create_task(download.callback())
            await asyncio.wait_for(entered.wait(), 10)
            assert download.loading and download.disabled and not first.done()
            second = asyncio.create_task(download.callback())
            gate.set()
            return await asyncio.gather(first, second)

        outputs = asyncio.run(exercise())
        assert len(workers) == 1 and workers[0] != owner
        assert all(output.getvalue() == expected for output in outputs)
        assert outputs[0] is not outputs[1]
        assert not download.loading and not download.disabled
    finally:
        gate.set()
        state.close()
