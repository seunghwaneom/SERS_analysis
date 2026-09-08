from __future__ import annotations

from collections import deque
from threading import Event, Thread, get_ident
from time import monotonic

import ipywidgets as widgets
from matplotlib.figure import Figure
import pytest

from sers_core import explorer_redesign, gallery_rendering


class Registry:
    region_ids = ("region-a", "region-b")
    region_labels = {"region-a": "Region 1 · 2200–2230 cm⁻¹", "region-b": "Region 2 · 2250–2280 cm⁻¹"}

    def __init__(self, build_gate=None):
        self.build_gate = build_gate
        self.selections = []
        self.build_threads = []
        self.figures = []

    def choices(self, category, region_id):
        assert region_id in self.region_ids
        return {
            "quality": (("representative-fit-residual", "Fit and residual"),),
            "voltage": (
                ("global-fit-voltage-set", "Voltage overview"),
                ("spot-slope-small-multiples", "Spot slopes"),
                ("aggregate-slope-forest", "Aggregate slopes"),
            ),
            "evidence": (("global-model-evidence", "Model evidence"),),
        }[category]

    def spots(self, region_id):
        return ("spot-a", "spot-b") if region_id == "region-a" else ("spot-c",)

    def voltages(self, region_id, spot_id=None):
        return (0.0, 0.2) if region_id == "region-a" else (0.4,)

    def build(self, selection):
        self.selections.append(selection)
        self.build_threads.append(get_ident())
        if self.build_gate is not None:
            self.build_gate(selection)
        figure = Figure(figsize=(3, 2))
        figure.subplots().plot([0, 1], [0, 1])
        self.figures.append(figure)
        return figure


def wait_until(predicate):
    deadline = monotonic() + 5.0
    while not predicate():
        assert monotonic() < deadline, "Timed out waiting for notebook render."
        Event().wait(0.005)


def publish_ready(gallery):
    wait_until(lambda: not gallery.pending)
    gallery.poll()
    assert gallery.snapshot()["render_state"] == "ready"


@pytest.fixture
def gallery_factory(monkeypatch):
    monkeypatch.setattr(gallery_rendering, "AnalysisGalleryRegistry", lambda result: result)
    galleries = []

    def create(registry=None, *, schedule=lambda _callback: False, on_state_change=None):
        gallery = explorer_redesign._NotebookResultGallery(widgets, schedule, on_state_change)
        galleries.append(gallery)
        gallery.set_result(registry or Registry())
        return gallery

    yield create
    for gallery in galleries:
        gallery.close()
        for worker in gallery._retired_workers:
            worker.close(wait=True)


def test_quality_is_lazy_png_with_ui_thread_publication_and_closed_figures(gallery_factory):
    registry = Registry()
    completed_threads = []
    gallery = gallery_factory(registry, on_state_change=lambda: completed_threads.append(get_ident()))
    completed_threads.clear()
    image_threads = []
    gallery.images[0].observe(lambda _change: image_threads.append(get_ident()), names="value")

    wait_until(lambda: not gallery.pending)
    assert len(registry.selections) == 1
    assert registry.selections[0].category == "quality"
    assert not any(bytes(image.value) for image in gallery.images)
    assert completed_threads == []

    gallery.poll()

    assert bytes(gallery.images[0].value).startswith(b"\x89PNG\r\n\x1a\n")
    assert not any(bytes(image.value) for image in gallery.images[1:])
    assert image_threads == completed_threads == [get_ident()]
    assert registry.build_threads[0] != get_ident()
    assert all(figure.axes == [] for figure in registry.figures)
    assert gallery.owned_resources()["open_figures"] == 0
    assert gallery.snapshot()["rendered_keys"] == (("region-a", "representative-fit-residual"),)
    assert all(child.layout.min_height == "320px" for child in gallery.tabs.children)
    assert all(child.layout.margin == "0" and child.layout.min_width == "0" for child in gallery.tabs.children)
    assert all(image.layout.max_width == "100%" and image.layout.margin == "0" for image in gallery.images)
    assert gallery.widget.children[0].layout.flex_flow == "row wrap"
    assert gallery.region.options[0] == ("Region 1 · 2200–2230 cm⁻¹", "region-a")


def test_selection_filters_and_category_controls_follow_shared_policy(gallery_factory):
    registry = Registry()
    gallery = gallery_factory(registry)
    publish_ready(gallery)

    gallery.spot.value = "spot-a"
    gallery.voltage.value = 0.2
    gallery.representative.value = "worst_residual"
    publish_ready(gallery)
    selected = registry.selections[-1]
    assert (selected.spot_id, selected.voltage, selected.representative) == (
        "spot-a", 0.2, "worst_residual"
    )

    gallery.tabs.selected_index = 1
    gallery.spot.value = "spot-b"
    publish_ready(gallery)
    assert registry.selections[-1].category == "voltage"
    assert registry.selections[-1].spot_id == "spot-b"
    assert gallery.voltage.disabled and gallery.representative.disabled
    assert not gallery.spot.disabled

    gallery.tabs.selected_index = 2
    publish_ready(gallery)
    assert registry.selections[-1].category == "evidence"
    assert gallery.voltage.disabled and gallery.representative.disabled and gallery.spot.disabled

    gallery.tabs.selected_index = 0
    gallery.region.value = "region-b"
    publish_ready(gallery)
    assert registry.selections[-1].region_id == "region-b"
    assert registry.selections[-1].spot_id is None
    assert registry.selections[-1].voltage is None
    assert gallery.spot.options == (("All spots", ""), ("spot-c", "spot-c"))
    assert gallery.voltage.options == (("All voltages", ""), ("0.4 V", 0.4))
    assert gallery.spot.label == "All spots"
    assert gallery.voltage.label == "All voltages"


def test_all_selector_labels_survive_reselection_and_preserve_unfiltered_contract(gallery_factory, monkeypatch):
    registry = Registry()
    gallery = gallery_factory(registry)
    publish_ready(gallery)
    requests = []
    original_request = gallery._worker.request

    def request(selection):
        requests.append(selection)
        return original_request(selection)

    monkeypatch.setattr(gallery._worker, "request", request)
    assert gallery.spot.label == "All spots"
    assert gallery.voltage.label == "All voltages"

    gallery.spot.value = "spot-a"
    gallery.voltage.value = 0.0
    publish_ready(gallery)
    assert registry.selections[-1].voltage == 0.0
    assert gallery.snapshot()["selected_voltage"] == 0.0

    gallery.voltage.index = 0
    gallery.spot.index = 0
    publish_ready(gallery)
    assert gallery.spot.index == gallery.voltage.index == 0
    assert gallery.spot.label == "All spots"
    assert gallery.voltage.label == "All voltages"
    assert requests[-1].spot_id is None
    assert requests[-1].voltage is None
    assert gallery.snapshot()["selected_spot"] is None
    assert gallery.snapshot()["selected_voltage"] is None


def test_aggregate_slopes_clear_spot_and_restore_supported_spot_controls(gallery_factory):
    registry = Registry()
    gallery = gallery_factory(registry)
    publish_ready(gallery)
    gallery.spot.value = "spot-a"
    gallery.tabs.selected_index = 1
    publish_ready(gallery)
    assert registry.selections[-1].spot_id == "spot-a"

    gallery.figure.value = "aggregate-slope-forest"
    assert gallery.spot.disabled
    assert gallery.spot.label == "All spots"
    assert gallery.snapshot()["selected_spot"] is None
    publish_ready(gallery)
    selected = registry.selections[-1]
    assert selected.figure_name == "aggregate-slope-forest"
    assert selected.spot_id is None

    for figure_name in ("spot-slope-small-multiples", "global-fit-voltage-set"):
        gallery.figure.value = figure_name
        assert not gallery.spot.disabled
        gallery.spot.value = "spot-b"
        publish_ready(gallery)
        assert registry.selections[-1].figure_name == figure_name
        assert registry.selections[-1].spot_id == "spot-b"

    gallery.tabs.selected_index = 0
    assert not gallery.spot.disabled
    publish_ready(gallery)
    assert registry.selections[-1].category == "quality"
    assert registry.selections[-1].spot_id == "spot-b"


def test_unavailable_scheduler_exposes_manual_refresh_without_background_publication(gallery_factory):
    started, release = Event(), Event()

    def gate(_selection):
        started.set()
        assert release.wait(5.0)

    gallery = gallery_factory(Registry(gate))
    image_threads = []
    gallery.images[0].observe(lambda _change: image_threads.append(get_ident()), names="value")
    try:
        assert started.wait(1.0)
        assert gallery.snapshot()["render_state"] == "refresh_required"
        assert "Automatic refresh is unavailable" in gallery.statuses[0].value
        assert "Refresh figure" in gallery.statuses[0].value
        assert "Preparing" not in gallery.statuses[0].value
        assert gallery.refresh.layout.display != "none"
        gallery.refresh.click()
        assert gallery.snapshot()["render_state"] == "refresh_required"
    finally:
        release.set()

    wait_until(lambda: not gallery.pending)
    assert gallery.snapshot()["render_state"] == "refresh_required"
    assert image_threads == []
    assert not bytes(gallery.images[0].value)
    gallery.refresh.click()
    assert gallery.snapshot()["render_state"] == "ready"
    assert bytes(gallery.images[0].value).startswith(b"\x89PNG\r\n\x1a\n")
    assert image_threads == [get_ident()]
    assert gallery.refresh.layout.display == "none"


def test_available_scheduler_publishes_without_manual_refresh(gallery_factory):
    callbacks = deque()
    gallery = gallery_factory(schedule=lambda callback: (callbacks.append(callback) or True))
    assert gallery.snapshot()["render_state"] == "pending"
    assert "Preparing" in gallery.statuses[0].value
    assert gallery.refresh.layout.display == "none"
    wait_until(lambda: not gallery.pending)
    callbacks.popleft()()
    assert gallery.snapshot()["render_state"] == "ready"
    assert bytes(gallery.images[0].value).startswith(b"\x89PNG\r\n\x1a\n")
    assert not callbacks


def test_new_selection_discards_pending_png(gallery_factory):
    started, release = Event(), Event()

    def gate(selection):
        if selection.voltage is None:
            started.set()
            assert release.wait(5.0)

    registry = Registry(gate)
    gallery = gallery_factory(registry)
    try:
        assert started.wait(1.0)
        gallery.voltage.value = 0.2
        assert not bytes(gallery.images[0].value)
    finally:
        release.set()
    publish_ready(gallery)
    assert gallery.snapshot()["selected_voltage"] == 0.2
    assert registry.selections[-1].voltage == 0.2
    assert len(registry.selections) == 2
    assert all(figure.axes == [] for figure in registry.figures)


def test_new_analysis_retires_old_renderer_without_publishing_its_result(gallery_factory):
    started, release = Event(), Event()

    def gate(_selection):
        started.set()
        assert release.wait(5.0)

    old_registry = Registry(gate)
    gallery = gallery_factory(old_registry)
    old_worker = gallery._worker
    try:
        assert started.wait(1.0)
        new_registry = Registry()
        gallery.set_result(new_registry)
        assert old_worker.state == "closed"
        assert gallery.owned_resources()["worker_threads"] == 2
        assert not any(bytes(image.value) for image in gallery.images)
    finally:
        release.set()
    publish_ready(gallery)
    wait_until(lambda: not old_worker.alive)
    assert len(new_registry.selections) == 1
    assert old_worker.poll() == ()
    assert all(figure.axes == [] for figure in old_registry.figures)
    assert gallery.owned_resources()["worker_threads"] == 1


def test_close_drops_scheduled_publication_and_stops_worker(gallery_factory):
    callbacks = deque()
    gallery = gallery_factory(schedule=lambda callback: (callbacks.append(callback) or True))
    worker = gallery._worker
    wait_until(lambda: not gallery.pending)
    assert callbacks

    gallery.close()
    while callbacks:
        callbacks.popleft()()
    wait_until(lambda: not worker.alive)

    assert gallery.snapshot()["render_state"] == "idle"
    assert gallery.snapshot()["rendered_keys"] == ()
    assert not any(bytes(image.value) for image in gallery.images)
    assert gallery.owned_resources() == {"worker_threads": 0, "open_figures": 0}


def test_render_failure_is_explicit_and_html_escaped(gallery_factory):
    def fail(_selection):
        raise ValueError("<invalid fit>")

    gallery = gallery_factory(Registry(fail))
    wait_until(lambda: not gallery.pending)
    gallery.poll()

    assert gallery.snapshot()["render_state"] == "error"
    assert not bytes(gallery.images[0].value)
    assert "&lt;invalid fit&gt;" in gallery.statuses[0].value
    assert 'role="alert"' in gallery.statuses[0].value
    assert gallery.snapshot()["rendered_keys"] == ()


def test_gallery_rejects_widget_publication_from_worker_thread(gallery_factory):
    gallery = gallery_factory()
    wait_until(lambda: not gallery.pending)
    errors = []

    def poll_in_worker():
        try:
            gallery.poll()
        except RuntimeError as exc:
            errors.append(str(exc))

    thread = Thread(target=poll_in_worker)
    thread.start()
    thread.join(timeout=1.0)
    assert errors == ["Notebook images must be published on the notebook UI thread."]
    assert not bytes(gallery.images[0].value)
    publish_ready(gallery)


def descendants(widget):
    yield widget
    for child in getattr(widget, "children", ()):
        yield from descendants(child)


def control(app, widget_type, description):
    return next(item for item in descendants(app)
                if isinstance(item, widget_type) and item.description == description)


@pytest.mark.parametrize("close_before_complete", [False, True])
def test_headless_publication_requires_manual_poll_and_close_discards_png(monkeypatch, close_before_complete):
    from sers_core import uvvis

    started, release, rendered = Event(), Event(), Event()
    displayed = []
    figure = Figure(figsize=(3, 2))
    figure.subplots().plot([0, 1], [0, 1])

    def plot_summary(_records):
        started.set()
        assert release.wait(5.0)
        return figure

    def timer_forbidden(*_args, **_kwargs):
        raise AssertionError("Headless notebook publication must not use a timer thread.")

    def no_async_loop():
        raise RuntimeError("No running loop")

    original_clear = figure.clear

    def cleared(*args, **kwargs):
        original_clear(*args, **kwargs)
        rendered.set()

    monkeypatch.setattr(explorer_redesign, "get_ipython", lambda: None)
    monkeypatch.setattr(explorer_redesign.asyncio, "get_running_loop", no_async_loop)
    monkeypatch.setattr(explorer_redesign.threading, "Timer", timer_forbidden)
    monkeypatch.setattr(uvvis, "iter_uvvis_filepaths", lambda _path: ("sample.csv",))
    monkeypatch.setattr(uvvis, "load_uvvis_record", lambda _path: object())
    monkeypatch.setattr(uvvis, "plot_uvvis_summary", plot_summary)
    monkeypatch.setattr("IPython.display.display", lambda image: displayed.append((image, get_ident())))
    monkeypatch.setattr(figure, "clear", cleared)
    app = explorer_redesign.build_explorer_gui("/headless-preview")
    try:
        control(app, widgets.Dropdown, "Type").value = "uvvis"
        control(app, widgets.Button, "Discover candidates").click()
        assert started.wait(1.0)
        if close_before_complete:
            app.close()
        release.set()
        assert rendered.wait(2.0)
        assert displayed == []
        app.manual_qa_wait_idle()
        if close_before_complete:
            wait_until(lambda: app.manual_qa_owned_resources()["worker_threads"] == 0)
            assert displayed == []
        else:
            assert len(displayed) == 1
            assert displayed[0][0].data.startswith(b"\x89PNG\r\n\x1a\n")
            assert displayed[0][1] == get_ident()
        assert figure.axes == []
    finally:
        release.set()
        app.close()
