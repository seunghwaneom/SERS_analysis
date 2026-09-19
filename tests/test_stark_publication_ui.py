from concurrent.futures import CancelledError
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import pytest

from sers_core.gallery_rendering import AnalysisGalleryRegistry, GalleryRenderWorker, GallerySelection
from sers_local_gui.app import SersGuiApp
from test_plot_quality_rendering import wait_result
from test_stark_fit_figures import measured_scale_fixture


def test_shared_adapter_builds_every_main_publication_choice_from_exact_result():
    result = measured_scale_fixture()
    registry = AnalysisGalleryRegistry(result)
    region_id = registry.region_ids[0]
    choices = registry.choices("publication", region_id)
    assert {name.split(":")[0] for name, _ in choices} == {"P0", "M1", "M2", "M2-shape", "M3", "M4"}
    assert len({label for _, label in choices}) == len(choices)
    assert registry.publication_context["measured_diagnostics"]["status"] == "not_run"
    for name, _ in choices:
        selection = GallerySelection(region_id, "publication", name)
        figure = registry.build(selection)
        try:
            assert registry.caption(selection)
            assert figure.axes
        finally:
            plt.close(figure)
            figure.clear()


def test_publication_choices_keep_distinct_groups_with_duplicate_labels(monkeypatch):
    from sers_core import stark_inference_figures

    context = {"exact": object()}
    result = measured_scale_fixture()
    registry = AnalysisGalleryRegistry(result, publication_context=context)
    choices = tuple({"asset_key": f"M3:region:group-{i}", "panel_id": "M3", "label": "Same label"} for i in range(2))
    monkeypatch.setattr(stark_inference_figures, "stark_inference_panel_choices", lambda actual, **_: choices if actual is context else ())
    selected = registry.choices("publication", registry.region_ids[0])
    assert len(dict((label, name) for name, label in selected)) == 6
    assert {name for name, _ in selected[-2:]} == {row["asset_key"] for row in choices}


def test_publication_caption_survives_worker_png_cache():
    registry = AnalysisGalleryRegistry(measured_scale_fixture())
    selection = GallerySelection(registry.region_ids[0], "publication", "M2")
    worker = GalleryRenderWorker(registry)
    try:
        worker.request(selection)
        first, = wait_result(worker)
        assert first.state == "ready", first.error
        assert first.caption == registry.caption(selection)
        assert first.caption and first.png_bytes.startswith(b"\x89PNG")
        worker.request(selection)
        cached, = worker.poll()
        assert cached.png_bytes == first.png_bytes
        assert cached.caption == first.caption
        assert cached.render_seconds == 0
    finally:
        worker.close(wait=True)
    assert not worker.alive and worker.cache_bytes == 0


class Value:
    def __init__(self, value=""):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


def tk_export_boundary():
    app = object.__new__(SersGuiApp)
    result = measured_scale_fixture()
    config = object()
    app.state = SimpleNamespace(
        last_result=result, last_config=config, last_export=None, running=False, cancelling=False,
        status_var=Value(), last_error_var=Value(), python_figures=[],
        workflow=SimpleNamespace(generation=7, last_result=result, last_valid_draft=None),
    )
    app.core = SimpleNamespace(STARK_PUBLICATION_PROTOCOL_PATH="protocol.json", STARK_PUBLICATION_INPUT_MANIFEST_PATH="inputs.json")
    app.cancel_event = Event()
    app.events = SimpleQueue()
    app.active_thread = None
    app.root = Mock()
    app._update_buttons = Mock()
    app.analysis_visualization = Mock()
    app.output = Mock()
    app._source = lambda: "source"
    app._persist_recovery_snapshot = Mock()
    return app, result, config


def test_tk_button_freezes_selection_and_progress_generation_before_dispatch(monkeypatch, tmp_path):
    from sers_core import stark_publication_run

    app, result, config = tk_export_boundary()
    monkeypatch.setattr("sers_local_gui.app.filedialog.askdirectory", lambda **_: str(tmp_path))
    dispatched = []
    app._start = lambda label, operation: dispatched.append(operation)
    seen = []

    def exporter(actual, actual_config, destination, **kwargs):
        seen.append((actual, actual_config, Path(destination), kwargs))
        kwargs["progress_callback"]("diagnostics", 1, 4)
        return SimpleNamespace(result=actual, context={}, output_dir=destination)

    monkeypatch.setattr(stark_publication_run, "export_stark_publication_result", exporter)
    app.save_publication_export()
    app.state.workflow.generation += 1
    app.cancel_event.set()
    app.state.last_result, app.state.last_config = None, None
    dispatched[0]()
    actual, actual_config, destination, kwargs = seen[0]
    assert actual is result and actual_config is config
    assert destination.parent == tmp_path and not destination.exists()
    assert kwargs["protocol_path"] == "protocol.json"
    assert kwargs["input_manifest_path"] == "inputs.json"
    assert kwargs["cancel_check"]() is True
    assert app.events.get_nowait() == ("progress", 7, ("diagnostics", 1, 4))
    assert app.state.last_export is None


@pytest.mark.parametrize("invalidate", ("none", "cancel", "reset", "shutdown"))
def test_tk_package_completion_is_only_published_for_current_open_run(invalidate):
    app, original, _config = tk_export_boundary()
    package = SimpleNamespace(result=object(), context={"measured_diagnostics": "actual"}, output_dir=Path("package"))
    app.events.put(("success", 7, ("publication_export", package)))
    if invalidate == "cancel":
        app.cancel()
    elif invalidate == "reset":
        app.state.workflow.generation += 1
    elif invalidate == "shutdown":
        app.shutdown(destroy_root=False)
    app._drain()
    if invalidate == "none":
        assert app.state.last_result is package.result
        assert app.state.workflow.last_result is package.result
        assert app.state.last_export is package
        app.analysis_visualization.present_gallery.assert_called_once_with(package.result, publication_context=package.context)
    else:
        assert app.state.last_result is original
        assert app.state.last_export is None
        app.analysis_visualization.present_gallery.assert_not_called()
        app.output.append_output_now.assert_not_called()
        if invalidate == "shutdown":
            with pytest.raises(RuntimeError, match="closed"):
                app._start("late", lambda: None)


def test_tk_export_worker_only_returns_package_and_cooperates_with_cancel(monkeypatch, tmp_path):
    from sers_core import stark_publication_run

    app, result, config = tk_export_boundary()
    started, finish = Event(), Event()
    errors = []

    def exporter(actual, actual_config, destination, **kwargs):
        assert actual is result and actual_config is config
        started.set()
        finish.wait(2)
        if kwargs["cancel_check"]():
            raise CancelledError()
        pytest.fail("Cancellation must reach the common exporter")

    monkeypatch.setattr(stark_publication_run, "export_stark_publication_result", exporter)

    def operation():
        try:
            app.export_publication_result(
                tmp_path / "new", result=result, config=config, generation=7,
            )
        except CancelledError as error:
            errors.append(error)

    worker = Thread(target=operation)
    worker.start()
    try:
        assert started.wait(1)
        app.cancel_event.set()
        finish.set()
        worker.join(2)
        assert not worker.is_alive() and len(errors) == 1
        assert app.state.last_export is None and app.state.last_result is result
        app.analysis_visualization.present_gallery.assert_not_called()
    finally:
        finish.set()
        worker.join(2)


@pytest.mark.parametrize("kind", ("progress", "success", "error"))
def test_tk_stale_events_cannot_release_a_newer_live_worker(kind):
    app, _result, _config = tk_export_boundary()
    app.state.workflow.generation = 8
    app.state.running = True
    app._active_generation = 8
    current_worker = SimpleNamespace(is_alive=lambda: True)
    app.active_thread = current_worker
    payload = ("diagnostics", 1, 4) if kind == "progress" else CancelledError()
    app.events.put((kind, 7, payload))
    app._drain()
    assert app.active_thread is current_worker
    assert app._is_busy() and app._active_generation == 8
    app.root.after.assert_called_once_with(25, app._drain)


def test_tk_reset_progress_keeps_old_worker_busy_until_terminal_event():
    app, _result, _config = tk_export_boundary()
    app.state.workflow.generation = 8
    app.state.running = True
    app._active_generation = 7
    old_worker = SimpleNamespace(is_alive=lambda: True)
    app.active_thread = old_worker
    app.events.put(("progress", 7, ("diagnostics", 1, 4)))
    app._drain()
    assert app.active_thread is old_worker and app._is_busy()
    app.events.put(("error", 7, CancelledError()))
    old_worker.is_alive = lambda: False
    old_worker.join = lambda **_kwargs: None
    app._drain()
    assert app.active_thread is None and not app._is_busy()


def test_notebook_publication_dropdown_renders_audited_full_range_preprocessing(tmp_path):
    import ipywidgets as widgets
    from sers_core.explorer_redesign import _NotebookResultGallery
    from test_notebook_quality_ui import publish_ready
    from tests.test_stark_preprocessing_evidence import preprocessing_fixture

    result = preprocessing_fixture(tmp_path).result
    gallery = _NotebookResultGallery(widgets, lambda _callback: False)
    try:
        gallery.set_result(result)
        publish_ready(gallery)
        gallery.tabs.selected_index = 3
        assert ("P0 · Full-range preprocessing", "P0") in gallery.figure.options
        gallery.figure.value = "P0"
        publish_ready(gallery)
        snapshot = gallery.snapshot()
        assert snapshot["selected_category"] == "publication"
        assert snapshot["selected_figure"] == "P0"
        assert (gallery.region.value, "P0") in snapshot["rendered_keys"]
        assert bytes(gallery.images[3].value).startswith(b"\x89PNG\r\n\x1a\n")
        assert "preprocessing" in gallery.statuses[3].value.casefold()
        assert gallery.spot.disabled and gallery.voltage.disabled
        assert snapshot["selected_spot"] is None and snapshot["selected_voltage"] is None
    finally:
        gallery.close()
        for worker in gallery._retired_workers:
            worker.close(wait=True)
    assert gallery.owned_resources() == {"worker_threads": 0, "open_figures": 0}
