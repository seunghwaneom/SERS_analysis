"""Headless GUI selection wiring with real registry/Agg rendering."""
from io import BytesIO
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core.gallery_rendering import GallerySelection, RenderedGalleryImage
from sers_local_gui import analysis_visualization as module
from tests.test_analysis_visualization import _Variable, _visualization
from tests.test_joint_peak_plotting import joint_result


class Control:
    def __init__(self):
        self.options = {}
        self.current = 0
        self.deleted = False

    def configure(self, **options):
        self.options.update(options)

    def grid(self, **kwargs):
        pass

    def grid_remove(self):
        pass

    def select(self, index):
        self.current = index

    def index(self, value):
        return self.current

    def delete(self, tag):
        self.deleted = True

    def after(self, *args):
        return "scheduled"

    def after_cancel(self, identifier):
        pass


class AggWorker:
    """Deterministic delivery double; selection and figure construction are real."""
    def __init__(self, registry):
        self.registry = registry
        self.generation = 0
        self.selections = []
        self.completed = []
        self.closed = False
        self.png = b""
        self.gid = None
        self.lines = {}

    def request(self, selection):
        assert isinstance(selection, GallerySelection)
        self.generation += 1
        self.selections.append(selection)
        figure = self.registry.build(selection)
        try:
            self.gid = figure.get_gid()
            self.lines = {line.get_gid(): (np.asarray(line.get_xdata()).copy(),
                                          np.asarray(line.get_ydata()).copy())
                          for axis in figure.axes for line in axis.lines if line.get_gid()}
            stream = BytesIO()
            FigureCanvasAgg(figure).print_png(stream)
            self.png = stream.getvalue()
            self.completed = [RenderedGalleryImage(self.generation, selection, "ready", self.png)]
        finally:
            plt.close(figure)
            figure.clear()
        return self.generation

    def invalidate(self):
        self.generation += 1
        self.completed.clear()

    def poll(self):
        completed, self.completed = self.completed, []
        return completed

    def close(self):
        self.closed = True
        self.completed.clear()


def gallery_view(monkeypatch):
    monkeypatch.setattr(module, "GalleryRenderWorker", AggWorker)
    view = _visualization()
    for name in ("region", "spot", "voltage", "choice", "representative", "status"):
        setattr(view, f"gallery_{name}_var", _Variable())
    for name in ("region", "spot", "voltage", "choice", "representative"):
        setattr(view, f"gallery_{name}_combo", Control())
    for name in ("gallery_copy_button", "gallery_open_button", "gallery_controls",
                 "gallery_notebook", "evidence_controls", "frame"):
        setattr(view, name, Control())
    view.canvas.widget.grid_remove = lambda: None
    view._gallery_worker = view._gallery_registry = view._gallery_result = None
    view._gallery_after_id = None
    view._gallery_generation = 0
    view._gallery_resize_after = {}
    view._gallery_canvases = {key: Control() for key, _ in module.GALLERY_CATEGORIES}
    view._gallery_pngs, view._gallery_photos, view._gallery_titles = {}, {}, {}
    view._copy_image = view._show_image = None
    view._display_gallery_image = lambda category: None
    return view


@pytest.fixture
def gallery(monkeypatch):
    view = gallery_view(monkeypatch)
    view.present_gallery(joint_result())
    worker = view._gallery_worker
    try:
        yield view
    finally:
        view.close()
        assert worker.closed
        assert not view.figure.axes
        assert not view._gallery_pngs


def select_joint(view, category=0):
    view.gallery_region_var.set("All regions")
    view.gallery_notebook.select(category)
    view._gallery_selection_changed()


def test_present_gallery_exposes_joint_without_changing_real_inventory(gallery):
    assert gallery._gallery_registry.region_ids == ("region-1", "region-2")
    assert gallery._gallery_region_ids["All regions"] == "all-regions"
    assert "All regions" in gallery.gallery_region_combo.options["values"]


def test_joint_center_selection_clears_voltage_filter(gallery):
    # Inject the delivered catalog independently of present_gallery to expose stale state.
    gallery._gallery_region_ids["All regions"] = "all-regions"
    gallery.gallery_spot_var.set("A")
    gallery.gallery_voltage_var.set("1 V")
    gallery.gallery_representative_var.set("Worst residual")
    select_joint(gallery, 1)
    selection = gallery._gallery_worker.selections[-1]
    assert selection == GallerySelection("all-regions", "voltage", "joint-center-voltage", "A")
    assert gallery.gallery_voltage_var.get() == "All voltages"
    assert gallery.gallery_voltage_combo.options["state"] == "disabled"
    assert gallery.gallery_representative_var.get() == "Representative"
    assert gallery.gallery_representative_combo.options["state"] == "disabled"
    assert gallery.gallery_spot_combo.options["state"] == "readonly"
    for x, _ in gallery._gallery_worker.lines.values():
        np.testing.assert_array_equal(x, [0, 1])


def test_joint_overlay_uses_selected_common_native_record(gallery):
    gallery.gallery_spot_var.set("A")
    gallery.gallery_voltage_var.set("1 V")
    gallery.gallery_representative_var.set("Worst residual")
    select_joint(gallery)
    worker = gallery._gallery_worker
    assert worker.selections[-1] == GallerySelection(
        "all-regions", "quality", "joint-component-overlay", "A", 1.0)
    assert worker.gid == "A-1.asc"
    assert gallery.gallery_voltage_combo.options["state"] == "readonly"
    assert gallery.gallery_representative_combo.options["state"] == "disabled"
    for region in gallery._gallery_result.region_results:
        x, y = worker.lines[f"{region.region.region_id}/observed"]
        fit = region.fits[1]
        np.testing.assert_array_equal(x[np.isfinite(x)], fit.x_roi)
        np.testing.assert_array_equal(y[np.isfinite(x)], fit.y_roi)


@pytest.mark.parametrize("category", [2, 3])
def test_empty_joint_category_clears_image_pending_and_rejects_old_delivery(gallery, category):
    select_joint(gallery)
    worker = gallery._gallery_worker
    old = worker.completed[0]
    key = module.GALLERY_CATEGORIES[category][0]
    gallery._gallery_pngs[key] = b"stale"
    gallery._gallery_photos[key] = object()
    gallery._gallery_titles[key] = "stale"
    before = tuple(worker.selections)
    select_joint(gallery, category)
    assert tuple(worker.selections) == before
    assert not gallery._gallery_render_pending
    assert key not in gallery._gallery_pngs
    assert key not in gallery._gallery_photos
    assert key not in gallery._gallery_titles
    assert gallery._gallery_canvases[key].deleted
    assert gallery.gallery_choice_var.get() == ""
    assert gallery.gallery_copy_button.options["state"] == "disabled"
    assert gallery.gallery_open_button.options["state"] == "disabled"
    status = gallery.gallery_status_var.get()
    assert status
    worker.completed = [old]
    gallery._poll_gallery()
    assert gallery.gallery_status_var.get() == status
    assert "quality" not in gallery._gallery_pngs


def test_switch_back_preserves_regional_quality_choices(gallery):
    select_joint(gallery, 1)
    label = gallery._gallery_registry.region_labels["region-1"]
    gallery.gallery_region_var.set(label)
    gallery.gallery_notebook.select(0)
    gallery._gallery_selection_changed(SimpleNamespace(widget=gallery.gallery_region_combo))
    assert gallery._gallery_worker.selections[-1] == GallerySelection(
        "region-1", "quality", "representative-fit-residual")
    assert gallery.gallery_representative_combo.options["state"] == "readonly"
    assert gallery.gallery_voltage_combo.options["state"] == "readonly"
