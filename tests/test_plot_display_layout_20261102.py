from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from sers_core import plotting, preview_views
from sers_core.discovery_background import DiscoveryBackgroundTrace
from sers_core.types import PeakCandidate
from test_plot_quality_rendering import scientific_result


def _inside(figure, artist, renderer):
    bounds = artist.get_window_extent(renderer)
    assert bounds.x0 >= figure.bbox.x0 - 0.5
    assert bounds.y0 >= figure.bbox.y0 - 0.5
    assert bounds.x1 <= figure.bbox.x1 + 0.5
    assert bounds.y1 <= figure.bbox.y1 + 0.5
    return bounds


@pytest.mark.parametrize("count", [2, 49, 63])
def test_atlas_preserves_full_source_names_without_squeezing_native_rows(count):
    base = scientific_result()
    region = base.region_results[0]
    template = region.fits[0]
    prefix = "PhCN SAM 633nm 5mW 20Xlense 100um grating2 5sx7 cell 2000 "
    fits = tuple(replace(
        template, filepath=f"/experiment/{prefix}{index:03d}.asc", spot_letter="A",
        voltage=-0.01 * index, sigma=np.ones_like(template.y_roi),
    ) for index in range(count))
    result = replace(base, region_results=(replace(region, fits=fits),))
    observed = tuple(fit.y_roi.copy() for fit in fits)
    figure = plotting.build_residual_atlas_figure(result, region.region.region_id)
    try:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        axis, colorbar = figure.axes
        assert axis.get_window_extent(renderer).width >= 0.55 * figure.bbox.width
        assert len(axis.collections) == count
        source_key = figure._supxlabel.get_text().replace("\n", "")
        assert repr(prefix) in source_key
        recovered = set()
        label_boxes = []
        for label in axis.get_yticklabels():
            text = label.get_text().replace("\n", "")
            recovered.add(prefix + text.split(" · ", 2)[2])
            label_boxes.append(_inside(figure, label, renderer))
        assert recovered == {f"{prefix}{index:03d}.asc" for index in range(count)}
        for first, second in zip(label_boxes, label_boxes[1:]):
            assert not first.overlaps(second)
        title = _inside(figure, axis.title, renderer)
        suptitle = _inside(figure, figure._suptitle, renderer)
        colorbar_label = _inside(figure, colorbar.yaxis.label, renderer)
        _inside(figure, figure._supxlabel, renderer)
        assert not title.overlaps(suptitle)
        assert not title.overlaps(colorbar_label)
        expected = sorted(fits, key=lambda fit: fit.voltage)
        for mesh, fit in zip(axis.collections, expected):
            np.testing.assert_array_equal(mesh.get_array().ravel(), fit.y_roi - fit.fitted_y)
        for fit, original in zip(fits, observed):
            np.testing.assert_array_equal(fit.y_roi, original)
    finally:
        plt.close(figure)


def test_atlas_wraps_unrelated_long_filenames_without_dropping_characters():
    base = scientific_result()
    region = base.region_results[0]
    names = ("Alpha_" + "long_acquisition_metadata_" * 3 + ".asc",
             "Beta_" + "different_acquisition_metadata_" * 3 + ".asc")
    fits = tuple(replace(region.fits[index], filepath=f"/experiment/{name}",
                         sigma=np.ones_like(region.fits[index].y_roi))
                 for index, name in enumerate(names))
    figure = plotting.build_residual_atlas_figure(
        replace(base, region_results=(replace(region, fits=fits),)), region.region.region_id,
    )
    try:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        axis = figure.axes[0]
        assert axis.get_window_extent(renderer).width >= 0.55 * figure.bbox.width
        assert {label.get_text().replace("\n", "").split(" · ", 2)[2]
                for label in axis.get_yticklabels()} == set(names)
        for label in axis.get_yticklabels():
            _inside(figure, label, renderer)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("proposed", [(), ((2200.0, 2230.0),)])
def test_candidate_legend_cannot_obscure_rightmost_region(monkeypatch, proposed):
    x = np.linspace(1800.0, 2400.0, 61)
    y = np.cos(x / 50.0)
    trace = DiscoveryBackgroundTrace(
        record_id="record", filepath="record.asc", spot_id="A", voltage=0.0,
        x_context=x, corrected_context=y, baseline=np.zeros_like(x),
        search_mask=np.ones_like(x, dtype=bool), converged=True, termination="test", reason=None,
    )
    candidates = tuple(PeakCandidate(
        candidate_id=f"candidate-{index}", center_cm1=1800.0 + 65.0 * index,
        prominence=1.0, width_cm1=10.0, support_record_count=1, total_record_count=1,
        support_fraction=1.0, observations=(),
    ) for index in range(1, 10))
    captured = []
    monkeypatch.setattr(preview_views, "_png", lambda figure: captured.append(figure) or b"png")
    preview_views.candidate_decision_preview(
        (trace,), search_range_cm1=(1800.0, 2400.0), candidates=candidates,
        names={candidate.candidate_id: f"Candidate {index}"
               for index, candidate in enumerate(candidates, 1)},
        regions=tuple((f"R{index}", (candidate.center_cm1 - 12, candidate.center_cm1 + 12))
                      for index, candidate in enumerate(candidates, 1)),
        proposed=proposed,
    )
    figure = captured[0]
    try:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        legend = figure.legends[0]
        bounds = _inside(figure, legend, renderer)
        axis = figure.axes[0]
        assert not bounds.overlaps(axis.get_window_extent(renderer))
        for annotation in axis.texts:
            assert not bounds.overlaps(_inside(figure, annotation, renderer))
        assert not bounds.overlaps(axis.xaxis.label.get_window_extent(renderer))
        assert "R9" in {text.get_text() for text in axis.texts}
        np.testing.assert_array_equal(trace.corrected_context, y)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), y)
    finally:
        plt.close(figure)
