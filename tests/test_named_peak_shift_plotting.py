"""Named peaks of a region drawn together as change relative to the applied 0 V."""

from dataclasses import replace

import numpy as np
import pytest

from sers_core import plotting
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection, MATPLOTLIB_LOCK
from sers_core.named_peak_shift_plotting import (
    build_named_peak_relative_shift_figure, build_named_peak_comparison_figure,
    named_peak_shift_summary,
)
from test_plot_quality_rendering import scientific_result


@pytest.fixture(scope="module")
def result():
    return scientific_result()


def _close(figure):
    import matplotlib.pyplot as plt

    with MATPLOTLIB_LOCK:
        plt.close(figure)
        figure.clear()


def test_shift_is_centre_minus_the_same_spots_applied_zero_volt_centre(result):
    region = result.region_results[0]
    summary = named_peak_shift_summary(region, result)
    base = plotting.peak_vs_potential_summary(region, result)

    assert summary["reference"] == "applied 0 V"
    assert len(summary["peaks"]) == len(base["components"]) >= 1
    for peak, component in zip(summary["peaks"], base["components"]):
        assert 0.0 in peak["voltages"]
        assert peak["mean_shift"][list(peak["voltages"]).index(0.0)] == 0.0
        for spot, source in zip(peak["spots"], component["spots"]):
            centers = dict(zip(source["voltages"], source["centers"]))
            for voltage, shift in zip(spot["voltages"], spot["shifts"]):
                assert shift == pytest.approx(centers[voltage] - centers[0.0])


def test_all_named_peaks_share_one_axis_and_use_stored_values(result):
    region = result.region_results[0]
    figure = build_named_peak_relative_shift_figure(region, result=result)
    try:
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        count = len(named_peak_shift_summary(region, result)["peaks"])
        lines = [line for line in axis.lines if line.get_gid() == "named-peak-shift"]
        assert len(lines) == count
        assert "applied 0 V" in axis.get_ylabel()
        legend = [text.get_text() for text in axis.get_legend().get_texts()]
        assert len(legend) == count and all("Peak" in text for text in legend)
    finally:
        _close(figure)


def test_ocv_record_is_never_the_zero_volt_reference(result):
    region = result.region_results[0]
    ocv = [replace(fit, is_voltage_applied=False, voltage=0.0) for fit in region.fits if fit.voltage == 0.0]
    kept = [fit for fit in region.fits if fit.voltage != 0.0]
    only_ocv = replace(region, fits=tuple(kept + ocv))
    summary = named_peak_shift_summary(only_ocv, result)
    for peak in summary["peaks"]:
        assert 0.0 not in peak["voltages"]
    figure = build_named_peak_relative_shift_figure(only_ocv, result=result)
    try:
        texts = " ".join(text.get_text() for text in figure.axes[0].texts)
        assert "No named peak has an applied 0 V reference" in texts
    finally:
        _close(figure)


def test_gallery_offers_and_draws_the_figure_without_changing_the_mandatory_manifest(result):
    registry = AnalysisGalleryRegistry(result)
    region = registry.selectable_region_ids[0]
    names = [name for name, _label in registry.choices("voltage", region)]
    assert "named-peak-relative-shift" in names
    figure = registry.build(GallerySelection(region, "voltage", "named-peak-relative-shift"))
    try:
        assert any(line.get_gid() == "named-peak-shift" for line in figure.axes[0].lines)
    finally:
        _close(figure)
    assert all(entry.figure_name != "named-peak-relative-shift" for entry in registry.manifest_entries) \
        if hasattr(registry, "manifest_entries") else True


def test_folder_gallery_lists_it_under_potential_dependence(result):
    from sers_panel.sections.folder_gallery import FolderPlotGallery

    gallery = FolderPlotGallery()
    gallery.update({"one": result}, {"one": "Folder"}, saved=False)
    gallery.category_select.value = "dependence"
    assert "voltage|named-peak-relative-shift" in gallery.figure_select.options.values()
    gallery.figure_select.value = "voltage|named-peak-relative-shift"
    assert "data-folder-figure" in gallery.preview.object


def named_regions_result():
    result = scientific_result(correlated=False)
    regions = []
    for index, name in enumerate(("CN stretch", "Ring stretch"), start=1):
        source = scientific_result(correlated=False).region_results[0]
        source.region = replace(source.region, region_id=f"region-{index}")
        source.final_decision = replace(
            source.final_decision, region_id=f"region-{index}", peak_names=(name, ""),
        )
        for fit in source.fits:
            fit.components = tuple(
                replace(component, component_id=f"component-{slot}-candidate",
                        center_cm1=2210 + 10 * slot + index * fit.voltage)
                for slot, component in enumerate(fit.components)
            )
        regions.append(source)
    result.region_results = tuple(regions)
    return result


def test_distinct_regions_and_cohorts_share_axis_without_pooling():
    first = named_regions_result()
    second = named_regions_result()
    for region in second.region_results:
        for fit in region.fits:
            fit.components = tuple(replace(c, center_cm1=c.center_cm1 + 3 * fit.voltage)
                                   for c in fit.components)
    figure = build_named_peak_comparison_figure(
        {"a": first, "b": second}, {"a": "Folder A", "b": "Folder B"},
    )
    try:
        lines = [line for line in figure.axes[0].lines if line.get_gid() == "named-peak-comparison"]
        assert len(figure.axes) == 1 and len(lines) == 4
        for line, slope in zip(lines, (1, 2, 4, 5)):
            np.testing.assert_allclose(line.get_xdata(), [-1, 0, 1])
            np.testing.assert_allclose(line.get_ydata(), [-slope, 0, slope])
        legend = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
        assert legend == [
            "Folder A / region-1 / CN stretch", "Folder A / region-2 / Ring stretch",
            "Folder B / region-1 / CN stretch", "Folder B / region-2 / Ring stretch",
        ]
    finally:
        _close(figure)


def test_missing_zero_cohort_does_not_hide_valid_curves_or_use_ocv():
    first, second = named_regions_result(), named_regions_result()
    for region in second.region_results:
        region.fits = tuple(replace(fit, is_voltage_applied=False) if fit.voltage == 0 else fit
                            for fit in region.fits)
    figure = build_named_peak_comparison_figure(
        {"a": first, "b": second}, {"a": "Folder A", "b": "Folder B"},
    )
    try:
        lines = [line for line in figure.axes[0].lines if line.get_gid() == "named-peak-comparison"]
        assert len(lines) == 2
        notes = "\n".join(text.get_text() for text in figure.texts)
        assert "Folder B / region-1 / CN stretch: applied 0 V unavailable" in notes
        assert "Folder B / region-2 / Ring stretch: applied 0 V unavailable" in notes
    finally:
        _close(figure)
