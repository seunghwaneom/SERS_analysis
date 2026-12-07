"""Names follow stored identities through display reordering."""
from dataclasses import replace
import json

import matplotlib.pyplot as plt
import pytest

from sers_core import plotting
from sers_core.config import analysis_plan_content_sha256
from sers_core.reporting import load_report_manifest, write_report_manifest
from sers_core.voltage_mean_plotting import build_voltage_mean_summary
from test_plot_quality_rendering import scientific_result
from test_reporting import _global_reporting_result


def test_absolute_center_legend_is_outside_plot_and_inside_figure(tmp_path):
    result = scientific_result(correlated=False)
    figure = build_voltage_mean_summary(result, result.region_results[0].region.region_id)
    try:
        figure.savefig(tmp_path / "legend-outside.png", dpi=100)
        renderer = figure.canvas.get_renderer()
        axis = figure.axes[1]
        legend_box = axis.get_legend().get_window_extent(renderer)
        assert not legend_box.overlaps(axis.get_window_extent(renderer))
        assert figure.bbox.contains(legend_box.x0, legend_box.y0)
        assert figure.bbox.contains(legend_box.x1, legend_box.y1)
    finally:
        plt.close(figure)


def test_voltage_summary_names_follow_component_ids_after_center_reordering():
    result = scientific_result(correlated=False)
    region = result.region_results[0]
    region.final_decision = replace(
        region.final_decision, peak_names=("High CN", "Low CN"),
    )
    for fit in region.fits:
        fit.components = tuple(
            replace(component, component_id=f"component-{index}-candidate",
                    center_cm1=2225.0 - 10 * index + fit.voltage)
            for index, component in enumerate(fit.components)
        )[::-1]

    figure = build_voltage_mean_summary(result, region.region.region_id)
    try:
        labels = [
            line.get_label() for axis in figure.axes for line in axis.lines
            if line.get_gid() == "mean-absolute-center"
        ]
        assert labels == ["Low CN", "High CN"]
        heights = [
            line.get_label() for axis in figure.axes for line in axis.lines
            if line.get_gid() == "mean-peak-height"
        ]
        assert heights == ["Low CN", "High CN"]
    finally:
        plt.close(figure)
    assert plotting._slope_peak_label(region, "candidate", "component-0-candidate") == "High CN"


def test_named_decision_survives_report_export_and_rejects_malformed_names(tmp_path):
    result = _global_reporting_result(str(tmp_path / "source.asc"))
    region = result.region_results[0]
    names = tuple(f"Peak name {index}" for index in range(region.final_decision.choice.component_count))
    region.final_decision = replace(region.final_decision, peak_names=names)
    plan = replace(result.plan, final_decisions=(region.final_decision,))
    result.plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))

    write_report_manifest(result, tmp_path / "report")
    manifest = load_report_manifest(tmp_path / "report" / "summary_manifest.json")

    assert tuple(manifest["regions"][0]["final_decision"]["peak_names"]) == names
    malformed = json.loads((tmp_path / "report" / "summary_manifest.json").read_text(encoding="utf-8"))
    malformed["regions"][0]["final_decision"]["peak_names"] = [3]
    with pytest.raises(ValueError, match="peak_names"):
        load_report_manifest(malformed)
