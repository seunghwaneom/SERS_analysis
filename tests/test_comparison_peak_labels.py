"""Display names remain unambiguous while exact scientific identities are preserved."""

from dataclasses import replace

import pytest
from matplotlib.text import Text

from sers_core.comparison_plotting import build_dataset_comparison_panel, comparison_peak_options
from sers_core.comparison_response_plotting import build_comparison_response_panel
from test_comparison_plotting import _overview_fixture, _overview_snapshot, _selected_overview
from test_multicohort_summary import _region


def labelled_fixture():
    comparison, results = _overview_fixture(2)
    for result in results.values():
        regions = []
        for index in range(2):
            region_id = f"region-{index + 1:064x}"
            fits = tuple(replace(
                fit, region_id=region_id,
                components=tuple(replace(
                    fit.components[0], candidate_id=f"candidate-{slot + 1:064x}",
                    component_id=f"component-{slot}-candidate-{slot + 1:064x}",
                    center_cm1=fit.components[0].center_cm1 + slot * 10,
                ) for slot in range(2)),
            ) for fit in result.region_results[0].fits)
            region = _region([], count=2)
            regions.append(replace(
                region, fits=fits, region=replace(region.region, region_id=region_id),
                recommendation=replace(region.recommendation, region_id=region_id),
                final_decision=replace(region.final_decision, region_id=region_id,
                                       peak_names=("CN", "CN")),
            ))
        result.region_results = tuple(regions)
    return comparison, results


def test_readable_labels_distinguish_duplicate_names_and_preserve_keys_after_reordering():
    comparison, results = labelled_fixture()
    before = _overview_snapshot(results)
    options = comparison_peak_options(comparison, results)
    for cohort_id, choices in options.items():
        assert len(set(label for key, label in choices)) == 4
        for key, label in choices:
            assert "CN" in label and not any(part in label for part in key)
            region = next(r for r in results[cohort_id].region_results if r.region.region_id == key[0])
            assert any((c.candidate_id, c.component_id) == key[1:] for c in region.fits[0].components)
    assert _overview_snapshot(results) == before
    for result in results.values():
        for region in result.region_results:
            region.fits = tuple(replace(fit, components=tuple(reversed(fit.components)))
                                for fit in reversed(region.fits))
    assert comparison_peak_options(comparison, results) == options


@pytest.mark.parametrize("panel", ["position", "shift", "spectrum", "response_precision", "shape_map",
                                   "response_full_overlay", "response_common_overlay"])
def test_plot_names_match_controls_without_exposing_peak_ids(panel):
    comparison, results = labelled_fixture()
    choices = _selected_overview(comparison, results)
    options = comparison_peak_options(comparison, results)
    # Keep a hidden Au baseline, and choose the second region/peak for the visible member.
    selected, label = options["dataset-0"][-1]
    choices["selected_peaks"]["dataset-0"] = selected
    if panel not in ("response_full_overlay", "response_common_overlay"):
        choices["visible_cohort_ids"] = ("dataset-0",)
    before = _overview_snapshot(results)
    if panel in ("position", "shift", "spectrum"):
        figure, ledger = build_dataset_comparison_panel(
            comparison, results, panel, width_in=8, height_in=4, **choices)
    else:
        figure, ledger = build_comparison_response_panel(comparison, results, panel, **choices)
    visible_text = "\n".join(text.get_text() for text in figure.findobj(Text))
    assert label in visible_text.replace("\n", " ")
    assert "region-" not in visible_text and "candidate-" not in visible_text
    assert ledger and not all(row["kind"] == "unavailable" for row in ledger)
    if panel in ("position", "shift"):
        assert all((row["region"], row["candidate_id"], row["component_id"]) == selected
                   for row in ledger)
    assert _overview_snapshot(results) == before
