"""A sole fitted component stays one display peak when discovery labels differ by SPOT."""

from dataclasses import replace

import numpy as np
import pytest

from sers_core.comparison_plotting import (
    _dataset_zero_baseline, build_dataset_comparison_panel, canonical_comparison_peak,
    comparison_peak_options,
)
from sers_core.comparison_response_plotting import RESPONSE_PANELS
from sers_panel.comparison_state import ComparisonState
from sers_panel.sections.comparison import ComparisonSection
from test_comparison_plotting import _overview_snapshot, _selected_overview
from test_comparison_response_plotting import draw, response_fixture


def single_component_fixture():
    stored, results = response_fixture()
    for result in results.values():
        region = result.region_results[0]
        region.fits = tuple(replace(fit, components=(replace(
            fit.components[0], candidate_id="zz-other-candidate", component_id="zz-other-component",
        ),)) if fit.spot_letter == "C" else fit for fit in region.fits)
    return stored, results


def test_one_component_options_and_retained_aliases_preserve_all_spots_and_repeats():
    stored, results = single_component_fixture()
    before = _overview_snapshot(results)
    options = comparison_peak_options(stored, results)
    choices = _selected_overview(stored, results)
    for cohort, result in results.items():
        assert len(options[cohort]) == 1
        selected = options[cohort][0][0]
        alias = (selected[0], "zz-other-candidate", "zz-other-component")
        assert canonical_comparison_peak(result, alias) == selected
        # An old primary and additional choice for the same sole component collapse once.
        choices["selected_peaks"][cohort] = (alias, selected)
        baseline = _dataset_zero_baseline(stored, results, cohort, alias)
        assert baseline["reason"] is None
        assert baseline["value_cm1"] == pytest.approx(2240.1)
        assert baseline["repeat_counts"] == {"A": 2, "B": 1, "C": 1}
        assert baseline["component_match"] == "single_component_model"
        assert len(baseline["stored_component_keys"]) == 2
    _, rows = build_dataset_comparison_panel(stored, results, "position", width_in=9, height_in=4, **choices)
    records = [row for row in rows if row["kind"] == "record"]
    assert len(records) == sum(len(result.region_results[0].fits) for result in results.values())
    assert {row["stored_candidate_id"] for row in records} == {"z", "zz-other-candidate"}
    assert not any(row["kind"] == "unavailable" for row in rows)
    _, rows = build_dataset_comparison_panel(stored, results, "shift", width_in=9, height_in=4, **choices)
    means = [row for row in rows if row["kind"] == "mean"]
    assert len(means) == 11 and all(row["spot_count"] == 3 for row in means)
    for row in means:
        voltage = row["x"][0]
        index = int(row["cohort"][-1])
        values = [2240 + spot*0.1 + (3+spot+index)*voltage - 2240.1 for spot in range(3)]
        assert row["y"][0] == pytest.approx(np.mean(values), abs=1e-10)
        assert row["sd"][0] == pytest.approx(np.std(values, ddof=1))
    assert not any(row["kind"] == "unavailable" for row in rows)
    assert _overview_snapshot(results) == before


@pytest.mark.parametrize("panel", [key for key in RESPONSE_PANELS if not key.startswith("shape_")])
def test_response_uses_same_sole_component_centres_with_stored_identity_receipts(panel):
    original, original_results = response_fixture()
    _, expected = draw(panel, original, original_results)
    stored, results = single_component_fixture()
    before = _overview_snapshot(results)
    choices = {key: ("region", "zz-other-candidate", "zz-other-component") for key in results}
    _, rows = draw(panel, stored, results, selected_peaks=choices)
    assert not any(row["kind"] == "unavailable" for row in rows)
    sources = [row for row in rows if row["kind"] == "source_summary"]
    assert len(sources) == 2
    for actual, wanted in zip(sources, (row for row in expected if row["kind"] == "source_summary")):
        for field in ("groups", "repeats", "response", "slopes", "native", "common", "mean_fit"):
            assert actual[field] == wanted[field]
        assert actual["component_match"] == "single_component_model"
        assert len(actual["stored_components"]) == len(results[actual["cohort"]].region_results[0].fits)
    assert _overview_snapshot(results) == before


@pytest.mark.parametrize("invalid", ["unknown", "declared_multiple", "duplicate", "nonfinite_zero"])
def test_single_component_matching_does_not_rescue_invalid_or_multicomponent_selection(invalid):
    stored, results = single_component_fixture()
    region = results["dataset-0"].region_results[0]
    selected = ("region", "z", "z")
    if invalid == "unknown":
        selected = ("region", "absent", "absent")
    elif invalid == "declared_multiple":
        region.final_decision = replace(region.final_decision, choice=replace(
            region.final_decision.choice, component_count=2))
    else:
        fit = next(fit for fit in region.fits if fit.voltage == 0 and fit.spot_letter == "C")
        if invalid == "duplicate":
            fit.components = (*fit.components, fit.components[0])
        else:
            fit.components = (replace(fit.components[0], center_cm1=float("nan")),)
    baseline = _dataset_zero_baseline(stored, results, "dataset-0", selected)
    assert baseline["value_cm1"] is None and baseline["reason"]
    if invalid == "declared_multiple":
        assert len(comparison_peak_options(stored, results)["dataset-0"]) == 2
    if invalid == "unknown":
        assert canonical_comparison_peak(results["dataset-0"], selected) == selected


def test_failed_and_ocv_alias_records_do_not_enter_the_baseline():
    stored, results = single_component_fixture()
    region = results["dataset-0"].region_results[0]
    zero = next(fit for fit in region.fits if fit.voltage == 0)
    bad = replace(zero, filepath="failed.asc", success=False,
                  components=(replace(zero.components[0], center_cm1=9999),))
    ocv = replace(bad, filepath="ocv.asc", success=True, is_voltage_applied=False)
    region.fits = (*region.fits, bad, ocv)
    baseline = _dataset_zero_baseline(stored, results, "dataset-0", ("region", "z", "z"))
    assert baseline["value_cm1"] == pytest.approx(2240.1)
    assert baseline["repeat_counts"] == {"A": 2, "B": 1, "C": 1}


def test_panel_refresh_migrates_retained_alias_and_removes_duplicate_extra(monkeypatch):
    state = ComparisonState()
    try:
        section = ComparisonSection(state)
        monkeypatch.setattr(section, "_render_overview", lambda: None)
        stored, results = single_component_fixture()
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        control = section.peak_selects["dataset-0"]
        alias = ("region", "zz-other-candidate", "zz-other-component")
        control.options = {**control.options, "Old Peak 2": alias}
        control.value = alias
        checks = section.extra_peak_checks["dataset-0"]
        checks.options = {"Old Peak 1": ("region", "z", "z")}
        checks.value = [("region", "z", "z")]
        section._sync_overview_controls({})
        assert control.value == ("region", "z", "z")
        assert checks.value == [] and not checks.visible
        assert len(control.options) == 2  # unpaired + the sole model component
        assert any("2240.2" in label for label in control.options)  # includes alias SPOT C
        assert section._selected_overview_peaks()["dataset-0"] == control.value
    finally:
        state.close()
