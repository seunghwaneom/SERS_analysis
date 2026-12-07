"""Pool repeat SD across physical SPOTs without inventing spatial replication."""

from dataclasses import replace
from statistics import stdev

import panel as pn
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_panel.comparison_state import ComparisonState
from sers_panel.sections import comparison as module
from test_comparison_plotting import _assert_texts_inside_and_apart, _overview_snapshot, _selected_overview
from test_comparison_response_plotting import draw
from test_force_constant_repeat_rate import repeat_fixture
from test_multicohort_summary import _fit, _region


MIXED_REPEATS = (("A1", 2200., 2.), ("A2", 2204., 4.),
                 ("B1", 2210., 6.), ("B2", 2220., 10.), ("B3", 2230., 14.))


def mixed_repeat_fixture():
    comparison, results = repeat_fixture()
    fits = []
    for name, zero, slope in MIXED_REPEATS:
        folder = f"SPOT {name}"
        for voltage in (-.6, -.2, 0., .1):
            fit = _fit(f"measured/{folder}/{voltage}V.asc", voltage, spot_folder=folder)
            fits.append(replace(fit, spot_letter=name[0], components=(
                replace(fit.components[0], center_cm1=zero+slope*voltage),)))
    results["dataset-0"] = replace(results["dataset-0"], region_results=(_region(fits),))
    return comparison, results


def selected_rows(ledger, kind):
    return [r for r in ledger if r["kind"] == kind and r.get("cohort") == "dataset-0"]


@pytest.mark.parametrize("panel,kind", [
    ("response_precision", "response_fit"),
    ("slope_spot_sd", "slope_comparison"),
    ("slope_position_sd", "reproducibility"),
])
def test_one_spot_three_repeats_have_sample_slope_sd_and_preserve_centres(panel, kind):
    comparison, results = repeat_fixture()
    before = _overview_snapshot(results)
    _, ledger = draw(panel, comparison, results)
    row, = selected_rows(ledger, kind)
    assert row["sd_basis"] == "repeat_sweep"
    assert row["slope_summary"]["sd"] == pytest.approx(stdev([2., 5., 8.]))
    assert row["slope_summary"]["mean"] == pytest.approx(5.)
    assert row["slope_summary"]["count"] == 3
    assert len(row["spot_fits"]) == 1
    assert len(row["sample_fits"]) == 3
    assert all(r["potentials_v"] == [-.6, -.2, 0., .1] for r in row["sample_fits"])
    if panel == "slope_position_sd":
        assert row["total_spot_count"] == 1
        assert row["position_sd_mean_cm1"] == pytest.approx(sum(10+3*v for v in [-.6, -.2, 0, .1])/4)
    else:
        assert row["mean_fit"]["slope_cm1_per_v"] == pytest.approx(5.)
    assert _overview_snapshot(results) == before


@pytest.mark.parametrize("panel", ["response_precision", "response_full_overlay", "response_absolute_full_overlay",
                                   "response_common_overlay", "response_absolute_common_overlay"])
def test_repeat_position_sd_uses_sample_spread_and_fixed_zero_baseline(panel):
    comparison, results = repeat_fixture()
    _, ledger = draw(panel, comparison, results)
    rows = selected_rows(ledger, "mean")
    assert rows
    for row in rows:
        v = row["potential_v"]
        assert row["mean"] == pytest.approx(2210+5*v)
        assert row["sd"] == pytest.approx(stdev([2200+2*v, 2210+5*v, 2220+8*v]))
        assert row["count"] == 1 and row["sd_count"] == 3
        assert row["sd_basis"] == "repeat_measurement"
        if "shift_cm1" in row:
            assert row["shift_cm1"] == pytest.approx(5*v)
    zero, = [r for r in rows if r["potential_v"] == 0]
    assert zero["sd"] == pytest.approx(10)


def test_incomplete_sweep_is_not_paired_by_row_order_or_shorter_range():
    comparison, results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(reversed([f for f in region.fits if not (f.spot_folder == "SPOT A3" and f.voltage == -.6)]))
    _, ledger = draw("response_precision", comparison, results)
    row, = selected_rows(ledger, "response_fit")
    assert row["slope_summary"]["count"] == 2
    assert row["slope_summary"]["sd"] == pytest.approx(stdev([2., 5.]))
    incomplete, = [r for r in row["sample_fits"] if r["reason"]]
    assert incomplete["reason"] == "incomplete_repeat_sweep" and incomplete["fit"] is None
    source, = selected_rows(ledger, "source_summary")
    assert source["potentials"] == [-.6, -.2, 0., .1]
    assert [r["sd_count"] for r in source["response"]] == [2, 3, 3, 3]


def test_duplicate_source_does_not_increase_position_or_slope_sd_sample_counts():
    comparison, results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits += (region.fits[0],)
    _, ledger = draw("response_precision", comparison, results)
    row, = selected_rows(ledger, "response_fit")
    assert row["slope_summary"]["count"] == 3
    assert row["slope_summary"]["sd"] == pytest.approx(3)
    assert all(r["sd_count"] == 3 for r in selected_rows(ledger, "mean"))
    assert selected_rows(ledger, "mean")[0]["sd"] == pytest.approx(8.2)


@pytest.mark.parametrize("case", ["one_repeat", "missing_identity", "unpaired_sources", "conflicting_duplicate"])
def test_missing_slope_replication_remains_unavailable_without_hiding_mean(case):
    comparison, results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    if case == "one_repeat":
        region.fits = tuple(f for f in region.fits if f.spot_folder == "SPOT A1")
    elif case == "conflicting_duplicate":
        fit = region.fits[0]
        region.fits += (replace(fit, components=(replace(fit.components[0], center_cm1=2300),)),)
    else:
        for index, fit in enumerate(region.fits):
            if case == "missing_identity":
                fit.spot_folder = ""
            else:
                fit.filepath = f"unpaired/record-{index}/spectrum.asc"
    _, ledger = draw("response_precision", comparison, results)
    row, = selected_rows(ledger, "response_fit")
    assert row["slope_summary"]["sd"] is None
    assert row["mean_fit"] is not None
    if case in ("missing_identity", "conflicting_duplicate"):
        assert row["sd_excluded"]
    rows = selected_rows(ledger, "mean")
    if case == "one_repeat":
        assert all(r["sd"] is None and r["sd_count"] == 1 for r in rows)
    elif case == "conflicting_duplicate":
        assert rows[0]["sd"] is None and rows[0]["sd_excluded"]
    else:
        assert all(r["sd"] is not None for r in rows)


def test_identical_repeat_slopes_have_real_zero_sd():
    comparison, results = repeat_fixture()
    for fit in results["dataset-0"].region_results[0].fits:
        fit.components = (replace(fit.components[0], center_cm1=2200+4*fit.voltage),)
    _, ledger = draw("response_precision", comparison, results)
    row, = selected_rows(ledger, "response_fit")
    assert row["slope_summary"]["sd"] == 0.


@pytest.mark.parametrize("panel,kind", [
    ("response_precision", "response_fit"),
    ("slope_spot_sd", "slope_comparison"),
    ("slope_position_sd", "reproducibility"),
])
def test_two_and_three_repeats_use_five_slopes_and_two_physical_spots(panel, kind):
    comparison, results = mixed_repeat_fixture()
    before = _overview_snapshot(results)
    _, ledger = draw(panel, comparison, results)
    row, = selected_rows(ledger, kind)
    assert row["sd_basis"] == "repeat_sweep"
    assert row["slope_summary"]["sd"] == pytest.approx(stdev([2, 4, 6, 10, 14]))
    assert row["slope_summary"]["mean"] == pytest.approx(7.2)
    assert row["slope_summary"]["count"] == len(row["sample_fits"]) == 5
    assert len(row["spot_fits"]) == 2
    assert [r["spot"] for r in row["sample_fits"]] == ["A", "A", "B", "B", "B"]
    if panel == "slope_position_sd":
        assert row["total_spot_count"] == 2
        expected = [stdev([zero+slope*v for _, zero, slope in MIXED_REPEATS]) for v in [-.6, -.2, 0, .1]]
        assert row["position_sd_mean_cm1"] == pytest.approx(sum(expected)/4)
    else:
        assert row["mean_fit"]["slope_cm1_per_v"] == pytest.approx(6.5)
    assert _overview_snapshot(results) == before


@pytest.mark.parametrize("panel", ["response_precision", "response_full_overlay", "response_absolute_full_overlay",
                                   "response_common_overlay", "response_absolute_common_overlay"])
def test_mixed_repeat_position_sd_pools_all_five_but_preserves_equal_spot_means(panel):
    comparison, results = mixed_repeat_fixture()
    _, ledger = draw(panel, comparison, results)
    for row in selected_rows(ledger, "mean"):
        v = row["potential_v"]
        assert row["count"] == 2 and row["sd_count"] == 5
        assert row["sd_basis"] == "repeat_measurement"
        assert row["mean"] == pytest.approx(2211+6.5*v)
        assert row["sd_mean_cm1"] == pytest.approx(2212.8+7.2*v)
        assert row["sd"] == pytest.approx(stdev([zero+slope*v for _, zero, slope in MIXED_REPEATS]))
        if "shift_cm1" in row:
            assert row["shift_cm1"] == pytest.approx(6.5*v)
            assert row["baseline_cm1"] == pytest.approx(2211)


@pytest.mark.parametrize("case", ["incomplete", "duplicate", "conflict", "missing_identity", "unpaired"])
def test_mixed_repeat_coverage_and_source_identity_cannot_invent_slope_samples(case):
    comparison, results = mixed_repeat_fixture()
    region = results["dataset-0"].region_results[0]
    if case == "incomplete":
        region.fits = tuple(f for f in region.fits if not (f.spot_folder == "SPOT B3" and f.voltage == -.6))
    elif case in ("duplicate", "conflict"):
        fit = region.fits[0]
        region.fits += (fit if case == "duplicate" else replace(
            fit, components=(replace(fit.components[0], center_cm1=2300),)),)
    else:
        for index, fit in enumerate(region.fits):
            if case == "missing_identity":
                fit.spot_folder = ""
            else:
                fit.filepath = f"unpaired/{index}/spectrum.asc"
    region.fits = tuple(reversed(region.fits))
    _, ledger = draw("response_precision", comparison, results)
    row, = selected_rows(ledger, "response_fit")
    if case == "incomplete":
        assert row["slope_summary"]["count"] == 4
        assert row["slope_summary"]["sd"] == pytest.approx(stdev([2, 4, 6, 10]))
        assert sum(r["reason"] == "incomplete_repeat_sweep" for r in row["sample_fits"]) == 1
    elif case == "duplicate":
        assert row["slope_summary"]["count"] == 5
        assert row["slope_summary"]["sd"] == pytest.approx(stdev([2, 4, 6, 10, 14]))
        assert all(r["sd_count"] == 5 for r in selected_rows(ledger, "mean"))
    else:
        assert row["slope_summary"]["sd"] is None
        assert row["mean_fit"] is not None


@pytest.mark.parametrize("width", [3.75, 11.])
@pytest.mark.parametrize("fixture", [repeat_fixture, mixed_repeat_fixture])
def test_repeat_response_annotation_and_footer_fit_export(width, fixture):
    comparison, results = fixture()
    fig, _ = draw("response_precision", comparison, results, width_in=width)
    FigureCanvasAgg(fig).draw()
    _assert_texts_inside_and_apart(fig)


@pytest.mark.parametrize("panel", ["response_precision", "slope_position_sd"])
@pytest.mark.parametrize("fixture,slopes,counts", [(repeat_fixture, [2, 5, 8], (3, 1)),
                                                 (mixed_repeat_fixture, [2, 4, 6, 10, 14], (5, 2))])
def test_panel_repeat_sd_preview_export_and_counts_use_same_stored_values(monkeypatch, panel, fixture, slopes, counts):
    ledgers = []
    real = module.build_comparison_response_panel

    def render(*args, **kwargs):
        fig, ledger = real(*args, **kwargs)
        ledgers.append(ledger)
        return fig, ledger

    def forbidden(*args, **kwargs):
        pytest.fail("Repeat SD display must not reload or refit spectra")

    monkeypatch.setattr(module, "build_comparison_response_panel", render)
    monkeypatch.setattr("sers_core.io.load_spectral_data", forbidden)
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", forbidden)
    state = ComparisonState()
    try:
        stored, results = fixture()
        stored = replace(stored, folder_results=results)
        section = module.ComparisonSection(state)
        state.stored, state.request = stored, stored.request
        section._rendering = True
        section._sync_overview_controls({})
        for key, peak in _selected_overview(stored, results)["selected_peaks"].items():
            section.peak_selects[key].value = peak
        section.response_choice.value = panel
        section._rendering = False
        section._render_response()
        assert len(ledgers) == 2 and ledgers[0] == ledgers[1]
        row, = selected_rows(ledgers[0], "response_fit" if panel == "response_precision" else "reproducibility")
        assert row["slope_summary"]["sd"] == pytest.approx(stdev(slopes))
        html = "".join(str(p.object) for p in section.response_plot.select(pn.pane.HTML))
        if panel == "slope_position_sd":
            assert f"<td>{counts[0]}</td><td>{counts[1]}</td>" in html and "<td>repeat</td>" in html
        download, = section.response_plot.select(pn.widgets.FileDownload)
        assert download.callback().getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        state.close()
