"""Numerical and provenance contracts for the user's fixed CN-local transform."""
import csv
import io
import json
from dataclasses import replace
from statistics import linear_regression, stdev

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from sers_core.cn_local_correction_plotting import (
    METHODS, CNLocalSelection, build_cn_local_figure, cn_local_csv, cn_peak_options,
    compute_cn_local_correction,
)
from sers_core.cn_local_wavenumber import _linear_fits
from test_comparison_plotting import _overview_snapshot
from test_comparison_response_plotting import response_fixture
from test_multicohort_summary import _fit, _region


def with_regions(result, regions):
    return replace(result, region_results=tuple(regions), plan=replace(
        result.plan, selected_regions=tuple(r.region for r in regions),
        recommendations=tuple(r.recommendation for r in regions),
        final_decisions=tuple(r.final_decision for r in regions)))


def paired_fixture():
    comparison, results = response_fixture()
    result = results["dataset-0"]
    regions = []
    for role in ("out", "in"):
        fits = []
        # B has no zero, C lacks an in-phase partner at -0.1 V.
        for spot, volts in (("A", (0.0, -0.1)), ("B", (-0.1,)), ("C", (0.0, -0.1))):
            for voltage in volts:
                if role == "in" and spot == "C" and voltage == -0.1:
                    continue
                for offset in ((-1.0, 1.0) if spot == "A" else (0.0,)):
                    index = "ABC".index(spot)
                    center = (2120 + 10 * index + voltage * (2 + index) + offset if role == "out"
                              else 2260 + 3 * index + voltage * (5 + index) + offset)
                    fit = _fit(f"{spot}/{voltage}/{offset}.asc", voltage, spot_folder=spot)
                    fit.spot_letter = spot
                    fit.components = (replace(fit.components[0], center_cm1=center),)
                    fits.append(fit)
        region = _region(fits)
        region = replace(region, region=replace(region.region, region_id=role),
                         recommendation=replace(region.recommendation, region_id=role),
                         final_decision=replace(region.final_decision, region_id=role),
                         fits=tuple(replace(fit, region_id=role) for fit in fits))
        regions.append(region)
    results = {"dataset-0": with_regions(result, regions)}
    return comparison, results


def paired_selection():
    return {"dataset-0": CNLocalSelection("PhCCCN", ("in", "z", "z"))}


def repeat_fixture():
    _, results = paired_fixture()
    region = results["dataset-0"].region_results[1]
    fits = []
    for index in range(3):
        folder = f"SPOT A{index + 1}"
        for voltage, center in ((0., 2250. + 10 * index), (-.1, 2248. + 7 * index)):
            fit = _fit(f"measured/{folder}/{voltage:.1f}V.asc", voltage, spot_folder=folder)
            fits.append(replace(fit, spot_letter="A", region_id="in", components=(
                replace(fit.components[0], center_cm1=center),)))
    return {"dataset-0": with_regions(results["dataset-0"], (replace(region, fits=tuple(fits)),))}


def test_in_phase_only_full_precision_ratio_and_own_spot_zero():
    _, results = paired_fixture()
    before = _overview_snapshot(results)
    evidence = compute_cn_local_correction(results, paired_selection())
    item, = evidence["series"]
    rows = {(r["spot"], r["potential_v"]): r for r in item["spots"]}
    assert set(rows) == {("A", -0.1), ("A", 0.0), ("B", -0.1), ("C", 0.0)}
    a0 = rows["A", 0.0]
    ratio = 2227.8192620 / 2399.6078217
    assert METHODS["PhCCCN"]["ratio"] == ratio
    assert a0["estimated_cm1"] == pytest.approx(2260 * ratio, abs=1e-11, rel=0)
    assert a0["estimated_cm1"] < a0["primary_cm1"]
    assert a0["primary_sources"]["record_count"] == 2
    assert rows["A", -0.1]["shift_cm1"] == pytest.approx(-.5 * ratio)
    assert rows["B", -0.1]["shift_cm1"] is None
    assert rows["B", -0.1]["relative_unavailable"] == "missing_own_SPOT_measured_exact_0V"
    assert not item["excluded"]  # Lower-mode records do not affect eligibility.
    zero = next(r for r in item["summary"] if r["kind"] == "absolute" and r["potential_v"] == 0)
    expected = [rows[s, 0]["estimated_cm1"] for s in "AC"]
    assert zero["mean_cm1"] == pytest.approx(np.mean(expected))
    assert zero["sd_cm1"] == pytest.approx(np.std(expected, ddof=1))
    assert zero["spot_count"] == 2  # A's repeats do not increase its weight.
    relative = next(r for r in item["summary"] if r["kind"] == "relative" and r["potential_v"] == -.1)
    assert relative["spot_count"] == 1 and relative["sd_cm1"] is None
    assert relative["sd_basis"] == "spatial_spot"  # Do not switch units at sparse potentials.
    assert _overview_snapshot(results) == before
    json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize(("molecule", "ratio"), [(m, v["ratio"]) for m, v in METHODS.items()])
def test_ratio_preserves_normalized_shift_and_spatial_sd(molecule, ratio):
    _, results = response_fixture()
    evidence = compute_cn_local_correction(results, {
        key: CNLocalSelection(molecule, ("region", "z", "z")) for key in results})
    for item in evidence["series"]:
        for row in item["spots"]:
            assert row["estimated_cm1"] == pytest.approx(ratio * row["primary_cm1"])
            zero_raw = next(r["primary_cm1"] for r in item["spots"]
                            if r["spot"] == row["spot"] and r["potential_v"] == 0)
            assert row["shift_cm1"] / row["zero_cm1"] == pytest.approx(
                (row["primary_cm1"] - zero_raw) / zero_raw, abs=1e-15)
        relative = next(r for r in item["summary"] if r["kind"] == "relative" and r["potential_v"] == -.1)
        assert relative["sd_cm1"] == pytest.approx(.1 * ratio)
        for fit in item["linear_fits"].values():
            assert fit["slope_sd_cm1_per_v"] == pytest.approx(ratio)
            assert fit["slope_sd_basis"] == "spatial_spot"
            assert fit["slope_sd_count"] == 3
            assert {sample["spot"] for sample in fit["sample_fits"]} == set("ABC")


@pytest.mark.parametrize(("molecule", "ratio"), [(m, v["ratio"]) for m, v in METHODS.items()])
def test_single_spot_repeat_sd_and_paired_own_zero_covariance(molecule, ratio):
    results = repeat_fixture()
    evidence = compute_cn_local_correction(results, {
        "dataset-0": CNLocalSelection(molecule, ("in", "z", "z"))})
    item, = evidence["series"]
    assert len(item["spots"]) == 2 and len(item["repeats"]) == 6
    rows = {(r["kind"], r["potential_v"]): r for r in item["summary"]}
    for row in rows.values():
        assert row["sd_basis"] == "repeat_sweep"
        assert row["spot_count"] == 1
        assert row["repeat_count"] == row["sample_count"] == 3
    assert rows["absolute", 0]["mean_cm1"] == pytest.approx(2260 * ratio)
    assert rows["absolute", 0]["sd_cm1"] == pytest.approx(10 * ratio)
    assert rows["absolute", -.1]["sd_cm1"] == pytest.approx(7 * ratio)
    assert rows["relative", -.1]["mean_cm1"] == pytest.approx(-5 * ratio)
    assert rows["relative", -.1]["sd_cm1"] == pytest.approx(3 * ratio)
    assert rows["relative", 0]["sd_cm1"] == 0  # Exact self-subtraction, not missing uncertainty.
    assert rows["relative", 0]["display_sd_cm1"] == pytest.approx(10 * ratio)
    assert rows["relative", 0]["display_sd_kind"] == "zero_reference_sd"
    assert rows["relative", -.1]["display_sd_cm1"] == rows["relative", -.1]["sd_cm1"]
    fig = build_cn_local_figure(evidence)
    FigureCanvasAgg(fig).draw()
    assert all(len(ax.containers) == 1 for ax in fig.axes)  # Both rows have error bars.
    segments = fig.axes[1].containers[0].lines[2][0].get_segments()
    zero_bar, = [s for s in segments if np.all(s[:, 0] == 0)]
    np.testing.assert_allclose(zero_bar[:, 1], [-10 * ratio, 10 * ratio])
    fig.clear()


def test_relative_zero_reference_sd_preserves_spatial_basis_and_exports():
    _, results = paired_fixture()
    evidence = compute_cn_local_correction(results, paired_selection())
    item, = evidence["series"]
    rows = {(r["kind"], r["potential_v"]): r for r in item["summary"]}
    zero = rows["relative", 0]
    # SPOT A's two records still count as one spatial observation, alongside C.
    assert zero["sample_count"] == 2 and zero["sd_basis"] == "spatial_spot"
    assert zero["sd_cm1"] == 0
    assert zero["display_sd_cm1"] == pytest.approx(3 * np.sqrt(2) * METHODS["PhCCCN"]["ratio"])
    assert zero["display_sd_cm1"] == rows["absolute", 0]["sd_cm1"]
    assert rows["relative", -.1]["display_sd_cm1"] is None
    exported = list(csv.DictReader(io.StringIO(cn_local_csv(evidence, summary=True).decode("utf-8-sig"))))
    exported_zero, = [r for r in exported if r["kind"] == "relative" and float(r["potential_v"]) == 0]
    assert float(exported_zero["sd_cm1"]) == 0
    assert float(exported_zero["display_sd_cm1"]) == zero["display_sd_cm1"]
    assert exported_zero["display_sd_kind"] == "zero_reference_sd"


def test_relative_zero_reference_sd_uses_only_known_paired_repeats():
    results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(replace(f, spot_folder="") if f.spot_folder == "SPOT A3" else f
                        for f in region.fits)
    item, = compute_cn_local_correction(results, paired_selection())["series"]
    rows = {(r["kind"], r["potential_v"]): r for r in item["summary"]}
    assert rows["absolute", 0]["sd_cm1"] is None
    assert rows["relative", 0]["sample_count"] == 2
    assert rows["relative", 0]["display_sd_cm1"] == pytest.approx(
        5 * np.sqrt(2) * METHODS["PhCCCN"]["ratio"])


def test_multiple_spots_preserve_existing_within_spot_source_mean():
    results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    source = next(f for f in region.fits if f.spot_folder == "SPOT A1" and f.voltage == 0)
    extra = replace(source, filepath="measured/SPOT A1/extra-zero.asc", components=(
        replace(source.components[0], center_cm1=2252.),))
    other = replace(source, filepath="measured/SPOT B1/0.0V.asc", spot_letter="B", spot_folder="SPOT B1",
                    components=(replace(source.components[0], center_cm1=2300.),))
    region.fits = (*region.fits, extra, other)
    item, = compute_cn_local_correction(results, paired_selection())["series"]
    a0 = next(r for r in item["spots"] if r["spot"] == "A" and r["potential_v"] == 0)
    assert a0["primary_cm1"] == np.mean([2250., 2260., 2270., 2252.])
    absolute = next(r for r in item["summary"] if r["kind"] == "absolute" and r["potential_v"] == 0)
    expected = np.array([a0["primary_cm1"], 2300.]) * METHODS["PhCCCN"]["ratio"]
    assert absolute["sd_basis"] == "spatial_spot"
    assert absolute["mean_cm1"] == pytest.approx(np.mean(expected))
    assert absolute["sd_cm1"] == pytest.approx(np.std(expected, ddof=1))


def test_phcccn_unchanged_when_all_lower_bands_removed():
    _, results = paired_fixture()
    expected = compute_cn_local_correction(results, paired_selection())
    results["dataset-0"] = with_regions(results["dataset-0"], (results["dataset-0"].region_results[1],))
    assert compute_cn_local_correction(results, paired_selection()) == expected


def test_missing_repeat_zero_excludes_only_that_relative_pair():
    results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(f for f in reversed(region.fits)
                        if not (f.spot_folder == "SPOT A3" and f.voltage == 0))
    item, = compute_cn_local_correction(results, paired_selection())["series"]
    ratio = METHODS["PhCCCN"]["ratio"]
    rows = {(r["kind"], r["potential_v"]): r for r in item["summary"]}
    assert rows["absolute", -.1]["sample_count"] == 3
    assert rows["relative", -.1]["sample_count"] == 2
    assert rows["relative", -.1]["mean_cm1"] == pytest.approx(-3.5 * ratio)
    assert rows["relative", -.1]["sd_cm1"] == pytest.approx(np.std([-2., -5.], ddof=1) * ratio)
    omitted = next(r for r in item["repeats"] if r["repeat_folder"] == "SPOT A3")
    assert omitted["shift_cm1"] is None
    assert omitted["relative_unavailable"] == "missing_own_repeat_measured_exact_0V"


def test_duplicate_records_and_multiple_records_in_a_sweep_do_not_inflate_n():
    results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    source = next(f for f in region.fits if f.spot_folder == "SPOT A1" and f.voltage == -.1)
    extra = replace(source, filepath="measured/SPOT A1/extra.asc", components=(
        replace(source.components[0], center_cm1=2250.),))
    region.fits = (*region.fits, source, extra)
    item, = compute_cn_local_correction(results, paired_selection())["series"]
    relative = next(r for r in item["summary"] if r["kind"] == "relative" and r["potential_v"] == -.1)
    assert relative["sample_count"] == 3
    assert relative["mean_cm1"] == pytest.approx(np.mean([-1., -5., -8.]) * METHODS["PhCCCN"]["ratio"])
    assert relative["sd_cm1"] == pytest.approx(np.std([-1., -5., -8.], ddof=1) * METHODS["PhCCCN"]["ratio"])


@pytest.mark.parametrize("excluded_second_spot", [False, True])
def test_conflicting_centres_for_one_source_are_excluded_with_reason(excluded_second_spot):
    results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    source = next(f for f in region.fits if f.spot_folder == "SPOT A1" and f.voltage == -.1)
    conflict = replace(source, components=(replace(source.components[0], center_cm1=2250.),))
    region.fits = (*region.fits, conflict)
    if excluded_second_spot:
        other = replace(source, filepath="measured/SPOT B1/extra.asc", spot_letter="B", spot_folder="SPOT B1")
        region.fits = (*region.fits, other, replace(other, components=conflict.components))
    item, = compute_cn_local_correction(results, paired_selection())["series"]
    relative = next(r for r in item["summary"] if r["kind"] == "relative" and r["potential_v"] == -.1)
    assert relative["sample_count"] == 2
    assert relative["sd_basis"] == "repeat_sweep"
    assert len(item["excluded"]) == (2 if excluded_second_spot else 1)
    assert item["excluded"][0] == {"spot": "A", "potential_v": -.1, "record": source.filepath,
                                    "reason": "ambiguous_duplicate_source_record"}


@pytest.mark.parametrize("unknown_identity", [False, True])
def test_one_repeat_or_unknown_repeat_identity_has_no_fabricated_sd(unknown_identity):
    results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    region.fits = (tuple(replace(f, spot_folder="") for f in region.fits) if unknown_identity
                   else tuple(f for f in region.fits if f.spot_folder == "SPOT A1"))
    item, = compute_cn_local_correction(results, paired_selection())["series"]
    assert all(r["sd_cm1"] is None for r in item["summary"])
    assert all(r["display_sd_cm1"] is None for r in item["summary"])
    if unknown_identity:
        assert all(r["mean_cm1"] is None for r in item["summary"] if r["kind"] == "relative")


def test_missing_mode_or_failed_dataset_does_not_borrow_other_dataset():
    _, results = paired_fixture()
    other = with_regions(results["dataset-0"], (results["dataset-0"].region_results[1],))
    results["dataset-0"] = with_regions(results["dataset-0"], (results["dataset-0"].region_results[0],))
    results["other"] = other
    evidence = compute_cn_local_correction(results, paired_selection())
    assert evidence["series"][0]["spots"] == []
    evidence = compute_cn_local_correction(results, paired_selection(), unavailable={"dataset-0": "failed"})
    assert evidence["series"][0]["excluded"] == [{"reason": "failed"}]


def test_ocv_failed_fits_and_missing_zero_are_not_fabricated():
    _, results = response_fixture([[-.1, .00001], [-.1]])
    result = results["dataset-0"]
    region = result.region_results[0]
    failed = replace(region.fits[0], filepath="bad.asc", voltage=0.0, success=False)
    # OCV is not equivalent to applied 0 V, even if its voltage field is zero.
    ocv = replace(region.fits[0], filepath="ocv.asc", voltage=0.0, is_voltage_applied=False)
    region.fits = (*region.fits, failed, ocv)
    evidence = compute_cn_local_correction(results, {"dataset-0": CNLocalSelection("PhCN", ("region", "z", "z"))})
    item, = evidence["series"]
    assert all(row["shift_cm1"] is None for row in item["spots"])
    assert {r.get("record") for r in item["excluded"]} == {"bad.asc", "ocv.asc"}
    assert all(r["mean_cm1"] is None for r in item["summary"] if r["kind"] == "relative")


def test_explicit_in_phase_role_warnings_and_export_receipts():
    _, results = paired_fixture()
    assert len(cn_peak_options(results["dataset-0"])) == 2
    selected = CNLocalSelection("PhCCCN", None)
    invalid = compute_cn_local_correction(results, {"dataset-0": selected})
    assert not invalid["series"][0]["spots"]
    region = results["dataset-0"].region_results[1]
    region.fits = tuple(replace(f, warnings=("component_identity_ambiguous",)) for f in region.fits)
    evidence = compute_cn_local_correction(results, paired_selection())
    assert evidence["series"][0]["warnings"] == ["component_identity_ambiguous"]
    rows = list(csv.DictReader(io.StringIO(cn_local_csv(evidence).decode("utf-8-sig"))))
    assert len(rows) == 4
    assert rows[0]["formula"] == "(2227.8192620 / 2399.6078217) * in-phase"
    assert json.loads(rows[0]["primary_sources"])["record_count"] == 2
    repeats = list(csv.DictReader(io.StringIO(cn_local_csv(evidence, repeats=True).decode("utf-8-sig"))))
    assert repeats and "repeat_id" in repeats[0] and "zero_cm1" in repeats[0]


def test_figure_has_shared_row_scales_and_no_connected_observations():
    _, results = response_fixture([[-.4, -.2, 0, .2, .4], [-.6, -.4, -.2, 0, .1]])
    evidence = compute_cn_local_correction(results, {
        "dataset-0": CNLocalSelection("PhCN", ("region", "z", "z")),
        "dataset-1": CNLocalSelection("CCPhCN", ("region", "z", "z"))})
    fig = build_cn_local_figure(evidence)
    FigureCanvasAgg(fig).draw()
    assert len(fig.axes) == 4
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    assert fig.axes[2].get_ylim() == fig.axes[3].get_ylim()
    for ax, item, kind in zip(fig.axes, evidence["series"] * 2,
                              ("absolute", "absolute", "relative", "relative")):
        assert ax.get_xlim() == pytest.approx((-.65, .45))
        np.testing.assert_array_equal(ax.get_xticks(), fig.axes[0].get_xticks())
        assert ax.get_legend() is None
        regression, = [line for line in ax.lines if line.get_gid() == "cn-local-ols"]
        fit = item["linear_fits"][kind]
        np.testing.assert_allclose(regression.get_xdata(), fit["potential_range_v"])
        np.testing.assert_allclose(regression.get_ydata(),
                                   regression.get_xdata() * fit["slope_cm1_per_v"] + fit["intercept_cm1"])
        label, = ax.texts
        assert label.get_text() == (f"{fit['slope_cm1_per_v']:.1f} ± "
                                    f"{fit['slope_sd_cm1_per_v']:.1f} cm⁻¹ V⁻¹")
        assert all(line.get_linestyle() in ("None", ":") for line in ax.lines if line is not regression)
    fig.clear()


def test_linear_fits_use_full_range_equal_potential_weight_and_free_intercept():
    _, results = response_fixture([[-.4, -.2, 0, .2, .4], [-.6, -.4, -.2, 0, .1]])
    # A curved response and unequal sampling expose accidental common-range or
    # raw-observation weighting. Stored-centre values are only changed in this fixture.
    region = results["dataset-0"].region_results[0]
    region.fits = tuple(replace(f, components=(replace(f.components[0],
        center_cm1=f.components[0].center_cm1 + 8 * f.voltage ** 2),)) for f in region.fits
        if not (f.spot_letter == "C" and f.voltage == -.4))
    before = _overview_snapshot(results)
    evidence = compute_cn_local_correction(results, {
        "dataset-0": CNLocalSelection("PhCN", ("region", "z", "z")),
        "dataset-1": CNLocalSelection("CCPhCN", ("region", "z", "z"))})
    for item in evidence["series"]:
        for kind, fit in item["linear_fits"].items():
            rows = [r for r in item["summary"] if r["kind"] == kind]
            x, y = [r["potential_v"] for r in rows], [r["mean_cm1"] for r in rows]
            expected = linear_regression(x, y)
            assert fit["potential_count"] == len(x)
            assert fit["potential_range_v"] == [min(x), max(x)]
            assert fit["slope_cm1_per_v"] == pytest.approx(expected.slope)
            assert fit["intercept_cm1"] == pytest.approx(expected.intercept)
            # Unit slopes use their own full ranges, even with unequal coverage.
            unit_slopes = []
            for sample in fit["sample_fits"]:
                unit = [r for r in item["spots"] if r["spot"] == sample["spot"]]
                ux = [r["potential_v"] for r in unit]
                uy = [r["estimated_cm1" if kind == "absolute" else "shift_cm1"] for r in unit]
                unit_fit = linear_regression(ux, uy)
                assert sample["slope_cm1_per_v"] == pytest.approx(unit_fit.slope)
                assert sample["potential_range_v"] == [min(ux), max(ux)]
                unit_slopes.append(unit_fit.slope)
            assert fit["slope_sd_cm1_per_v"] == pytest.approx(stdev(unit_slopes))
        changed_sd = [dict(r, sd_cm1=1000, display_sd_cm1=0) for r in item["summary"]]
        for kind, fit in _linear_fits(changed_sd).items():
            assert fit == {key: item["linear_fits"][kind][key] for key in fit}
    assert evidence["series"][0]["linear_fits"]["relative"]["intercept_cm1"] != pytest.approx(0)
    assert _overview_snapshot(results) == before


@pytest.mark.parametrize("slope", [-2., 0., 3.])
def test_linear_fits_keep_slope_sign_and_reject_insufficient_finite_potentials(slope):
    rows = [dict(kind="relative", potential_v=x, mean_cm1=1 + slope*x) for x in [-.4, 0, .2]]
    fit = _linear_fits(rows)["relative"]
    assert fit["slope_cm1_per_v"] == pytest.approx(slope)
    assert fit["intercept_cm1"] == pytest.approx(1)
    for incomplete in ([], rows[:2], [rows[0]] * 3,
                       [rows[0], rows[1], dict(rows[2], mean_cm1=float("nan"))]):
        missing = _linear_fits(incomplete)["relative"]
        assert missing["unavailable"] == "fewer_than_three_distinct_potentials"
        assert "slope_cm1_per_v" not in missing


@pytest.mark.parametrize("omission", ["none", "zero", "identity", "short"])
def test_single_spot_slope_sd_preserves_repeat_pairing_and_missingness(omission):
    results = repeat_fixture()
    region = results["dataset-0"].region_results[0]
    fits = list(region.fits)
    for source in region.fits:
        if source.voltage != 0:
            continue
        index = int(source.spot_folder[-1]) - 1
        for voltage in (.1, .2):
            fits.append(replace(source, voltage=voltage,
                filepath=f"measured/{source.spot_folder}/{voltage:.1f}V.asc",
                components=(replace(source.components[0],
                    center_cm1=2250 + 10 * index + (20 + 30 * index) * voltage),)))
    if omission == "zero":
        fits = [f for f in fits if not (f.spot_folder == "SPOT A3" and f.voltage == 0)]
    elif omission == "identity":
        fits = [replace(f, spot_folder="") if f.spot_folder == "SPOT A3" else f for f in fits]
    elif omission == "short":
        fits = [f for f in fits if f.spot_folder == "SPOT A1" or f.voltage <= 0]
    region.fits = tuple(fits)
    before = _overview_snapshot(results)
    evidence = compute_cn_local_correction(results, paired_selection())
    item, = evidence["series"]
    ratio = METHODS["PhCCCN"]["ratio"]
    for kind, fit in item["linear_fits"].items():
        count = 1 if omission == "short" else 2 if (
            omission == "identity" or (omission == "zero" and kind == "relative")) else 3
        assert fit["slope_sd_basis"] == "repeat_sweep"
        assert fit["slope_sd_count"] == count
        slopes = [sample["slope_cm1_per_v"] for sample in fit["sample_fits"]
                  if "slope_cm1_per_v" in sample]
        assert slopes == pytest.approx([20 * ratio, 50 * ratio, 80 * ratio][:count])
        if count > 1:
            assert fit["slope_sd_cm1_per_v"] == pytest.approx(stdev(slopes))
            assert "slope_sd_unavailable" not in fit
        else:
            assert fit["slope_sd_cm1_per_v"] is None
            assert fit["slope_sd_unavailable"]
    assert _overview_snapshot(results) == before
    json.dumps(evidence, allow_nan=False)
    if omission == "short":
        figure = build_cn_local_figure(evidence)
        assert all("SD n/a" in ax.texts[0].get_text() and "±" not in ax.texts[0].get_text()
                   for ax in figure.axes)
        figure.clear()
