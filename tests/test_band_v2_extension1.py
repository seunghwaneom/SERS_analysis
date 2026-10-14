"""Frozen extension ordering, raw construction, noise and bounded real pipeline."""

from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

from scripts import band_v2_extension1 as extension
from sers_core.background_sensitivity import file_sha256
from sers_core.models import composite_pseudo_voigt
from sers_core.pipeline import _build_staged_region_input, _prepare_staged_working_records
from sers_core.preprocess import ProjectBaselineProvider
from tests.test_band_v2_stage2_script import _tiny_context


def _full_context(tmp_path):
    context = _tiny_context(tmp_path)
    source = next(iter(context.records_by_id.values()))
    source = replace(
        source,
        wavenumbers=np.concatenate(([2100.0, 2120.0, 2140.0], source.wavenumbers, [2290.0, 2320.0, 2350.0])),
        intensities=np.concatenate(([19001.0, 18002.0, 17003.0], source.intensities, [16001.0, 17002.0, 18003.0])),
    )
    working = _prepare_staged_working_records(
        [source], context.config, context.plan.acquisition_profile, cancel_check=None,
    )
    inputs = _build_staged_region_input(
        working, context.region, context.plan, ProjectBaselineProvider(), cancel_check=None,
    )
    return replace(context, inputs=inputs, records_by_id={source.filepath: source})


def test_condition_order_and_seed_formula():
    conditions = extension.registered_conditions()
    assert len(conditions) == 54
    assert Counter(c.block for c in conditions) == {1: 5, 2: 24, 3: 15, 4: 6, 5: 4}
    assert [(c.spot, c.scenario) for c in conditions if c.block == 2] == [
        (spot, scenario) for spot in "BCDEFG" for scenario in (1, 2, 3, 4)
    ]
    assert [(c.base, c.scenario) for c in conditions if c.block == 3] == [
        (base, scenario) for base in ("B2", "B3", "B4") for scenario in (1, 2, 3, 4, 5)
    ]
    assert [c.scenario for c in conditions if c.block == 4] == [6, 7, 8, 9, 10, 11]
    assert [(c.scenario, c.noise) for c in conditions if c.block == 5] == [
        (1, "ar1"), (1, "drift"), (2, "ar1"), (2, "drift"),
    ]
    seeds = []
    for block in range(1, 6):
        members = [c for c in conditions if c.block == block]
        assert [c.condition_index for c in members] == list(range(1, len(members) + 1))
        for c in members:
            for replicate in range(50):
                expected = 20261014 + 100000 * block + 1000 * c.condition_index + replicate
                assert extension.series_seed(c, replicate) == expected
                seeds.append(expected)
    assert len(set(seeds)) == 54 * 50


def test_full_range_preserves_real_outside_intensities_and_raw_order(tmp_path):
    context = _full_context(tmp_path)
    source, grid, background, _ = extension.source_setup(context, "A")
    source = replace(source, wavenumbers=source.wavenumbers[::-1], intensities=source.intensities[::-1])
    condition = extension.registered_conditions()[0]
    replacement = background + np.arange(grid.size)
    raw = extension.construct_raw_record(source, grid, replacement, condition, 3, "test")
    outside = (source.wavenumbers < grid[0]) | (source.wavenumbers > grid[-1])
    assert outside.sum() == 6
    np.testing.assert_array_equal(raw.wavenumbers, source.wavenumbers)
    np.testing.assert_array_equal(raw.intensities[outside], source.intensities[outside])
    inside_order = np.argsort(raw.wavenumbers[~outside])
    np.testing.assert_array_equal(raw.intensities[~outside][inside_order], replacement)
    assert raw.voltage == -0.3


def test_ar1_stationary_marginal_sigma_and_spatial_correlation():
    sigma = 7.5
    noise = extension.draw_noise(np.random.default_rng(20261014), sigma, 200000, "ar1")
    assert abs(noise.mean()) < 0.05 * sigma
    assert noise.std(ddof=1) == pytest.approx(sigma, rel=0.015)
    assert np.corrcoef(noise[:-1], noise[1:])[0, 1] == pytest.approx(0.5, abs=0.015)
    rng = np.random.default_rng(71)
    raw = rng.normal(0, sigma, 4)
    expected = raw.copy()
    for i in range(1, 4):
        expected[i] = 0.5 * expected[i - 1] + np.sqrt(0.75) * raw[i]
    np.testing.assert_array_equal(
        extension.draw_noise(np.random.default_rng(71), sigma, 4, "ar1"), expected,
    )


def test_drift_is_linear_positive_signal_axis_offset():
    condition = next(c for c in extension.registered_conditions() if c.block == 5 and c.noise == "drift")
    offsets = [extension.drift_offset("drift", i) for i in range(7)]
    np.testing.assert_allclose(offsets, np.linspace(0, 0.1, 7), atol=1e-16, rtol=0)
    assert extension.drift_offset("ar1", 6) == 0
    x = np.linspace(2210, 2240, 121)
    stationary = replace(condition, noise="independent")
    for i, potential in enumerate(extension.stage2.POTENTIALS):
        np.testing.assert_array_equal(
            extension.signal(x, condition, float(potential), i),
            extension.signal(x - offsets[i], stationary, float(potential), i),
        )


def test_raw_background_ramps_and_doublet_generator():
    conditions = extension.registered_conditions()
    x = np.asarray([2175.0, 2200.0, 2225.6, 2251.2, 2276.2])
    offset = next(c for c in conditions if c.scenario == 9)
    tilt = next(c for c in conditions if c.scenario == 10)
    np.testing.assert_array_equal(extension.background_ramp(x, offset, -0.6), np.zeros(5))
    np.testing.assert_array_equal(extension.background_ramp(x, offset, 0), np.full(5, 50.0))
    end_tilt = extension.background_ramp(x, tilt, 0)
    assert end_tilt[2] == 0
    assert end_tilt[3] - end_tilt[1] == pytest.approx(50)
    assert end_tilt[0] < end_tilt[1] and end_tilt[-1] > end_tilt[-2]
    doublet = next(c for c in conditions if c.base == "B4" and c.scenario == 1)
    sigma = 10 / extension._component_fwhm_cm1(1, 0.3, 0)
    expected = composite_pseudo_voigt(
        x, np.asarray([500, 2222.5, sigma, 0.3, 0, 500, 2228.5, sigma, 0.3, 0]),
        family="asymmetric_pseudo_voigt", component_count=2,
    )
    np.testing.assert_array_equal(extension.signal(x, doublet, 0, 6), expected)


def test_registered_csv_comparison_decodes_remaining_numeric_and_json_fields():
    condition = extension.registered_conditions()[0]
    registered = []
    for value in (1.0, 3.0):
        row = {
            "scenario": 1, "window": "W_full", "background": "B_none",
            "descriptor": "C", "translation_slope": "0.0",
        }
        for estimator in ("ols", "wls"):
            row.update({
                f"{estimator}_slope": value, f"{estimator}_se": 0.5,
                f"{estimator}_record_refusals": "0", f"{estimator}_exclusions": "[]",
            })
        registered.append(row)
    summary = {
        **condition.fields(), "descriptor": "C", "window": "W_full", "background": "B_none",
        "estimator": "ols", "units": "cm-1 / V", "n_valid_slopes": 2,
        "mean_slope": 4.0, "sd": 3.0, "mean_reported_se": 0.75,
    }
    comparison = extension.compare_stage2([summary], registered)[0]
    assert comparison["context_only_mean"] == 2.0
    assert comparison["context_only_sd"] == pytest.approx(np.sqrt(2))
    assert comparison["context_only_mean_se"] == 0.5
    assert comparison["full_range_minus_context_only_mean"] == 2.0
    assert comparison["full_range_minus_context_only_mean_se"] == 0.25
    assert comparison["context_only_n_valid"] == 2
    assert registered[0]["translation_slope"] == "0.0"
    assert registered[0]["ols_exclusions"] == "[]"


def test_tiny_r2_end_to_end_outputs_and_references(tmp_path):
    context = _full_context(tmp_path)
    condition = extension.registered_conditions()[1]
    results = extension.run_characterization(context, replicates=2, conditions=(condition,))
    slopes, references = results
    assert len(slopes) == 2 * 21 and len(references) == 2 * 21
    assert {r["replicate"] for r in slopes} == {0, 1}
    assert all(r["seed"] == extension.series_seed(condition, r["replicate"]) for r in slopes)
    assert all(r["n_records"] == 7 for r in slopes)
    assert all(r["n_ols"] + len(r["ols_exclusions"]) == 7 for r in slopes)
    assert all(r["n_wls"] + len(r["wls_exclusions"]) == 7 for r in slopes)
    assert not any(r["descriptor"] == "C_f_0_50" for r in slopes)
    assert not any(r["window"] == "W_inner" and r["descriptor"] == "C_half" for r in slopes)
    assert {(r["descriptor"], r["background"]) for r in slopes if r["descriptor"] in ("M2_signed", "R_core")} == {
        ("M2_signed", "B_none"), ("M2_signed", "B_endpoint"), ("R_core", "B_none"),
    }
    for row in slopes:
        if row["descriptor"] in ("M2_signed", "R_core"):
            assert len(row["descriptor_record_flags"]) == 7
            assert row["descriptor_flag_name"] == (
                "negative_M2_flag" if row["descriptor"] == "M2_signed"
                else "ratio_outside_unit_interval_flag"
            )
        else:
            assert row["descriptor_record_flags"] == []
    for ref in references:
        incompatible = ref["descriptor"] in ("A", "M2_signed", "R_core")
        assert (ref["imposed_translation_slope"] is None) == incompatible
        if incompatible:
            assert ref["imposed_translation_slope_reason"] == "dimensionally_invalid_reference"
        else:
            assert ref["imposed_translation_slope"] == 1.5
    output = tmp_path / "results"
    extension.write_outputs(output, results, [], {"report_only": True}, replicates=2)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {
        "conditions": 1, "replicates_per_condition": 2, "descriptor_conditions": 21,
        "slope_rows": 42, "summary_rows": 42, "reference_rows": 42,
        "joint_vectors": 2, "raw_records": 14, "noise_free_raw_records": 7,
    }
    assert all(file_sha256(output / name) == digest for name, digest in manifest["outputs_sha256"].items())
    covariance = json.loads((output / "joint_covariance.json").read_text(encoding="utf-8"))
    assert len(covariance[condition.condition_id]["descriptor_order"]) == 21
    assert covariance[condition.condition_id]["diagnostics"]["n_requested"] == 2
    summaries = extension.summarize(slopes, references, 2)
    for row in summaries:
        assert row["n_requested"] == 2
        if row["descriptor"] in ("A", "M2_signed", "R_core"):
            assert row["bias_against_imposed_translation_slope"] is None
            assert row["rmse_against_imposed_translation_slope"] is None
        assert row["record_refusals"] >= 0
