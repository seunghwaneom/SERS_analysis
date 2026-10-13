"""Fast contracts for the separate context-only Stage-2 correction report."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import band_v2_stage2_correction as correction
from scripts import band_v2_stage2_pipeline as stage2
from test_band_v2_stage2_script import _tiny_context


def _row(replicate, slope, se, descriptor="C"):
    return {
        "scenario": 2, "scenario_name": "translation", "replicate": replicate,
        "window": "W_full", "background": "B_none", "descriptor": descriptor,
        "ols_slope": slope, "ols_se": se, "ols_reason": None,
        "wls_slope": slope, "wls_se": se, "wls_reason": None,
    }


def _reference(descriptor="C", estimator="ols"):
    return {
        "scenario": 2, "scenario_name": "translation", "window": "W_full",
        "background": "B_none", "descriptor": descriptor, "estimator": estimator,
        "imposed_translation_slope": None if descriptor == "A" else 1.5,
        "imposed_translation_slope_reason": "dimensionally_invalid_reference"
        if descriptor == "A" else None,
        "clean_native_descriptor_slope": 1.2,
        "noise_free_pipeline_descriptor_slope": 1.1,
    }


def test_mcse_and_paired_se_formulas():
    slopes = [_row(0, 1.0, 0.2), _row(1, 3.0, 0.4), _row(2, 5.0, None),
              _row(3, None, 0.8), _row(4, float("nan"), float("nan"))]
    for estimator in ("ols", "wls"):
        row = correction.summarize_correction(
            slopes, [_reference(estimator=estimator)], n_requested=5,
        )[0]
        assert row["n_requested"] == 5
        assert row["n_valid_slopes"] == 3
        assert row["n_valid_se"] == 3
        assert row["paired_n_for_se_sd_comparison"] == 2
        assert row["mean_slope"] == 3.0
        assert row["sd"] == 2.0
        assert row["mean_slope_mcse"] == pytest.approx(2 / np.sqrt(3))
        assert row["sd_mcse"] == 1.0
        assert row["mean_reported_se"] == pytest.approx(0.3)
        assert row["rms_reported_se"] == pytest.approx(np.sqrt(0.1))
        assert row["paired_slope_sd"] == pytest.approx(np.sqrt(2))
        assert row["mean_reported_se_over_paired_sd"] == pytest.approx(0.3 / np.sqrt(2))
        assert row["bias_against_imposed_translation_slope"] == 1.5
        assert row["rmse_against_imposed_translation_slope"] == pytest.approx(
            np.sqrt(np.mean((np.asarray([1, 3, 5]) - 1.5)**2)),
        )


@pytest.mark.parametrize("slopes, expected_n", [([], 0), ([_row(0, 1.0, 0.0)], 1)])
def test_sd_mcse_unavailable_without_two_slopes(slopes, expected_n):
    row = correction.summarize_correction(slopes, [_reference()], n_requested=1)[0]
    assert row["n_valid_slopes"] == expected_n
    assert row["sd"] is None
    assert row["sd_mcse"] is None
    assert row["mean_slope_mcse"] is None


@pytest.fixture
def identity_references(tmp_path, monkeypatch):
    context = _tiny_context(tmp_path)
    original_source_setup = stage2.source_setup
    source, grid, _, sigma = original_source_setup(context)
    zero_background = np.zeros(grid.size)
    context = replace(context, inputs=replace(
        context.inputs, baseline_values=(zero_background,),
    ))
    monkeypatch.setattr(stage2, "source_setup", lambda _: (source, grid, zero_background, sigma))
    monkeypatch.setattr(
        correction, "_prepare_staged_working_records",
        lambda raw, config, profile, cancel_check: raw,
    )

    def identity_inputs(raw, region, plan, provider, cancel_check):
        return SimpleNamespace(
            x_values=[record.wavenumbers for record in raw],
            corrected_y_values=[record.intensities for record in raw],
            sigma_values=[np.full(grid.size, sigma) for _ in raw],
            fit_masks=[context.inputs.fit_masks[0] for _ in raw],
        )

    monkeypatch.setattr(correction, "_build_staged_region_input", identity_inputs)
    return correction.compute_reference_slopes(context)


def test_area_translation_reference_is_dimensionally_invalid(identity_references):
    area = [row for row in identity_references if row["descriptor"] == "A"]
    assert len(area) == 5 * 4 * 2
    assert all(row["imposed_translation_slope"] is None for row in area)
    assert all(row["imposed_translation_slope_reason"] == "dimensionally_invalid_reference"
               for row in area)
    assert all(row["clean_native_descriptor_slope"] is not None
               and row["noise_free_pipeline_descriptor_slope"] is not None for row in area)
    summary = correction.summarize_correction(
        [_row(0, 2.0, 0.3, "A"), _row(1, 4.0, 0.4, "A")],
        [_reference("A")], n_requested=2,
    )[0]
    assert summary["bias_against_imposed_translation_slope"] is None
    assert summary["rmse_against_imposed_translation_slope"] is None
    assert summary["bias_against_clean_native_descriptor_slope"] == pytest.approx(1.8)
    assert summary["rmse_against_noise_free_pipeline_descriptor_slope"] is not None


def test_zero_background_identity_pipeline_matches_clean_native(identity_references):
    assert len(identity_references) == 5 * 18 * 2
    for row in identity_references:
        assert row["clean_native_descriptor_slope"] is not None
        assert row["noise_free_pipeline_descriptor_slope"] == row["clean_native_descriptor_slope"]
        assert row["noise_free_pipeline_descriptor_slope_reason"] == row["clean_native_descriptor_slope_reason"]
        assert row["noise_free_pipeline_descriptor_slope_n_records"] == 7


def test_exact_alias_is_dropped_once_per_condition():
    rows = [_row(r, float(r), 0.1, name)
            for r in range(3) for name in ("C_half", "C_f_0_50", "C")]
    joint = correction.build_joint_descriptor_vectors(rows)
    assert joint["descriptor_order"] == ["C(W_full,B_none)", "C_half(W_full,B_none)"]
    assert joint["dropped_aliases"] == ["C_f_0_50(W_full,B_none)"]
    assert joint["replicate_ids"] == [0, 1, 2]
    assert joint["values"] == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    assert not joint["registered_alias_already_omitted"]
    covariance = correction.estimate_joint_descriptor_covariance(joint)
    np.testing.assert_array_equal(covariance["covariance"], [[1.0, 1.0], [1.0, 1.0]])
    np.testing.assert_array_equal(covariance["correlation"], [[1.0, 1.0], [1.0, 1.0]])
    assert covariance["dropped_aliases"] == joint["dropped_aliases"]


def test_joint_covariance_uses_complete_replicates_without_imputation():
    rows = [_row(0, 1.0, 0.1), _row(1, 3.0, 0.1), _row(2, 100.0, 0.1),
            _row(0, 2.0, 0.1, "A"), _row(1, 6.0, 0.1, "A"),
            _row(2, None, None, "A")]
    joint = correction.build_joint_descriptor_vectors(rows)
    assert joint["values"][2] == [None, 100.0]
    assert joint["unavailable_reasons"][2] == {"A(W_full,B_none)": "unavailable_ols_slope"}
    result = correction.estimate_joint_descriptor_covariance(joint)
    assert result["replicate_ids"] == [0, 1]
    assert result["diagnostics"]["n_complete"] == 2
    np.testing.assert_allclose(result["covariance"], [[8.0, 4.0], [4.0, 2.0]])
    np.testing.assert_allclose(result["correlation"], np.ones((2, 2)))


def test_constant_descriptor_has_unavailable_correlation():
    joint = correction.build_joint_descriptor_vectors([_row(0, 1.0, 0.1), _row(1, 1.0, 0.1)])
    result = correction.estimate_joint_descriptor_covariance(joint)
    assert result["covariance"] == [[0.0]]
    assert result["correlation"] == [[None]]


def test_output_destination_must_be_new(tmp_path):
    with pytest.raises(SystemExit) as result:
        correction.main([
            "--analysis-plan", "unused.json", "--base-dir", str(tmp_path),
            "--analysis-type", "nir", "--region-id", "unused", "--output-dir", str(tmp_path),
        ])
    assert result.value.code == 2
