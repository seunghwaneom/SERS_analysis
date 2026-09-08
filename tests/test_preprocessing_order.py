from dataclasses import replace
import json

import numpy as np
import pytest

from sers_core import pipeline
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    built_in_acquisition_profile,
    validate_acquisition_profile,
)
from sers_core.types import (
    BaselineChallengeSpec, BaselineSpec, SpectralRecord, canonical_json_bytes,
    freeze_json_mapping,
)


def _fixture():
    base = built_in_acquisition_profile()
    profile = validate_acquisition_profile(replace(
        base,
        discovery=replace(
            base.discovery,
            baseline=BaselineSpec(
                method="endpoint", parameters=freeze_json_mapping({}),
                context_pad_cm1=25.0, provider="project_endpoint",
                provider_version="project-endpoint/v1",
                irregular_grid_policy="uniform_baseline_interpolation",
            ),
            challengers=BaselineChallengeSpec(
                enabled=False, methods=(), center_drift_cm1=1.0,
                width_relative_drift=0.25, count_mismatch_is_sensitive=True,
            ),
        ),
    ))
    config = AnalysisConfig(
        base_dir="/synthetic", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in", profile_base_id="nir-cn-v1", verbose=False,
    )
    x = np.linspace(1700.0, 2700.0, 4001)
    clean = 0.002 * np.sin(2.0 * np.pi * np.arange(x.size) / 40.0) + 120.0 + 0.03 * (x - 2200.0) + 12.0 * np.exp(-0.5 * ((x - 2240.0) / 1.0) ** 2)
    y = clean.copy()
    for index, magnitude in ((720, 400.0), (1960, 400.0), (3240, -400.0)):
        y[index] += magnitude
    record = SpectralRecord(
        "/synthetic/full.asc", None, 0.0, 0, "SPOT A1", "A", x[::-1], y[::-1], {},
    )
    return record, config, clean


def test_discovery_removes_impulses_over_full_raw_range_before_background():
    record, config, clean = _fixture()
    original_x, original_y = record.wavenumbers.copy(), record.intensities.copy()
    result = pipeline.run_analysis_on_records([record], config)
    working = result.records[0]
    assert working.metadata["despike"]["enabled"] is True
    assert set(working.metadata["despike"]["corrected_indices"]) == {720, 1960, 3240}
    slope = working.metadata["endpoint_leveling"]["slope_intensity_per_cm1"]
    np.testing.assert_allclose(
        working.intensities, clean - slope * (working.wavenumbers - 2200.0), atol=1e-12,
    )
    np.testing.assert_array_equal(record.wavenumbers, original_x)
    np.testing.assert_array_equal(record.intensities, original_y)


def test_native_full_range_is_leveled_before_any_discovery_crop():
    record, config, clean = _fixture()
    result = pipeline.run_analysis_on_records([record], config)
    working = result.records[0]
    np.testing.assert_array_equal(working.wavenumbers, record.wavenumbers[::-1])
    assert working.intensities[0] == pytest.approx(working.intensities[-1], abs=1e-10)
    assert working.intensities[0] == pytest.approx(120.0)
    assert np.max(working.intensities) > 100.0
    assert working.metadata["endpoint_leveling"]["source_range_cm1"] == [1700.0, 2700.0]


def test_full_source_leveling_precedes_shared_discovery_context(monkeypatch):
    record, config, _ = _fixture()
    second = replace(
        record, filepath='/synthetic/short.asc', voltage=1.0,
        wavenumbers=record.wavenumbers[400:-400].copy(),
        intensities=record.intensities[400:-400].copy(),
    )
    calls = []
    estimate = pipeline.ProjectBaselineProvider.estimate

    def capture(self, x, y, spec, *, cancel_check=None):
        calls.append((x.copy(), y.copy()))
        return estimate(self, x, y, spec, cancel_check=cancel_check)

    monkeypatch.setattr(pipeline.ProjectBaselineProvider, 'estimate', capture)
    result = pipeline.run_analysis_on_records([record, second], config)
    first = result.records[0]
    assert first.metadata['endpoint_leveling']['source_range_cm1'] == [1700.0, 2700.0]
    assert calls[0][0][0] == 1775.0
    assert calls[0][0][-1] == 2625.0
    mask = (first.wavenumbers >= 1775.0) & (first.wavenumbers <= 2625.0)
    np.testing.assert_array_equal(calls[0][1], first.intensities[mask])
    assert first.metadata['endpoint_leveling']['anchor_wavenumber_cm1'] == 2200.0


def test_discovery_processing_order_and_stage_audits_are_serializable():
    from sers_core.preprocess import FULL_RANGE_PREPROCESSING_ORDER
    record, config, _ = _fixture()
    result = pipeline.run_analysis_on_records([record], config)
    provenance = json.loads(canonical_json_bytes(result.draft.preprocessing_provenance))
    execution = provenance['discovery_execution']
    assert execution['processing_order'][:4] == list(FULL_RANGE_PREPROCESSING_ORDER)
    assert execution['processing_order'].index('endpoint_level_full_range') < execution['processing_order'].index('baseline_correct_context')
    primary = execution['primary_records'][0]
    assert primary['endpoint_leveling'] == result.records[0].metadata['endpoint_leveling']
    assert primary['despike']['output_sha256'] == primary['endpoint_leveling']['input_sha256']


def test_disabled_stages_preserve_native_values_and_explicit_audits():
    record, config, _ = _fixture()
    config = replace(config, endpoint_leveling_enabled=False, despike_enabled=False)
    result = pipeline.run_analysis_on_records([record], config)
    working = result.records[0]
    np.testing.assert_array_equal(working.intensities, record.intensities[::-1])
    assert working.metadata['endpoint_leveling']['status'] == 'disabled'
    assert working.metadata['endpoint_leveling']['slope_intensity_per_cm1'] == 0.0
    assert working.metadata['despike']['corrected_indices'] == []


@pytest.mark.parametrize('normalization', ['none', 'minmax', 'background_match'])
def test_optional_normalization_follows_identical_native_leveling(normalization):
    from sers_core.preprocess import replay_full_range_preprocessing
    record, config, _ = _fixture()
    result = pipeline.run_analysis_on_records([record], replace(config, spectrum_normalization=normalization))
    native = pipeline._prepare_staged_working_records([record], config, config.acquisition_profile, cancel_check=None)[0]
    actual = result.records[0]
    assert actual.metadata['endpoint_leveling'] == native.metadata['endpoint_leveling']
    stages = replay_full_range_preprocessing(record, actual.metadata)
    np.testing.assert_array_equal(stages['leveled'], native.intensities)
    if normalization == 'minmax':
        assert actual.intensities.min() == 0.0
        assert actual.intensities.max() == 1.0


@pytest.mark.parametrize('legacy_field', ['schema', 'endpoint_leveling', 'processing_order'])
def test_old_preprocessing_provenance_cannot_silently_enable_new_algorithm(legacy_field):
    from sers_core.config import build_analysis_plan_draft
    record, config, _ = _fixture()
    provenance = pipeline._staged_preprocessing_provenance(config)
    del provenance[legacy_field]
    plan = build_analysis_plan_draft(
        lifecycle='needs_discovery', acquisition_profile=config.acquisition_profile,
        preprocessing_provenance=provenance,
    )
    with pytest.raises(ValueError, match='preprocessing provenance is missing'):
        pipeline.run_analysis_on_records([record], config, plan)


@pytest.mark.parametrize('changed', [{'endpoint_leveling_enabled': False}, {'endpoint_leveling_fraction': 0.04}])
def test_changed_leveling_settings_invalidate_discovered_plan(changed):
    record, config, _ = _fixture()
    discovered = pipeline.run_analysis_on_records([record], config)
    with pytest.raises(ValueError, match='endpoint_leveling.*does not match'):
        pipeline.run_analysis_on_records([record], replace(config, **changed), discovered.draft)


@pytest.mark.parametrize('fraction', [0, -0.01, 0.3, float('nan'), float('inf'), True])
def test_invalid_leveling_fraction_rejected(fraction):
    record, config, _ = _fixture()
    with pytest.raises(ValueError, match='endpoint_leveling_fraction'):
        replace(config, endpoint_leveling_fraction=fraction)


def test_endpoint_leveling_uses_nonuniform_x_and_preserves_peak_shape_and_offset():
    from sers_core.preprocess import level_full_range_endpoints
    x = np.linspace(1700.0, 2700.0, 2001) + 0.08 * np.sin(np.arange(2001) * 0.4)
    x[0], x[-1] = 1700.0, 2700.0
    peak = 30.0 * np.exp(-0.5 * ((x - 2240.0) / 0.7) ** 2)
    y = 110.0 + 0.08 * (x - 2200.0) + peak
    original_x, original_y = x.copy(), y.copy()
    output, audit = level_full_range_endpoints(x, y)
    np.testing.assert_allclose(output, 110.0 + peak, atol=1e-12)
    assert audit['slope_intensity_per_cm1'] == pytest.approx(0.08, abs=1e-14)
    assert audit['output_endpoint_levels'][0] == pytest.approx(audit['output_endpoint_levels'][1], abs=1e-12)
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(np.diff(output, n=2), np.diff(y - audit['slope_intensity_per_cm1'] * (x - 2200.0), n=2))
    assert not np.shares_memory(output, y)


def test_robust_endpoint_support_resists_single_edge_extremes_and_noise():
    from sers_core.preprocess import level_full_range_endpoints
    rng = np.random.default_rng(32)
    x = np.cumsum(rng.uniform(0.4, 1.6, 1001)) + 1700.0
    y = 70.0 + 0.06 * (x - (x[0] + x[-1]) / 2.0) + rng.normal(0, 0.04, x.size)
    y[0] += 1000.0
    y[-1] -= 1000.0
    output, audit = level_full_range_endpoints(x, y)
    assert audit['output_endpoint_levels'][0] == pytest.approx(audit['output_endpoint_levels'][1], abs=1e-12)
    assert audit['slope_intensity_per_cm1'] == pytest.approx(0.06, abs=0.0001)
    assert audit['left_support']['count'] >= 3
    assert audit['right_support']['count'] >= 3
    assert abs(output[0] - output[-1]) > 1000.0
    assert audit['rescaled'] is False


def test_endpoint_leveling_flat_short_disabled_and_unit_scaling():
    from sers_core.preprocess import level_full_range_endpoints
    x = np.linspace(0.0, 100.0, 101)
    flat, audit = level_full_range_endpoints(x, np.full(x.size, 31.0))
    np.testing.assert_array_equal(flat, np.full(x.size, 31.0))
    assert audit['status'] == 'applied'
    assert audit['slope_intensity_per_cm1'] == 0.0
    short, audit = level_full_range_endpoints(x[:5], np.arange(5.0))
    np.testing.assert_array_equal(short, np.arange(5.0))
    assert audit['status'] == 'skipped_insufficient_edge_support'
    y = 10.0 + 0.3 * (x - 50.0) + np.exp(-((x - 50.0) / 5.0) ** 2)
    output, audit = level_full_range_endpoints(x, y)
    scaled, scaled_audit = level_full_range_endpoints(x, y * 1e-8 + 4e-8)
    np.testing.assert_allclose(scaled, output * 1e-8 + 4e-8, rtol=1e-14, atol=1e-22)
    assert scaled_audit['slope_intensity_per_cm1'] == pytest.approx(audit['slope_intensity_per_cm1'] * 1e-8)
    disabled, disabled_audit = level_full_range_endpoints(x, y, enabled=False)
    np.testing.assert_array_equal(disabled, y)
    assert disabled_audit['status'] == 'disabled'


def test_replay_rejects_altered_raw_corrections_and_coherently_forged_tilt():
    from copy import deepcopy
    from sers_core.preprocess import replay_full_range_preprocessing, _spectrum_array_sha256
    record, config, _ = _fixture()
    working = pipeline._prepare_staged_working_records([record], config, config.acquisition_profile, cancel_check=None)[0]
    stages = replay_full_range_preprocessing(record, working.metadata)
    np.testing.assert_array_equal(stages['leveled'], working.intensities)
    mutated_raw = replace(record, intensities=record.intensities + 0.1)
    with pytest.raises(ValueError, match='Despike audit'):
        replay_full_range_preprocessing(mutated_raw, working.metadata)
    edited = deepcopy(working.metadata)
    edited['despike']['corrected_values_after'][0] += 1.0
    with pytest.raises(ValueError, match='Despike audit'):
        replay_full_range_preprocessing(record, edited)
    forged = deepcopy(working.metadata)
    audit = forged['endpoint_leveling']
    audit['slope_intensity_per_cm1'] += 0.1
    fake_y = stages['despiked'] - audit['slope_intensity_per_cm1'] * (stages['x'] - audit['anchor_wavenumber_cm1'])
    audit['output_sha256'] = _spectrum_array_sha256(stages['x'], fake_y)
    with pytest.raises(ValueError, match='Endpoint leveling audit'):
        replay_full_range_preprocessing(record, forged)


@pytest.mark.parametrize("edge", [1704.0, 2696.0])
def test_resolved_narrow_peak_inside_edge_support_survives_full_preprocessing(edge):
    record, config, _ = _fixture()
    x = record.wavenumbers[::-1].copy()
    peak = 20.0 * np.exp(-0.5 * ((x - edge) / 0.8) ** 2)
    y = 120.0 + 0.03 * (x - 2200.0) + peak + 0.002 * np.sin(np.arange(x.size) * 2 * np.pi / 40)
    raw = replace(record, wavenumbers=x, intensities=y)
    working = pipeline._prepare_staged_working_records([raw], config, config.acquisition_profile, cancel_check=None)[0]
    assert working.metadata["despike"]["corrected_indices"] == []
    audit = working.metadata["endpoint_leveling"]
    np.testing.assert_array_equal(working.intensities, y - audit["slope_intensity_per_cm1"] * (x - 2200.0))
    local = np.abs(x - edge) < 3.0
    restored_peak = working.intensities - (120.0 + (0.03 - audit["slope_intensity_per_cm1"]) * (x - 2200.0))
    np.testing.assert_allclose(restored_peak[local], peak[local], atol=0.0021)
