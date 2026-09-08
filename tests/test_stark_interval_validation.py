from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sers_core.publication_estimands import SlopeEstimator
from sers_core.stark_interval_validation import (
    DevelopmentSelection, SpectrumIntervalProducer, estimate_spectrum_intervals,
    record_development_selection, run_interval_validation, summarize_interval_trials,
)
from sers_core.stark_spectral_benchmark import NativeSpectrum, SpectralVariant
from sers_core.stark_trend_diagnostics import TrendInput, project_trend
from sers_core.stark_validation_protocol import NativeGrid, generate_stark_trials
from tests.test_stark_validation_protocol import _protocol


def _producer(fixed_estimator=None, **changes):
    variant = SpectralVariant("interval-unit", ("component",), (2225.0,), ((2220.0, 2230.0),),
        initial_sigma_cm1=2.5, fixed_eta=0.5, baseline_degree=1, max_nfev=300)
    return replace(SpectrumIntervalProducer(variant, "component", 8, 721, 2, 0.25,
        fixed_estimator=fixed_estimator), **changes)


def _small_protocol(producer=None):
    base = _protocol()
    target = replace(base.target, center_definition="component_model_maximum")
    grids = tuple(NativeGrid(g.record_id, tuple(np.linspace(2210, 2240, 31)), g.raw_sha256) for g in base.grids)
    base = replace(base, target=target, grids=grids, scenarios=base.scenarios[:2])
    if producer is not None:
        base = replace(base, splits=tuple(replace(s, producer_id=producer.producer_id, trials_per_scenario=1)
            if s.scope != "hierarchy_final" else s for s in base.splits))
    return base


def _rows(total, intervals, covered, truth=0.0):
    return tuple({"trial_id": str(i), "fit_success": i < intervals, "estimate": 0.0 if i < intervals else None,
        "interval": (-1.0, 1.0) if i < covered else (1.0, 2.0) if i < intervals else None,
        "truth": truth, "reasons": [] if i < intervals else ["fit_failed"]} for i in range(total))


def test_three_coverage_denominators_and_zero_interval_are_distinct():
    result = summarize_interval_trials(_rows(1000, 900, 855), maximum_mcse=0.01)
    assert [result[k]["value"] for k in ("interval_availability", "conditional_coverage", "success_and_coverage")] == [0.9, 0.95, 0.855]
    assert result["conditional_coverage"]["denominator"] == 900
    assert result["error_denominator"] == 900
    empty = summarize_interval_trials(_rows(20, 0, 0))
    assert empty["conditional_coverage"]["value"] is None
    assert empty["interval_availability"]["value"] == empty["success_and_coverage"]["value"] == 0
    assert empty["bias"] is None and empty["rmse"] is None
    assert empty["failure_reasons"] == {"fit_failed": 20}


def test_unknown_truth_keeps_availability_but_no_fabricated_coverage():
    result = summarize_interval_trials(_rows(10, 5, 4, truth=None))
    assert result["n_estimate"] == 5 and result["n_interval"] == 5
    assert result["interval_availability"]["value"] == 0.5
    assert result["n_covered"] is None and result["bias"] is None
    assert result["conditional_coverage"]["value"] is None


def test_low_availability_reports_its_own_monte_carlo_precision():
    result = summarize_interval_trials(_rows(1000, 20, 19), maximum_mcse=0.01)
    assert result["interval_availability"]["precision_status"] == "met"
    assert result["conditional_coverage"]["precision_status"] == "not_met"


@pytest.mark.parametrize("change", [dict(bootstrap_trials=1), dict(minimum_successful_refits=9),
    dict(minimum_success_fraction=0), dict(confidence_level=1), dict(generation_noise="iid_point_resampling"), dict(noise_rho=0.2)])
def test_invalid_computational_generator_contract_rejected(change):
    with pytest.raises(ValueError):
        _producer(**change)


def test_producer_binds_method_settings_and_analysis_source_bytes():
    producer = _producer()
    assert producer.producer_id != replace(producer, bootstrap_seed=722).producer_id
    assert producer.producer_id != replace(producer, confidence_level=0.9).producer_id
    hashes = producer.to_dict()["analysis_source_sha256"]
    assert len(hashes) == 6 and all(len(value) == 64 for value in hashes.values())


def test_fixed_and_native_variance_use_distinct_maps():
    protocol = _small_protocol()
    fixed = SlopeEstimator("fixed_target_projection", protocol.target, protocol.target.fixed_weight, "frozen equal precision")
    covariance = np.diag([1.0, 9.0, 4.0, 16.0, 2.0])
    centers = tuple(2225 + 4 * np.asarray(protocol.target.design.potentials_v))
    series = TrendInput(protocol.target.design.record_ids, protocol.target.design.potentials_v, centers,
        covariance, "component_model_maximum")
    native, target = project_trend(series), project_trend(series, fixed_estimator=fixed)
    assert native.slope_cm1_v == pytest.approx(4)
    assert target.slope_cm1_v == pytest.approx(4)
    assert native.linear_map != target.linear_map
    assert target.standard_error_cm1_v**2 == pytest.approx(np.asarray(target.linear_map) @ covariance @ target.linear_map)
    assert native.standard_error_cm1_v != pytest.approx(target.standard_error_cm1_v)


def test_final_requires_development_selection_exact_producer_and_separate_scope():
    producer = _producer()
    protocol = _small_protocol(producer)
    with pytest.raises(ValueError, match="development selection"):
        run_interval_validation(protocol, producer, scope="spectrum_interval_final")
    with pytest.raises(ValueError, match="hierarchy"):
        run_interval_validation(protocol, producer, scope="hierarchy_final")
    with pytest.raises(ValueError, match="exact frozen"):
        run_interval_validation(protocol, replace(producer, confidence_level=0.9), scope="development")
    with pytest.raises(ValueError, match="completed development"):
        record_development_selection(protocol, producer, {"scope": "development"})


def test_development_selection_requires_actual_digest_shapes():
    producer = _producer()
    protocol = _small_protocol(producer)
    with pytest.raises(ValueError, match="SHA256"):
        DevelopmentSelection(protocol.protocol_id, protocol.corpus_id("development"), producer.producer_id, "")


def test_metadata_only_development_skeleton_cannot_issue_selection():
    producer = _producer(bootstrap_trials=2)
    protocol = _small_protocol(producer)
    trials = generate_stark_trials(protocol, "development")
    skeleton = {"scope": "development", "protocol_id": protocol.protocol_id,
        "corpus_id": protocol.corpus_id("development"), "producer_id": producer.producer_id,
        "producer": producer.to_dict(), "trial_ids": [trial.trial_id for trial in trials],
        "trials": [{"trial_id": trial.trial_id, "scenario_id": trial.scenario_id,
            "target_id": protocol.target.target_id, "truth": trial.fixed_target_slope, "method": method}
            for trial in trials for method in ("conditional_plugin", "full_parametric_refit")]}
    with pytest.raises(ValueError, match="completed development"):
        record_development_selection(protocol, producer, skeleton)
    skeleton.update(schema_version="spectrum-interval-validation/v1", mode="characterize", status="characterization")
    with pytest.raises(ValueError, match="executed result"):
        record_development_selection(protocol, producer, skeleton)


def test_development_selection_rejects_tampered_summary_and_refit_counters():
    producer = _producer(bootstrap_trials=2)
    protocol = _small_protocol(producer)
    development = run_interval_validation(protocol, producer, scope="development")
    tampered = json.loads(json.dumps(development))
    tampered["summaries"][0]["n_interval"] += 1
    with pytest.raises(ValueError, match="reproducible"):
        record_development_selection(protocol, producer, tampered)
    tampered = json.loads(json.dumps(development))
    tampered["trials"][0]["result"]["n_bootstrap_attempted"] += 1
    with pytest.raises(ValueError, match="bootstrap counters"):
        record_development_selection(protocol, producer, tampered)


def test_full_native_refit_is_reproducible_and_preserves_source_arrays():
    protocol = _small_protocol()
    fixed = SlopeEstimator("fixed_target_projection", protocol.target, protocol.target.fixed_weight, "frozen equal precision")
    producer = _producer(fixed, bootstrap_trials=4)
    trial = generate_stark_trials(protocol, "development")[0]
    spectra = tuple(NativeSpectrum(grid.record_id, u, x, y) for grid, u, x, y in zip(
        protocol.grids, protocol.target.design.potentials_v, trial.x, trial.y, strict=True))
    hashes = tuple(sha256(row.x.tobytes() + row.y.tobytes()).hexdigest() for row in spectra)
    result = estimate_spectrum_intervals(spectra, producer)
    repeat = estimate_spectrum_intervals(spectra, producer)
    assert result.fit_success and result.estimate is not None
    assert result.to_dict() == repeat.to_dict()
    assert len(result.bootstrap_refits) == 4
    assert result.bootstrap_interval is not None
    assert "no_wavenumber_point_resampling" in result.assumptions
    assert hashes == tuple(sha256(row.x.tobytes() + row.y.tobytes()).hexdigest() for row in spectra)
    with pytest.raises(ValueError, match="External fixed baselines"):
        estimate_spectrum_intervals((replace(spectra[0], baseline=np.zeros(len(spectra[0].x))), *spectra[1:]), producer)


def test_all_planned_refit_failures_remain_in_report(monkeypatch):
    import sers_core.stark_interval_validation as module
    protocol = _small_protocol()
    producer = _producer(bootstrap_trials=4)
    trial = generate_stark_trials(protocol, "development")[0]
    spectra = tuple(NativeSpectrum(grid.record_id, u, x, y) for grid, u, x, y in zip(
        protocol.grids, protocol.target.design.potentials_v, trial.x, trial.y, strict=True))
    def unavailable(*args):
        raise ValueError("declared_generation_failure")
    monkeypatch.setattr(module, "_synthetic_refit_input", unavailable)
    result = estimate_spectrum_intervals(spectra, producer)
    assert result.fit_success
    assert result.bootstrap_interval is None
    assert len(result.bootstrap_refits) == 4
    assert all(row["estimate"] is None for row in result.bootstrap_refits)
    assert "insufficient_successful_refits" in result.bootstrap_reasons


def test_development_then_separate_final_corpus_preserves_frozen_truth():
    producer = _producer(bootstrap_trials=2)
    protocol = _small_protocol(producer)
    development = run_interval_validation(protocol, producer, scope="development")
    selection = record_development_selection(protocol, producer, development)
    assert record_development_selection(protocol, producer, json.loads(json.dumps(development))) == selection
    incomplete = dict(development, trials=development["trials"][:-1])
    with pytest.raises(ValueError, match="completed development"):
        record_development_selection(protocol, producer, incomplete)
    final = run_interval_validation(protocol, producer, scope="spectrum_interval_final", development_selection=selection)
    assert final["status"] == "characterization"
    assert not final["hierarchy_validation_supported"]
    assert set(final["trial_ids"]).isdisjoint(development["trial_ids"])
    assert {row["target_id"] for row in final["trials"]} == {protocol.target.target_id}
    assert all(row["n_trials"] == 1 for row in final["summaries"])
    assert all(row["interval_availability"]["precision_status"] == "criterion_unset" for row in final["summaries"])


def test_known_diagonal_noise_generator_runs_actual_whole_spectrum_fits():
    base = _producer(bootstrap_trials=2, generation_noise="gaussian_known_diagonal")
    producer = replace(base, variant=replace(base.variant, noise_model="gaussian_known"))
    protocol = _small_protocol(producer)
    report = run_interval_validation(protocol, producer, scope="development")
    isolated = [row for row in report["trials"] if row["scenario_id"] == "isolated"]
    assert all(row["fit_success"] for row in isolated)
    assert all(row["estimate"] is not None for row in isolated)


def test_covariance_missing_ols_is_not_labeled_native_weight_covariance(monkeypatch):
    import sers_core.stark_interval_validation as module
    actual_fit = module.fit_spectral_variant
    def without_covariance(*args):
        return replace(actual_fit(*args), center_covariance=None)
    monkeypatch.setattr(module, "fit_spectral_variant", without_covariance)
    protocol = _small_protocol()
    producer = _producer(bootstrap_trials=2)
    trial = generate_stark_trials(protocol, "development")[0]
    spectra = tuple(NativeSpectrum(grid.record_id, u, x, y) for grid, u, x, y in zip(
        protocol.grids, protocol.target.design.potentials_v, trial.x, trial.y, strict=True))
    result = estimate_spectrum_intervals(spectra, producer)
    assert result.estimator_kind == "descriptive_ols"
    assert result.conditional_interval is None
    assert result.to_dict()["conditional_weight_treatment"] == "equal_design_weights_no_conditional_covariance"


def test_validation_rejects_producer_binding_changed_during_execution(monkeypatch):
    import sers_core.stark_interval_validation as module
    changed = [False]
    actual_dict = SpectrumIntervalProducer.to_dict
    actual_estimate = module.estimate_spectrum_intervals
    def changing_dict(self):
        payload = actual_dict(self)
        if changed[0]:
            payload["environment_id"] = "0" * 64
        return payload
    def changing_estimate(*args):
        result = actual_estimate(*args)
        changed[0] = True
        return result
    monkeypatch.setattr(SpectrumIntervalProducer, "to_dict", changing_dict)
    producer = _producer(bootstrap_trials=2)
    protocol = _small_protocol(producer)
    monkeypatch.setattr(module, "estimate_spectrum_intervals", changing_estimate)
    with pytest.raises(ValueError, match="changed during"):
        run_interval_validation(protocol, producer, scope="development")
