"""Durable per-cohort gallery replay, including the spawned-worker boundary."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import pytest

from sers_core import multicohort as batch
from sers_core.comparison_plot_evidence import (
    decode_comparison_plot_result, encode_comparison_plot_result,
)
from sers_core.config import build_analysis_plan_draft, resolve_analysis_plan
from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection
from sers_core.multicohort_store import ComparisonStore, load_comparison
from sers_core.multicohort_summary import summarize_cohort
from sers_core.multicohort_types import CohortEntry, ComparisonRequest, ItemStatus
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.types import (
    AdmissionLedgerRecord, AdmissionLedgerSnapshot, canonical_json_bytes, freeze_json_mapping,
)
from test_multicohort import _config, _request
from test_multicohort_summary import _resolved_comparison_plan, comparison_fixture


def _fixture(item_id="first", *, multiple=False):
    result, entry = comparison_fixture(item_id)
    original_region = result.region_results[0]
    selected = (original_region.region,)
    if multiple:
        selected += (replace(original_region.region, region_id="other-region"),)
    plan = _resolved_comparison_plan(selected, entry.member_paths)
    plan = resolve_analysis_plan(build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=plan.acquisition_profile, candidates=plan.candidates,
        selected_regions=plan.selected_regions, recommendations=plan.recommendations,
        partial_decisions=tuple(replace(item, peak_names=(f"Peak {i + 1}",))
                                for i, item in enumerate(plan.final_decisions)),
        preprocessing_provenance=plan.preprocessing_provenance,
    ))
    result.plan = plan
    regions = []
    for selected, recommendation, decision in zip(
        plan.selected_regions, plan.recommendations, plan.final_decisions, strict=True,
    ):
        fits = tuple(replace(
            fit, region_id=selected.region_id,
            components=(replace(fit.components[0], component_id=f"component-0-{selected.candidate_ids[0]}",
                                candidate_id=selected.candidate_ids[0]),),
            parameter_order=("height", "center", "sigma"), covariance=np.eye(3),
            fit_strategy="individual", global_fit_id=None,
            baseline=np.zeros_like(fit.y_corrected), sigma=np.ones_like(fit.y_roi),
            peak_prediction=fit.fitted_y.copy(), background_prediction=np.zeros_like(fit.fitted_y),
            warnings=("retained warning",), diagnostics=freeze_json_mapping({"center_scope": "observed"}),
        ) for fit in original_region.fits)
        regions.append(replace(
            original_region, region=selected, recommendation=recommendation, final_decision=decision,
            fits=fits, spot_slopes=tuple(replace(
                slope, region_id=selected.region_id, candidate_id=selected.candidate_ids[0],
                component_id=f"component-0-{selected.candidate_ids[0]}",
            ) for slope in original_region.spot_slopes),
        ))
    result.region_results = tuple(regions)
    result.producer_context = freeze_json_mapping({"producer": "synthetic comparison fixture"})
    result.input_admission = AdmissionLedgerSnapshot(
        "sers-a-admission-ledger/v1", entry.member_paths,
        tuple(AdmissionLedgerRecord(record.filepath, record.admission_binding)
              for record in result.source_records),
        (), entry.member_paths,
    )
    return result, entry


def _outcome(entry):
    result, _ = _fixture(entry.cohort_id, multiple=True)
    return batch.ItemOutcome(
        ItemStatus(entry.cohort_id, "cohort", "resolved"), summarize_cohort(result, entry),
        plan=analysis_plan_to_dict(result.plan), result=result,
    )


def _spawned_gallery_item(entry, request, config, cancelled):
    """The real production capture/drop code runs inside a spawned process."""
    with patch.object(batch, "run_item", return_value=_outcome(entry)):
        return batch._process_item(entry, request, config, cancelled)


def _store(root, result=None, entry=None):
    if result is None:
        result, entry = _fixture(multiple=True)
    projection = summarize_cohort(result, entry)
    store = ComparisonStore(root, _request(entry))
    store.write_cohort(
        projection, plan=analysis_plan_to_dict(result.plan),
        gallery_evidence=encode_comparison_plot_result(result),
    )
    return store, result, entry


def _forbidden(*args, **kwargs):
    pytest.fail("Gallery replay must not read spectra or recompute fitting evidence")


def test_save_load_retains_all_regions_names_arrays_and_ocv_without_sources(tmp_path, monkeypatch):
    store, original, entry = _store(tmp_path / "comparison")
    assert not any(Path(record.filepath).exists() for record in original.source_records)
    monkeypatch.setattr("sers_core.io.load_spectral_record", _forbidden)
    monkeypatch.setattr("sers_core.io.load_spectral_data", _forbidden)
    monkeypatch.setattr("sers_core.pipeline.run_analysis", _forbidden)
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", _forbidden)
    monkeypatch.setattr(batch, "capture_projection_inputs", _forbidden)
    restored = load_comparison(store.root).folder_results[entry.cohort_id]
    assert encode_comparison_plot_result(restored) == encode_comparison_plot_result(original)
    assert restored.input_admission == original.input_admission
    assert restored.producer_context == original.producer_context
    assert len(restored.region_results) == 2
    for actual, expected in zip(restored.region_results, original.region_results, strict=True):
        assert actual.final_decision.peak_names == expected.final_decision.peak_names
        assert actual.final_decision.peak_name(actual.fits[0].components[0].component_id).startswith("Peak ")
        assert actual.spot_slopes == expected.spot_slopes
        assert actual.fits[-1].voltage_label == "OCV"
        assert actual.fits[-1].is_voltage_applied is False
        for actual_fit, expected_fit in zip(actual.fits, expected.fits, strict=True):
            assert actual_fit.components == expected_fit.components
            assert actual_fit.warnings == expected_fit.warnings
            assert actual_fit.diagnostics == expected_fit.diagnostics
            for name in ("x_roi", "y_roi", "fitted_y", "covariance", "x_corrected", "y_corrected",
                         "sigma", "fit_mask", "baseline", "peak_prediction", "background_prediction"):
                np.testing.assert_array_equal(getattr(actual_fit, name), getattr(expected_fit, name))
    registry = AnalysisGalleryRegistry(restored)
    live_registry = AnalysisGalleryRegistry(original)
    assert registry.region_ids == live_registry.region_ids
    assert registry.voltages(registry.region_ids[0]) == (0, 1, 2)
    for region_id in registry.region_ids:
        for category in ("quality", "voltage", "evidence", "publication"):
            assert registry.choices(category, region_id) == live_registry.choices(category, region_id)
    import matplotlib.pyplot as plt
    figure = registry.build(GallerySelection("region", "quality", "representative-fit-residual"))
    try:
        figure.canvas.draw()
        assert figure.axes
    finally:
        plt.close(figure)


def test_replay_arrays_and_cohorts_are_independently_owned(tmp_path):
    store, original, entry = _store(tmp_path / "comparison")
    first = load_comparison(store.root)
    second = load_comparison(store.root)
    actual = first.folder_results[entry.cohort_id].region_results[0].fits[0].fitted_y
    other = second.folder_results[entry.cohort_id].region_results[0].fits[0].fitted_y
    assert not np.shares_memory(actual, other)
    actual[0] += 20
    np.testing.assert_array_equal(other, original.region_results[0].fits[0].fitted_y)
    with pytest.raises(TypeError):
        first.folder_results["foreign"] = original


def test_old_store_without_gallery_evidence_remains_readable(tmp_path):
    result, entry = _fixture()
    store = ComparisonStore(tmp_path / "legacy", _request(entry))
    store.write_cohort(summarize_cohort(result, entry))
    saved = load_comparison(store.root)
    assert saved.folder_results == {}
    assert saved.cohorts[entry.cohort_id].plan_sha256 == result.plan.content_sha256


def test_gallery_asset_is_hash_bound_and_missing_asset_fails(tmp_path):
    store, _, _ = _store(tmp_path / "comparison")
    asset = next(store.root.rglob("gallery-result.json"))
    original = asset.read_bytes()
    asset.write_bytes(original[:-1] + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_comparison(store.root)
    asset.unlink()
    with pytest.raises(FileNotFoundError):
        load_comparison(store.root)


def _replace_asset(store, payload):
    asset = next(store.root.rglob("gallery-result.json"))
    asset.write_bytes(canonical_json_bytes(payload))
    index_path = store.root / "comparison.json"
    index = json.loads(index_path.read_bytes())
    index["items"][0]["assets"][asset.relative_to(store.root).as_posix()] = sha256(asset.read_bytes()).hexdigest()
    index_path.write_bytes(canonical_json_bytes(index))


@pytest.mark.parametrize("change", ["schema", "class", "shape", "record", "raw_hash", "ocv", "region", "matrix_shape"])
def test_rehashed_malformed_or_foreign_gallery_evidence_is_rejected(tmp_path, change):
    store, _, _ = _store(tmp_path / "comparison")
    payload = json.loads(next(store.root.rglob("gallery-result.json")).read_bytes())
    if change == "schema":
        payload["schema_version"] = "future"
    elif change == "class":
        payload["__class__"] = "subprocess.Popen"
    elif change == "shape":
        payload["regions"][0]["fits"][0]["fit"]["arrays"]["fitted_y"]["shape"] = [1]
    elif change == "record":
        payload["regions"][0]["fits"][0]["fit"]["filepath"] = "foreign-cohort.asc"
    elif change == "raw_hash":
        payload["source_records"][0]["admission_binding"]["raw_bytes_sha256"] = "f" * 64
    elif change == "ocv":
        payload["regions"][0]["fits"][-1]["fit"]["is_voltage_applied"] = True
    elif change == "region":
        payload["regions"][0]["region_id"] = "foreign-region"
    else:
        payload["regions"][0]["voltage_matrices"] = [{
            "numeric": {"shape": [1, 10**12], "active_mask": [[]], "x": [[]], "y": [[]], "sigma": [[]]},
        }]
    _replace_asset(store, payload)
    with pytest.raises(ValueError):
        load_comparison(store.root)


def test_foreign_cohort_gallery_cannot_be_published(tmp_path):
    first, entry = _fixture("first")
    second, _ = _fixture("second")
    store = ComparisonStore(tmp_path / "comparison", _request(entry))
    with pytest.raises(ValueError, match="source or plan identity"):
        store.write_cohort(
            summarize_cohort(first, entry), plan=analysis_plan_to_dict(first.plan),
            gallery_evidence=encode_comparison_plot_result(second),
        )
    assert load_comparison(store.root).statuses == ()


def test_parallel_workers_publish_same_gallery_evidence_as_serial(tmp_path, monkeypatch):
    entries = tuple(_fixture(item_id)[1] for item_id in ("first", "second"))
    monkeypatch.setattr(batch, "run_item", lambda entry, *args: _outcome(entry))
    monkeypatch.setattr("sers_core.pipeline.run_analysis", _forbidden)
    monkeypatch.setattr(batch, "run_analysis_on_records", _forbidden)
    monkeypatch.setattr(batch, "load_spectral_record", _forbidden)
    serial = batch.run_comparison(_request(*entries), tmp_path / "serial", config=_config())
    monkeypatch.setattr(batch, "_process_item", _spawned_gallery_item)
    parallel = batch.run_comparison(_request(*entries, workers=2), tmp_path / "parallel", config=_config())
    assert set(parallel.stored.folder_results) == {"first", "second"}
    assert all(outcome.result is None and isinstance(outcome.gallery_evidence, bytes)
               for outcome in parallel.outcomes)
    replayed = load_comparison(tmp_path / "parallel")
    for entry in entries:
        assert encode_comparison_plot_result(replayed.folder_results[entry.cohort_id]) == (
            encode_comparison_plot_result(serial.stored.folder_results[entry.cohort_id])
        )
        assert all(record.filepath.startswith(entry.cohort_id + "/")
                   for record in replayed.folder_results[entry.cohort_id].source_records)


def test_real_synthetic_pipeline_result_replays_after_source_removal(tmp_path, monkeypatch):
    from sers_core.io import load_spectral_record
    from tests.p1_support import actual_cn_result

    source_root = tmp_path / "synthetic-input"
    original = actual_cn_result(source_root)
    # The CPA test helper returns its numerical checkpoint result, whose old
    # codec omits producer records. Capture the generated sources before removal.
    original.source_records = tuple(load_spectral_record(record.filepath) for record in original.raw_records)
    paths = tuple(record.filepath for record in original.source_records)
    entry = CohortEntry("synthetic", "cpa", "Au", "20260106", str(source_root), paths, "automatic")
    store = ComparisonStore(
        tmp_path / "comparison", ComparisonRequest("synthetic-gallery", original.plan.acquisition_profile.profile_id, (entry,)),
    )
    store.write_cohort(
        summarize_cohort(original, entry), plan=analysis_plan_to_dict(original.plan),
        gallery_evidence=encode_comparison_plot_result(original),
    )
    shutil.rmtree(source_root)
    monkeypatch.setattr("sers_core.io.load_spectral_record", _forbidden)
    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", _forbidden)
    restored = load_comparison(store.root).folder_results["synthetic"]
    assert encode_comparison_plot_result(restored) == encode_comparison_plot_result(original)
    expected_region = original.region_results[0]
    actual_region = restored.region_results[0]
    assert actual_region.spot_slopes == expected_region.spot_slopes
    assert actual_region.aggregate_slopes == expected_region.aggregate_slopes
    for actual, expected in zip(actual_region.final_fit_provenance, expected_region.final_fit_provenance, strict=True):
        assert actual.objective_row_ids == expected.objective_row_ids
        if expected.center_covariance is not None:
            np.testing.assert_array_equal(actual.center_covariance.values, expected.center_covariance.values)
    for actual, expected in zip(actual_region.voltage_matrices, expected_region.voltage_matrices, strict=True):
        for name in ("x", "y", "sigma", "active_mask"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    registry = AnalysisGalleryRegistry(restored)
    assert registry.voltages(registry.region_ids[0]) == (-0.4, -0.2, 0, 0.2)
    import matplotlib.pyplot as plt
    figure = registry.build(GallerySelection(registry.region_ids[0], "quality", "representative-fit-residual"))
    try:
        figure.canvas.draw()
        assert any(axis.lines for axis in figure.axes)
    finally:
        plt.close(figure)


def test_codec_rejects_draft_and_noncanonical_or_duplicate_json():
    result, _ = _fixture()
    payload = encode_comparison_plot_result(result)
    with pytest.raises(ValueError, match="canonical"):
        decode_comparison_plot_result(payload + b"\n")
    with pytest.raises(ValueError, match="duplicate"):
        decode_comparison_plot_result(b'{"schema_version":1,"schema_version":2}')
    with pytest.raises(ValueError, match="resolved"):
        encode_comparison_plot_result(replace(result, plan=None, region_results=(), draft=build_analysis_plan_draft(
            lifecycle="needs_discovery", acquisition_profile=result.plan.acquisition_profile,
        )))
