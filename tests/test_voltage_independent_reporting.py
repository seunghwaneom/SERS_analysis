from __future__ import annotations

import csv
import json
from concurrent.futures import CancelledError
from dataclasses import replace
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from sers_core.candidate_discovery import record_content_digests
from sers_core.config import AnalysisConfig, acquisition_profile_sha256, build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.cpa_band import (
    BandModelFit, CPABandResult, CPABandSettings, _record_identity,
    native_band_input_sha256, voltage_independent_models,
)
from sers_core.cpa_band_reporting import _asset_descriptor, save_cpa_band_report
from sers_core.pipeline import _prepare_staged_working_records, _staged_preprocessing_provenance, _validate_staged_working_evidence, finalize_voltage_independent_analysis
from sers_core.types import (
    AnalysisResult, CandidateSet, ComponentRecommendation, ModelAssessment,
    ModelChoice, PeakCandidate, SelectedRegion, SpectralRecord,
    VoltageIndependentRegionResult,
)
from sers_core.voltage_independent_reporting import (
    load_voltage_independent_report_manifest, write_voltage_independent_report,
)


class _Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.links = []
        self.payload = ""
        self.in_payload = False
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self.links.append(attrs["href"])
        if tag == "script" and attrs.get("id") == "payload":
            self.in_payload = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_payload = False

    def handle_data(self, data):
        if self.in_payload:
            self.payload += data


def _fit(record, choice, identity):
    x = record.wavenumbers
    count = choice.component_count
    centers = tuple(1970.0 + 20 * index + record.suffix * 0.1 for index in range(count))
    components = np.vstack([20 * np.exp(-((x - center) / 12) ** 2) for center in centers])
    baseline = 100 + 0.04 * (x - 2010)
    flags = ("sensitivity_instability",) if identity == "not_identifiable" else ()
    block = 5 if choice.family == "asymmetric_pseudo_voigt" else 4
    parameters = np.zeros((count, block))
    parameters[:, :4] = np.array([(20, center, 12, 0.5) for center in centers])
    labels = tuple(f"{'segment-2-' if record.suffix == 2 else ''}branch-{i + 1}" for i in range(count)) if identity == "tracked_post_fit" and count == 2 else ()
    return BandModelFit(
        choice=choice, bounds_cm1=(1930.0, 2100.0), baseline_degree=1,
        success=True, flags=flags, n_points=len(x), n_parameters=count * block + 2,
        successful_starts=6, near_best_starts=3, rmse_counts=1.0,
        aicc=100.0 + count, bic=105.0 + count, residual_lag1=0.1,
        noise_sigma_counts=1.0, jacobian_condition=20.0,
        centers_cm1=centers, fwhm_cm1=(20.0,) * count, heights_counts=(20.0,) * count,
        center_standard_errors_cm1=(0.2,) * count, center_start_spans_cm1=(0.1,) * count,
        component_areas=tuple(float(np.trapezoid(row, x)) for row in components),
        band_area=float(np.trapezoid(components.sum(axis=0), x)), band_centroid_cm1=2000.0,
        parameters=parameters, baseline_coefficients=np.array([100.0, 4.0]),
        x=x.copy(), raw_y=record.intensities.copy(), baseline=baseline,
        components=components, fitted_y=baseline + components.sum(axis=0),
        component_labels=labels,
        component_identity_status=identity if count == 2 else "count_not_preferred",
        component_identity_note="Independent empirical continuity only.",
        optimization_rounds=3, optimization_termination="round_limit",
        fwhm_standard_errors_cm1=(0.3,) * count, component_area_standard_errors=(1.2,) * count,
    )


def _result(*, normalization="none", preprocessing=True):
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir=".", acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="ui_override", profile_base_id=profile.profile_id.split("@", 1)[0],
        spectrum_normalization=normalization, despike_enabled=preprocessing,
        endpoint_leveling_enabled=preprocessing,
    )
    x = np.linspace(1930, 2100, 81)
    raw = 100 + 0.2 * (x - 2010) + 30 * np.exp(-((x - 2000) / 18) ** 2)
    voltages = (-0.3, -0.2, -0.1, 0.0, 0.0, 0.0, float("nan"), 0.1)
    identities = ("tracked_post_fit", "not_identifiable", "tracked_post_fit", "replicate_voltage", "replicate_voltage", "non_applied_voltage", "missing_voltage")
    records = tuple(SpectralRecord(
        filepath=f"Ag/CPA35/replicate-{index}.asc", datetime=None, voltage=voltage,
        suffix=index, spot_folder="CPA35", spot_letter=None,
        wavenumbers=x.copy() if index < 7 else x[:12].copy(),
        intensities=raw.copy() if index < 7 else raw[:12].copy(),
        metadata={"voltage_label": "OCV" if index == 5 else ("missing voltage" if index == 6 else f"{voltage:g} V"), "is_voltage_applied": index != 5},
    ) for index, voltage in enumerate(voltages))
    working = tuple(_prepare_staged_working_records(list(records), config, profile, cancel_check=None))
    band_results = []
    for record, identity in zip(working, identities):
        fits = tuple(_fit(record, choice, identity) for choice in voltage_independent_models(4))
        metal, spot = _record_identity(record, require_cpa=False)
        band_results.append(CPABandResult(
            filepath=record.filepath, metal=metal, spot=spot, voltage=record.voltage,
            settings=CPABandSettings(), input_sha256=native_band_input_sha256(record.wavenumbers, record.intensities),
            fits=fits, sensitivity_fits=tuple(replace(fit, baseline_degree=2, baseline_coefficients=np.array([100.0, 4.0, 0.0])) for fit in fits),
            center_drifts_cm1={fit.key: (0.3,) * fit.choice.component_count for fit in fits},
            status="review_required" if identity == "not_identifiable" else "preferred_count",
            preferred_model=None, preferred_component_count=None if identity == "not_identifiable" else 2,
            notes=("Review uncertainty separately from empirical components.",),
            voltage_label=record.metadata["voltage_label"], is_voltage_applied=record.metadata["is_voltage_applied"],
        ))
    profile = built_in_acquisition_profile()
    discovery_records = tuple(record for record in records if np.isfinite(record.voltage))
    candidates = tuple(PeakCandidate(
        f"peak-{index}", center, 20.0, 20.0,
        len(discovery_records), len(discovery_records), 1.0, (),
    ) for index, center in enumerate((1960.0, 1980.0, 2000.0, 2020.0)))
    region = SelectedRegion("band/unsafe<id>", (1930.0, 2100.0), tuple(item.candidate_id for item in candidates), "manual", "Explicit native band ROI.")
    assessments = tuple(ModelAssessment(
        choice=ModelChoice(family, count), record_count=8, n_points=0, n_parameters=20,
        neg2_log_likelihood=None, aic=None, aicc=None, bic=None, covariance_condition=None,
        eligible=False, rejection_reasons=("width_out_of_bounds", "possible_saturation"),
        residuals=(), fit_status="fit_failed",
    ) for count in range(1, 5) for family in ("pseudo_voigt", "asymmetric_pseudo_voigt"))
    recommendation = ComponentRecommendation(
        region_id=region.region_id, status="no_eligible_model", recommendation=None,
        assessments=assessments, rationale="Global width/saturation gates rejected the pool.",
        assessment_input_sha256="a" * 64,
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile,
        candidates=CandidateSet(
            (1900.0, 2120.0), candidates, profile.discovery,
            tuple(record.filepath for record in discovery_records),
            record_digests=record_content_digests(discovery_records),
        ),
        selected_regions=(region,), recommendations=(recommendation,), preprocessing_provenance=_staged_preprocessing_provenance(config),
    )
    fallback = VoltageIndependentRegionResult(
        region=region, global_assessment_input_sha256=recommendation.assessment_input_sha256,
        global_rejection_reasons=("possible_saturation", "width_out_of_bounds"),
        records=tuple(band_results), record_errors=((records[-1].filepath, "Native spectrum has fewer than 60 points in the selected ROI."),),
    )
    return AnalysisResult(records=working, raw_records=records, draft=draft, plan=None,
                          region_results=(), diagnostics={}, voltage_independent_results=(fallback,))


def _rehash_manifest(payload):
    content = {key: value for key, value in payload.items() if key != "content_sha256"}
    payload["content_sha256"] = sha256(json.dumps(content, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("finalized", [False, True])
def test_report_consumer_reloads_curves_tracks_and_complete_native_error_ledger(tmp_path, finalized):
    result = _result()
    if finalized:
        result = finalize_voltage_independent_analysis(result)
    index = write_voltage_independent_report(result, tmp_path / "report")
    before = index.read_bytes()
    view = load_voltage_independent_report_manifest(index)
    assert index.read_bytes() == before
    assert view["voltage_independent_finalized"] is finalized
    assert view["global_decision_state"] == "unresolved"
    region_ids = tuple(item.region.region_id for item in result.voltage_independent_results)
    assert tuple(view["finalized_region_ids"]) == (region_ids if finalized else ())
    assert tuple(view["unresolved_region_ids"]) == (() if finalized else region_ids)
    assert view["draft"]["recommendations"][0]["status"] == "no_eligible_model"
    assert view["regions"][0]["global_assessment_input_sha256"] == "a" * 64
    with pytest.raises(TypeError):
        view["regions"][0]["global_assessment_input_sha256"] = "b" * 64
    overview = _Page(index)
    region_path = view["regions"][0]["report_path"]
    assert region_path in overview.links
    page = _Page(index.parent / region_path)
    data = json.loads(page.payload)
    assert data["manifest"]["model_keys"] == [f"{choice.family}/{choice.component_count}" for choice in voltage_independent_models(4)]
    assert "asymmetric_pseudo_voigt/4" in data["manifest"]["model_keys"]
    first = data["records"][0]["fits"][0]
    assert first["center_standard_errors_cm1"] == [0.2]
    assert data["records"][0]["center_drifts_cm1"][first["choice"]["key"]] == [0.3]
    assert data["records"][1]["status"] == "review_required"
    assert data["records"][1]["preferred_component_count"] is None
    np.testing.assert_array_equal(first["arrays"]["raw_y"], result.records[0].intensities)
    assert not np.array_equal(result.records[0].intensities, result.raw_records[0].intensities)
    np.testing.assert_allclose(np.asarray(first["arrays"]["baseline"]) + np.asarray(first["arrays"]["components"]).sum(axis=0), first["arrays"]["fitted_y"])
    np.testing.assert_array_equal(np.asarray(first["arrays"]["raw_y"]) - first["arrays"]["fitted_y"], first["arrays"]["residual"])
    trends = data["manifest"]["voltage_independent_context"]["voltage_rows"]
    tracked = [row for row in trends if row["track_id"]]
    assert {row["component_count"] for row in tracked} == {2}
    before_gap = {row["track_id"] for row in tracked if row["voltage"] == -0.3}
    after_gap = {row["track_id"] for row in tracked if row["voltage"] == -0.1}
    assert before_gap and after_gap and before_gap.isdisjoint(after_gap)
    assert all(row["track_id"] is None for row in trends if row["identity_status"] in {"not_identifiable", "replicate_voltage", "non_applied_voltage", "missing_voltage"})
    assert any(row["voltage"] is None and row["identity_status"] == "missing_voltage" for row in trends)
    with (index.parent / "record_ledger.csv").open(encoding="utf-8", newline="") as stream:
        ledger = list(csv.DictReader(stream))
    assert {row["filepath"] for row in ledger} == {record.filepath for record in result.raw_records}
    assert len(ledger) == len(result.raw_records)
    assert [row["status"] for row in ledger].count("record_error") == 1
    assert "60 points" in ledger[-1]["error"]
    assert {row["replicate_suffix"] for row in ledger if row["voltage"] == "0.0"} == {"3", "4", "5"}
    for source, raw, working in zip(view["sources"], result.raw_records, result.records):
        with np.load(index.parent / source["native_asset"], allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["x"], raw.wavenumbers)
            np.testing.assert_array_equal(archive["raw_y"], raw.intensities)
            assert native_band_input_sha256(archive["x"], archive["raw_y"]) == source["input_sha256"]
        with np.load(index.parent / source["working_asset"], allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["x"], working.wavenumbers)
            np.testing.assert_array_equal(archive["working_y"], working.intensities)
            assert native_band_input_sha256(archive["x"], archive["working_y"]) == source["working_input_sha256"]


@pytest.mark.parametrize("asset", ["index.html", "regions/region-0001/records.json", "regions/region-0001/voltage_components.csv", "native/source-0001.npz", "working/source-0001.npz"])
def test_loader_rejects_tampered_published_assets(tmp_path, asset):
    index = write_voltage_independent_report(_result(), tmp_path / "report")
    path = index.parent / asset
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="byte size or SHA-256"):
        load_voltage_independent_report_manifest(index.parent)


@pytest.mark.parametrize("change", ["global_rejection", "scope_hash", "dropped_error", "unsafe_path"])
def test_loader_checks_cross_evidence_even_when_manifest_digest_is_recomputed(tmp_path, change):
    index = write_voltage_independent_report(_result(), tmp_path / "report")
    payload = json.loads((index.parent / "voltage_independent_manifest.json").read_text(encoding="utf-8"))
    if change == "global_rejection":
        payload["regions"][0]["global_rejection_reasons"] = []
    elif change == "scope_hash":
        payload["regions"][0]["global_assessment_input_sha256"] = "f" * 64
    elif change == "dropped_error":
        payload["regions"][0]["record_ledger"].pop()
    else:
        payload["assets"][0]["path"] = "../outside.npz"
    _rehash_manifest(payload)
    with pytest.raises(ValueError):
        load_voltage_independent_report_manifest(payload)


def test_error_only_region_is_reviewable_without_invented_curves(tmp_path):
    result = _result()
    fallback = result.voltage_independent_results[0]
    result.voltage_independent_results = (replace(fallback, records=(), record_errors=tuple((record.filepath, "Native fit failed.") for record in result.raw_records)),)
    index = write_voltage_independent_report(result, tmp_path / "report")
    view = load_voltage_independent_report_manifest(index)
    assert view["regions"][0]["report_path"] is None
    assert view["regions"][0]["summary"] == {"record_error": len(result.raw_records)}
    assert all(item["status"] == "record_error" for item in view["regions"][0]["record_ledger"])
    payload = json.loads((index.parent / "voltage_independent_manifest.json").read_text(encoding="utf-8"))
    payload["voltage_independent_finalized"] = True
    _rehash_manifest(payload)
    with pytest.raises(ValueError, match="completed native fits"):
        load_voltage_independent_report_manifest(payload)


def test_collision_and_cancellation_never_replace_existing_data_or_publish_partial_report(tmp_path):
    result = _result()
    output = tmp_path / "report"
    output.mkdir()
    existing = output / "user-data.txt"
    existing.write_text("untouched", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_voltage_independent_report(result, output)
    assert existing.read_text(encoding="utf-8") == "untouched"
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 5:
            raise CancelledError("user cancelled")

    with pytest.raises(CancelledError):
        write_voltage_independent_report(result, tmp_path / "cancelled", cancel_check=cancel)
    assert not (tmp_path / "cancelled").exists()
    assert not list(tmp_path.glob(".*voltage-independent-staging-*"))


def test_dynamic_family_counts_are_not_accepted_as_standalone_cpa_policy(tmp_path):
    result = _result().voltage_independent_results[0].records[0]
    with pytest.raises(ValueError, match="supported primary model set"):
        save_cpa_band_report([result], tmp_path / "standalone")
    assert not (tmp_path / "standalone" / "index.html").exists()


def test_final_report_keeps_error_only_and_other_global_regions_unresolved(tmp_path):
    result = _result()
    fallback, = result.voltage_independent_results
    error_region = replace(fallback.region, region_id="error-only")
    other_region = replace(fallback.region, region_id="other-global", bounds_cm1=(1950.0, 2100.0))
    recommendation, = result.draft.recommendations
    draft = build_analysis_plan_draft(
        lifecycle=result.draft.lifecycle,
        acquisition_profile=result.draft.acquisition_profile,
        candidates=result.draft.candidates,
        selected_regions=(fallback.region, error_region, other_region),
        recommendations=(
            recommendation, replace(recommendation, region_id=error_region.region_id),
            replace(recommendation, region_id=other_region.region_id),
        ),
        preprocessing_provenance=result.draft.preprocessing_provenance,
    )
    error_only = replace(
        fallback, region=error_region, records=(),
        record_errors=tuple((raw.filepath, "No native fit available.") for raw in result.raw_records),
    )
    assessed = replace(result, draft=draft, voltage_independent_results=(fallback, error_only))
    final = finalize_voltage_independent_analysis(assessed)
    index = write_voltage_independent_report(final, tmp_path / "report")
    view = load_voltage_independent_report_manifest(index)
    assert view["voltage_independent_finalized"] is True
    assert tuple(view["finalized_region_ids"]) == (fallback.region.region_id,)
    assert tuple(view["unresolved_region_ids"]) == ("error-only", "other-global")
    assert view["global_decision_state"] == "unresolved"
    assert all(item["status"] == "no_eligible_model" for item in view["draft"]["recommendations"])
    assert tuple(item["region"]["region_id"] for item in view["regions"]) == (fallback.region.region_id, "error-only")
    assert view["regions"][1]["report_path"] is None
    assert all(item["status"] == "record_error" for item in view["regions"][1]["record_ledger"])


@pytest.mark.parametrize("change", ["flag_type", "assessed_scope", "missing_final_region", "missing_unresolved_region", "global_resolved"])
def test_loader_rejects_fabricated_final_state_even_with_recomputed_digest(tmp_path, change):
    index = write_voltage_independent_report(_result(), tmp_path / "report")
    payload = json.loads((index.parent / "voltage_independent_manifest.json").read_text(encoding="utf-8"))
    if change == "flag_type":
        payload["voltage_independent_finalized"] = "final"
    elif change == "assessed_scope":
        payload["finalized_region_ids"] = [payload["regions"][0]["region"]["region_id"]]
    elif change == "missing_final_region":
        payload["voltage_independent_finalized"] = True
        payload["unresolved_region_ids"] = []
    elif change == "missing_unresolved_region":
        payload["unresolved_region_ids"] = []
    else:
        payload["global_decision_state"] = "resolved"
    _rehash_manifest(payload)
    with pytest.raises(ValueError):
        load_voltage_independent_report_manifest(payload)


def _save_manifest(path, payload):
    _rehash_manifest(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _refresh_asset(payload, directory, relative):
    item = next(item for item in payload["assets"] if item["path"] == relative)
    item.update(_asset_descriptor(directory / relative, item["kind"], relative))


def _legacy_archive(index, version):
    manifest_path = index.parent / "voltage_independent_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["schema_version"] = f"sers-voltage-independent-report/{version}"
    if version == "v1":
        for field in ("voltage_independent_finalized", "finalized_region_ids", "unresolved_region_ids"):
            payload.pop(field)
    working_assets = {source["working_asset"] for source in payload["sources"]}
    payload["assets"] = [item for item in payload["assets"] if item["path"] not in working_assets]
    for source in payload["sources"]:
        for field in ("working_input_sha256", "working_asset", "record_datetime", "spot_folder", "spot_letter", "raw_metadata", "working_metadata"):
            source.pop(field)
    for region in payload["regions"]:
        region["independent_policy"]["input"] = "original_native_raw_spectrum"
        for entry in region["record_ledger"]:
            entry.pop("working_input_sha256")
        if region["report_path"]:
            relative = str(Path(region["report_path"]).parent / "manifest.json").replace("\\", "/")
            child_path = index.parent / relative
            child = json.loads(child_path.read_text(encoding="utf-8"))
            child["voltage_independent_context"]["independent_policy"]["input"] = "original_native_raw_spectrum"
            child_path.write_text(json.dumps(child, ensure_ascii=False), encoding="utf-8")
            _refresh_asset(payload, index.parent, relative)
    _save_manifest(manifest_path, payload)
    return manifest_path, payload


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_loader_accepts_existing_raw_fit_report_without_promoting_or_rewriting_it(tmp_path, version):
    # Real raw-fit semantics: preprocessing was explicitly disabled for this archive.
    index = write_voltage_independent_report(_result(preprocessing=False), tmp_path / "report")
    manifest_path, payload = _legacy_archive(index, version)
    before = manifest_path.read_bytes()
    view = load_voltage_independent_report_manifest(index)
    assert view.get("voltage_independent_finalized", False) is False
    assert view["global_decision_state"] == "unresolved"
    assert view["content_sha256"] == payload["content_sha256"]
    assert manifest_path.read_bytes() == before
    assert load_voltage_independent_report_manifest(view)["content_sha256"] == view["content_sha256"]


def test_legacy_schema_cannot_relabel_preprocessed_fit_as_raw(tmp_path):
    index = write_voltage_independent_report(_result(), tmp_path / "report")
    _legacy_archive(index, "v2")
    with pytest.raises(ValueError, match="fit input hash"):
        load_voltage_independent_report_manifest(index)


@pytest.mark.parametrize("normalization", ["minmax", "background_match"])
def test_report_replays_configured_batch_normalization(tmp_path, normalization):
    result = _result(normalization=normalization)
    index = write_voltage_independent_report(result, tmp_path / "report")
    view = load_voltage_independent_report_manifest(index)
    assert len(view["sources"]) == len(result.raw_records)
    assert all(source["working_metadata"]["normalization"] is not None for source in view["sources"])


@pytest.mark.parametrize("change", ["voltage", "x", "y", "suffix", "datetime", "acquisition", "audit"])
def test_unknown_voltage_keeps_all_authenticated_working_checks(change):
    from datetime import datetime

    result = _result()
    records = list(result.records)
    record = records[6]
    assert np.isnan(record.voltage)
    if change == "voltage":
        record = replace(record, voltage=0.0)
    elif change in {"x", "y"}:
        name = "wavenumbers" if change == "x" else "intensities"
        values = getattr(record, name).copy()
        values[10] += 0.25
        record = replace(record, **{name: values})
    elif change == "suffix":
        record = replace(record, suffix=99)
    elif change == "datetime":
        record = replace(record, datetime=datetime(2026, 1, 1))
    else:
        metadata = dict(record.metadata)
        metadata["voltage_label" if change == "acquisition" else "processing_order"] = "tampered"
        record = replace(record, metadata=metadata)
    records[6] = record
    with pytest.raises(ValueError, match="working"):
        _validate_staged_working_evidence(list(result.raw_records), records, result.draft)


@pytest.mark.parametrize("change", ["working_values", "audit", "acquisition", "raw_values"])
def test_rehashed_archive_cannot_bypass_shared_preprocessing_authentication(tmp_path, change):
    index = write_voltage_independent_report(_result(), tmp_path / "report")
    path = index.parent / "voltage_independent_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = payload["sources"][0]
    if change in {"working_values", "raw_values"}:
        working = change == "working_values"
        asset_key = "working_asset" if working else "native_asset"
        y_key = "working_y" if working else "raw_y"
        hash_key = "working_input_sha256" if working else "input_sha256"
        asset_path = index.parent / source[asset_key]
        with np.load(asset_path, allow_pickle=False) as archive:
            x, y = archive["x"], archive[y_key].copy()
        y[30] += 0.125
        np.savez_compressed(asset_path, x=x, **{y_key: y})
        source[hash_key] = native_band_input_sha256(x, y)
        for region in payload["regions"]:
            next(entry for entry in region["record_ledger"] if entry["source_id"] == source["source_id"])[hash_key] = source[hash_key]
        _refresh_asset(payload, index.parent, source[asset_key])
    elif change == "audit":
        source["working_metadata"]["processing_order"] = ["endpoint_leveling", "despike"]
    else:
        source["working_metadata"]["is_voltage_applied"] = False
    _save_manifest(path, payload)
    with pytest.raises(ValueError, match="working|content|digest|changed"):
        load_voltage_independent_report_manifest(index)


def test_rehashed_fit_arrays_still_must_match_exact_working_roi(tmp_path):
    index = write_voltage_independent_report(_result(), tmp_path / "report")
    path = index.parent / "voltage_independent_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    relative = "regions/region-0001/records.json"
    records_path = index.parent / relative
    records = json.loads(records_path.read_text(encoding="utf-8"))
    fit = records[0]["fits"][0]
    fit["arrays"]["raw_y"][30] += 0.125
    fit["arrays"]["residual"][30] = fit["arrays"]["raw_y"][30] - fit["arrays"]["fitted_y"][30]
    # Deliberately replace the array digests too: the archived input is authoritative.
    for name in ("raw_y", "residual"):
        fit["array_sha256"][name] = sha256(np.asarray(fit["arrays"][name], dtype="<f8").tobytes()).hexdigest()
    records_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    _refresh_asset(payload, index.parent, relative)
    _save_manifest(path, payload)
    with pytest.raises(ValueError, match="native fit-input ROI"):
        load_voltage_independent_report_manifest(index)
