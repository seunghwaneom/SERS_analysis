from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.io import load_spectral_record
from sers_core.potential_response_inputs import (
    PotentialResponseInputError,
    admit_records,
    discover_potential_response_candidates,
    load_potential_response_records,
    review_records,
)
from concurrent.futures import CancelledError
from sers_core.types import SpectralRecord


def _raw(
    tmp_path,
    name="CPA_633nm_50um_+0.0V.asc",
    offset=0.0,
    descending=False,
    bounds=(1650.0, 2450.0),
):
    path = tmp_path / "Au" / "CPA" / "SPOTA1" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(*bounds, 161)
    if descending:
        x = x[::-1]
    y = 30 + offset + 150 * np.exp(-0.5 * ((x - 2024) / 12) ** 2)
    lines = [f"{a:.12g} {b:.12g}" for a, b in zip(x, y)]
    lines.insert(70, "1999 nan")
    lines += ["Slit: 100 um", "Laser Wavelength: 633.3 nm", "Grating: 1200 lines/mm"]
    path.write_text("\n".join(lines), encoding="utf-8")
    return load_spectral_record(str(path))


def _settings(**kw):
    return SimpleNamespace(window_cm1=(1700, 2400), review_input_sha256=None, **kw)


def test_source_review_uses_the_producer_buffer_for_native_indices(tmp_path, monkeypatch):
    from sers_core import io

    raw = _raw(tmp_path, descending=True)
    read_bytes = io._read_asc_bytes
    reads = []

    def capture(filepath):
        reads.append(filepath)
        return read_bytes(filepath)

    def forbid_redecode(*args, **kwargs):
        raise AssertionError("Source text must come from the producer buffer")

    monkeypatch.setattr("sers_core.io._read_asc_bytes", capture)
    monkeypatch.setattr("sers_core.io.read_asc_text", forbid_redecode)
    review = review_records([raw])
    assert reads == [raw.filepath]
    assert not review["exclusions"]
    source = review["records"][0]
    assert source["native_indices"][69:72] == [69, 71, 72]
    assert source["raw_file_sha256"] == raw.admission_binding.raw_bytes_sha256


def test_changed_source_bytes_require_reload_even_when_native_values_match(tmp_path):
    raw = _raw(tmp_path)
    path = Path(raw.filepath)
    path.write_bytes(path.read_bytes() + b"\nChanged header\n")
    review = review_records([raw])
    assert review["records"] == []
    assert "stale producer admission binding" in review["exclusions"][0]["reason"]

    refreshed = load_spectral_record(raw.filepath)
    np.testing.assert_array_equal(refreshed.intensities, raw.intensities)
    fresh_review = review_records([refreshed])
    assert not fresh_review["exclusions"]
    assert fresh_review["records"][0]["raw_file_sha256"] == sha256(path.read_bytes()).hexdigest()


def test_source_change_after_buffer_capture_is_excluded(tmp_path, monkeypatch):
    from sers_core import potential_response_inputs

    raw = _raw(tmp_path)
    load_source = potential_response_inputs.load_spectral_record_source

    def change_after_capture(filepath):
        captured = load_source(filepath)
        path = Path(filepath)
        path.write_bytes(path.read_bytes() + b"\nChanged after capture\n")
        return captured

    monkeypatch.setattr(
        "sers_core.potential_response_inputs.load_spectral_record_source",
        change_after_capture,
    )
    review = review_records([raw])
    assert review["records"] == []
    assert review["exclusions"][0]["reason"] == "raw file changed during admission"


def test_raw_hash_gap_sort_and_metadata_conflict_are_preserved(tmp_path):
    raw = _raw(tmp_path, descending=True)
    old_x, old_y = raw.wavenumbers.copy(), raw.intensities.copy()
    digest = sha256(__import__("pathlib").Path(raw.filepath).read_bytes()).hexdigest()
    groups, audit = admit_records([raw], _settings())
    source, selected = audit["records"][0], groups[0]["records"][0]
    assert source["raw_file_sha256"] == digest
    assert source["native_indices"][69:72] == [69, 71, 72]
    assert np.all(np.diff(selected["x"]) > 0)
    assert np.all(np.diff(selected["native_indices"]) < 0)
    values = dict(zip(source["native_indices"], zip(source["x"], source["y"])))
    assert all(
        values[int(i)] == (x, y)
        for i, x, y in zip(selected["native_indices"], selected["x"], selected["y"])
    )
    assert np.array_equal(raw.wavenumbers, old_x)
    assert np.array_equal(raw.intensities, old_y)
    fields = {row["field"] for row in source["metadata_evidence"]["conflicts"]}
    assert fields == {"slit", "laser_wavelength"}
    assert (
        source["metadata_evidence"]["calibration_status"]
        == "observed_profile_uncalibrated"
    )


def test_ocv_is_not_zero_and_normal_repeated_voltage_is_retained(tmp_path):
    zero = _raw(tmp_path)
    repeat = _raw(tmp_path, "CPA_633nm_50um_+0.0V1.asc", offset=1)
    ocv = _raw(tmp_path, "CPA_633nm_50um_OCV.asc", offset=2)
    groups, audit = admit_records([ocv, repeat, zero], _settings())
    assert len(groups[0]["records"]) == 2
    assert [row["voltage"] for row in groups[0]["records"]] == [0.0, 0.0]
    assert next(row for row in audit["records"] if row["ocv"])["voltage"] is None
    assert any(row["reason"] == "OCV" for row in audit["exclusions"])


def test_ocv_only_identity_is_audited_without_an_empty_fit_group(tmp_path):
    zero = _raw(tmp_path)
    repeat = _raw(tmp_path, "CPA_633nm_50um_+0.4V.asc", offset=1)
    ocv = _raw(tmp_path, "CPA_633nm_50um_OCV.asc", offset=2)
    ocv = replace(ocv, metadata={**ocv.metadata, "electrode_id": "ocv-only"})

    groups, audit = admit_records([zero, repeat, ocv], _settings())

    assert len(groups) == 1
    assert len(groups[0]["records"]) == 2
    assert all(row["identity"].get("electrode_id") != "ocv-only" for row in groups)
    ocv_id = next(row["record_id"] for row in audit["records"] if row["ocv"])
    assert any(
        exclusion["record_id"] == ocv_id and exclusion["reason"] == "OCV"
        for exclusion in audit["exclusions"]
    )


def test_excluded_applied_identity_remains_in_expected_group_denominator(tmp_path):
    first = _raw(tmp_path)
    duplicate = _raw(tmp_path, "CPA_633nm_50um_+0.1V.asc")
    duplicate = replace(
        duplicate, metadata={**duplicate.metadata, "electrode_id": "excluded"}
    )
    groups, audit = admit_records([first, duplicate], _settings())
    assert len(groups) == 2
    excluded = next(group for group in groups if not group["records"])
    assert excluded["expected_record_ids"] == [duplicate.filepath]
    assert excluded["exclusions"][0]["reason"] == "exact_duplicate_file_bytes"
    assert audit["coverage_status"] == "partial"


def test_duplicate_file_bytes_are_not_normal_replicates(tmp_path):
    first = _raw(tmp_path)
    duplicate = _raw(tmp_path, "CPA_633nm_50um_+0.1V.asc")
    groups, audit = admit_records([first, duplicate], _settings())
    assert len(groups[0]["records"]) == 1
    assert any(
        row["reason"] == "exact_duplicate_file_bytes" for row in audit["exclusions"]
    )
    with pytest.raises(ValueError, match="duplicate record ID"):
        review_records([first, first])


def test_source_spot_electrode_and_sweep_identity_do_not_merge(tmp_path):
    first = _raw(tmp_path / "electrode-A")
    second = _raw(tmp_path / "electrode-B", offset=1)
    groups, _ = admit_records([first, second], _settings())
    assert len(groups) == 2
    assert groups[0]["identity"]["electrode_id"] == "unknown"
    sweeps = [
        replace(first, metadata={**first.metadata, "sweep_id": "out"}),
        replace(
            _raw(tmp_path / "electrode-A", "CPA_633nm_50um_+0.1V.asc", offset=2),
            metadata={**first.metadata, "sweep_id": "back"},
        ),
    ]
    assert len(admit_records(sweeps, _settings())[0]) == 2


def test_rejects_processed_arrays_and_unaudited_voltage_mapping(tmp_path):
    raw = _raw(tmp_path)
    processed = replace(raw, intensities=raw.intensities / 2)
    audit = review_records([processed])
    assert "differ from original" in audit["exclusions"][0]["reason"]
    assert audit["exclusions"][0]["raw_file_sha256"] is not None
    remapped = review_records([replace(raw, voltage=0.8)])
    assert "voltage differs" in remapped["exclusions"][0]["reason"]
    ocv = _raw(tmp_path, "CPA_633nm_50um_OCV.asc", offset=1)
    bad = replace(
        ocv,
        metadata={
            **ocv.metadata,
            "voltage_kind": "applied",
            "is_voltage_applied": True,
        },
    )
    assert "OCV cannot" in review_records([bad])["exclusions"][0]["reason"]


def test_review_binding_invalidates_metadata_and_source_changes(tmp_path):
    raw = _raw(tmp_path)
    reviewed = review_records([raw])
    settings = _settings()
    settings.review_input_sha256 = reviewed["input_sha256"]
    admit_records([raw], settings)
    with pytest.raises(ValueError, match="stale"):
        admit_records(
            [replace(raw, metadata={**raw.metadata, "electrode_id": "new"})], settings
        )
    changed = _raw(tmp_path, offset=0.1)
    with pytest.raises(ValueError, match="stale"):
        admit_records([changed], settings)


def test_in_memory_raw_requires_explicit_provenance_and_no_time_fabrication():
    raw = SpectralRecord(
        "not-existing/A1/r",
        None,
        0.0,
        0,
        "A1",
        "A",
        np.linspace(1700, 2400, 30),
        np.ones(30),
        {"voltage_kind": "applied", "is_voltage_applied": True, "metal": "Ag"},
    )
    assert review_records([raw])["n_snapshotted"] == 0
    raw = replace(raw, metadata={**raw.metadata, "source_kind": "synthetic"})
    row = review_records([raw])["records"][0]
    assert row["timestamp"] is None and row["acquisition_order"] is None
    assert row["raw_file_sha256"] is None
    assert row["raw_hash_status"] == "unavailable_in_memory"


def test_cancellation_propagates_before_source_or_discovery():
    def cancel():
        raise CancelledError()

    raw = SpectralRecord("x", None, 0.0, 0, "A1", "A", np.arange(10), np.ones(10))
    with pytest.raises(CancelledError):
        review_records([raw], cancel)


def test_discovery_reuses_candidate_engine_without_changing_raw_input(tmp_path):
    raw = _raw(tmp_path)
    before = raw.intensities.copy()
    review = discover_potential_response_candidates([raw])
    assert review["discovery_only"]
    assert review["candidate_set"]["record_ids"] == [raw.filepath]
    assert review["role_status"] == "unassigned_requires_explicit_confirmation"
    assert np.array_equal(raw.intensities, before)


def test_discovery_admits_only_records_measuring_the_requested_window(tmp_path):
    complete = _raw(tmp_path / "complete")
    partial = _raw(tmp_path / "partial", bounds=(1800.0, 2300.0))
    source_audit = review_records([complete, partial])

    review = discover_potential_response_candidates([complete, partial])
    audited = review["source_review"]

    assert audited["records"] == source_audit["records"]
    assert review["input_sha256"] == audited["input_sha256"]
    assert review["input_sha256"] == source_audit["input_sha256"]
    assert audited["n_used"] == 1
    assert audited["coverage_status"] == "partial"
    assert [
        (row["record_id"], row["reason"], row["stage"])
        for row in audited["exclusions"]
    ] == [
        (
            partial.filepath,
            "requested_window_not_measured",
            "window_admission",
        )
    ]
    assert audited["records"][1]["native_indices"] == source_audit["records"][1][
        "native_indices"
    ]
    assert review["candidate_set"]["record_ids"] == [complete.filepath]


def test_discovery_reports_typed_input_error_when_no_record_measures_window(
    tmp_path,
):
    partial = _raw(tmp_path, bounds=(1800.0, 2300.0))

    with pytest.raises(PotentialResponseInputError, match="cover the requested window"):
        discover_potential_response_candidates([partial])


def test_explicit_metadata_override_preserves_conflicting_values(tmp_path):
    raw = _raw(tmp_path)
    loaded = load_potential_response_records(
        raw.filepath, {"*": {"applied_voltage": 0.1, "slit": "75 um"}}
    )
    row = review_records(loaded)["records"][0]
    assert row["voltage"] == 0.1
    assert row["metadata"]["user_overrides"]["applied_voltage"] == 0.1
    assert row["metadata_evidence"]["footer"]["slit"] == ["100 um"]
    assert row["metadata_evidence"]["user_and_loader"]["slit"] == "75 um"
