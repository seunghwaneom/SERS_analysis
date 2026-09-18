"""Synthetic selected-source/window tests; no measured data or holdout access."""
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path

import numpy as np
import pytest

from sers_core.preprocess import first_difference_mad_sigma
from sers_core.types import SpectralRecord
from sers_local_gui.cc_calibration import estimate_cc_noise


WINDOWS = ((2.0, 8.0), (20.0, 26.0))
PATTERN = np.asarray([0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0])


def record(name="a.asc", scale=1.0):
    x = np.arange(31, dtype=float)
    y = np.full(x.shape, 1e12)
    y[2:9] = 50 + scale * PATTERN
    y[20:27] = 1000 + 2 * scale * PATTERN
    return SpectralRecord(
        filepath=name, datetime=None, voltage=0.1, suffix=0,
        spot_folder="SPOT A1", spot_letter="A", wavenumbers=x, intensities=y,
        metadata={"voltage_kind": "applied", "is_voltage_applied": True},
    )


def estimate(records, sources=None, windows=WINDOWS):
    return estimate_cc_noise(records, source_paths=sources or [r.filepath for r in records], windows_cm1=windows)


def test_raw_selected_sources_windows_and_equal_source_weight():
    first, second, excluded = record(), record("b.asc", 3), record("unselected.asc", 1e9)
    excluded.metadata["spot_combination"] = {"mode": "mean"}
    originals = [(r.wavenumbers.copy(), r.intensities.copy()) for r in (first, second, excluded)]
    result = estimate([excluded, second, first], sources=[Path("a.asc"), Path("b.asc")])
    unit = 1.4826 / np.sqrt(2)
    assert result.status == "estimated"
    assert result.sigma_counts == pytest.approx(6 * unit)
    assert [item.sigma_counts for item in result.records] == pytest.approx([3 * unit, 9 * unit])
    assert result.records[0].windows[0].sigma_counts == first_difference_mad_sigma(first.intensities[2:9])
    assert result.records[0].windows[0].native_indices == tuple(range(2, 9))
    assert result.records[0].windows[1].native_indices == tuple(range(20, 27))
    assert result.minimum_points_per_window == 5
    for original, current in zip(originals, (first, second, excluded)):
        np.testing.assert_array_equal(original[0], current.wavenumbers)
        np.testing.assert_array_equal(original[1], current.intensities)


def test_differences_never_cross_selected_window_gaps():
    source = record()
    baseline = estimate([source])
    source.intensities[9:20] = np.nan
    source.intensities[:2] = -1e20
    source.intensities[27:] = 1e20
    source.intensities[20:27] += 1e12
    result = estimate([source])
    assert result.sigma_counts == baseline.sigma_counts
    for window, old in zip(result.records[0].windows, baseline.records[0].windows):
        assert window.sigma_counts == old.sigma_counts
    # Constant counts with a huge step only between windows contain no estimated noise.
    source.intensities[2:9] = 10
    source.intensities[20:27] = 1e12
    result = estimate([source])
    assert result.status == "not_estimable"
    assert result.sigma_counts is None


@pytest.mark.parametrize("values", [np.zeros(7), np.arange(7) + 1e6,
    1e9 + np.asarray([0, 1, 0, 2, 0, 1, 0]) * np.spacing(1e9)])
def test_nonpositive_or_precision_floor_is_unavailable(values):
    source = record()
    source.intensities[2:9] = values
    result = estimate([source], windows=(WINDOWS[0],))
    assert result.status == "not_estimable"
    assert result.sigma_counts is None
    assert result.records[0].windows[0].sigma_counts is None
    assert first_difference_mad_sigma(values) > 0  # Shared computational floor must not pass through.
    json.dumps(result.audit_payload(), allow_nan=False)


def test_flat_window_is_audited_but_positive_window_can_estimate_source():
    source = record()
    source.intensities[2:9] = 10
    result = estimate([source])
    assert result.status == "estimated"
    assert result.records[0].windows[0].status == "not_estimable"
    assert result.sigma_counts == result.records[0].windows[1].sigma_counts


def test_unestimable_source_is_not_silently_dropped():
    first, flat = record(), record("flat.asc")
    flat.intensities[:] = 10
    result = estimate([first, flat])
    assert result.status == "not_estimable"
    assert result.sigma_counts is None
    assert result.records[0].sigma_counts is not None
    assert result.records[1].sigma_counts is None


@pytest.mark.parametrize(("windows", "status"), [
    (((-1.0, 8.0),), "uncovered_window"),
    (((2.0, 5.0),), "insufficient_samples"),
])
def test_coverage_and_minimum_samples_are_required(windows, status):
    result = estimate([record()], windows=windows)
    assert result.sigma_counts is None
    assert result.records[0].windows[0].status == status


def test_one_invalid_window_blocks_an_otherwise_positive_source():
    source = record()
    source.intensities[20] = np.nan
    result = estimate([source])
    assert result.sigma_counts is None
    assert result.records[0].windows[0].sigma_counts is not None
    assert result.records[0].windows[1].status == "nonfinite_counts"
    json.dumps(result.audit_payload(), allow_nan=False)


@pytest.mark.parametrize("change", [
    {"wavenumbers": np.asarray([1.0, 3.0, 2.0])},
    {"wavenumbers": np.asarray([1.0, np.nan, 2.0])},
    {"intensities": np.ones(4)},
])
def test_invalid_native_arrays_are_not_estimable(change):
    result = estimate([replace(record(), **change)])
    assert result.status == "not_estimable"
    assert result.records[0].windows == ()


@pytest.mark.parametrize("change", [
    {"metadata": {"voltage_kind": "ocv", "is_voltage_applied": False}},
    {"metadata": {"voltage_kind": "applied", "is_voltage_applied": True, "spot_combination": {"mode": "sum"}}},
    {"voltage": float("nan")},
])
def test_only_original_applied_sources_are_admitted(change):
    with pytest.raises(ValueError, match="original|applied"):
        estimate([replace(record(), **change)])


@pytest.mark.parametrize("sources", [[], ["missing.asc"], ["a.asc", "./a.asc"]])
def test_selected_source_identity_must_be_complete_and_unique(sources):
    with pytest.raises(ValueError):
        estimate_cc_noise([record()], source_paths=sources, windows_cm1=WINDOWS)


def test_duplicate_selected_catalogue_source_is_rejected():
    with pytest.raises(ValueError, match="more than once"):
        estimate([record(), record()], sources=["a.asc"])


@pytest.mark.parametrize("windows", [(), ((2, 2),), ((2, float("inf")),),
    ((2, 10), (8, 20)), ((2, 10), (10, 20)), ((True, 10),)])
def test_invalid_windows_are_rejected(windows):
    with pytest.raises(ValueError):
        estimate([record()], windows=windows)


def test_deterministic_detached_immutable_provenance():
    first, second = record(), record("b.asc", 3)
    result = estimate([first, second], sources=["b.asc", "a.asc"])
    repeated = estimate([second, first], sources=["b.asc", "a.asc"], windows=tuple(reversed(WINDOWS)))
    assert result == repeated
    payload = result.audit_payload()
    assert payload["windows_cm1"] == [list(window) for window in WINDOWS]
    assert [item["source_path"] for item in payload["records"]] == ["b.asc", "a.asc"]
    assert len(payload["records"][0]["windows"][0]["selected_native_sha256"]) == 64
    assert payload["sigma_counts"] == result.sigma_counts
    payload["records"][0]["windows"][0]["native_indices"].clear()
    assert result.records[0].windows[0].native_indices == tuple(range(2, 9))
    with pytest.raises(FrozenInstanceError):
        result.sigma_counts = 9
    with pytest.raises(FrozenInstanceError):
        result.records[0].windows[0].sigma_counts = 9
    before = result.audit_payload()
    first.intensities[2] += 2
    assert result.audit_payload() == before
    changed = estimate([first, second], sources=["b.asc", "a.asc"])
    assert changed.records[1].windows[0].selected_native_sha256 != result.records[1].windows[0].selected_native_sha256
