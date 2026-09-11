"""Raw ASC boundaries of the core module injected into the native GUI."""
from concurrent.futures import CancelledError
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import voigt_profile

from sers_core.cc_mechanism import CCFitSettings
from sers_core.io import InputAdmissionError, MalformedSpectrumError


@pytest.fixture(scope="module")
def launcher():
    name = "sers_launcher_cc_entry_contract"
    path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def settings():
    # Deliberately bounded fits: these tests concern admission, not convergence.
    return CCFitSettings(
        windows_cm1=((970.0, 1070.0), (1090.0, 1130.0)),
        center_bounds_cm1=((985.0, 1015.0), (1025.0, 1055.0), (1100.0, 1120.0)),
        instrument_sigma_cm1=1.5,
        noise_sigma_counts=0.2,
        starts=1,
        max_nfev=1,
        profile_points=0,
    )


def write_series(root):
    spot = root / "20260911" / "Au" / "SPOTA1"
    spot.mkdir(parents=True)
    x = np.linspace(960.0, 1140.0, 181)
    paths, signals = [], []
    for index, voltage in enumerate((-0.5, 0.0, 0.5)):
        centers = [1000.0 + 2 * voltage, 1040.0 - voltage, 1110.0 + voltage]
        y = -3.0 + 0.01 * (x - 1040.0)
        y += voigt_profile(x[:, None] - centers, 1.5, [2.0, 2.5, 1.5]) @ np.array([90.0, 50.0, 70.0])
        # An isolated raw spike and negative background must survive intake.
        y[25] += 1000.0 + index
        path = spot / f"CPA {voltage:+.1f}V 785nm.asc"
        path.write_text(
            "Date and Time: Fri Sep 11 12:00:00 2026\n"
            + "\n".join(f"{axis!r} {counts!r}" for axis, counts in zip(x.tolist(), y.tolist())),
            encoding="utf-8",
        )
        paths.append(path)
        signals.append(y)
    return paths, x, signals


def test_explicit_files_preserve_native_counts_and_acquisition_without_loading_siblings(launcher, settings, tmp_path):
    paths, x, signals = write_series(tmp_path)
    (paths[0].parent / "unselected.asc").write_text("broken", encoding="utf-8")
    result, report = launcher.run_cc_comparison(paths, settings)
    assert report is None
    sources = result.to_payload()["provenance"]["records"]
    assert {item["record_id"] for item in sources} == {str(path.resolve()) for path in paths}
    for source, expected_y, voltage in zip(sources, signals, (-0.5, 0.0, 0.5)):
        np.testing.assert_array_equal(source["x"], x)
        np.testing.assert_array_equal(source["y"], expected_y)
        assert source["voltage"] == voltage
        assert source["datetime"] == "2026-09-11T12:00:00"
        assert source["spot_folder"] == "SPOTA1"
        assert source["spot_letter"] == "A"
        assert source["metadata"]["metal_group_path"] == "Au"
        assert source["metadata"]["nm_value"] == "785"
        assert source["metadata"]["voltage_kind"] == "applied"


def test_overlapping_file_directory_selections_do_not_duplicate_observations(launcher, settings, tmp_path):
    paths, _, _ = write_series(tmp_path)
    result, _ = launcher.run_cc_comparison([paths[0], paths[0].parent, paths[1]], settings)
    sources = result.to_payload()["provenance"]["records"]
    assert [item["record_id"] for item in sources] == [str(path.resolve()) for path in paths]


def test_directory_with_rejected_asc_refuses_partial_comparison(launcher, settings, tmp_path):
    paths, _, _ = write_series(tmp_path)
    (paths[0].parent / "broken.asc").write_text("not a spectrum", encoding="utf-8")
    destination = tmp_path / "must-not-publish"
    with pytest.raises(InputAdmissionError):
        launcher.run_cc_comparison([paths[0].parent], settings, output_dir=destination)
    assert not destination.exists()


def test_explicit_malformed_file_is_not_silently_excluded(launcher, settings, tmp_path):
    paths, _, _ = write_series(tmp_path)
    broken = paths[0].parent / "broken.asc"
    broken.write_text("not a spectrum", encoding="utf-8")
    with pytest.raises(MalformedSpectrumError):
        launcher.run_cc_comparison([*paths, broken], settings)


@pytest.mark.parametrize("invalid", ["missing", "empty_directory", "unsupported_file", "empty_selection", "blank_path"])
def test_invalid_explicit_sources_are_not_dropped_or_replaced_by_defaults(launcher, settings, tmp_path, invalid):
    paths, _, _ = write_series(tmp_path)
    if invalid == "empty_selection":
        selection, error = [], ValueError
    elif invalid == "blank_path":
        selection, error = [""], ValueError
    else:
        source = tmp_path / invalid
        error = FileNotFoundError
        if invalid == "empty_directory":
            source.mkdir()
            error = InputAdmissionError
        elif invalid == "unsupported_file":
            source.write_text("970 1\n980 2", encoding="utf-8")
            error = ValueError
        selection = [*paths, source]
    with pytest.raises(error):
        launcher.run_cc_comparison(selection, settings)


def test_identically_named_spots_from_distinct_acquisitions_are_not_pooled(launcher, settings, tmp_path):
    first, _, _ = write_series(tmp_path / "first")
    second, _, _ = write_series(tmp_path / "second")
    with pytest.raises(ValueError, match="one metal and source spot"):
        launcher.run_cc_comparison([first[0].parent, second[0].parent], settings)


def test_cancellation_during_intake_preserves_original_exception_and_publishes_nothing(launcher, settings, tmp_path):
    paths, _, _ = write_series(tmp_path)
    cancellation = CancelledError("stop selected source intake")
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise cancellation

    destination = tmp_path / "cancelled-report"
    with pytest.raises(CancelledError) as caught:
        launcher.run_cc_comparison(paths, settings, output_dir=destination, cancel_check=cancel)
    assert caught.value is cancellation
    assert not destination.exists()


def test_report_export_never_overwrites_existing_analyst_directory(launcher, settings, tmp_path):
    paths, _, _ = write_series(tmp_path)
    destination = tmp_path / "existing-report"
    destination.mkdir()
    sentinel = destination / "index.html"
    sentinel.write_bytes(b"Existing analyst result")
    with pytest.raises(FileExistsError):
        launcher.run_cc_comparison(paths, settings, output_dir=destination)
    assert sentinel.read_bytes() == b"Existing analyst result"
    assert set(destination.iterdir()) == {sentinel}
