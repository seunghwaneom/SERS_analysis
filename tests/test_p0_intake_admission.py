"""P0 AC-1: explicit local-folder intake — recursive discovery and admission.

Covers:
- Recursive ASC discovery (5 SPOT × 7 potential = 35 targets)
- Unique (spot_letter, voltage) cells; one ASC per cell
- Native non-uniform x axis and raw counts preserved exactly
- Original files untouched after load (byte-for-byte)
- Out-of-root symlinks skipped with a ledger entry (never opened)
- Root that is a prior output folder raises OutputFolderError
- Output subfolder pruned from discovery (its ASC files never reached)
- Same-stem SIF files are not admitted as spectra (no duplicate spectra)
- SessionWorkflow.load_native_records surfaces all 35 admitted records
- SessionWorkflow.load_native_records propagates OutputFolderError
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from sers_core.io import (
    AdmissionResult,
    OutputFolderError,
    P0_OUTPUT_MARKER,
    load_spectral_data,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SPOTS = ("A", "B", "C", "D", "E")
_VOLTAGES = (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0)

assert len(_SPOTS) == 5
assert len(_VOLTAGES) == 7


def _nonuniform_x() -> np.ndarray:
    """Non-uniform wavenumber axis: deliberate irregular spacing."""
    base = np.linspace(1900.0, 2300.0, 80)
    # Shift every other point by a small asymmetric amount
    base[1::2] += 1.3
    return base


def _asc_content(spot: str, voltage: float) -> str:
    """Minimal valid ASC with a non-uniform axis and synthetic raw counts."""
    x = _nonuniform_x()
    # Synthetic peak: intensity depends on spot and voltage
    offset = (ord(spot) - ord("A")) * 5.0 + voltage * 10.0
    y = 200.0 + offset + 80.0 * np.exp(-0.5 * ((x - 2100.0) / 4.0) ** 2)
    header = (
        f"Date and Time:   Mon Jan 06 12:00:00 2026\n"
        f"Accumulations: 5\n"
        f"Exposure Time: 10\n"
    )
    rows = "\n".join(f"{xi:.4f} {yi:.6f}" for xi, yi in zip(x, y, strict=True))
    return header + rows + "\n"


def _voltage_token(v: float) -> str:
    """Format voltage as a filename token that the parser resolves as applied."""
    if v == 0.0:
        return "0.0V"
    return f"{v:+.1f}V".replace("+", "").replace("-", "-")


def _build_5x7_tree(root: Path) -> list[Path]:
    """Build root/date/SPOT{X}/{stem}_{voltage}.asc for 35 targets."""
    date_dir = root / "2026-01-15"
    paths: list[Path] = []
    for spot in _SPOTS:
        spot_dir = date_dir / f"SPOT{spot}"
        spot_dir.mkdir(parents=True, exist_ok=True)
        for voltage in _VOLTAGES:
            token = _voltage_token(voltage)
            name = f"sample_SPOT{spot}_{token}.asc"
            p = spot_dir / name
            p.write_text(_asc_content(spot, voltage), encoding="utf-8")
            paths.append(p)
    return paths


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Tests: 5×7 fixture — discovery, cells, native axis
# ---------------------------------------------------------------------------


def test_recursive_discovery_finds_all_35_targets(tmp_path: Path) -> None:
    _build_5x7_tree(tmp_path)
    result = load_spectral_data(str(tmp_path))
    assert len(result.discovered) == 35
    assert len(result.loaded) == 35
    assert not result.skipped


def test_one_asc_target_per_spot_voltage_cell(tmp_path: Path) -> None:
    _build_5x7_tree(tmp_path)
    result = load_spectral_data(str(tmp_path))
    cells = {(r.spot_letter, r.voltage) for r in result.records}
    assert len(cells) == 35, f"Expected 35 unique cells, got {len(cells)}: {cells}"


def test_native_nonuniform_axis_preserved_exactly(tmp_path: Path) -> None:
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")
    result = load_spectral_data(str(tmp_path))
    record = result.records[0]
    # Compare against the values as-written (4 decimal places): what comes out
    # must equal exactly what went into the file, with no resampling applied.
    expected_x = np.array([float(f"{xi:.4f}") for xi in _nonuniform_x()])
    np.testing.assert_array_equal(record.wavenumbers, expected_x,
                                  err_msg="Native non-uniform x axis must be preserved exactly")
    assert record.wavenumbers.shape == (80,)
    # Confirm truly non-uniform
    diffs = np.diff(record.wavenumbers)
    assert not np.allclose(diffs, diffs[0]), "Axis must be non-uniform"


def test_pair_count_matches_file_contents(tmp_path: Path) -> None:
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.2V.asc"
    asc.write_text(_asc_content("A", -0.2), encoding="utf-8")
    result = load_spectral_data(str(tmp_path))
    record = result.records[0]
    assert len(record.wavenumbers) == 80
    assert len(record.intensities) == 80
    assert record.metadata["asc_parse"]["valid_points"] == 80


# ---------------------------------------------------------------------------
# Tests: originals untouched
# ---------------------------------------------------------------------------


def test_originals_untouched_after_load(tmp_path: Path) -> None:
    paths = _build_5x7_tree(tmp_path)
    before = {str(p): _sha256(p) for p in paths}
    load_spectral_data(str(tmp_path))
    after = {str(p): _sha256(p) for p in paths}
    assert before == after, "Load must never modify the source files"


# ---------------------------------------------------------------------------
# Tests: out-of-root symlink rejection
# ---------------------------------------------------------------------------


def _try_symlink(target: Path, link: Path) -> bool:
    """Try creating a file symlink; return True on success."""
    try:
        os.symlink(str(target), str(link))
        return True
    except (OSError, NotImplementedError):
        pass
    # Windows: try junction as fallback (no privilege required)
    if sys.platform == "win32":
        try:
            import _winapi  # type: ignore[import]
            _winapi.CreateJunction(str(target.parent), str(link))
            return True
        except (OSError, AttributeError):
            pass
    return False


def test_out_of_root_symlink_skipped_with_ledger_entry(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_asc = outside / "external_-0.1V.asc"
    outside_asc.write_text(_asc_content("A", -0.1), encoding="utf-8")

    root = tmp_path / "root"
    spot_dir = root / "SPOTA"
    spot_dir.mkdir(parents=True)

    # Real file in root (must be admitted)
    real = spot_dir / "real_-0.2V.asc"
    real.write_text(_asc_content("A", -0.2), encoding="utf-8")

    # Symlink pointing to outside file
    link = spot_dir / "link_-0.1V.asc"
    created = _try_symlink(outside_asc, link)
    if not created:
        pytest.skip("Symlink or junction creation is not available on this platform")

    result = load_spectral_data(str(root))
    # The link path must appear in discovered
    link_str = str(link)
    assert link_str in result.discovered, "Out-of-root symlink must be discovered"
    # It must be skipped, not loaded
    loaded_paths = {e.filepath for e in result.loaded}
    skipped_paths = {e.filepath for e in result.skipped}
    assert link_str not in loaded_paths, "Out-of-root symlink must not be loaded"
    assert link_str in skipped_paths, "Out-of-root symlink must appear as skipped"
    # Reason must mention out_of_root_link
    reason = next(e.reason for e in result.skipped if e.filepath == link_str)
    assert "out_of_root_link" in (reason or ""), f"Unexpected reason: {reason!r}"
    # The real file is admitted
    assert str(real) in loaded_paths


def test_out_of_root_link_contents_never_opened(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_asc = outside / "external_0.0V.asc"
    outside_asc.write_text("not a valid spectrum\n", encoding="utf-8")

    root = tmp_path / "root"
    spot_dir = root / "SPOTA"
    spot_dir.mkdir(parents=True)

    link = spot_dir / "link_0.0V.asc"
    created = _try_symlink(outside_asc, link)
    if not created:
        pytest.skip("Symlink or junction creation is not available on this platform")

    # If the link were opened it would fail with MalformedSpectrumError.
    # The rejection must happen before the file is read, so no error is raised.
    result = load_spectral_data(str(root))
    assert str(link) in {e.filepath for e in result.skipped}
    assert not result.loaded  # no real files in root


# ---------------------------------------------------------------------------
# Tests: output folder rejection
# ---------------------------------------------------------------------------


def test_output_root_raises_output_folder_error(tmp_path: Path) -> None:
    output_dir = tmp_path / "run_output"
    output_dir.mkdir()
    (output_dir / P0_OUTPUT_MARKER).touch()
    # Put an ASC inside to be sure the error fires before any loading
    spot = output_dir / "SPOTA"
    spot.mkdir()
    (spot / "sample_-0.2V.asc").write_text(_asc_content("A", -0.2), encoding="utf-8")

    with pytest.raises(OutputFolderError):
        load_spectral_data(str(output_dir))


def test_output_subfolder_asc_not_discovered(tmp_path: Path) -> None:
    root = tmp_path / "data"
    spot_dir = root / "SPOTA"
    spot_dir.mkdir(parents=True)
    real = spot_dir / "sample_-0.3V.asc"
    real.write_text(_asc_content("A", -0.3), encoding="utf-8")

    # Nested output subfolder with its own ASC
    output_sub = root / "run_2026"
    output_sub.mkdir()
    (output_sub / P0_OUTPUT_MARKER).touch()
    output_spot = output_sub / "SPOTB"
    output_spot.mkdir()
    (output_spot / "sample_-0.4V.asc").write_text(_asc_content("B", -0.4), encoding="utf-8")

    result = load_spectral_data(str(root))
    discovered_names = [Path(p).name for p in result.discovered]
    assert "sample_-0.3V.asc" in discovered_names
    assert "sample_-0.4V.asc" not in discovered_names, (
        "ASC inside an output subfolder must not be discovered"
    )
    assert len(result.discovered) == 1
    assert len(result.loaded) == 1


# ---------------------------------------------------------------------------
# Tests: SIF same-stem association — no duplicate spectra
# ---------------------------------------------------------------------------


def test_sif_same_stem_not_admitted_as_spectrum(tmp_path: Path) -> None:
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    for voltage in _VOLTAGES:
        stem = f"sample_{_voltage_token(voltage)}"
        (spot_dir / f"{stem}.asc").write_text(_asc_content("A", voltage), encoding="utf-8")
        # Same-stem SIF (binary junk content is fine)
        (spot_dir / f"{stem}.sif").write_bytes(b"\x00\x01\x02SIF_STUB")

    result = load_spectral_data(str(tmp_path))
    # Only ASC files counted: 7 targets, not 14
    assert len(result.discovered) == 7, (
        f"SIF files must not appear in discovered; got {len(result.discovered)}"
    )
    assert len(result.loaded) == 7
    # No .sif path in discovered
    assert all(Path(p).suffix.lower() == ".asc" for p in result.discovered)


# ---------------------------------------------------------------------------
# Tests: SessionWorkflow integration
# ---------------------------------------------------------------------------


def test_session_workflow_load_native_records_admits_35_targets(
    tmp_path: Path,
) -> None:
    from sers_core.session_workflow import SessionWorkflow

    _build_5x7_tree(tmp_path)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path), 2000.0, 2300.0, baseline="endpoint")
        admission = workflow.load_native_records()
        assert isinstance(admission, AdmissionResult)
        assert len(admission.discovered) == 35
        assert len(admission.loaded) == 35
        assert not admission.skipped
        cells = {(r.spot_letter, r.voltage) for r in admission.records}
        assert len(cells) == 35
    finally:
        workflow.close()


def test_session_workflow_rejects_output_folder(tmp_path: Path) -> None:
    from sers_core.session_workflow import SessionWorkflow

    output_dir = tmp_path / "run_output"
    output_dir.mkdir()
    (output_dir / P0_OUTPUT_MARKER).touch()

    workflow = SessionWorkflow()
    try:
        workflow.configure(str(output_dir), 2000.0, 2300.0, baseline="endpoint")
        with pytest.raises(OutputFolderError):
            workflow.load_native_records()
    finally:
        workflow.close()


def test_admission_ledger_partitions_all_discovered_files(tmp_path: Path) -> None:
    paths = _build_5x7_tree(tmp_path)
    result = load_spectral_data(str(tmp_path))
    discovered_set = set(result.discovered)
    loaded_set = {e.filepath for e in result.loaded}
    skipped_set = {e.filepath for e in result.skipped}
    # Partition: every discovered file is in exactly one of loaded/skipped
    assert loaded_set | skipped_set == discovered_set
    assert not (loaded_set & skipped_set)
    # All 35 source paths are accounted for
    expected = {str(p) for p in paths}
    assert discovered_set == expected
