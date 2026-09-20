"""P0 AC-2: native non-uniform x axis and raw counts preserved through the pipeline.

Covers:
- 1650 x/count pairs per synthetic target loaded without resampling or rescaling
- Native non-uniform wavenumber axis preserved bit-for-bit after read
- Raw intensity counts preserved bit-for-bit (no baseline subtraction at intake)
- Footer text appended after spectral rows excluded from numeric arrays
- Batch of 5 SPOT x 7 potential = 35 targets each carrying 1650 pairs
- SessionWorkflow.load_native_records retains all 1650 native pairs per record
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sers_core.io import load_spectral_data, load_spectral_record

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PAIR_COUNT = 1650

_SPOTS = ("A", "B", "C", "D", "E")
_VOLTAGES = (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0)

assert len(_SPOTS) == 5
assert len(_VOLTAGES) == 7


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _nonuniform_axis_1650() -> np.ndarray:
    """1650-point non-uniform wavenumber axis spanning ~1700–2420 cm⁻¹.

    Base linspace is perturbed by a small repeating asymmetric offset so that
    adjacent spacings differ.  The result is reproducible and purely synthetic.
    """
    base = np.linspace(1700.0, 2420.0, PAIR_COUNT)
    # Shift every 3rd point by a small asymmetric amount to break uniformity
    base[2::3] += 0.7
    base[1::3] -= 0.4
    return base


def _raw_counts_1650(spot: str, voltage: float) -> np.ndarray:
    """Synthetic raw integer-valued counts for one SERS spectrum."""
    x = _nonuniform_axis_1650()
    offset = (ord(spot) - ord("A")) * 50.0 + voltage * 100.0
    # Lorentzian peak centred near 2050 cm⁻¹ on a sloping background
    background = 500.0 + 0.3 * (x - 1700.0) + offset
    peak = 3200.0 / (1.0 + ((x - 2050.0) / 6.0) ** 2)
    return background + peak


def _asc_content_1650(spot: str, voltage: float, *, footer: bool = False) -> str:
    """ASC content with 1650 data rows and an optional non-numeric footer."""
    x = _nonuniform_axis_1650()
    y = _raw_counts_1650(spot, voltage)
    header = (
        f"Date and Time:   Mon Jan 06 12:00:00 2026\n"
        f"Accumulations: 10\n"
        f"Exposure Time: 1\n"
    )
    rows = "\n".join(f"{xi:.6f} {yi:.8f}" for xi, yi in zip(x, y, strict=True))
    content = header + rows + "\n"
    if footer:
        content += (
            "Total acquisition time: 15 s\n"
            "Device: Raman system\n"
            "End of file\n"
        )
    return content


def _voltage_token(v: float) -> str:
    if v == 0.0:
        return "0.0V"
    return f"{v:+.1f}V".replace("+", "").replace("-", "-")


def _build_5x7_tree_1650(root: Path) -> list[Path]:
    """Write root/date/SPOT{X}/{stem}_{voltage}.asc for 35 targets, 1650 pairs each."""
    date_dir = root / "2026-01-15"
    paths: list[Path] = []
    for spot in _SPOTS:
        spot_dir = date_dir / f"SPOT{spot}"
        spot_dir.mkdir(parents=True, exist_ok=True)
        for voltage in _VOLTAGES:
            token = _voltage_token(voltage)
            name = f"sample_SPOT{spot}_{token}.asc"
            p = spot_dir / name
            p.write_text(_asc_content_1650(spot, voltage), encoding="utf-8")
            paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Tests: single-file 1650-pair preservation
# ---------------------------------------------------------------------------


def test_1650_pairs_loaded_without_resampling(tmp_path: Path) -> None:
    """The loader must keep all 1650 (x, y) pairs without any resampling."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    asc.write_text(_asc_content_1650("A", -0.3), encoding="utf-8")

    record = load_spectral_record(str(asc))

    assert len(record.wavenumbers) == PAIR_COUNT, (
        f"Expected {PAIR_COUNT} wavenumbers, got {len(record.wavenumbers)}"
    )
    assert len(record.intensities) == PAIR_COUNT, (
        f"Expected {PAIR_COUNT} intensities, got {len(record.intensities)}"
    )
    assert record.metadata["asc_parse"]["valid_points"] == PAIR_COUNT


def test_native_nonuniform_axis_1650_preserved_exactly(tmp_path: Path) -> None:
    """Each loaded wavenumber must equal the value as written, with no resampling."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    asc.write_text(_asc_content_1650("A", -0.3), encoding="utf-8")

    record = load_spectral_record(str(asc))

    # Reconstruct expected axis at the same precision used when writing
    expected_x = np.array([float(f"{xi:.6f}") for xi in _nonuniform_axis_1650()])
    np.testing.assert_array_equal(
        record.wavenumbers, expected_x,
        err_msg="Native 1650-point non-uniform x axis must be preserved exactly"
    )

    # Confirm the axis is genuinely non-uniform
    diffs = np.diff(record.wavenumbers)
    assert not np.allclose(diffs, diffs[0], atol=1e-9), (
        "Wavenumber axis must be non-uniform; uniform spacing would indicate resampling"
    )


def test_raw_counts_1650_preserved_without_rescaling(tmp_path: Path) -> None:
    """Loaded intensities must equal the values as-written; no rescaling applied."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    asc.write_text(_asc_content_1650("A", -0.3), encoding="utf-8")

    record = load_spectral_record(str(asc))

    expected_y = np.array([float(f"{yi:.8f}") for yi in _raw_counts_1650("A", -0.3)])
    np.testing.assert_array_equal(
        record.intensities, expected_y,
        err_msg="Raw counts must be preserved exactly; rescaling at intake is forbidden"
    )

    # Confirm magnitudes are plausible raw counts (not normalised to [0,1])
    assert np.max(record.intensities) > 100.0, (
        "Intensities appear rescaled; raw counts should have magnitudes > 100"
    )


def test_footer_text_excluded_from_numeric_arrays_1650(tmp_path: Path) -> None:
    """Non-numeric footer lines after the data block must not appear in arrays."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()
    asc = spot_dir / "sample_-0.3V.asc"
    # Write with footer=True; footer lines start with text, not numbers
    asc.write_text(_asc_content_1650("A", -0.3, footer=True), encoding="utf-8")

    record = load_spectral_record(str(asc))

    # Array length must equal data rows, not data+footer
    assert len(record.wavenumbers) == PAIR_COUNT, (
        f"Footer lines must not appear in wavenumbers; got {len(record.wavenumbers)}"
    )
    assert len(record.intensities) == PAIR_COUNT
    assert record.metadata["asc_parse"]["valid_points"] == PAIR_COUNT
    # data_rows counts only lines whose first token parses as a number
    assert record.metadata["asc_parse"]["data_rows"] == PAIR_COUNT


def test_footer_text_result_identical_to_no_footer(tmp_path: Path) -> None:
    """Adding a footer must not change the loaded spectral arrays at all."""
    spot_dir = tmp_path / "SPOTA"
    spot_dir.mkdir()

    no_footer = spot_dir / "no_footer_-0.3V.asc"
    no_footer.write_text(_asc_content_1650("A", -0.3, footer=False), encoding="utf-8")

    with_footer = spot_dir / "with_footer_-0.3V.asc"
    with_footer.write_text(_asc_content_1650("A", -0.3, footer=True), encoding="utf-8")

    r_no = load_spectral_record(str(no_footer))
    r_with = load_spectral_record(str(with_footer))

    np.testing.assert_array_equal(r_no.wavenumbers, r_with.wavenumbers)
    np.testing.assert_array_equal(r_no.intensities, r_with.intensities)


# ---------------------------------------------------------------------------
# Tests: 5×7 batch — all 35 targets carry 1650 pairs
# ---------------------------------------------------------------------------


def test_batch_35_targets_all_carry_1650_pairs(tmp_path: Path) -> None:
    """Every admitted target in a 5×7 batch must carry exactly 1650 pairs."""
    _build_5x7_tree_1650(tmp_path)
    result = load_spectral_data(str(tmp_path))

    assert len(result.loaded) == 35, f"Expected 35 admitted targets, got {len(result.loaded)}"

    for entry in result.loaded:
        rec = entry.record
        assert rec is not None
        n = len(rec.wavenumbers)
        assert n == PAIR_COUNT, (
            f"{entry.filepath}: expected {PAIR_COUNT} pairs, got {n}"
        )
        assert len(rec.intensities) == PAIR_COUNT
        assert rec.metadata["asc_parse"]["valid_points"] == PAIR_COUNT


def test_batch_35_targets_native_axis_identical_across_records(tmp_path: Path) -> None:
    """All records from the same instrument should share the identical x axis (no drift)."""
    _build_5x7_tree_1650(tmp_path)
    result = load_spectral_data(str(tmp_path))

    expected_x = np.array([float(f"{xi:.6f}") for xi in _nonuniform_axis_1650()])
    for entry in result.loaded:
        rec = entry.record
        assert rec is not None
        np.testing.assert_array_equal(
            rec.wavenumbers, expected_x,
            err_msg=f"{entry.filepath}: native x axis was modified at intake"
        )


# ---------------------------------------------------------------------------
# Tests: SessionWorkflow integration at 1650 pairs
# ---------------------------------------------------------------------------


def test_session_workflow_retains_1650_native_pairs(tmp_path: Path) -> None:
    """SessionWorkflow.load_native_records must surface all 1650 pairs per record."""
    from sers_core.io import AdmissionResult
    from sers_core.session_workflow import SessionWorkflow

    _build_5x7_tree_1650(tmp_path)
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(tmp_path), 2000.0, 2300.0, baseline="endpoint")
        admission = workflow.load_native_records()
        assert isinstance(admission, AdmissionResult)
        assert len(admission.loaded) == 35
        for entry in admission.loaded:
            rec = entry.record
            assert rec is not None
            assert len(rec.wavenumbers) == PAIR_COUNT, (
                f"{entry.filepath}: SessionWorkflow lost wavenumber pairs"
            )
            assert len(rec.intensities) == PAIR_COUNT, (
                f"{entry.filepath}: SessionWorkflow lost intensity pairs"
            )
    finally:
        workflow.close()
