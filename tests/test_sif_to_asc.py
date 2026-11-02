"""Behavioral tests for SIF conversion; fake parser is not a SIF binary fixture."""

import sys
import json
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.io import load_spectral_record
from sers_core.sif_to_asc import ConversionError, Options, convert_one, convert_tree


def install_parser(monkeypatch, datasets):
    def np_open(path):
        value = datasets[Path(path).name]
        if isinstance(value, Exception):
            raise value
        return value

    parser = SimpleNamespace(
        np_open=np_open,
        utils=SimpleNamespace(extract_calibration=lambda info: info.get("test_axis")),
    )
    monkeypatch.setitem(sys.modules, "sif_parser", parser)


def make_source(directory, name):
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic input: fake parser provides the data")
    return path


def test_multiframe_nm_conversion_round_trips_through_existing_loader(tmp_path, monkeypatch):
    src = make_source(tmp_path, "sample -0_50V.sif")
    axis_nm = np.array([730.0, 720.0, 710.0])
    data = np.array([[[11.0, 12.0, 13.0]], [[21.0, 22.0, 23.0]]])
    info = {"test_axis": axis_nm, "RamanExWavelength": 633.3, "CalibrationUnits": "nm"}
    install_parser(monkeypatch, {src.name: (data, info)})
    out = tmp_path / "out"

    result = convert_one(src, tmp_path, out, Options())

    assert result["number_of_frames"] == 2
    assert result["sif_axis_unit"] == "nm"
    assert result["laser_nm_used"] == pytest.approx(633.3)
    assert len(result["outputs"]) == 2
    expected_x = 1e7 * (1 / 633.3 - 1 / axis_nm)
    order = np.argsort(expected_x)
    for i, output in enumerate(result["outputs"]):
        record = load_spectral_record(output["output"])
        np.testing.assert_allclose(record.wavenumbers, expected_x[order], atol=1e-9)
        np.testing.assert_allclose(record.intensities, data[i, 0, order], atol=1e-8)
        assert record.voltage == pytest.approx(-0.5)
        assert output["status"] == "written"


def test_ambiguous_calibrated_range_is_not_guessed(tmp_path, monkeypatch):
    src = make_source(tmp_path, "unknown.sif")
    info = {"test_axis": np.array([710.0, 720.0]), "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {src.name: (np.array([[[1.0, 2.0]]]), info)})
    with pytest.raises(ConversionError, match="(?i)(ambiguous|unit|axis)"):
        convert_one(src, tmp_path, tmp_path / "out", Options())
    assert not list((tmp_path / "out").rglob("*.asc"))


def test_display_axis_label_does_not_establish_raw_calibration_unit(tmp_path, monkeypatch):
    src = make_source(tmp_path, "display_label.sif")
    info = {"test_axis": np.array([710., 720.]), "RamanExWavelength": 633.3,
            "FrameAxis": "Raman shift (cm-1)", "ImageAxis": "Wavelength (nm)"}
    install_parser(monkeypatch, {src.name: (np.array([[[1., 2.]]]), info)})
    with pytest.raises(ConversionError, match="(?i)(unknown|ambiguous|unit|axis)"):
        convert_one(src, tmp_path, tmp_path / "out", Options())


def test_wavelength_requires_known_excitation_and_explicit_override_is_recorded(tmp_path, monkeypatch):
    src = make_source(tmp_path, "wavelength.sif")
    data = np.array([[[7., 8.]]])
    info = {"test_axis": np.array([710., 720.]), "CalibrationUnits": "nm"}
    install_parser(monkeypatch, {src.name: (data, info)})
    with pytest.raises(ConversionError, match="(?i)(laser|wavelength)"):
        convert_one(src, tmp_path, tmp_path / "out", Options())
    result = convert_one(src, tmp_path, tmp_path / "out", Options(laser_nm=633.3))
    assert result["laser_nm_source"] == "explicit_user_setting"
    assert result["laser_nm_used"] == pytest.approx(633.3)
    record = load_spectral_record(result["outputs"][0]["output"])
    np.testing.assert_allclose(record.wavenumbers, 1e7 * (1/633.3 - 1/info["test_axis"]), atol=1e-9)


@pytest.mark.parametrize("axis", [None, np.array([1.0, 2.0, 3.0])])
def test_missing_or_pixel_calibration_fails_even_if_unit_is_explicit(tmp_path, monkeypatch, axis):
    src = make_source(tmp_path, "uncalibrated.sif")
    info = {"test_axis": axis, "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {src.name: (np.array([[[1.0, 2.0, 3.0]]]), info)})
    with pytest.raises(ConversionError, match="(?i)(calibrat|pixel|axis)"):
        convert_one(src, tmp_path, tmp_path / "out", Options(sif_axis="nm"))
    assert not list((tmp_path / "out").rglob("*.asc"))


def test_batch_records_failure_without_losing_other_files(tmp_path, monkeypatch):
    root = tmp_path / "input"
    good = make_source(root / "SPOT A1", "good.sif")
    bad = make_source(root / "SPOT A1", "bad.sif")
    info = {"test_axis": np.array([2000., 2100., 2200.]), "CalibrationUnits": "cm-1", "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {good.name: (np.array([[[1., 2., 3.]]]), info), bad.name: ValueError("damaged")})

    result = convert_tree(root, tmp_path / "out", Options(), progress=lambda _: None)

    assert result["summary"]["errors"] == 1
    assert result["summary"]["asc_written"] == 1
    failures = [item for item in result["files"] if item["status"] == "error"]
    assert len(failures) == 1 and "damaged" in failures[0]["error"]
    record = load_spectral_record(str(tmp_path / "out" / "SPOT A1" / "good.asc"))
    np.testing.assert_allclose(record.wavenumbers, [2000., 2100., 2200.])
    np.testing.assert_allclose(record.intensities, [1., 2., 3.])


def test_cancellation_is_not_downgraded_to_per_file_error(tmp_path, monkeypatch):
    src = make_source(tmp_path, "cancelled.sif")
    install_parser(monkeypatch, {src.name: CancelledError()})
    with pytest.raises(CancelledError):
        convert_tree(src, tmp_path / "out", Options(), progress=lambda _: None)


def test_analysis_output_directory_is_not_reingested(tmp_path, monkeypatch):
    root = tmp_path / "input"
    good = make_source(root, "good.sif")
    prior = make_source(root / "old_output", "should_not_read.sif")
    (prior.parent / ".sers_run_output").touch()
    info = {"test_axis": np.array([2000., 2100.]), "CalibrationUnits": "cm-1"}
    install_parser(monkeypatch, {good.name: (np.array([[[1., 2.]]]), info)})
    result = convert_tree(root, tmp_path / "out", Options(), progress=lambda _: None)
    assert result["summary"]["sources"] == 1
    assert result["summary"]["errors"] == 0
    assert result["files"][0]["relative_source"] == "good.sif"
    with pytest.raises(ConversionError, match="(?i)(output|analysis)"):
        convert_tree(prior.parent, tmp_path / "out2", Options(), progress=lambda _: None)


def test_outside_root_sif_symlink_is_reported_without_opening(tmp_path, monkeypatch):
    root = tmp_path / "input"
    good = make_source(root, "good.sif")
    outside = make_source(tmp_path / "outside", "external.sif")
    link = root / "linked.sif"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("This platform does not allow symlink creation")
    info = {"test_axis": np.array([2000., 2100.]), "CalibrationUnits": "cm-1"}
    install_parser(monkeypatch, {good.name: (np.array([[[1., 2.]]]), info)})
    result = convert_tree(root, tmp_path / "out", Options(), progress=lambda _: None)
    assert result["summary"]["sources"] == 2
    assert result["summary"]["errors"] == 1
    failure = next(item for item in result["files"] if item["status"] == "error")
    assert failure["relative_source"] == "linked.sif"
    assert "outside" in failure["error"].lower()


def test_manifest_preserves_metadata_and_input_is_not_modified(tmp_path, monkeypatch):
    src = make_source(tmp_path, "sample.sif")
    original = src.read_bytes()
    info = {"test_axis": np.array([2000., 2100.]), "CalibrationUnits": "cm-1",
            "ExposureTime": 5.0, "NumberOfFrames": 1}
    install_parser(monkeypatch, {src.name: (np.array([[[1., 2.]]]), info)})
    out = tmp_path / "out"
    result = convert_tree(src, out, Options(), progress=lambda _: None)
    manifest = json.loads((out / "sif_to_asc_manifest.json").read_text(encoding="utf-8"))
    assert src.read_bytes() == original
    assert manifest["files"][0]["sif_metadata"]["ExposureTime"] == 5.0
    assert manifest["files"][0]["sif_metadata"]["NumberOfFrames"] == 1
    assert manifest["files"][0]["source_sha256"] == result["files"][0]["source_sha256"]
    assert manifest["files"][0]["outputs"][0]["validation"] == "existing_ASC_loader_roundtrip_passed"


def test_existing_asc_is_never_overwritten_by_default(tmp_path, monkeypatch):
    src = make_source(tmp_path, "sample.sif")
    out = tmp_path / "out"
    out.mkdir()
    existing = out / "sample.asc"
    original = b"2000 123\n2100 456\n"
    existing.write_bytes(original)
    info = {"test_axis": np.array([2000., 2100.]), "CalibrationUnits": "cm-1", "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {src.name: (np.array([[[1., 2.]]]), info)})

    result = convert_one(src, tmp_path, out, Options())

    assert existing.read_bytes() == original
    assert result["outputs"][0]["status"] == "skipped_existing"


def test_explicit_raman_axis_preserves_values_without_double_conversion(tmp_path, monkeypatch):
    src = make_source(tmp_path, "raman.sif")
    axis = np.array([2200.0, 2100.0, 2000.0])
    info = {"test_axis": axis, "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {src.name: (np.array([[[10., 20., 30.]]]), info)})
    result = convert_one(src, tmp_path, tmp_path / "out", Options(sif_axis="raman"))
    record = load_spectral_record(result["outputs"][0]["output"])
    np.testing.assert_allclose(record.wavenumbers, [2000., 2100., 2200.])
    np.testing.assert_allclose(record.intensities, [30., 20., 10.])


def test_frame_mean_requires_same_calibration_without_interpolation(tmp_path, monkeypatch):
    src = make_source(tmp_path, "different_axes.sif")
    info = {"test_axis": np.array([[2000., 2100.], [2001., 2101.]]),
            "CalibrationUnits": "cm-1", "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {src.name: (np.array([[[1., 2.]], [[3., 4.]]]), info)})
    with pytest.raises(ConversionError, match="(?i)(calibration|axes|axis)"):
        convert_one(src, tmp_path, tmp_path / "out", Options(frames="mean"))
    assert not list((tmp_path / "out").rglob("*.asc"))


@pytest.mark.parametrize("axis,signal", [
    ([2000., 2000.], [1., 2.]),
    ([2000., 2100.], [1., np.nan]),
    ([2000., np.inf], [1., 2.]),
])
def test_invalid_data_is_rejected_instead_of_discarding_rows(tmp_path, monkeypatch, axis, signal):
    src = make_source(tmp_path, "invalid.sif")
    info = {"test_axis": np.asarray(axis), "CalibrationUnits": "cm-1", "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {src.name: (np.array([[signal]]), info)})
    with pytest.raises(ConversionError):
        convert_one(src, tmp_path, tmp_path / "out", Options())
    assert not list((tmp_path / "out").rglob("*.asc"))


def test_later_invalid_frame_cannot_leave_earlier_partial_output(tmp_path, monkeypatch):
    src = make_source(tmp_path, "bad_later_frame.sif")
    info = {"test_axis": np.array([[2000., 2100.], [2000., 2000.]]),
            "CalibrationUnits": "cm-1", "RamanExWavelength": 633.3}
    install_parser(monkeypatch, {src.name: (np.array([[[1., 2.]], [[3., 4.]]]), info)})
    with pytest.raises(ConversionError):
        convert_one(src, tmp_path, tmp_path / "out", Options())
    assert not list((tmp_path / "out").rglob("*.asc"))


def test_frame_suffix_preserves_existing_voltage_parsing():
    from sers_core.io import extract_voltage_info
    original = extract_voltage_info('sample -0_50V.asc')
    assert extract_voltage_info('sample -0_50V_frame0001.asc') == original


@pytest.mark.parametrize("unit", ["nm", "raman"])
def test_unlabelled_axis_is_resolved_by_paired_solis_asc(tmp_path, monkeypatch, unit):
    source_root = tmp_path / "source"
    src = make_source(source_root, "SPOT A1/sample -0_50V.sif")
    x = np.array([700.0, 710.0, 720.0]) if unit == "nm" else np.array([2100., 2200., 2300.])
    y = np.array([11., 31., 21.])
    info = {"test_axis": x, "FrameAxis": b"Raman shift"}
    if unit == "nm":
        info["RamanExWavelength"] = 633.26
    install_parser(monkeypatch, {src.name: (y.reshape(1, 1, -1), info)})
    refs = tmp_path / "solis"
    reference = refs / "SPOT A1" / "sample -0_50V.asc"
    reference.parent.mkdir(parents=True)
    shifts = 1e7 * (1 / 633.26 - 1 / x) if unit == "nm" else x
    np.savetxt(reference, np.column_stack((shifts, y)), fmt="%.3f")

    entry = convert_one(src, source_root, tmp_path / "out", Options(reference_dir=refs))

    assert entry["sif_axis_unit"] == unit
    assert entry["axis_unit_decision"] == "paired_solis_ASC_unique_match"
    assert entry["axis_unit_evidence"]["reference_path"] == str(reference)
    assert len(entry["axis_unit_evidence"]["reference_sha256"]) == 64
    assert entry["axis_unit_evidence"]["max_abs_raman_cm1"] <= 0.005


@pytest.mark.parametrize("mismatch", ["intensity", "axis", "length"])
def test_wrong_reference_does_not_establish_a_unit(tmp_path, monkeypatch, mismatch):
    src = make_source(tmp_path / "source", "sample.sif")
    info = {"test_axis": np.array([700., 710., 720.]), "RamanExWavelength": 633.26}
    y = np.array([10., 20., 30.])
    install_parser(monkeypatch, {src.name: (y.reshape(1, 1, -1), info)})
    refs = tmp_path / "refs"
    refs.mkdir()
    x = 1e7 * (1 / 633.26 - 1 / info["test_axis"])
    if mismatch == "intensity":
        y = y + 10
    elif mismatch == "axis":
        x = x + 1
    else:
        x, y = x[:-1], y[:-1]
    np.savetxt(refs / "sample.asc", np.column_stack((x, y)))
    with pytest.raises(ConversionError):
        convert_one(src, src.parent, tmp_path / "out", Options(reference_dir=refs))
    assert not list((tmp_path / "out").rglob("*.asc"))


def test_reference_inference_does_not_propagate_unit_to_other_files(tmp_path, monkeypatch):
    source = tmp_path / "source"
    a = make_source(source, "a.sif")
    b = make_source(source, "b.sif")
    x = np.array([700., 710., 720.])
    y = np.array([10., 20., 30.])
    info = {"test_axis": x, "RamanExWavelength": 633.26}
    install_parser(monkeypatch, {p.name: (y.reshape(1, 1, -1), info) for p in (a, b)})
    refs = tmp_path / "refs"
    refs.mkdir()
    np.savetxt(refs / "a.asc", np.column_stack((1e7 * (1 / 633.26 - 1 / x), y)))
    result = convert_tree(source, tmp_path / "out", Options(reference_dir=refs), progress=lambda _: None)
    assert result["summary"]["errors"] == 1
    assert result["files"][0]["axis_unit_decision"] == "paired_solis_ASC_unique_match"
    assert result["files"][1]["status"] == "error"
