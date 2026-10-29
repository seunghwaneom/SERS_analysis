from pathlib import Path

import pytest

from sers_core.io import InputAdmissionError, load_spectral_data
from sers_core import sif_to_asc


def _fake_conversion(root, output, options, progress):
    (output / "sample.asc").write_text("2100 5\n2101 6\n", encoding="utf-8")
    return {
        "output_root": str(output),
        "summary": {"asc_written": 1, "errors": 0},
        "files": [{"status": "processed", "outputs": [
            {"relative_output": "sample.asc", "output": str(output / "sample.asc")}
        ]}],
    }


def test_existing_asc_does_not_trigger_sif_conversion(tmp_path, monkeypatch):
    (tmp_path / "sample.asc").write_text("2100 5\n2101 6\n")
    (tmp_path / "sample.sif").write_bytes(b"example")
    def unexpected(*args, **kwargs):
        raise AssertionError("must not convert when any ASC exists")
    monkeypatch.setattr(sif_to_asc, "convert_tree", unexpected)
    admitted = load_spectral_data(str(tmp_path))
    assert len(admitted.records) == 1
    assert admitted.records[0].wavenumbers.tolist() == [2100., 2101.]


def test_missing_asc_converts_and_loads_using_existing_parser(tmp_path, monkeypatch):
    (tmp_path / "sample.sif").write_bytes(b"example")
    monkeypatch.setattr(sif_to_asc, "convert_tree", _fake_conversion)
    admitted = load_spectral_data(str(tmp_path))
    assert len(admitted.records) == 1
    assert admitted.records[0].intensities.tolist() == [5., 6.]
    manifest = __import__("json").loads((tmp_path / sif_to_asc.MANIFEST_NAME).read_text())
    assert manifest["output_root"] == str(tmp_path)
    assert manifest["files"][0]["outputs"][0]["output"] == str(tmp_path / "sample.asc")


def test_failure_leaves_no_partial_asc_and_retry_does_not_skip(tmp_path, monkeypatch):
    (tmp_path / "good.sif").write_bytes(b"one")
    (tmp_path / "bad.sif").write_bytes(b"two")
    calls = []
    def partial(root, output, options, progress):
        calls.append(1)
        (output / "good.asc").write_text("2100 5\n2101 6\n")
        return {
            "summary": {"asc_written": 1, "errors": 1},
            "files": [{"status": "error", "relative_source": "bad.sif",
                       "error": "unknown axis", "outputs": []}],
        }
    monkeypatch.setattr(sif_to_asc, "convert_tree", partial)
    for _ in range(2):
        with pytest.raises(InputAdmissionError, match="bad.sif: unknown axis"):
            load_spectral_data(str(tmp_path))
        assert not list(tmp_path.rglob("*.asc"))
    assert len(calls) == 2
