from pathlib import Path

import numpy as np
import pytest

from sers_core.io import load_spectral_data, load_spectral_record
from sers_core.spot_summary import summarize_spots


@pytest.mark.parametrize("filename, compound", [
    ("sample_+0.0V.asc", "sample"),
    ("sample_-0.2V.asc", "sample"),
    ("sample -0_25V2 633nm.asc", "sample"),
    ("sample_OCV_sig.asc", "sample"),
    ("CoV2O5 633nm 0.0V.asc", "CoV2O5"),
])
def test_acquisition_condition_tokens_are_not_compound_identity(tmp_path, filename, compound):
    path = tmp_path / filename
    path.write_text("2200 1\n2201 2\n", encoding="utf-8")

    record = load_spectral_record(str(path))

    assert record.metadata["sam_compound"] == compound
    assert record.filepath == str(path)
    assert record.wavenumbers.tolist() == [2200.0, 2201.0]


def test_native_loader_outputs_can_be_summarized_across_potentials(tmp_path: Path):
    x = np.arange(2200.0, 2207.0)
    for spot, intensity in (("A", 10.0), ("B", 20.0)):
        folder = tmp_path / f"Spot {spot}"
        folder.mkdir()
        for condition in ("-0.2V", "+0.0V", "OCV"):
            np.savetxt(folder / f"sample_{condition}.asc", np.c_[x, np.full(7, intensity)])
    records = load_spectral_data(str(tmp_path)).records

    summary = summarize_spots(records)

    assert len(summary.curves) == 3
    assert summary.provenance["n_spots"] == 2
    assert {curve.condition for curve in summary.curves} == {
        ("applied", True, -0.2), ("applied", True, 0.0), ("ocv", False, 0.0),
    }
    for curve in summary.curves:
        np.testing.assert_array_equal(curve.mean, np.full(7, 15.0))
