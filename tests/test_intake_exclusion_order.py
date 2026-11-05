"""Intake exclusions retain discovery order across filesystem and load phases."""
from pathlib import Path

import pytest

from sers_core.io import load_spectral_data
from sers_core.pipeline import _admission_ledger_snapshot


@pytest.mark.parametrize("max_workers", [1, 2])
@pytest.mark.parametrize("malformed_asc", [False, True])
def test_exclusions_follow_discovery_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    max_workers: int, malformed_asc: bool,
) -> None:
    filenames = ["z.sif", "y.sif", "c_0V.asc", "b_0.1V.asc"]
    for name in filenames:
        (tmp_path / name).write_text("2200 10\n2240 20\n2280 11\n", encoding="utf-8")
    expected = ["y.sif", "z.sif"]
    if malformed_asc:
        filenames.append("a.asc")
        (tmp_path / "a.asc").write_text("not a spectrum", encoding="utf-8")
        expected.insert(0, "a.asc")
    monkeypatch.setattr(
        "sers_core.io.os.walk",
        lambda _root: iter([(str(tmp_path), [], filenames)]),
    )

    admission = load_spectral_data(str(tmp_path), max_workers=max_workers)
    ledger = _admission_ledger_snapshot(admission, admission.records)

    assert [Path(entry.filepath).name for entry in admission.skipped] == expected
    assert [Path(entry.record_id).name for entry in ledger.excluded] == expected
    assert [Path(entry.filepath).name for entry in admission.loaded] == [
        "b_0.1V.asc", "c_0V.asc",
    ]
    assert all(entry.reason.startswith("sif_missing_asc:") for entry in admission.skipped[-2:])
