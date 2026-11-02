"""Exercise the submitted Panel settings through the real intake/converter."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


@pytest.mark.parametrize("mode", ["explicit_nm", "explicit_raman", "reference", "unknown"])
def test_panel_sif_settings_reach_conversion(tmp_path, monkeypatch, mode):
    root = tmp_path / "source"
    root.mkdir()
    (root / "sample -0_50V.sif").write_bytes(b"fake parser supplies data")
    x = np.array([700., 710., 720.])
    y = np.array([10., 30., 20.])
    info = {"RamanExWavelength": 633.26, "FrameAxis": b"Raman shift"}
    monkeypatch.setitem(sys.modules, "sif_parser", SimpleNamespace(
        np_open=lambda _: (y.reshape(1, 1, -1), info),
        utils=SimpleNamespace(extract_calibration=lambda _: x),
    ))
    state = SessionState(SessionWorkflow())
    try:
        section = SourceSection(state)
        section.form.widgets["source"].value = str(root)
        if mode == "explicit_nm":
            section.form.widgets["sif_axis"].value = "nm"
            section.form.widgets["sif_laser_nm"].value = "633.3"
        elif mode == "explicit_raman":
            section.form.widgets["sif_axis"].value = "raman"
        elif mode == "reference":
            refs = tmp_path / "reference"
            refs.mkdir()
            np.savetxt(refs / "sample -0_50V.asc", np.column_stack((1e7 * (1 / 633.26 - 1 / x), y)))
            section.form.widgets["sif_reference_dir"].value = str(refs)
        section.form._submit()
        worker = state.workflow._worker
        if worker is not None:
            worker.join(timeout=20)
            assert not worker.is_alive()
        state.refresh(force=True)
        if mode == "unknown":
            assert state.workflow.native_admission is None
            assert not list(root.glob("*.asc"))
            assert "SIF" in str(state.workflow.error)
            return
        admitted = state.workflow.native_admission
        assert admitted is not None, state.workflow.error
        assert len(admitted.records) == 1
        entry = json.loads((root / "sif_to_asc_manifest.json").read_text())["files"][0]
        assert entry["sif_axis_unit"] == ("raman" if mode == "explicit_raman" else "nm")
        if mode == "explicit_nm":
            assert entry["laser_nm_used"] == pytest.approx(633.3)
        elif mode == "reference":
            assert entry["axis_unit_decision"] == "paired_solis_ASC_unique_match"
        np.testing.assert_allclose(admitted.records[0].intensities, y)
    finally:
        state.workflow.close()
