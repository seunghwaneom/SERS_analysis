from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk

import numpy as np

from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import build_analysis_plan_draft
from sers_core.types import AnalysisPlanDraft
from sers_local_gui.app import SersGuiApp, _candidate_support_details
from tests.test_candidate_discovery import _endpoint_profile, _gaussian, _record


def _support_draft() -> AnalysisPlanDraft:
    """Discover a two-of-three peak while quarantining a fourth sparse spectrum."""
    x = np.linspace(2200.0, 2280.0, 801)
    records = [
        _record("SPOT A1/peak-a", x, _gaussian(x, 2230.0, 2.0, 10.0)),
        _record("SPOT A1/peak-b", x, _gaussian(x, 2230.0, 2.0, 12.0)),
        _record("SPOT A1/no-peak", x, np.zeros_like(x)),
        _record("SPOT A1/sparse", x[[0, -1]], np.zeros(2)),
    ]
    profile = _endpoint_profile()
    candidates = discover_peak_candidates(records, profile)
    return build_analysis_plan_draft(
        lifecycle="discovered", acquisition_profile=profile,
        candidates=candidates, preprocessing_provenance={},
    )


def _native_support_scenario(tmp_path: Path) -> None:
    root = tk.Tk()
    app = SersGuiApp(SimpleNamespace(
        DEFAULT_DATA_ROOT=tmp_path,
        GUI_RECOVERY_PATH=tmp_path / "recovery.json",
    ), root)
    try:
        draft = _support_draft()
        assert draft.candidates is not None
        candidates = draft.candidates
        assert len(candidates.candidates) == 1
        candidate = candidates.candidates[0]
        assert (candidate.support_record_count, candidate.total_record_count) == (2, 3)
        assert len({item.record_id for item in candidate.observations}) == 2
        assert "/synthetic/SPOT A1/no-peak.asc" in candidates.record_ids
        assert "/synthetic/SPOT A1/sparse.asc" not in candidates.record_ids

        app.state.workflow.draft = draft
        app._refresh_workflow_controls()
        root.update_idletasks()
        box = app.controls.candidate_listbox
        assert "2/3 spectra (67%)" in box.get(0)
        box.selection_set(0)
        app.select_candidates(box)
        assert app.state.workflow.selected_candidate_ids == {candidate.candidate_id}
        assert box.get(0).startswith("[IN]")
        assert "2/3 spectra (67%)" in box.get(0)
        box.selection_set(0)
        app.deselect_candidates(box)
        assert not app.state.workflow.selected_candidate_ids
        assert "2/3 spectra (67%)" in box.get(0)

        button = box.master.master.nametowidget("support_details")
        button.invoke()
        assert app.output.text is not None
        details = app.output.text.get("1.0", "end")
        assert "2/3 spectra (67%)" in details
        assert candidate.candidate_id in details
        assert "2200" in details and "2280" in details
        assert all(record_id in details for record_id in candidates.record_ids)
        assert "/synthetic/SPOT A1/sparse.asc" in details
        assert "insufficient shared coverage" in details
        assert "Source QC" in details
        assert "Discovery snapshot" in details
        assert "one retained observation per spectrum" in details
        assert str(candidates.config.minimum_prominence_noise_ratio) in details
        assert app.state.workflow.draft == draft
    finally:
        app.shutdown()


def test_native_support_counts_exclusions_and_candidate_identity(tmp_path: Path) -> None:
    # A fresh process owns all Tk objects; allow dependency imports before UI checks.
    completed = subprocess.run(
        [sys.executable, "-c", (
            "import sys; from pathlib import Path; "
            "from tests.test_candidate_support_ui import _native_support_scenario; "
            "_native_support_scenario(Path(sys.argv[1]))"
        ), str(tmp_path)],
        capture_output=True, text=True, timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_support_details_keeps_excluded_windows_path_and_other_record_warning() -> None:
    draft = _support_draft()
    assert draft.candidates is not None
    excluded = "D:/root/SPOT A1/sparse.asc"
    retained = draft.candidates.record_ids[0]
    warning = f"record:{retained}:primary:withheld"
    candidates = replace(draft.candidates, warnings=(
        f"record:{excluded}:quarantined_insufficient_shared_coverage", warning,
    ))
    details = _candidate_support_details(candidates)
    assert f"{excluded}: insufficient shared coverage" in details
    assert f"{retained}: insufficient shared coverage" not in details
    assert warning in details
    assert "2/3 spectra (67%)" in details
    assert "3 spectra" in details


def test_missing_or_empty_discovery_does_not_invent_zero_support() -> None:
    assert "no discovery snapshot" in _candidate_support_details(None)
    draft = _support_draft()
    assert draft.candidates is not None
    empty = replace(draft.candidates, candidates=())
    details = _candidate_support_details(empty)
    assert "No candidates discovered" in details
    assert "0%" not in details
    assert all(record_id in details for record_id in empty.record_ids)
