from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from types import SimpleNamespace

import pytest

from sers_core.config import build_analysis_plan_draft
from sers_core.spot_combination import spot_record_id
from sers_local_gui.app import SersGuiApp
from sers_local_gui.cc_comparison import build_cc_peak_selection
from tests.test_cc_gui_integration import _record, _selected_peak_draft


def test_pair_must_belong_to_fitted_components() -> None:
    with pytest.raises(ValueError, match="pair must belong to the selected CC peaks"):
        build_cc_peak_selection(
            _selected_peak_draft(),
            {"lower_cc": "peak-1", "upper_cc": "peak-2"},
            selected_cc_candidate_ids=("peak-1", "peak-3"),
        )


@pytest.mark.parametrize("scenario", ("reorder", "deselect", "replace_scope"))
def test_cc_pair_identity_native(tmp_path: Path, scenario: str) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from tests.test_cc_pair_identity import _native_pair_contract; "
            "_native_pair_contract(Path(sys.argv[1]), sys.argv[2])",
            str(tmp_path),
            scenario,
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _native_pair_contract(tmp_path: Path, scenario: str) -> None:
    root = tk.Tk()
    app = SersGuiApp(
        SimpleNamespace(
            DEFAULT_DATA_ROOT=tmp_path,
            GUI_RECOVERY_PATH=tmp_path / "recovery.json",
        ),
        root,
    )
    try:
        records = tuple(
            _record(tmp_path / f"{voltage:+g}V.asc", voltage, suffix=index)
            for index, voltage in enumerate((-0.4, 0.0, 0.4))
        )
        draft = _selected_peak_draft(extra_selected=True)
        app.state.workflow.draft = draft
        app._publish_spot_catalogue(records)
        app.state.workflow.pending_spot_ids = {spot_record_id(records[0])}
        app._refresh_spot_list()
        app.analysis_mode_var.set("cc")
        app.cc_instrument_sigma_var.set("1.25")
        app.cc_noise_sigma_var.set("2.5")
        app.cc_role_vars["lower_cc"].set("peak-1")
        app.cc_role_vars["upper_cc"].set("peak-2")
        root.update_idletasks()
        before = app._build_cc_run_request()
        assert before.peaks.audit_payload()["comparison_pair_candidate_ids"] == [
            "peak-1", "peak-2",
        ]

        if scenario == "reorder":
            assert draft.candidates is not None
            app.state.workflow.draft = build_analysis_plan_draft(
                lifecycle=draft.lifecycle,
                acquisition_profile=draft.acquisition_profile,
                candidates=replace(
                    draft.candidates,
                    candidates=tuple(sorted(
                        draft.candidates.candidates,
                        key=lambda candidate: candidate.center_cm1,
                        reverse=True,
                    )),
                ),
                selected_regions=draft.selected_regions,
                preprocessing_provenance=draft.preprocessing_provenance,
            )
            app._on_cc_input_changed()
            assert app.cc_role_display_vars["lower_cc"].get().startswith("P4 -")
            assert app.cc_role_display_vars["upper_cc"].get().startswith("P2 -")
            after = app._build_cc_run_request()
            assert after.peaks.roles == before.peaks.roles
            assert after.peaks.audit_payload()["comparison_pair_candidate_ids"] == [
                "peak-1", "peak-2",
            ]
            app.cc_role_vars["upper_cc"].set("peak-1")
            assert not app._cc_peak_ready
            assert "distinct" in app.cc_role_error_var.get()
            app.cc_role_vars["upper_cc"].set("unknown-candidate")
            assert app.cc_role_vars["upper_cc"].get() == ""
            assert not app._cc_peak_ready
            assert str(app.controls.run_button.cget("state")) == "disabled"
            return

        app.cc_comparison_view.result = object()
        app.cc_comparison_view.payload = {"fixture": "stale"}
        app.cc_comparison_view._request = before
        app.cc_comparison_view.report_path = tmp_path / "prior-report"
        revision = app.cc_comparison_view.input_revision
        if scenario == "deselect":
            box = app.options.cc_peak_listbox
            box.selection_set(2)
            box.selection_clear(0)
            box.event_generate("<<ListboxSelect>>")
            root.update_idletasks()
            assert app.cc_role_vars["lower_cc"].get() == ""
            assert app.cc_role_vars["upper_cc"].get() == "peak-2"
            assert app._cc_selected_peak_ids == {"peak-2", "peak-3"}
        else:
            app.state.workflow.draft = build_analysis_plan_draft(
                lifecycle=draft.lifecycle,
                acquisition_profile=draft.acquisition_profile,
                candidates=draft.candidates,
                selected_regions=draft.selected_regions[1:],
                preprocessing_provenance=draft.preprocessing_provenance,
            )
            app._on_cc_input_changed()
            assert app.cc_role_vars["lower_cc"].get() == ""
            assert app.cc_role_vars["upper_cc"].get() == ""
            assert app._cc_selected_peak_ids == set()

        assert not app._cc_peak_ready
        assert "Assign a selected peak" in app.cc_role_error_var.get()
        assert str(app.controls.run_button.cget("state")) == "disabled"
        assert app.cc_comparison_view.input_revision > revision
        assert app.cc_comparison_view.result is None
        assert app.cc_comparison_view.report_path is None
        with pytest.raises(ValueError, match="Run a current CC comparison before exporting"):
            app.cc_comparison_view.begin_export()

        lower, upper = (("peak-2", "peak-3") if scenario == "deselect"
                        else ("peak-4", "peak-3"))
        app.cc_role_vars["lower_cc"].set(lower)
        app.cc_role_vars["upper_cc"].set(upper)
        assert app._cc_peak_ready
        for mode in ("peak", "cc"):
            app.analysis_mode_var.set(mode)
        restored = app._build_cc_run_request()
        assert restored.peaks.audit_payload()["comparison_pair_candidate_ids"] == [
            lower, upper,
        ]
    finally:
        app.shutdown()
