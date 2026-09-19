from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from types import SimpleNamespace

import pytest

from sers_core.spot_combination import spot_record_id
from sers_local_gui.app import SersGuiApp
from sers_local_gui.cc_comparison import (
    CCComparisonView,
    CCExportOutcome,
    CCRunOutcome,
    build_cc_fit_settings,
    build_cc_peak_selection,
    select_cc_raw_records,
)
from sers_local_gui.state import create_gui_state
from tests.test_cc_gui_integration import (
    _assignments,
    _record,
    _request,
    _selected_peak_draft,
)


def _lifecycle_view(root: tk.Misc, *, revision: int = 7) -> CCComparisonView:
    """Build the non-rendering edge of the real CC view lifecycle."""
    view = object.__new__(CCComparisonView)
    view.input_revision = revision
    view.input_ready = True
    view.input_message = "ready"
    view.running = False
    view.operation = ""
    view._closed = False
    view._request = None
    view.result = None
    view.payload = None
    view.report_path = None
    view.status_var = tk.StringVar(root, "ready")
    view.audit_text = SimpleNamespace(
        configure=lambda **_kwargs: None,
        delete=lambda *_args: None,
        insert=lambda *_args: None,
    )
    view.cleared_statuses = []

    def clear_published(status: str) -> None:
        view.result = None
        view.payload = None
        view.cleared_statuses.append(status)

    view._clear_published = clear_published
    return view


class _AlwaysAliveThread:
    @staticmethod
    def is_alive() -> bool:
        return True


class _AfterRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, object]] = []

    def after(self, delay: int, callback: object) -> None:
        self.calls.append((delay, callback))


@pytest.mark.parametrize("operation", ("comparison", "export"))
def test_cancelled_cc_operation_stays_busy_until_its_stale_generation_event_drains(
    operation: str,
) -> None:
    root = tk.Tk(useTk=False)
    state = create_gui_state(root, "D:/synthetic")
    generation = state.workflow.generation
    state.running = True
    view = _lifecycle_view(root)
    displayed_result = object()
    displayed_request = SimpleNamespace(input_revision=view.input_revision)
    displayed_payload = {"evidence": "synthetic"}
    if operation == "comparison":
        view.running = True
        view.operation = "comparison"
        view._request = displayed_request
    else:
        view.result = displayed_result
        view._request = displayed_request
        view.payload = displayed_payload
        assert view.begin_export() == view.input_revision

    app = object.__new__(SersGuiApp)
    app.state = state
    app.root = _AfterRecorder()
    app.active_thread = _AlwaysAliveThread()
    app._active_generation = generation
    app.cancel_event = threading.Event()
    app.events = queue.SimpleQueue()
    app.cc_comparison_view = view
    app._update_buttons = lambda: None

    app.cancel()
    app._drain()

    assert app._is_busy()
    assert state.running and state.cancelling
    assert app.root.calls == [(25, app._drain)]

    # This operation's terminal message is stale after an input generation change,
    # but it still owns the worker and must be drained before busy clears.
    state.workflow.generation += 1
    app.events.put(("error", generation, CancelledError()))
    app.active_thread = SimpleNamespace(is_alive=lambda: False, join=lambda **_kwargs: None)
    app._drain()

    assert not app._is_busy()
    assert not state.running and not state.cancelling
    assert not view.running and view.operation == ""
    if operation == "comparison":
        assert view.result is None and view.payload is None and view._request is None
        assert view.cleared_statuses
    else:
        assert view.result is displayed_result
        assert view._request is displayed_request
        assert view.payload is displayed_payload


def test_current_export_uses_and_attaches_to_exact_displayed_result_and_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tk.Tcl()
    view = _lifecycle_view(root, revision=11)
    request = _request(tmp_path, revision=view.input_revision)
    result = object()
    payload = {"result": "synthetic"}
    view._request = request
    view.result = result
    view.payload = payload

    app = object.__new__(SersGuiApp)
    app.cc_comparison_view = view
    app.state = SimpleNamespace(base_dir_var=tk.StringVar(root, str(tmp_path)))
    pending: list[tuple[str, object]] = []
    app._start = lambda label, operation: pending.append((label, operation))
    monkeypatch.setattr(
        "sers_local_gui.app.filedialog.askdirectory", lambda **_kwargs: str(tmp_path)
    )
    exported: list[tuple[object, Path, object]] = []
    report_path = tmp_path / "synthetic-report" / "index.html"

    def save_report(actual_result, destination, *, cancel_check):
        exported.append((actual_result, destination, cancel_check))
        return report_path

    monkeypatch.setattr(
        "sers_core.cc_mechanism_reporting.save_cc_mechanism_report", save_report
    )
    app._cancel_check = lambda: None

    app.save_cc_export()
    outcome = pending[0][1]()

    assert exported[0][0] is result
    assert exported[0][2] == app._cancel_check
    assert isinstance(outcome, CCExportOutcome)
    assert outcome.input_revision == request.input_revision
    assert view.present_export(outcome)
    assert view.result is result
    assert view._request is request
    assert view.payload is payload
    assert view.report_path == report_path


def test_cc_mode_continuity_and_source_invalidation_use_real_tk_app(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from tests.test_cc_ui_lifecycle import _native_mode_and_source_scenario; "
                "_native_mode_and_source_scenario(Path(sys.argv[1]))"
            ),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _native_mode_and_source_scenario(tmp_path: Path) -> None:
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
            _record(tmp_path / "spot-a" / f"{voltage:+g}V.asc", voltage, suffix=index)
            for index, voltage in enumerate((-0.4, 0.0, 0.4))
        )
        selected_spot = spot_record_id(records[0])
        app.state.workflow.draft = _selected_peak_draft()
        app._publish_spot_catalogue(records)
        app.state.workflow.pending_spot_ids = {selected_spot}
        app._refresh_spot_list()
        app.analysis_mode_var.set("cc")
        app.cc_instrument_sigma_var.set("1.25")
        app.cc_noise_sigma_var.set("2.5")
        app.cc_advanced_settings_var.set('{"starts":3,"profile_points":0}')
        for role, candidate_id in _assignments().items():
            app.cc_role_vars[role].set(candidate_id)
        root.update_idletasks()

        peak_result = object()
        cc_result = object()
        cc_payload = {"evidence": "synthetic"}
        request = app._build_cc_run_request()
        report = tmp_path / "existing-report"
        app.state.last_result = peak_result
        app.state.workflow.last_result = peak_result
        app.cc_comparison_view.result = cc_result
        app.cc_comparison_view.payload = cc_payload
        app.cc_comparison_view._request = request
        app.cc_comparison_view.report_path = report
        revision = app.cc_comparison_view.input_revision

        expected_values = (
            frozenset(app.state.workflow.pending_spot_ids),
            tuple(app.cc_role_vars[key].get() for key in _assignments()),
            app.cc_instrument_sigma_var.get(),
            app.cc_noise_sigma_var.get(),
            app.cc_advanced_settings_var.get(),
        )
        for mode in ("advanced", "basic"):
            app.state.ui_mode_var.set(mode)
            root.update_idletasks()
            assert (
                frozenset(app.state.workflow.pending_spot_ids),
                tuple(app.cc_role_vars[key].get() for key in _assignments()),
                app.cc_instrument_sigma_var.get(),
                app.cc_noise_sigma_var.get(),
                app.cc_advanced_settings_var.get(),
            ) == expected_values
            assert app.state.last_result is peak_result
            assert app.state.workflow.last_result is peak_result
            assert app.cc_comparison_view.result is cc_result
            assert app.cc_comparison_view.payload is cc_payload
            assert app.cc_comparison_view._request is request
            assert app.cc_comparison_view.report_path == report
            assert app.cc_comparison_view.input_revision == revision

        app.state.base_dir_var.set(str(tmp_path / "changed-source"))
        root.update_idletasks()
        assert app.cc_comparison_view.result is None
        assert app.cc_comparison_view.payload is None
        assert app.cc_comparison_view.report_path is None
    finally:
        app.shutdown()


def test_raw_input_rejects_two_selected_spots(tmp_path: Path) -> None:
    records = tuple(
        _record(tmp_path / spot / f"{voltage:+g}V.asc", voltage, spot=label)
        for spot, label in (("spot-a", "SPOT A1"), ("spot-b", "SPOT B1"))
        for voltage in (-0.4, 0.0, 0.4)
    )
    selected = tuple(dict.fromkeys(spot_record_id(record) for record in records))

    with pytest.raises(ValueError, match="exactly one raw spot"):
        select_cc_raw_records(records, selected)


def test_raw_input_rejects_fewer_than_three_applied_voltages(tmp_path: Path) -> None:
    records = tuple(
        _record(tmp_path / "spot-a" / f"{voltage:+g}V.asc", voltage)
        for voltage in (-0.4, 0.4)
    )
    with pytest.raises(ValueError, match="at least three applied voltages"):
        select_cc_raw_records(records, (spot_record_id(records[0]),))


def test_raw_input_rejects_combined_record_metadata(tmp_path: Path) -> None:
    records = tuple(
        replace(record, metadata={**record.metadata, "spot_combination": {"mode": "sum"}})
        for record in (
            _record(tmp_path / "spot-a" / f"{voltage:+g}V.asc", voltage)
            for voltage in (-0.4, 0.0, 0.4)
        )
    )
    with pytest.raises(ValueError, match="not summed or mean spot records"):
        select_cc_raw_records(records, (spot_record_id(records[0]),))


def test_raw_input_rejects_duplicate_resolved_physical_paths(tmp_path: Path) -> None:
    shared_path = tmp_path / "spot-a" / "same.asc"
    records = tuple(
        _record(shared_path, voltage, suffix=index)
        for index, voltage in enumerate((-0.4, 0.0, 0.4))
    )
    with pytest.raises(ValueError, match="duplicate physical source paths"):
        select_cc_raw_records(records, (spot_record_id(records[0]),))


@pytest.mark.parametrize(
    "assignments, message",
    (
        (_assignments() | {"unexpected": "peak-1"}, "Unknown CC role fields"),
        (_assignments() | {"cn_nuisance": "not-confirmed"}, "outside the confirmed selection"),
    ),
)
def test_peak_roles_reject_unknown_fields_and_unconfirmed_ids(
    assignments: dict[str, str], message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        build_cc_peak_selection(_selected_peak_draft(), assignments)


@pytest.mark.parametrize("field", ("instrument", "noise"))
@pytest.mark.parametrize("value", ("", "nan", "inf", "0", "-1"))
def test_calibration_rejects_empty_nonfinite_and_nonpositive_values(
    field: str, value: str,
) -> None:
    peaks = build_cc_peak_selection(_selected_peak_draft(), _assignments())
    values = {"instrument": "1.25", "noise": "2.5"}
    values[field] = value
    with pytest.raises(ValueError):
        build_cc_fit_settings(
            peaks,
            instrument_sigma_text=values["instrument"],
            noise_sigma_text=values["noise"],
            advanced_json='{"profile_points":0}',
        )


def test_immutable_run_clears_prior_evidence_and_publishes_exact_request(
    tmp_path: Path,
) -> None:
    root = tk.Tcl()
    request = _request(tmp_path, revision=13)
    view = _lifecycle_view(root, revision=request.input_revision)
    view.result = object()
    view.payload = {"prior": "evidence"}
    view._request = SimpleNamespace(input_revision=request.input_revision)
    view.report_path = tmp_path / "prior-report"
    new_result = SimpleNamespace(to_payload=lambda: {"new": "evidence"})
    captured: list[object] = []

    class Core:
        @staticmethod
        def run_cc_comparison(paths, settings, **kwargs):
            captured.append((tuple(paths), settings, kwargs))
            return new_result, None

    app = object.__new__(SersGuiApp)
    app.core = Core()
    app.cc_comparison_view = view
    app.state = SimpleNamespace(
        last_error_var=tk.StringVar(root, ""), status_var=tk.StringVar(root, "Ready")
    )
    app._is_busy = lambda: False
    app._is_cc_mode = lambda: True
    app._build_cc_run_request = lambda: request
    app._cancel_check = lambda: captured.append("cancel-check")
    pending: list[tuple[str, object]] = []
    app._start = lambda label, operation: pending.append((label, operation))

    app.run_cc_comparison()
    assert view.result is None and view.payload is None and view.report_path is None
    assert view._request is request
    assert view.running and view.operation == "comparison"
    assert len(view.cleared_statuses) == 1

    outcome = pending[0][1]()
    assert isinstance(outcome, CCRunOutcome)
    assert outcome.request is request
    assert new_result.to_payload() == {"new": "evidence"}
    assert outcome.payload == {"new": "evidence", "gui_selection": request.audit_payload()}
    assert outcome.result.to_payload() == outcome.payload
    paths, settings, kwargs = captured[1]
    assert paths == request.source_paths
    assert settings is request.settings
    assert kwargs["output_dir"] is None
    assert kwargs["cancel_check"] == app._cancel_check

    published: list[tuple[object, object, object]] = []
    view._show_result = lambda: published.append((view._request, view.result, view.payload))
    view.scores_tab = object()
    view.notebook = SimpleNamespace(select=lambda tab: captured.append(("tab", tab)))
    assert view.present_result(outcome)
    assert published == [(request, outcome.result, outcome.payload)]
    assert view._request is request
    assert view.result is outcome.result
    assert view.payload is outcome.payload
