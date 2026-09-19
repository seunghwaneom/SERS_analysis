"""Focused lifecycle checks for the direct observed potential-response UI seam."""

from __future__ import annotations

from pathlib import Path
import hashlib
import queue
from types import SimpleNamespace
import tkinter as tk

import numpy as np
import pytest

from sers_core.types import SpectralRecord
from sers_local_gui.potential_response import (
    PotentialExportOutcome,
    PotentialResponseState,
    PotentialRunOutcome,
    PotentialRunRequest,
    _payload_evidence_text,
    capture_raw_file_hashes,
    verify_raw_file_hashes,
)


class _Settings:
    settings_hash = "settings-hash"


class _Result:
    def to_payload(self):
        return {
            "status": "complete",
            "execution": {"status": "complete", "partial": False},
            "optimizer": {"starts": 2, "max_nfev": 20},
            "noise": {"model": "ar1", "status": "estimated"},
            "detection": {"band_2176": {"status": "detected", "center_cm1": 2176.2}},
            "identity": {"status": "observed_profile"},
            "uncertainty": {"status": "reported"},
            "scope": {"status": "raw_native_records"},
            "flags": ["uncalibrated_observed_profile"],
        }


def _request(revision: int = 3) -> PotentialRunRequest:
    return PotentialRunRequest(
        generation=7,
        input_revision=revision,
        source_label="raw source",
        records=(object(),),
        review={"input_sha256": "input-hash"},
        settings=_Settings(),
    )


def test_result_is_published_only_for_current_input_revision() -> None:
    state = PotentialResponseState(input_revision=3, input_ready=True)
    result = _Result()
    request = _request(3)
    outcome = PotentialRunOutcome(request, result, result.to_payload())

    assert state.present(outcome)
    assert state.result is result
    assert state.result_input_sha256 == "input-hash"
    assert state.result_settings_sha256 == "settings-hash"

    state.invalidate()
    assert state.result is None
    assert not state.present(outcome)


def test_export_requires_current_result_and_both_hashes() -> None:
    state = PotentialResponseState(input_revision=3, input_ready=True)
    result = _Result()
    assert state.present(PotentialRunOutcome(_request(3), result, result.to_payload()))
    exported = PotentialExportOutcome(
        input_revision=3,
        input_sha256="input-hash",
        settings_sha256="settings-hash",
        report_path=Path("report"),
    )
    assert state.present_export(exported)
    assert state.report_path == Path("report")

    state.report_path = None
    assert not state.present_export(
        PotentialExportOutcome(3, "different-input", "settings-hash", Path("stale"))
    )
    assert state.report_path is None


def test_evidence_text_keeps_diagnostic_sections_and_uncalibrated_state_visible() -> (
    None
):
    text = _payload_evidence_text(_Result().to_payload())
    assert "EXECUTION:" in text
    assert "NOISE:" in text
    assert "DETECTION:" in text
    assert "UNCERTAINTY:" in text
    assert "SCOPE:" in text
    assert "observed_profile_uncalibrated" in text


def test_run_request_detaches_arrays_metadata_and_file_hashes(tmp_path: Path) -> None:
    source = tmp_path / "raw.asc"
    source.write_bytes(b"raw bytes")
    record = SpectralRecord(
        filepath=str(source),
        datetime=None,
        voltage=0.2,
        suffix=0,
        spot_folder="spot",
        spot_letter=None,
        wavenumbers=np.array([1700.0, 1701.0]),
        intensities=np.array([1.0, 2.0]),
        metadata={"nested": {"value": 1}},
    )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    request = PotentialRunRequest(
        1,
        2,
        "raw",
        (record,),
        {"input_sha256": "input-hash"},
        _Settings(),
        ((str(source), digest),),
    )
    assert request.records[0] is not record
    assert not request.records[0].wavenumbers.flags.writeable
    assert not request.records[0].intensities.flags.writeable
    record.metadata["nested"]["value"] = 99
    assert request.records[0].metadata["nested"]["value"] == 1
    verify_raw_file_hashes(request.raw_file_hashes)
    source.write_bytes(b"edited bytes")
    with pytest.raises(ValueError, match="stale"):
        verify_raw_file_hashes(request.raw_file_hashes)


def test_nested_review_preserves_ancillary_binding_in_file_guard(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.json"
    raw = b'{"metal":"Au"}'
    metadata.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    binding = {
        "field": "metadata",
        "path": str(metadata),
        "sha256": digest,
        "byte_size": len(raw),
    }
    review = {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": "a" * 64,
        "source_review": {"records": [], "exclusions": []},
        "candidate_set": {"candidates": []},
        "ancillary_bindings": [binding],
    }
    assert (str(metadata), digest) in capture_raw_file_hashes(review)
    request = PotentialRunRequest(1, 2, "raw", (object(),), review, _Settings())
    assert request.review["ancillary_bindings"] == [binding]
    metadata.write_bytes(b'{"metal":"Ag"}')
    with pytest.raises(ValueError, match="stale"):
        verify_raw_file_hashes(request.raw_file_hashes)


def test_metadata_snapshot_rejects_replacement_after_single_capture(
    monkeypatch, tmp_path: Path
) -> None:
    from sers_core.potential_response_workflow import (
        verify_potential_response_ancillary_bindings,
    )
    from sers_local_gui.app import SersGuiApp

    metadata_path = tmp_path / "metadata.json"
    original_bytes = b'{"metal":"Au"}'
    replacement_bytes = b'{"metal":"Ag"}'
    metadata_path.write_bytes(original_bytes)
    app = object.__new__(SersGuiApp)
    app.potential_metadata_file_var = SimpleNamespace(
        get=lambda: str(metadata_path)
    )
    app.potential_metadata_json_var = SimpleNamespace(get=lambda: "")

    from sers_core.potential_response_workflow import (
        load_potential_response_metadata_with_provenance,
    )

    def load_then_replace(value):
        payload, binding = load_potential_response_metadata_with_provenance(value)
        metadata_path.write_bytes(replacement_bytes)
        return payload, binding

    monkeypatch.setattr(
        "sers_local_gui.app.load_potential_response_metadata_with_provenance",
        load_then_replace,
    )
    overrides, bindings = SersGuiApp._potential_metadata_snapshot(app)

    assert overrides == {"*": {"metal": "Au"}}
    assert len(bindings) == 1
    assert bindings[0].sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert bindings[0].byte_size == len(original_bytes)
    with pytest.raises(ValueError, match="changed since capture"):
        verify_potential_response_ancillary_bindings(bindings)


def test_loaded_review_refreshes_selection_then_run_uses_reviewed_snapshot(
    tmp_path: Path,
) -> None:
    from sers_core.spot_combination import spot_record_id
    from sers_local_gui.app import SersGuiApp

    def record(name: str, spot: str) -> SpectralRecord:
        return SpectralRecord(
            filepath=str(tmp_path / name),
            datetime=None,
            voltage=0.2,
            suffix=0,
            spot_folder="cohort",
            spot_letter=spot,
            wavenumbers=np.array([1700.0, 1701.0]),
            intensities=np.array([1.0, 2.0]),
            metadata={},
        )

    dedicated = record("dedicated.asc", "A")
    loaded_b = record("loaded-b.asc", "B")
    loaded_c = record("loaded-c.asc", "C")
    root = tk.Tcl()
    workflow = SimpleNamespace(
        generation=4,
        spot_records=(loaded_b, loaded_c),
        pending_spot_ids={spot_record_id(loaded_b)},
    )
    app = object.__new__(SersGuiApp)
    app.state = SimpleNamespace(workflow=workflow)
    app._potential_records = (dedicated,)
    app._potential_syncing = False
    app._is_busy = lambda: False
    app._update_buttons = lambda: None
    app._potential_invalidate = (
        lambda _message, **_kwargs: setattr(app, "_potential_records", ())
    )
    app.potential_metadata_json_var = tk.StringVar(root, "")
    app.potential_metadata_file_var = tk.StringVar(root, "")
    app.potential_source_var = tk.StringVar(root, "dedicated.asc")
    app.potential_error_var = tk.StringVar(root, "")
    app.potential_status_var = tk.StringVar(root, "")
    reviewed: list[tuple[SpectralRecord, ...]] = []
    app._start_potential_review = (
        lambda records, _source_label: reviewed.append(tuple(records))
    )

    SersGuiApp.review_loaded_potential_records(app)
    assert [item.filepath for item in reviewed[-1]] == [loaded_b.filepath]

    # A completed review freezes B, but a fresh button action must resolve the
    # now-selected C rather than reusing that frozen snapshot.
    app._potential_records = (loaded_b,)
    workflow.pending_spot_ids = {spot_record_id(loaded_c)}
    SersGuiApp.review_loaded_potential_records(app)
    assert [item.filepath for item in reviewed[-1]] == [loaded_c.filepath]
    app._potential_records = reviewed[-1]

    # Subsequent fitting remains bound to reviewed C even if the live selection
    # moves back to B before Run.
    workflow.pending_spot_ids = {spot_record_id(loaded_b)}
    app._potential_review = {"input_sha256": "input-hash"}
    app._potential_settings = _Settings()
    app._potential_input_revision = 2
    app._potential_raw_file_hashes = ()
    app._refresh_potential_inputs = lambda: None
    app.potential_response_view = SimpleNamespace(can_run=True)
    request = SersGuiApp._build_potential_run_request(app)
    assert [item.filepath for item in request.records] == [loaded_c.filepath]


def test_tk_run_uses_reviewed_runner_with_attached_bindings(
    monkeypatch, tmp_path: Path
) -> None:
    from sers_local_gui.app import SersGuiApp

    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(b"x")
    review = {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": "a" * 64,
        "source_review": {"records": [], "exclusions": []},
        "candidate_set": {"candidates": []},
        "ancillary_bindings": [{
            "field": "metadata",
            "path": str(metadata_path),
            "sha256": hashlib.sha256(b"x").hexdigest(),
            "byte_size": 1,
        }],
    }
    request = PotentialRunRequest(1, 2, "raw", (object(),), review, _Settings())
    pending = []
    calls = []
    result = _Result()
    view = SimpleNamespace(
        begin_run=lambda _request: None,
        finish_operation=lambda error: (_ for _ in ()).throw(error),
    )
    app = object.__new__(SersGuiApp)
    app._is_busy = lambda: False
    app._is_potential_response_mode = lambda: True
    app._build_potential_run_request = lambda: request
    app._cancel_check = lambda: None
    app.potential_response_view = view
    app._start = lambda _label, operation: pending.append(operation)
    app.potential_error_var = SimpleNamespace(set=lambda _value: None)
    app.state = SimpleNamespace(status_var=SimpleNamespace(set=lambda _value: None))

    def reviewed(records, settings, captured_review, *, cancel_check):
        calls.append((records, settings, captured_review, cancel_check))
        return result

    monkeypatch.setattr("sers_local_gui.app.run_reviewed_potential_response", reviewed)
    SersGuiApp.run_potential_response(app)
    outcome = pending.pop()()
    assert isinstance(outcome, PotentialRunOutcome)
    assert calls and calls[0][2]["ancillary_bindings"] == review["ancillary_bindings"]


def test_committed_export_is_attached_even_when_cancel_is_set() -> None:
    from sers_local_gui.app import SersGuiApp

    root = tk.Tcl()
    state = SimpleNamespace(
        workflow=SimpleNamespace(generation=1),
        running=True,
        cancelling=False,
        status_var=tk.StringVar(root, ""),
        last_error_var=tk.StringVar(root, ""),
        last_export=None,
    )
    path = Path("committed-report")
    view_state = PotentialResponseState(input_revision=2, input_ready=True)
    view_state.result = _Result()
    view_state.result_input_sha256 = "input-hash"
    view_state.result_settings_sha256 = "settings-hash"
    view = SimpleNamespace(
        running=True,
        present_export=view_state.present_export,
    )
    app = object.__new__(SersGuiApp)
    app.events = queue.Queue()
    app.cancel_event = __import__("threading").Event()
    app.cancel_event.set()
    app.active_thread = None
    app._active_generation = 1
    app.state = state
    app.potential_response_view = view
    app.output = SimpleNamespace(append_output_now=lambda _value: None)
    app._is_busy = lambda: False
    app._is_potential_response_mode = lambda: True
    app._update_buttons = lambda: None
    app._close_unconsumed_gallery = lambda _value: None
    app.events.put(("success", 1, PotentialExportOutcome(2, "input-hash", "settings-hash", path)))

    SersGuiApp._drain(app)

    assert state.last_export == path


def test_evidence_header_reports_recorded_bootstrap_and_model_identity() -> None:
    payload = {
        "groups": [{"models": {"RS": {"status": "qualified", "execution_status": "completed", "identity_status": "unresolved", "optimizer": {"converged": True}, "noise": {"converged": True}}}}],
        "validation": {"bootstrap_ledger": {"model_id": "RS", "n_requested": 2, "n_successful": 1, "n_failed_or_qualified": 1, "scientific_status": "conditional_unvalidated_not_paper_ready"}},
    }
    text = _payload_evidence_text(payload)
    assert '"n_requested": 2' in text
    assert '"n_failed_or_qualified": 1' in text
    assert "conditional_unvalidated_not_paper_ready" in text
    assert "identity=unresolved" in text
    assert 'OPTIMIZER: "not reported"' not in text


def test_native_validation_requires_an_explicit_fitted_model() -> None:
    from sers_local_gui.app import SersGuiApp

    def variable(value):
        return SimpleNamespace(get=lambda: value)

    app = SimpleNamespace(
        potential_bootstrap_replicates_var=variable("2"),
        potential_bootstrap_block_size_var=variable("8"),
        potential_bootstrap_shared_var=variable(False),
        potential_bootstrap_model_var=variable(""),
        _potential_settings=SimpleNamespace(models=("R", "RS")),
    )
    with pytest.raises(ValueError, match="fitted model"):
        SersGuiApp._potential_validation_parameters(app)
    app.potential_bootstrap_model_var = variable("RS")
    assert SersGuiApp._potential_validation_parameters(app) == (2, 8, False, "RS")
    app.potential_bootstrap_model_var = variable("RS_W")
    with pytest.raises(ValueError, match="fitted model"):
        SersGuiApp._potential_validation_parameters(app)


def test_export_uses_detached_review_after_live_selection_changes(monkeypatch, tmp_path):
    from sers_local_gui.app import SersGuiApp

    root = tk.Tcl()
    app = object.__new__(SersGuiApp)
    result = _Result()
    review = {
        "input_sha256": "input-hash",
        "candidate_set": {"candidates": [{"candidate_id": "reviewed"}]},
    }
    app.state = SimpleNamespace(
        base_dir_var=tk.StringVar(root, str(tmp_path)), last_export=None,
    )
    app._potential_review = review
    app._potential_settings = _Settings()
    app._potential_input_revision = 2
    app._potential_source_label = "raw"
    app._potential_raw_file_hashes = ()
    app._potential_result_source_spec = ("raw", ())
    app._potential_result_input_sha256 = "input-hash"
    app._potential_result_settings_sha256 = "settings-hash"
    app._cancel_check = lambda: None
    app.potential_response_view = SimpleNamespace(
        has_current_result=True, result=result, begin_export=lambda: 2,
    )
    pending = []
    app._start = lambda _label, operation: pending.append(operation)
    monkeypatch.setattr("sers_local_gui.app.filedialog.askdirectory", lambda **_kwargs: str(tmp_path))
    verified = []
    monkeypatch.setattr(
        "sers_local_gui.app.verify_potential_response_source_current",
        lambda snapshot, **_kwargs: verified.append(snapshot),
    )
    monkeypatch.setattr(
        "sers_core.potential_response_reporting.save_potential_response_report",
        lambda actual, destination, **_kwargs: destination / "report.html",
    )
    app.save_potential_export()
    review["candidate_set"]["candidates"][0]["candidate_id"] = "changed"
    app._potential_review = None
    app._potential_settings = None
    app._potential_input_revision = 3
    outcome = pending.pop()()
    assert verified[0]["candidate_set"]["candidates"][0]["candidate_id"] == "reviewed"
    assert outcome.input_revision == 2
    assert outcome.input_sha256 == "input-hash"
    assert outcome.settings_sha256 == "settings-hash"
    assert app.state.last_export is None
