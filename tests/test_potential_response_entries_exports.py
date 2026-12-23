"""Potential response entries exports."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import pytest
from sers_core.session_workflow import SessionWorkflow
from sers_core.potential_response_workflow import load_potential_response_metadata_with_provenance, load_potential_response_settings_with_provenance, verify_potential_response_ancillary_bindings


def test_potential_export_consumes_stored_result_without_refit(tmp_path, monkeypatch):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    result = SimpleNamespace(
        to_payload=lambda: {
            "schema_version": "sers-potential-response/v1",
            "status": "complete",
            "settings_sha256": "a" * 64,
            "provenance": {"input_sha256": "a" * 64, "code_hashes": {"x": "a" * 64}},
        }
    )
    workflow._state.potential_result = result  # type: ignore[assignment]
    calls: list[object] = []
    monkeypatch.setattr(
        "sers_core.potential_response_reporting.save_potential_response_report",
        lambda value, destination, cancel_check=None: calls.append(value)
        or Path(destination) / "index.html",
    )
    output = workflow.export_potential_response(str(tmp_path / "report"))
    assert output == (tmp_path / "report" / "index.html").resolve()
    assert calls == [result]


def test_potential_export_commit_survives_late_cancellation(tmp_path, monkeypatch):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    result = SimpleNamespace(
        to_payload=lambda: {
            "schema_version": "sers-potential-response/v1",
            "status": "complete",
            "settings_sha256": "a" * 64,
            "provenance": {"input_sha256": "a" * 64, "code_hashes": {"x": "a" * 64}},
        }
    )
    workflow._state.potential_result = result  # type: ignore[assignment]
    destination = tmp_path / "report"
    report_path = destination / "index.html"
    cancellation_requested = Event()

    def save_report(value, output, cancel_check=None):
        assert value is result
        destination_path = Path(output)
        destination_path.mkdir()
        saved_path = destination_path / "index.html"
        saved_path.write_text("published", encoding="utf-8")
        workflow.cancel()
        cancellation_requested.set()
        return saved_path

    monkeypatch.setattr(
        "sers_core.potential_response_reporting.save_potential_response_report",
        save_report,
    )
    workflow.start(
        lambda: workflow.export_potential_response(str(destination)),
        "Potential-response report export",
    )
    assert cancellation_requested.wait(5)
    worker = workflow._worker
    assert worker is not None
    worker.join(5)
    assert not worker.is_alive()
    assert workflow.poll()
    assert workflow.potential_last_export == report_path
    assert workflow.status == f"Potential-response report saved: {report_path}"
    assert workflow.error is None
    assert "cancelled" not in workflow.status.casefold()


def test_settings_file_binding_keeps_canonical_hash_distinct(tmp_path):
    from sers_core.potential_response_types import BandRole, PotentialResponseSettings

    settings = PotentialResponseSettings(
        bands=(BandRole("CN", "cn", (2200.0, 2250.0), "reviewer"),),
        models=("R",),
    )
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(settings.to_dict(), sort_keys=True), encoding="utf-8"
    )
    loaded, binding = load_potential_response_settings_with_provenance(settings_path)
    assert loaded.settings_hash != binding.sha256
    verify_potential_response_ancillary_bindings((binding,))


def test_ancillary_json_binding_rejects_same_path_byte_changes(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(b'{"metal":"Au"}')
    metadata, binding = load_potential_response_metadata_with_provenance(metadata_path)
    assert metadata == {"metal": "Au"}
    assert binding is not None
    verify_potential_response_ancillary_bindings((binding,))
    metadata_path.write_bytes(b'{"metal":"Ag"}')
    with pytest.raises(ValueError, match="changed since capture"):
        verify_potential_response_ancillary_bindings((binding,))
