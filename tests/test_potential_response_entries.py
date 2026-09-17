from __future__ import annotations

from concurrent.futures import CancelledError
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from sers_core.marimo_workflow import MarimoWorkflow
from sers_core.potential_response_workflow import (
    load_potential_response_metadata_with_provenance,
    load_potential_response_settings_with_provenance,
    verify_potential_response_ancillary_bindings,
    write_potential_response_review,
)

ROOT = Path(__file__).resolve().parents[1]


def _runner():
    path = ROOT / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location("potential_response_cli_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _review() -> dict[str, object]:
    return {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": "a" * 64,
        "source_review": {
            "input_sha256": "a" * 64,
            "records": [],
            "exclusions": [],
            "calibration_status": "observed_profile_uncalibrated",
        },
        "candidate_set": {"candidates": []},
    }


def test_potential_task_is_opt_in_and_dispatches_before_staged(monkeypatch):
    runner = _runner()
    defaults = runner.build_parser().parse_args([])
    assert defaults.task == "staged"
    assert defaults.potential_bootstrap == 0
    assert defaults.potential_bootstrap_shared is False
    args = runner.build_parser().parse_args(
        [
            "--task",
            "potential_response",
            "--base-dir",
            "/tmp/source",
            "--potential-review-output",
            "/tmp/review.json",
        ]
    )
    called: list[object] = []
    monkeypatch.setattr(
        runner,
        "run_potential_response_from_args",
        lambda value, **kwargs: called.append(value)
        or runner.CLIOutcome(0, {}, None, None, None),
    )
    outcome = runner.run_from_args(args, run_plots=False)
    assert outcome.exit_code == 0
    assert called == [args]


def test_potential_task_rejects_staged_plan_controls_before_source_io(tmp_path):
    runner = _runner()
    args = runner.build_parser().parse_args(
        [
            "--task",
            "potential_response",
            "--base-dir",
            str(tmp_path),
            "--analysis-plan",
            str(tmp_path / "old.json"),
        ]
    )
    with pytest.raises(runner.CLIUsageError, match="staged/publication"):
        runner.run_from_args(args, run_plots=False)


def test_potential_task_rejects_uvvis_modality_without_touching_loader(tmp_path):
    runner = _runner()
    args = runner.build_parser().parse_args(
        [
            "--task",
            "potential_response",
            "--analysis-type",
            "uvvis",
            "--base-dir",
            str(tmp_path),
        ]
    )
    with pytest.raises(runner.CLIUsageError, match="requires NIR/SERS"):
        runner.run_from_args(args, run_plots=False)


def test_potential_review_output_is_new_path_and_atomic(tmp_path):
    target = tmp_path / "review.json"
    output = write_potential_response_review(_review(), target)
    assert output == target.resolve()
    assert json.loads(target.read_text(encoding="utf-8"))["input_sha256"] == "a" * 64
    with pytest.raises(FileExistsError):
        write_potential_response_review(_review(), target)


def test_potential_workflow_configuration_invalidates_task_local_state(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = MarimoWorkflow()
    workflow.configure_potential_response(str(source))
    workflow._state.potential_review = _review()
    workflow._state.potential_result = object()  # type: ignore[assignment]
    workflow._state.potential_last_export = tmp_path / "old"
    workflow.configure_potential_response(str(source))
    assert workflow.potential_review is None
    assert workflow.potential_result is None
    assert workflow.potential_last_export is None


def test_applied_configuration_binds_metadata_bytes_before_review(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(b'{"metal":"Au"}')
    workflow = MarimoWorkflow()
    workflow.configure_potential_response(str(source), metadata_overrides=metadata_path)
    assert len(workflow.potential_ancillary_bindings) == 1
    metadata_path.write_bytes(b'{"metal":"Ag"}')
    with pytest.raises(ValueError, match="changed since capture"):
        workflow.review_potential_response()
    assert workflow.potential_review is None
    assert workflow.potential_result is None


def test_busy_form_submission_retires_generation_and_potential_result(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = MarimoWorkflow()
    workflow.configure_potential_response(str(source))
    workflow._state.potential_result = object()  # type: ignore[assignment]
    workflow.busy = True
    generation = workflow._generation
    workflow.block_form_submission_while_busy()
    assert workflow._generation == generation + 1
    assert workflow._cancel.is_set()
    assert workflow.potential_result is None
    assert workflow.potential_form_blocked


def test_potential_workflow_cancelled_generation_does_not_publish(tmp_path):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = MarimoWorkflow()
    workflow.configure_potential_response(str(source))
    original = workflow.potential_source
    entered, release = Event(), Event()

    def operation():
        workflow.configure_potential_response(str(source))
        entered.set()
        release.wait(5)
        raise CancelledError()

    workflow.start(operation, "potential review")
    assert entered.wait(5)
    workflow.cancel()
    release.set()
    workflow._worker.join(5)
    workflow.poll()
    assert workflow.potential_source == original
    assert not workflow.busy
    assert "cancelled" in workflow.status.lower()


def test_potential_export_consumes_stored_result_without_refit(tmp_path, monkeypatch):
    source = tmp_path / "sample.asc"
    source.write_text("2200 1\n2201 2\n", encoding="utf-8")
    workflow = MarimoWorkflow()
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
    workflow = MarimoWorkflow()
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


def test_notebook_uses_public_potential_controls_and_stable_producers():
    notebook = (ROOT / "SERS data analysis marimo.py").read_text(encoding="utf-8")
    import ast

    tree = ast.parse(notebook)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    assert "_potential_form" not in names
    assert "_bootstrap_replicates" not in names
    assert {
        "potential_form",
        "potential_bootstrap_replicates",
        "potential_export_path",
    } <= names
    for cell in (node for node in tree.body if isinstance(node, ast.FunctionDef)):
        stores = {
            node.id
            for node in ast.walk(cell)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        if stores & {"potential_bootstrap_replicates", "potential_export_path"}:
            assert "revision" not in {arg.arg for arg in cell.args.args}
        if "potential_export_path" in stores:
            assert any(
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Name)
                and node.value.id == "potential_export_path"
                for node in cell.body
            )


def test_marimo_bootstrap_validation_passes_explicit_model_to_shared_helper(
    monkeypatch,
):
    workflow = MarimoWorkflow()
    calls = []

    class _Result:
        def to_payload(self):
            return {"groups": [{"models": {"RS": {}}}]}

    settings = object()
    workflow._state.potential_result = _Result()  # type: ignore[assignment]
    workflow._state.potential_settings = settings  # type: ignore[assignment]

    def _validate(result, configured, **kwargs):
        calls.append((result, configured, kwargs))
        return result

    monkeypatch.setattr(
        "sers_core.marimo_workflow.validate_potential_response_result", _validate
    )
    workflow.validate_potential_response(
        n_replicates=2,
        block_size=4,
        seed=12,
        shared_across_voltages=True,
        model_id="RS",
    )
    assert calls
    assert calls[0][2]["n_replicates"] == 2
    assert calls[0][2]["block_size"] == 4
    assert calls[0][2]["seed"] == 12
    assert calls[0][2]["shared_across_voltages"] is True
    assert calls[0][2]["model_id"] == "RS"
    assert callable(calls[0][2]["cancel_check"])


def test_tk_entrypoint_uses_shared_reviewed_workflow() -> None:
    from sers_local_gui.app import SersGuiApp

    review_source = inspect.getsource(SersGuiApp.review_potential_source)
    review_source += inspect.getsource(SersGuiApp._start_potential_review)
    run_source = inspect.getsource(SersGuiApp.run_potential_response)
    assert "review_potential_response_records" in review_source
    assert "attach_potential_response_ancillary_bindings" in review_source
    assert "run_reviewed_potential_response" in run_source
