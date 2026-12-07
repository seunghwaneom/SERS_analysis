from __future__ import annotations

from concurrent.futures import CancelledError
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_core.models import pseudo_voigt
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


def _file_review(source: Path) -> dict[str, object]:
    review = _review()
    source_review = review["source_review"]
    assert isinstance(source_review, dict)
    source_review["records"] = [{
        "record_id": str(source),
        "source_id": str(source),
        "raw_file_sha256": sha256(source.read_bytes()).hexdigest(),
    }]
    return review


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
    workflow = SessionWorkflow()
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
    workflow = SessionWorkflow()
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
    workflow = SessionWorkflow()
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
    workflow = SessionWorkflow()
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


def test_stale_potential_evidence_does_not_discard_staged_worker_state(tmp_path):
    potential_source = tmp_path / "potential-A.asc"
    potential_source.write_bytes(b"original potential source")
    old_staged_source = tmp_path / "old-staged.asc"
    new_staged_source = tmp_path / "new-staged.asc"
    x = np.linspace(2160, 2320, 321)
    y = 80 + pseudo_voigt(x, 160, 2240, 4, 0.45)
    np.savetxt(old_staged_source, np.c_[x, y])
    np.savetxt(new_staged_source, np.c_[x, y])

    workflow = SessionWorkflow()
    workflow.configure(str(old_staged_source), 2200, 2280)
    workflow.configure_potential_response(str(potential_source))
    workflow._state.potential_review = _file_review(potential_source)
    workflow._state.potential_records = (object(),)  # type: ignore[assignment]
    workflow._state.potential_result = object()  # type: ignore[assignment]
    potential_source.write_bytes(b"changed potential source")

    def configure_and_discover():
        workflow.configure(str(new_staged_source), 2200, 2280)
        workflow.discover()

    workflow.start(configure_and_discover, "Configure and discover")
    worker = workflow._worker
    assert worker is not None
    worker.join(20)
    assert not worker.is_alive()
    assert workflow._state.source == str(old_staged_source.resolve())
    assert not workflow.records

    assert workflow.poll()
    assert workflow._state.source == str(new_staged_source.resolve())
    assert [record.filepath for record in workflow.records] == [
        str(new_staged_source.resolve())
    ]
    assert workflow.draft.lifecycle == "discovered"
    assert workflow.potential_review is None
    assert workflow.potential_result is None
    assert workflow.error is not None and "changed since review" in workflow.error


def test_stale_potential_worker_result_is_not_published(tmp_path, monkeypatch):
    source = tmp_path / "potential-A.asc"
    source.write_bytes(b"original potential source")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    workflow._state.potential_review = _file_review(source)
    workflow._state.potential_records = (object(),)  # type: ignore[assignment]
    workflow._state.potential_settings = SimpleNamespace(
        review_input_sha256="a" * 64
    )
    previous_result = object()
    workflow._state.potential_result = previous_result  # type: ignore[assignment]
    completed_result = SimpleNamespace(
        to_payload=lambda: {"status": "complete"}
    )
    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response",
        lambda *_args, **_kwargs: completed_result,
    )

    workflow.start(workflow.run_potential_response, "Potential-response fitting")
    worker = workflow._worker
    assert worker is not None
    worker.join(5)
    assert not worker.is_alive()
    assert workflow.potential_result is previous_result
    source.write_bytes(b"changed potential source")

    assert workflow.poll()
    assert workflow.potential_review is None
    assert workflow.potential_result is None
    assert workflow.error is not None and "changed since review" in workflow.error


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


def test_potential_controls_survive_a_refresh_as_the_same_instances():
    """A poll must never replace a control the analyst is part-way through.

    The surface this replaces had to keep widget-producing cells out of the
    poll path to achieve this. Here the controls are built once, so the
    contract becomes: refreshing does not swap them, and an entered value
    survives.
    """
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState
    from sers_core.session_workflow import SessionWorkflow

    state = SessionState(SessionWorkflow())
    try:
        section = PotentialResponseSection(state)
        before = (
            section.form.widgets["source"],
            section.replicates,
            section.export_path,
        )
        section.export_path.value = "/tmp/keep-me"
        section.replicates.value = 7

        for _ in range(3):
            state.refresh(force=True)

        after = (
            section.form.widgets["source"],
            section.replicates,
            section.export_path,
        )
        assert all(a is b for a, b in zip(before, after))
        assert section.export_path.value == "/tmp/keep-me"
        assert section.replicates.value == 7
    finally:
        state.workflow.close()


def test_potential_controls_are_reachable_by_public_names():
    """Controls are attributes of the section, not private locals."""
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState
    from sers_core.session_workflow import SessionWorkflow

    state = SessionState(SessionWorkflow())
    try:
        section = PotentialResponseSection(state)
        for name in ("form", "replicates", "block_size", "seed", "model",
                     "shared", "export_path", "review_button", "run_button",
                     "validate_button", "export_button"):
            assert hasattr(section, name), name
            assert not name.startswith("_")
    finally:
        state.workflow.close()


def test_session_bootstrap_validation_passes_explicit_model_to_shared_helper(
    monkeypatch,
):
    workflow = SessionWorkflow()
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
        "sers_core.session_workflow.validate_potential_response_result", _validate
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


def test_gui_task_selection_is_explicit_and_does_not_leak_between_runs(monkeypatch):
    runner = _runner()
    panel_calls = []
    monkeypatch.setattr(
        "sers_panel.launcher.main",
        lambda argv=None: panel_calls.append(list(argv or ())) or 0,
    )
    opened_tk_tasks = []
    monkeypatch.setattr(
        "sers_local_gui.run_gui",
        lambda core, *, initial_task="peak": opened_tk_tasks.append(initial_task) or 0,
    )
    assert runner.main(["--gui", "--task", "potential_response"]) == 0
    assert runner.main(["--gui"]) == 0
    assert runner.main([]) == 0
    monkeypatch.setattr(sys, "argv", [str(ROOT / "SERS data analysis local.py")])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(sys.argv[0], run_name="__main__")
    assert stopped.value.code == 0
    assert panel_calls == [[], [], [], []]
    assert opened_tk_tasks == []

    with pytest.warns(DeprecationWarning, match="legacy and frozen"):
        assert runner.main(["--gui", "--legacy-tk", "--task", "potential_response"]) == 0
    with pytest.warns(DeprecationWarning, match="legacy and frozen"):
        assert runner.main(["--gui", "--legacy-tk"]) == 0
    assert opened_tk_tasks == ["potential_response", "peak"]


def test_gui_rejects_incompatible_backend_before_launch(monkeypatch, capsys):
    runner = _runner()

    def unexpected_launch(**kwargs):
        pytest.fail("Incompatible backend must not open the GUI")

    monkeypatch.setattr(runner, "run_gui", unexpected_launch)
    assert runner.main(["--gui", "--legacy-tk", "--matplotlib-backend", "Agg"]) == 2
    assert "TkAgg" in capsys.readouterr().err


def test_gui_accepts_explicit_tkagg_backend(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "run_gui", lambda **kwargs: 0)
    assert runner.main(["--gui", "--legacy-tk", "--matplotlib-backend", "TkAgg"]) == 0


@pytest.mark.parametrize(
    "options",
    [
        ["--potential-settings", "{}"],
        ["--potential-metadata", "[]"],
        ["--potential-metadata", '{"unknown-record": {}}'],
    ],
)
def test_potential_invalid_json_inputs_remain_usage_errors(tmp_path, capsys, options):
    runner = _runner()
    source = tmp_path / "CPA_633nm_50um_+0.0V.asc"
    source.write_text("1700 1\n1701 2\n1702 1\n", encoding="utf-8")
    assert runner.main([
        "--task", "potential_response", "--base-dir", str(source), *options,
    ]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_potential_missing_source_remains_usage_error(tmp_path, capsys):
    runner = _runner()
    assert runner.main([
        "--task", "potential_response", "--base-dir", str(tmp_path / "missing"),
    ]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_potential_no_applied_records_is_usage_error_but_discovery_bug_is_not(
    tmp_path, monkeypatch, capsys,
):
    runner = _runner()
    source = tmp_path / "CPA_633nm_50um_OCV.asc"
    source.write_text("1700 1\n1701 2\n1702 1\n", encoding="utf-8")
    argv = ["--task", "potential_response", "--base-dir", str(source)]
    assert runner.main(argv) == 2

    def broken_discovery(*args, **kwargs):
        raise ValueError("candidate engine failed")

    monkeypatch.setattr(
        "sers_core.potential_response_workflow.review_potential_response_records",
        broken_discovery,
    )
    assert runner.main(argv) == 1
    assert "candidate engine failed" in capsys.readouterr().err
