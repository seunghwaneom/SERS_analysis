from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.io import InputAdmissionError
from sers_core.session_workflow import SessionWorkflow
from sers_core.potential_response_types import BandRole, PotentialResponseSettings
from sers_core.spot_summary import summary_cohort_id
from sers_core.types import SpectralRecord


def _write_spectrum(path: Path, center: float = 2200.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(1700.0, 2400.0, 71)
    y = 10.0 + np.exp(-((x - center) / 20.0) ** 2)
    np.savetxt(path, np.c_[x, y])


def _mixed_source(tmp_path: Path) -> Path:
    source = tmp_path / "intake"
    _write_spectrum(source / "experiment-a" / "Spot A" / "sample_+0.1V.asc")
    _write_spectrum(source / "experiment-b" / "Spot B" / "sample_+0.2V.asc")
    return source


def _record(path: Path) -> SpectralRecord:
    x = np.linspace(1700.0, 2400.0, 71)
    return SpectralRecord(
        filepath=str(path),
        datetime=None,
        voltage=0.1,
        suffix=0,
        spot_folder="Spot A",
        spot_letter="A",
        wavenumbers=x,
        intensities=np.ones_like(x),
        metadata={"voltage_kind": "applied", "is_voltage_applied": True},
    )


def _review(source: Path | None = None) -> dict[str, object]:
    records: list[dict[str, object]] = []
    if source is not None:
        records.append(
            {
                "record_id": str(source),
                "source_id": str(source),
                "raw_file_sha256": sha256(source.read_bytes()).hexdigest(),
            }
        )
    return {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": "a" * 64,
        "source_review": {
            "input_sha256": "a" * 64,
            "records": records,
            "exclusions": [],
            "calibration_status": "observed_profile_uncalibrated",
        },
        "candidate_set": {
            "candidates": [
                {
                    "candidate_id": "candidate-cn",
                    "center_cm1": 2225.0,
                    "bounds_cm1": [2200.0, 2250.0],
                }
            ]
        },
    }


def _settings(**changes: object) -> PotentialResponseSettings:
    settings = PotentialResponseSettings(
        bands=(
            BandRole(
                "CN",
                "candidate-cn",
                (2200.0, 2250.0),
                "analyst",
            ),
        ),
        models=("R",),
    )
    return replace(settings, **changes)


def _reviewed_workflow(tmp_path: Path, *, file_backed: bool = False) -> SessionWorkflow:
    source = tmp_path / "potential_+0.1V.asc"
    if file_backed:
        _write_spectrum(source)
    workflow = SessionWorkflow()
    workflow._state.potential_source = str(source)
    workflow._state.potential_records = (_record(source),)
    workflow._state.potential_review = _review(source if file_backed else None)
    return workflow


def test_native_intake_retains_sibling_cohorts_without_discovery(tmp_path, monkeypatch):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 1800.0, 2300.0)
    monkeypatch.setattr(
        workflow.controller,
        "preview",
        lambda *_args, **_kwargs: pytest.fail("intake must not discover candidates"),
    )

    admission = workflow.load_native_records()

    assert workflow.native_admission is admission
    assert workflow.records == []
    assert len(workflow.native_cohorts) == 2
    with pytest.raises(ValueError):
        workflow.select_native_cohort("")
    first, second = workflow.native_cohorts
    first_records = workflow.select_native_cohort(first)
    second_records = workflow.select_native_cohort(second)
    assert {summary_cohort_id(record) for record in first_records} == {first}
    assert {summary_cohort_id(record) for record in second_records} == {second}
    assert workflow.native_admission is admission


def test_background_publishes_before_discovery_and_reuses_only_exact_binding(tmp_path, monkeypatch):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure(str(source), 1800.0, 2300.0, "endpoint")
    workflow.load_native_records()
    workflow.select_native_cohort(workflow.native_cohorts[0])
    assert workflow.background is None
    assert workflow.draft.candidates is None

    from sers_core.discovery_background import prepare_discovery_background as prepare

    calls = []

    def counted(records, config, **kwargs):
        calls.append(tuple(record.filepath for record in records))
        return prepare(records, config, **kwargs)

    monkeypatch.setattr("sers_core.session_workflow.prepare_discovery_background", counted)
    workflow.prepare_background_view()
    background = workflow.background
    assert background is not None
    assert len(calls) == 1
    assert workflow.draft.candidates is None
    workflow.discover()
    assert workflow.background is background
    assert len(calls) == 1
    assert workflow.draft.candidates is not None

    workflow._state.background = replace(background, record_digests=())
    workflow.discover()
    assert len(calls) == 2
    assert workflow.background.record_digests
    workflow._state.background = replace(workflow.background, profile_sha256="a" * 64)
    workflow.discover()
    assert len(calls) == 3
    assert workflow.background.profile_sha256 == workflow.config.acquisition_profile_sha256
    workflow.select_native_cohort(workflow.native_cohort_id)
    assert workflow.background is None
    workflow.configure(str(source), 1800.0, 2300.0, "endpoint")
    assert workflow.background is None


def test_pipeline_receives_complete_intake_not_only_selected_cohort(tmp_path, monkeypatch):
    workflow = SessionWorkflow()
    workflow.configure(str(_mixed_source(tmp_path)), 1800.0, 2300.0)
    admission = workflow.load_native_records()
    selected = workflow.select_native_cohort(workflow.native_cohorts[0])
    captured = {}
    sentinel = object()

    def pipeline(records, config, plan, **kwargs):
        captured["records"] = tuple(records)
        captured["admission"] = kwargs["input_admission"]
        return sentinel

    monkeypatch.setattr("sers_core.session_workflow.run_analysis_on_records", pipeline)
    assert workflow._run_pipeline() is sentinel
    assert captured["admission"] is admission
    assert captured["records"] == tuple(selected)
    assert len(admission.loaded) == 2
    assert len(captured["records"]) == 1


def test_partial_native_admission_remains_blocked_at_selection(tmp_path):
    source = tmp_path / "intake"
    _write_spectrum(source / "Spot A" / "sample_+0.1V.asc")
    (source / "Spot A" / "broken.asc").write_text("not a spectrum", encoding="utf-8")
    workflow = SessionWorkflow()
    workflow.configure(str(source), 1800.0, 2300.0)

    admission = workflow.load_native_records()

    assert admission.has_skipped
    with pytest.raises(InputAdmissionError):
        workflow.select_native_cohort(workflow.native_cohorts[0])
    assert workflow.records == []


def test_background_worker_does_not_publish_before_poll(tmp_path):
    workflow = SessionWorkflow()
    workflow.configure(str(_mixed_source(tmp_path)), 1800.0, 2300.0, "endpoint")
    workflow.load_native_records()
    workflow.select_native_cohort(workflow.native_cohorts[0])
    workflow.start(workflow.prepare_background_view, "Background")
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    assert workflow.background is None
    workflow.poll()
    assert workflow.background is not None
    assert workflow.draft.candidates is None


def test_potential_intake_requires_explicit_experiment_without_review(tmp_path, monkeypatch):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    monkeypatch.setattr(
        "sers_core.session_workflow.review_potential_response_records",
        lambda *_args, **_kwargs: pytest.fail("intake and selection must not review candidates"),
    )

    intake = workflow.load_potential_response_records()

    assert intake
    assert workflow.potential_records == ()
    assert len(workflow.potential_experiments) == 2
    with pytest.raises(ValueError):
        workflow.select_potential_response_experiment("")
    selected_id = workflow.potential_experiments[0]
    selected = workflow.select_potential_response_experiment(selected_id)
    assert {summary_cohort_id(record) for record in selected} == {selected_id}
    assert workflow.potential_experiment_id == selected_id
    assert len(intake) == 2


def test_apply_approve_and_identical_submission_preserve_current_evidence(tmp_path):
    workflow = _reviewed_workflow(tmp_path)
    records = workflow.potential_records
    review = workflow.potential_review
    workflow._state.potential_result = SimpleNamespace()
    workflow._state.potential_last_export = tmp_path / "old-report"

    applied = workflow.apply_reviewed_potential_response_settings(_settings())
    workflow._state.potential_result = result = SimpleNamespace()
    workflow._state.potential_last_export = export = tmp_path / "current-report"
    workflow.approve_potential_response()
    revision = workflow.revision

    identical = workflow.apply_reviewed_potential_response_settings(applied.to_dict())

    assert identical is applied
    assert workflow.potential_records is records
    assert workflow.potential_review is review
    assert workflow.potential_result is result
    assert workflow.potential_last_export == export
    assert workflow.potential_approved
    assert workflow.revision == revision

    changed = workflow.apply_reviewed_potential_response_settings(
        replace(applied, starts=applied.starts + 1)
    )
    assert changed.starts == applied.starts + 1
    assert workflow.potential_records is records
    assert workflow.potential_review is review
    assert workflow.potential_result is None
    assert workflow.potential_last_export is None
    assert not workflow.potential_approved


def test_apply_reviewed_settings_rejects_mismatch_atomically(tmp_path):
    workflow = _reviewed_workflow(tmp_path)
    before = workflow._state
    revision = workflow.revision

    with pytest.raises(ValueError, match="match|stale"):
        workflow.apply_reviewed_potential_response_settings(
            _settings(review_input_sha256="b" * 64)
        )

    assert workflow._state is before
    assert workflow.potential_settings is None
    assert workflow.revision == revision


def test_approved_run_delegates_without_consuming_current_approval(tmp_path, monkeypatch):
    workflow = _reviewed_workflow(tmp_path)
    workflow.apply_reviewed_potential_response_settings(_settings())
    workflow.approve_potential_response()
    result = SimpleNamespace()
    calls: list[bool] = []
    monkeypatch.setattr(
        SessionWorkflow,
        "run_potential_response",
        lambda self: calls.append(self.potential_approved) or result,
    )

    assert workflow.run_approved_potential_response() is result
    assert calls == [True]
    assert workflow.potential_approved
    assert workflow.run_approved_potential_response() is result


def test_raw_change_clears_approval_result_and_export(tmp_path):
    workflow = _reviewed_workflow(tmp_path, file_backed=True)
    workflow.apply_reviewed_potential_response_settings(_settings())
    workflow._state.potential_result = SimpleNamespace()
    workflow._state.potential_last_export = tmp_path / "report"
    workflow.approve_potential_response()
    Path(workflow.potential_source).write_bytes(b"changed")

    with pytest.raises(ValueError, match="changed since review"):
        workflow.run_approved_potential_response()

    assert not workflow.potential_approved
    assert workflow.potential_result is None
    assert workflow.potential_last_export is None


def test_late_worker_cannot_restore_approval_or_result(tmp_path, monkeypatch):
    workflow = _reviewed_workflow(tmp_path)
    workflow.apply_reviewed_potential_response_settings(_settings())
    workflow.approve_potential_response()
    entered, release = Event(), Event()
    completed = SimpleNamespace(to_payload=lambda: {"status": "complete"})

    def blocked_run(*_args, **_kwargs):
        entered.set()
        assert release.wait(5)
        return completed

    monkeypatch.setattr(
        "sers_core.session_workflow.run_reviewed_potential_response", blocked_run
    )
    workflow.start(workflow.run_approved_potential_response, "approved run")
    assert entered.wait(5)

    workflow.block_form_submission_while_busy()
    assert not workflow.potential_approved
    release.set()
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    workflow.poll()

    assert workflow.potential_result is None
    assert workflow.potential_last_export is None
    assert not workflow.potential_approved


def test_reviewed_destination_is_fresh_and_outside_the_full_directory_intake(tmp_path):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))

    destination = tmp_path / "reviewed-report"
    assert workflow.validate_reviewed_potential_destination(destination) == destination.resolve()
    assert not destination.exists()

    for nested in (
        source,
        source / "new-report",
        source / "experiment-b" / "Spot B" / "selected-excluded-report",
    ):
        with pytest.raises(ValueError, match="outside the original intake"):
            workflow.validate_reviewed_potential_destination(nested)


def test_reviewed_destination_rejects_existing_and_dangling_link_paths(tmp_path):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))

    existing = tmp_path / "existing-report"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        workflow.validate_reviewed_potential_destination(existing)

    dangling = tmp_path / "dangling-report"
    try:
        dangling.symlink_to(tmp_path / "missing-report", target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are unavailable on this platform")
    with pytest.raises(FileExistsError, match="already exists"):
        workflow.validate_reviewed_potential_destination(dangling)
    assert not (tmp_path / "missing-report").exists()


def test_reviewed_destination_rejects_directory_aliases_when_supported(tmp_path):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    alias = tmp_path / "intake-alias"
    try:
        alias.symlink_to(source, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks are unavailable on this platform")

    with pytest.raises(ValueError, match="outside the original intake"):
        workflow.validate_reviewed_potential_destination(alias / "future-report")
    assert not (alias / "future-report").exists()


def test_reviewed_destination_requires_a_captured_directory_scope(tmp_path):
    source = tmp_path / "potential.asc"
    _write_spectrum(source)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    with pytest.raises(ValueError, match="captured directory intake"):
        workflow.validate_reviewed_potential_destination(tmp_path / "reviewed-report")

    rootless = _reviewed_workflow(tmp_path)
    with pytest.raises(ValueError, match="captured directory intake"):
        rootless.validate_reviewed_potential_destination(tmp_path / "rootless-report")


def test_reviewed_destination_fails_closed_when_original_directory_changes(tmp_path):
    source = tmp_path / "intake"
    _write_spectrum(source / "Spot A" / "sample_+0.1V.asc")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))
    moved = tmp_path / "moved-intake"
    source.rename(moved)

    with pytest.raises(ValueError, match="unavailable"):
        workflow.validate_reviewed_potential_destination(tmp_path / "reviewed-report")

    source.mkdir()
    with pytest.raises(ValueError, match="replaced|current"):
        workflow.validate_reviewed_potential_destination(tmp_path / "reviewed-report-2")


def test_reviewed_source_scope_lifetime_tracks_source_changes_worker_snapshots_and_reset(
    tmp_path,
):
    first_source = _mixed_source(tmp_path / "first")
    second_source = _mixed_source(tmp_path / "second")
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(first_source))
    first_admission = workflow._state.potential_source_admission
    assert first_admission is not None

    workflow.configure(str(tmp_path), 1800.0, 2300.0)
    assert workflow._state.potential_source_admission is first_admission

    workflow.start(
        lambda: workflow.configure_potential_response(str(second_source)),
        "Replace potential-response source",
    )
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert workflow._state.potential_source_admission is first_admission

    assert workflow.poll()
    second_admission = workflow._state.potential_source_admission
    assert second_admission is not None
    assert second_admission is not first_admission
    assert second_admission.canonical_path == second_source.resolve()

    workflow.reset()
    assert workflow._state.potential_source_admission is None


def test_reviewed_destination_validation_does_not_read_source_or_discover(
    tmp_path, monkeypatch,
):
    source = _mixed_source(tmp_path)
    workflow = SessionWorkflow()
    workflow.configure_potential_response(str(source))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("reviewed destination validation must be metadata-only")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(
        "sers_core.session_workflow.load_spectral_data",
        forbidden,
    )
    monkeypatch.setattr(
        "sers_core.session_workflow.load_spectral_record",
        forbidden,
    )
    destination = tmp_path / "reviewed-report"
    assert workflow.validate_reviewed_potential_destination(destination) == destination.resolve()
    assert not destination.exists()
