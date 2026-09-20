from __future__ import annotations

import builtins
from collections.abc import Callable
import io
import json
from pathlib import Path
from threading import Event

from bokeh.document import Document
from bokeh.models import CheckboxGroup
import numpy as np
import pytest

from sers_core.io import (
    AdmissionEntry,
    AdmissionResult,
    InputAdmissionError,
    P0_OUTPUT_MARKER,
    UNCONFIRMED_ANALYSIS_PERMISSION_LABEL,
    load_spectral_record,
)
from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


def _write_valid_source(root: Path, *, name: str = "cpa_SPOTA_-0.4V.asc") -> Path:
    source = root / "Au" / "SPOTA"
    source.mkdir(parents=True)
    x = np.linspace(1700.0, 2420.0, 1200)
    x[1::2] += 0.003
    background = 800.0 + 0.2 * (x - 1700.0)
    peak = 2000.0 / (1.0 + ((x - 1998.0) / 10.0) ** 2)
    rows = "\n".join(
        f"{xi:.6f} {yi:.6f}"
        for xi, yi in zip(x, background + peak, strict=True)
    )
    path = source / name
    path.write_text(
        "Date and Time: Mon Jan 06 12:00:00 2026\n"
        "Accumulations: 5\n"
        "Exposure Time: 10\n"
        + rows
        + "\n",
        encoding="utf-8",
    )
    return path


def _write_partial_source(root: Path) -> tuple[Path, Path]:
    valid = _write_valid_source(root)
    malformed = valid.with_name("malformed_SPOTA_0.0V.asc")
    malformed.write_bytes(b"this is not an ASC spectrum\n")
    return valid, malformed


def _run_worker(
    state: SessionState,
    trigger: Callable[[], None],
    *,
    timeout: float = 90.0,
) -> None:
    workflow = state.workflow
    generation = workflow._generation + 1
    completed = Event()

    def record_completion() -> None:
        if workflow._generation == generation and not workflow.busy:
            completed.set()

    state.subscribe(record_completion)
    trigger()
    assert workflow._generation == generation
    worker = workflow._worker
    if worker is not None:
        worker.join(timeout=timeout)
        assert not worker.is_alive(), workflow.status
    state.refresh(force=True)
    assert completed.is_set(), workflow.status
    assert not workflow.busy


def _load_partial_through_source_callback(
    section: SourceSection,
    root: Path,
    *,
    publish_before_wait: bool = False,
) -> None:
    widgets = section.form.widgets
    widgets["source_mode"].value = "text"
    widgets["source"].value = str(root)
    widgets["low"].value = 2190.0
    widgets["high"].value = 2260.0
    widgets["baseline"].value = "endpoint"

    def submit() -> None:
        section.form._submit()
        if publish_before_wait:
            worker = section.state.workflow._worker
            if worker is not None:
                worker.join(timeout=90.0)
                assert not worker.is_alive()
            section.state.refresh(force=True)

    _run_worker(section.state, submit)
    section.render()


@pytest.mark.parametrize(
    "publish_before_wait",
    [False, True],
    ids=["pending", "already-published"],
)
def test_source_callback_requires_explicit_current_exclusion_review(
    tmp_path: Path,
    publish_before_wait: bool,
) -> None:
    source_root = tmp_path / "partial" / "CPA"
    _, malformed = _write_partial_source(source_root)
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        section = SourceSection(state)
        _load_partial_through_source_callback(
            section,
            source_root,
            publish_before_wait=publish_before_wait,
        )

        admission = workflow.native_admission
        assert admission is not None
        assert len(admission.records) == 1
        assert len(admission.skipped) == 1
        assert admission.skipped[0].filepath == str(malformed)
        assert admission.skipped[0].reason
        assert section.cohort_select.value
        assert workflow.native_exclusions_acknowledged is False
        assert section.exclusion_acknowledgement.value is False
        assert section.exclusion_acknowledgement.disabled is False
        assert section.cohort_button.disabled is True
        checkbox_model = section.exclusion_acknowledgement.get_root(Document())
        assert isinstance(checkbox_model, CheckboxGroup)
        assert checkbox_model.labels == [section.exclusion_acknowledgement.label]

        with pytest.raises(InputAdmissionError):
            workflow.select_native_cohort(section.cohort_select.value)
        section._on_cohort(None)
        assert workflow.native_cohort_id is None
        assert state.notice

        section.exclusion_acknowledgement.value = True
        assert section.cohort_button.disabled is False
        section._on_cohort(None)
        assert state.notice == ""
        assert workflow.native_cohort_id == section.cohort_select.value
        assert workflow.native_exclusions_acknowledged is True
        assert tuple(record.filepath for record in workflow.records) == (
            str((source_root / "Au" / "SPOTA" / "cpa_SPOTA_-0.4V.asc").resolve()),
        )
    finally:
        workflow.close()


def _freeze_through_source_callback(
    section: SourceSection,
    *,
    permit_unconfirmed_analysis: bool,
    approvals: dict[str, bool],
) -> None:
    widgets = section.batch_form.widgets
    widgets["bands"].value = ["CC"]
    widgets["permit_unconfirmed_analysis"].value = permit_unconfirmed_analysis
    widgets["source_approved"].value = approvals["source"]
    widgets["candidate_model_approved"].value = approvals["candidate_model"]
    widgets["review_approved"].value = approvals["review"]
    widgets["roles_approved"].value = approvals["roles"]
    widgets["starts"].value = 2
    widgets["asymmetric_starts"].value = 2
    widgets["max_optimization_rounds"].value = 1
    widgets["check_sensitivity"].value = False
    section.batch_form._submit()
    assert section.state.notice == ""


def test_reviewed_partial_admission_keeps_other_gates_and_frozen_exclusion(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "partial" / "CPA"
    valid, malformed = _write_partial_source(source_root)
    malformed_before = malformed.read_bytes()
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    approvals = {
        "source": True,
        "candidate_model": True,
        "review": True,
        "roles": True,
    }
    try:
        section = SourceSection(state)
        _load_partial_through_source_callback(section, source_root)
        admission = workflow.native_admission
        assert admission is not None
        excluded = admission.skipped[0]

        section.exclusion_acknowledgement.value = True
        section._on_cohort(None)
        assert workflow.native_exclusions_acknowledged is True

        _run_worker(state, lambda: section._on_discover(None))
        assert workflow.error is None
        assert workflow.native_exclusions_acknowledged is True
        assert workflow.native_admission is admission
        assert workflow.native_admission.skipped == (excluded,)

        _freeze_through_source_callback(
            section,
            permit_unconfirmed_analysis=False,
            approvals=approvals,
        )
        metadata_blocked = workflow.cpa_batch.plan
        assert metadata_blocked is not None
        assert metadata_blocked.unconfirmed_analysis_permitted is False
        assert dict(metadata_blocked.approvals) == approvals
        assert metadata_blocked.records[0].reason is not None
        assert metadata_blocked.records[0].reason.startswith(
            "unconfirmed_metadata_gate:"
        )
        with pytest.raises(ValueError) as metadata_error:
            workflow.run_cpa_batch()
        assert UNCONFIRMED_ANALYSIS_PERMISSION_LABEL in str(metadata_error.value)

        approval_blocked = {**approvals, "candidate_model": False}
        _freeze_through_source_callback(
            section,
            permit_unconfirmed_analysis=True,
            approvals=approval_blocked,
        )
        missing_approval = workflow.cpa_batch.plan
        assert missing_approval is not None
        assert missing_approval.unconfirmed_analysis_permitted is True
        assert dict(missing_approval.approvals) == approval_blocked
        with pytest.raises(ValueError) as approval_error:
            workflow.run_cpa_batch()
        assert "candidate_model" in str(approval_error.value)

        _freeze_through_source_callback(
            section,
            permit_unconfirmed_analysis=True,
            approvals=approvals,
        )
        frozen = workflow.cpa_batch.plan
        assert frozen is not None
        assert frozen.exclusions[0].source_path == str(malformed)
        assert frozen.exclusions[0].reason == excluded.reason

        _run_worker(state, lambda: section._on_batch_run(None))
        assert workflow.error is None
        completed = workflow.cpa_batch
        assert completed.plan is not None
        assert completed.band_results
        target_id, band, payload = completed.band_results[0]
        assert target_id == completed.plan.records[0].target_id
        assert band == "CC"
        assert payload is not None, completed.log
        assert payload.as_dict()["model_evidence"]["fits"]

        output = tmp_path / "frozen-output"
        section.batch_export_path.value = str(output)
        section._on_batch_export(None)
        assert state.notice == ""
        assert workflow.cpa_batch.last_export == output

        manifest_bytes = (output / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        ledger = json.loads((output / "ledger.json").read_bytes())
        results = json.loads((output / "results.json").read_bytes())
        expected_exclusion = {
            "source_path": str(malformed),
            "reason": excluded.reason,
        }
        assert manifest["exclusions"] == [expected_exclusion]
        assert manifest["settings"]["source_admission"] == {
            "discovered_count": 2,
            "admitted_count": 1,
            "excluded_count": 1,
            "exclusions_acknowledged": True,
        }
        assert manifest["approvals"] == approvals
        assert manifest["unconfirmed_analysis_permitted"] is True
        assert ledger[0]["source_path"] == str(valid.resolve())
        assert results[0]["band"] == "CC"
        assert results[0]["payload"] is not None
        assert (output / P0_OUTPUT_MARKER).read_bytes() == (
            manifest["plan_id"] + "\n"
        ).encode("ascii")
        assert malformed.read_bytes() == malformed_before
    finally:
        workflow.close()


def test_source_change_resets_exclusion_acknowledgement(
    tmp_path: Path,
) -> None:
    partial_root = tmp_path / "partial" / "CPA"
    complete_root = tmp_path / "complete" / "CPA"
    _write_partial_source(partial_root)
    _write_valid_source(complete_root)
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        section = SourceSection(state)
        _load_partial_through_source_callback(section, partial_root)
        section.exclusion_acknowledgement.value = True
        section._on_cohort(None)
        assert workflow.native_exclusions_acknowledged is True

        section.form.widgets["source"].value = str(complete_root)
        _run_worker(state, section.form._submit)
        section.render()

        admission = workflow.native_admission
        assert admission is not None
        assert not admission.skipped
        assert workflow.native_exclusions_acknowledged is False
        assert workflow.native_cohort_id is None
        assert workflow.cpa_batch.plan is None
        assert section.exclusion_acknowledgement.value is False
        assert section.exclusion_acknowledgement.disabled is True
    finally:
        workflow.close()


def test_acknowledged_out_of_root_exclusion_is_never_opened_downstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root" / "CPA"
    valid = _write_valid_source(root)
    record = load_spectral_record(str(valid))
    outside = tmp_path / "outside" / "secret.asc"
    outside.parent.mkdir()
    outside.write_bytes(b"excluded target bytes must stay unread\n")
    outside_before = outside.read_bytes()
    linked_path = root / "Au" / "SPOTA" / "outside-link.asc"
    reason = f"out_of_root_link:{outside.resolve()}"
    admission = AdmissionResult(
        (str(valid), str(linked_path)),
        (AdmissionEntry(str(valid), record=record),),
        (AdmissionEntry(str(linked_path), reason=reason),),
    )

    import sers_core.session_workflow as session_workflow

    monkeypatch.setattr(
        session_workflow,
        "load_spectral_data",
        lambda _source, *, cancel_check=None: admission,
    )
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(root), 2190.0, 2260.0, baseline="endpoint")
        workflow.load_native_records()

        real_builtin_open = builtins.open
        real_io_open = io.open
        forbidden = {str(linked_path.resolve()), str(outside.resolve())}

        def reject_forbidden(file: object) -> None:
            if isinstance(file, (str, Path)):
                candidate = str(Path(file).resolve(strict=False))
                if candidate in forbidden:
                    raise AssertionError("excluded out-of-root target was opened")

        def guarded_builtin_open(file: object, *args: object, **kwargs: object):
            reject_forbidden(file)
            return real_builtin_open(file, *args, **kwargs)

        def guarded_io_open(file: object, *args: object, **kwargs: object):
            reject_forbidden(file)
            return real_io_open(file, *args, **kwargs)

        with monkeypatch.context() as open_guard:
            open_guard.setattr(builtins, "open", guarded_builtin_open)
            open_guard.setattr(io, "open", guarded_io_open)
            workflow.select_native_cohort("", acknowledge_exclusions=True)
            plan = workflow.freeze_cpa_batch(
                selected_bands=("CC",),
                permit_unconfirmed_analysis=True,
                approvals={
                    "source": True,
                    "candidate_model": True,
                    "review": True,
                    "roles": True,
                },
            )
            assert [(item.source_path, item.reason) for item in plan.exclusions] == [
                (str(linked_path), reason)
            ]

        assert outside.read_bytes() == outside_before
    finally:
        workflow.close()
