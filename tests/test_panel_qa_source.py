"""Focused source-intake QA contracts for the Panel surface."""
from __future__ import annotations

import re
from html import escape
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_core import workspace_ux as ux
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def write_spot(root, *, narrow_voltage=None):
    folder = root / "SPOT A1"
    folder.mkdir(parents=True, exist_ok=True)
    for voltage in (-0.4, 0.0, 0.4):
        bounds = (1752.0, 2592.0) if voltage == narrow_voltage else (1652.0, 2692.0)
        grid = np.linspace(*bounds, 180)
        peak = 900.0 * np.exp(-0.5 * ((grid - (2240.0 + 4.0 * voltage)) / 7.0) ** 2)
        body = "\n".join(f"{x:.3f}\t{y:.3f}" for x, y in zip(grid, peak + 120.0))
        name = f"sample {voltage:+.2f}V".replace(".", "_") + ".asc"
        (folder / name).write_text(
            "Date and Time:   Mon Jan 06 10:00:00 2026\n"
            "Exposure Time: 5\nAccumulations: 3\n" + body + "\n",
            encoding="utf-8",
        )


def test_source_warnings_separate_processing_receipts_from_real_alerts(session):
    section = SourceSection(session)
    receipts = (
        "baseline_execution:v1:record-01",
        "full_shared_spectral_range:lower=1652:upper=2692",
        "relative_prominence_filter_applied:minimum_fraction=0.1",
    )
    real_warnings = (
        "baseline:arpls:C:/measured/path/nonconverged-01.asc:nonconverged:iteration_limit",
        "baseline:arpls:C:/" + "very-long-directory/" * 12
        + "nonconverged-02.asc:nonconverged:iteration_limit",
    )
    session.workflow._state.warnings = receipts + real_warnings
    section._render_intake()

    assert session.workflow.warnings == receipts + real_warnings
    alert = re.search(
        r'<div class="sers-error" role="alert">(.*?)</div>',
        section.warnings.object,
        flags=re.DOTALL,
    )
    assert alert is not None
    assert "2 warnings" in alert.group(1)
    assert all(receipt not in alert.group(1) for receipt in receipts)
    assert all(warning not in alert.group(1) for warning in real_warnings)
    assert all(warning in section.warnings.object for warning in real_warnings)
    assert "<details>" in section.warnings.object
    assert "3 processing records" in section.warnings.object
    assert all(receipt in section.warnings.object for receipt in receipts)

    session.workflow._state.warnings = receipts
    section._render_intake()
    assert 'role="alert"' not in section.warnings.object


def test_intake_has_no_cpa_batch_and_discovery_has_no_raw_preview(session):
    section = SourceSection(session)
    assert not hasattr(section, "batch_form")
    assert not hasattr(section, "batch_status")
    assert not hasattr(section, "record_select")
    assert "CPA P0" not in str(section.layout())
    assert "A·B 공통" not in str(section.layout())
    assert "원본 기록" not in str(section.discovery_layout())
    assert section.discover_button in section.discovery_layout().objects


def test_source_tables_use_local_pagination(session):
    section = SourceSection(session)

    assert section.ledger.pagination == "local"
    assert section.spot_table.pagination == "local"


def test_pre_cohort_summary_does_not_claim_ranges_differ(session, tmp_path):
    write_spot(tmp_path)
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form._submit()
    worker = session.workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    session.refresh(force=True)

    assert session.workflow.native_admission is not None
    assert not session.workflow.records
    assert "different intervals" not in section.cohort_evidence.object
    assert "before a cohort is applied" in section.cohort_evidence.object


def test_outside_range_blocks_background_and_discovery_until_resubmitted(
    session, tmp_path, monkeypatch,
):
    write_spot(tmp_path)
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form.widgets["auto_range"].value = False
    section.form.widgets["low"].value = 99999.0
    section.form.widgets["high"].value = 100000.0
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    assert not session.workflow._worker.is_alive()
    session.refresh(force=True)

    with monkeypatch.context() as guarded:
        guarded.setattr(session.workflow, "prepare_background_view",
                        lambda: pytest.fail("outside range prepared a background"))
        section._on_cohort(None)
    status = session.workflow.native_range_status
    assert status.code == "manual_outside_coverage"
    assert (status.requested_low, status.requested_high) == (99999.0, 100000.0)
    assert (status.shared_low, status.shared_high) == (1652.0, 2692.0)
    assert session.workflow.background is None
    assert session.workflow.draft.candidates is None
    assert section.discover_blocked_reason() is not None
    assert section.discover_button.disabled is True
    assert 'data-range-status="manual_outside_coverage"' in section.range_reason.object
    assert section.range_reason in section.layout().objects
    assert "99999" in section.range_reason.object and "2692" in section.range_reason.object

    section.form.widgets["low"].value = 2200.0
    section.form.widgets["high"].value = 2280.0
    assert section.discover_button.disabled is True
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    assert not session.workflow._worker.is_alive()
    session.refresh(force=True)
    section._on_cohort(None)
    worker = session.workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    session.refresh(force=True)
    assert session.workflow.native_range_status.code == "ready"
    assert session.workflow.background is not None
    assert section.range_reason.object == ""
    assert section.discover_blocked_reason() is None
    assert section.discover_button.disabled is False


def test_unknown_voltage_warning_scopes_intake_and_cohort_with_colliding_names(
    session, tmp_path,
):
    for experiment in ("exp-1", "exp-2"):
        root = tmp_path / experiment
        write_spot(root)
        (root / "SPOT A1" / "Bare cell.asc").write_text(
            "\n".join(f"{x:.3f}\t120" for x in np.linspace(1652, 2692, 180)) + "\n",
            encoding="utf-8",
        )
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form.widgets["auto_range"].value = False
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    assert not session.workflow._worker.is_alive()
    session.refresh(force=True)
    admission = session.workflow.native_admission
    assert admission is not None and len(admission.records) == 8
    intake = ux.voltage_ledger(admission.records)
    assert intake["applied_records"] == 6 and intake["unknown_records"] == 2
    assert 'data-voltage-category="unknown" data-count="2"' in section.intake_voltage_warning.object
    assert section.intake_voltage_warning.object.count("Bare cell.asc") >= 2
    assert all(escape(record_id) in section.intake_voltage_warning.object
               for record_id in intake["unknown_record_ids"])
    assert "<details>" in section.intake_voltage_warning.object
    assert section.intake_voltage_warning in section.layout().objects

    section.cohort_select.value = next(iter(section.cohort_select.options.values()))
    section._on_cohort(None)
    worker = session.workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    session.refresh(force=True)
    cohort = ux.voltage_ledger(session.workflow.records)
    assert cohort["applied_records"] == 3 and cohort["unknown_records"] == 1
    assert set(cohort["unknown_record_ids"]) < set(intake["unknown_record_ids"])
    assert 'data-voltage-category="unknown" data-count="1"' in section.cohort_voltage_warning.object
    assert "Bare cell.asc" in section.cohort_voltage_warning.object
    assert section.cohort_voltage_warning in section.layout().objects


@pytest.mark.parametrize("upper_start", [1211.0, 1800.0])
def test_non_voltage_ranges_can_be_selected_without_moving_files(
    session, tmp_path, upper_start,
):
    for spot in ("SPOT A1", "SPOT B1"):
        folder = tmp_path / spot
        folder.mkdir()
        for name, bounds in (
            ("750", (48.0, 1375.0)),
            ("1800", (upper_start, 2328.0)),
        ):
            grid = np.linspace(*bounds, 180)
            peak = 120 + 900 * np.exp(-0.5 * ((grid - sum(bounds) / 2) / 20) ** 2)
            np.savetxt(folder / f"CPA SAM plate {name}.asc", np.c_[grid, peak])
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form.widgets["baseline"].value = "endpoint"
    section.form._submit()
    session.workflow._worker.join(timeout=20)
    assert not session.workflow._worker.is_alive()
    session.refresh(force=True)

    admission = session.workflow.native_admission
    assert len(admission.records) == 4
    assert 'role="alert"' not in section.intake_voltage_warning.object
    assert 'data-voltage-category="unknown" data-count="4"' in section.intake_voltage_warning.object
    assert len(section.cohort_select.options) == 3

    for low, high in ((upper_start, 2328.0), (48.0, 1375.0)):
        section.cohort_select.value = next(
            value for label, value in section.cohort_select.options.items()
            if f"{low:g}–{high:g}" in label
        )
        section._on_cohort(None)
        session.workflow._worker.join(timeout=20)
        assert not session.workflow._worker.is_alive()
        session.refresh(force=True)
        assert session.workflow.error is None
        assert section.state.notice == ""
        assert session.workflow.native_admission is admission
        assert len(session.workflow.records) == 2
        assert session.workflow.native_range_status.code == "ready"
        assert session.workflow.native_range_status.interval == (low, high)
        assert session.workflow.background is not None
        assert len(session.workflow.background.traces) == 2
        assert ux.voltage_ledger(session.workflow.records)["applied_records"] == 0
        assert section.discover_blocked_reason() is None


def _mixed_range_proposal(session, tmp_path):
    write_spot(tmp_path, narrow_voltage=0.0)
    section = SourceSection(session)
    section.form.widgets["source"].value = str(tmp_path)
    section.form._submit()
    worker = session.workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    session.refresh(force=True)
    assert session.workflow.native_range_status.code == "awaiting_selection"
    assert 'data-range-status="awaiting_selection"' in section.range_proposal.object
    assert tuple(session.workflow.draft.acquisition_profile.region_search.search_range_cm1) == (
        2200.0, 2280.0,
    )
    assert (section.form.widgets["low"].value, section.form.widgets["high"].value) == (
        2200.0, 2280.0,
    )
    section._on_cohort(None)
    session.refresh(force=True)
    return section, session.workflow.native_range_status


def test_mixed_coverage_proposes_narrowing_without_preparing_background(session, tmp_path):
    section, status = _mixed_range_proposal(session, tmp_path)
    workflow = session.workflow

    assert status.code == "confirmation_required"
    assert status.envelope == (1652.0, 2692.0)
    assert status.interval == (1752.0, 2592.0)
    assert status.narrowed is True
    assert len(status.proposal_digest) == 64
    assert len(status.per_record_coverage) == len(workflow.records) == 3
    assert {coverage[1:] for coverage in status.per_record_coverage} == {
        (1652.0, 2692.0), (1752.0, 2592.0),
    }
    assert f'data-proposal-digest="{status.proposal_digest}"' in section.range_proposal.object
    assert "<details>" in section.range_proposal.object
    assert section.range_proposal in section.layout().objects
    assert section.range_confirm_button in section.layout().objects
    assert section.range_confirm_button.disabled is False
    assert workflow.background is None
    assert workflow.draft.candidates is None
    assert tuple(workflow.draft.acquisition_profile.region_search.search_range_cm1) == (
        2200.0, 2280.0,
    )
    assert (section.form.widgets["low"].value, section.form.widgets["high"].value) == (
        2200.0, 2280.0,
    )
    assert (section.form.value["low"], section.form.value["high"]) == (2200.0, 2280.0)
    assert section.discover_blocked_reason() is not None
    assert section.discover_button.disabled is True
    assert 'data-range-status="confirmation_required"' in section.range_reason.object

    section._on_confirm_range(None)
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    session.refresh(force=True)
    assert workflow.native_range_status.code == "ready"
    assert workflow.native_range_status.proposal_digest == status.proposal_digest
    assert section.form.widgets["auto_range"].value is True
    assert workflow.background is not None
    assert tuple(workflow.draft.acquisition_profile.region_search.search_range_cm1) == status.interval
    assert (section.form.widgets["low"].value, section.form.widgets["high"].value) == status.interval
    assert (section.form.value["low"], section.form.value["high"]) == status.interval
    assert section.range_proposal.object == ""
    assert section.range_confirm_button.disabled is True
    assert section.discover_blocked_reason() is None
    assert section.discover_button.disabled is False


def test_narrowed_range_confirmation_uses_matching_two_press_guard(session, tmp_path):
    section, status = _mixed_range_proposal(session, tmp_path)
    workflow = session.workflow
    unsaved = SimpleNamespace(plan=object(), draft=None)
    workflow._state.result = unsaved
    profile = workflow.draft.acquisition_profile
    cohort = workflow.native_cohort_id

    section._on_confirm_range(None)
    assert session._discard_armed[0] == ("native_range", cohort, status.proposal_digest)
    assert workflow.result is unsaved
    assert workflow.native_cohort_id == cohort
    assert workflow.native_range_status is status
    assert workflow.draft.acquisition_profile is profile
    assert workflow.background is None
    assert workflow._worker is None
    assert section.range_confirm_button.disabled is False
    assert 'role="alert"' in section.range_discard_notice.object

    section._on_confirm_range(None)
    assert workflow.result is None
    assert workflow.native_range_status.code == "ready"
    assert workflow.native_range_status.proposal_digest == status.proposal_digest
    assert section.range_discard_notice.object == ""
    worker = workflow._worker
    assert worker is not None
    worker.join(timeout=20)
    assert not worker.is_alive()
    session.refresh(force=True)
    assert workflow.background is not None
    assert tuple(workflow.draft.acquisition_profile.region_search.search_range_cm1) == status.interval
    assert (section.form.value["low"], section.form.value["high"]) == status.interval


def test_browse_root_change_lists_the_new_root_at_once(session, tmp_path, monkeypatch):
    monkeypatch.setenv("SERS_PANEL_PREFERENCES", str(tmp_path / "default-folder.txt"))
    data, other = tmp_path / "data", tmp_path / "other"
    (data / "20250911").mkdir(parents=True)
    (other / "20260507").mkdir(parents=True)
    monkeypatch.setenv("SERS_DATA_ROOT", str(data))
    monkeypatch.setenv("SERS_BROWSE_ROOTS", str(other))
    section = SourceSection(session)

    def listed():
        return set(section.browser._selector.options.values())

    assert listed() == {str(data / "20250911")}
    section.browse_root_select.value = str(other)
    assert listed() == {str(other / "20260507")}
    section.browse_root_select.value = str(data)
    assert listed() == {str(data / "20250911")}
