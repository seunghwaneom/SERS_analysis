"""Focused source-intake QA contracts for the Panel surface."""
from __future__ import annotations

import re

import numpy as np
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def write_spot(root):
    folder = root / "SPOT A1"
    folder.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(1652.0, 2692.0, 180)
    for voltage in (-0.4, 0.0, 0.4):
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
    assert "경고 2건" in alert.group(1)
    assert all(receipt not in alert.group(1) for receipt in receipts)
    assert all(warning not in alert.group(1) for warning in real_warnings)
    assert all(warning in section.warnings.object for warning in real_warnings)
    assert "<details>" in section.warnings.object
    assert "처리 기록 3건" in section.warnings.object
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
    assert "다릅니다" not in section.cohort_evidence.object
    assert "코호트 적용 전" in section.cohort_evidence.object
