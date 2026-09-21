"""Workspace B-local failure feedback and table pagination contracts."""
from __future__ import annotations

import numpy as np
import pytest

from sers_core.session_workflow import SessionWorkflow
from sers_panel.sections.source import SourceSection
from sers_panel.sections.summary import SummarySection
from sers_panel.state import SessionState


@pytest.fixture
def session():
    state = SessionState(SessionWorkflow())
    yield state
    state.workflow.close()


def write_spot(root, spot, *, voltages=(-0.4, 0.0, 0.4)):
    folder = root / spot
    folder.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(2150.0, 2330.0, 180)
    for voltage in voltages:
        peak = 900.0 * np.exp(-0.5 * ((grid - (2240.0 + 4.0 * voltage)) / 7.0) ** 2)
        body = "\n".join(f"{x:.3f}\t{y:.3f}" for x, y in zip(grid, peak + 120.0))
        name = f"sample {voltage:+.2f}V".replace(".", "_") + ".asc"
        (folder / name).write_text(
            "Date and Time:   Mon Jan 06 10:00:00 2026\n"
            "Exposure Time: 5\nAccumulations: 3\n" + body + "\n",
            encoding="utf-8",
        )
    return folder


def load_and_apply(session, section, root):
    section.form.widgets["source"].value = str(root)
    section.form._submit()
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
    session.refresh(force=True)
    section._on_cohort(None)
    session.refresh(force=True)


def test_endpoint_failure_is_shown_at_b_and_clears_after_success(session, tmp_path):
    write_spot(tmp_path, "SPOT A1")
    section = SummarySection(session)
    load_and_apply(session, SourceSection(session), tmp_path)

    section.display_select.value = "endpoint"
    section._on_build(None)

    assert session.notice
    assert 'role="alert"' in section.build_error.object

    section.display_select.value = "raw"
    assert section.build_error.object == ""
    section._on_build(None)

    assert session.notice == ""
    assert section.build_error.object == ""


def test_spot_table_uses_local_pagination(session):
    section = SummarySection(session)

    assert section.table.pagination == "local"
