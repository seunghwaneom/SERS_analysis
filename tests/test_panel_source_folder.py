"""The server-local file browser can pick the folder it is showing.

Panel's FileSelector only moves list entries into its selection, so the folder
an analyst has navigated into could not itself be chosen. The 'Use this folder'
action makes the folder shown in the browser's Directory box the source that
the next apply loads.
"""
from __future__ import annotations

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


def _write_spot(root, spot, voltages=(-0.4, 0.0, 0.4)):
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


def _navigate_browser(section, folder):
    section.browser._directory.value = str(folder)


def _live_values(section):
    return {name: widget.value for name, widget in section.form.widgets.items()}


def _apply(session, section):
    section.form._submit()
    worker = session.workflow._worker
    if worker is not None:
        worker.join(timeout=20)
        assert not worker.is_alive()
    session.refresh(force=True)


def test_use_this_folder_loads_the_folder_shown_in_the_browser(session, tmp_path):
    data = tmp_path / "측정 자료"
    _write_spot(data, "SPOT A1")
    section = SourceSection(session)

    _navigate_browser(section, data)
    assert section.browser.directory == str(data)

    section.use_folder_button.clicks += 1

    selection = section.selection_of(_live_values(section))
    assert selection["error"] is None
    assert selection["path"] == str(data)

    _apply(session, section)
    admission = session.workflow.native_admission
    assert admission is not None
    assert len(admission.loaded) == 3


def test_use_this_folder_refuses_a_directory_that_no_longer_exists(session, tmp_path):
    data = tmp_path / "gone"
    data.mkdir()
    section = SourceSection(session)
    _navigate_browser(section, data)
    before = section.form.widgets["source"].value
    data.rmdir()

    section.use_folder_button.clicks += 1

    assert section.form.widgets["source"].value == before
    assert 'role="alert"' in section.browse_notice.object


def test_list_selection_still_selects_a_browsed_folder(session, tmp_path):
    data = tmp_path / "picked"
    _write_spot(data, "SPOT B1")
    section = SourceSection(session)
    section.browser.value = [str(data)]
    selection = section.selection_of(_live_values(section))
    assert selection["mode"] == "browser"
    assert selection["path"] == str(data)
