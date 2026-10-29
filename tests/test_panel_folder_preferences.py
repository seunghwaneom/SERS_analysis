"""Persistent folder choice and shortcuts exercise actual intake controls."""

from pathlib import Path

import pytest

from sers_panel.comparison_state import ComparisonState
from sers_panel.folder_preferences import default_folder, save_default_folder
from sers_panel.sections.comparison_intake import ComparisonIntake
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState
from test_panel_source_folder import _write_spot


@pytest.fixture(autouse=True)
def isolated_preferences(tmp_path, monkeypatch):
    monkeypatch.setenv("SERS_PANEL_PREFERENCES", str(tmp_path / "prefs" / "folder.txt"))
    monkeypatch.setenv("SERS_DATA_ROOT", str(tmp_path / "fallback"))


def test_saved_default_opens_in_both_new_intake_modes(tmp_path):
    saved = tmp_path / "saved"
    saved.mkdir()
    save_default_folder(str(saved))
    state = SessionState()
    comparison = ComparisonState()
    intake = ComparisonIntake(comparison)
    try:
        source = SourceSection(state)
        assert Path(source.form.widgets["source"].value) == saved
        assert Path(source.browser.directory) == saved
        assert Path(intake.folder.value) == saved
        assert Path(intake.browser.directory) == saved
    finally:
        intake.close()
        comparison.close()
        state.workflow.close()


@pytest.mark.parametrize("invalid", ["", "missing", "file.asc"])
def test_invalid_default_preserves_saved_folder(tmp_path, invalid):
    saved = tmp_path / "saved"
    saved.mkdir()
    (tmp_path / "file.asc").write_text("not a folder", encoding="utf-8")
    save_default_folder(str(saved))
    with pytest.raises(ValueError):
        save_default_folder(str(tmp_path / invalid) if invalid else "")
    assert Path(default_folder()) == saved


def test_unavailable_saved_folder_falls_back_to_environment(tmp_path):
    saved = tmp_path / "saved"
    saved.mkdir()
    save_default_folder(str(saved))
    saved.rmdir()
    assert Path(default_folder()) == tmp_path / "fallback"


def test_parent_and_default_shortcuts_do_not_load_data(tmp_path):
    folder = tmp_path / "data" / "child"
    folder.mkdir(parents=True)
    state = SessionState()
    try:
        source = SourceSection(state)
        source._navigate_folder(str(folder))
        source.folder_shortcuts.current_button.clicks += 1
        source.folder_shortcuts.parent_button.clicks += 1
        assert Path(source.browser.directory) == folder.parent
        source.folder_shortcuts.default_button.clicks += 1
        assert Path(source.browser.directory) == folder
        assert state.workflow.native_admission is None
        source.folder_shortcuts.default_path.value = str(tmp_path / "missing")
        source.folder_shortcuts.save_button.clicks += 1
        assert Path(default_folder()) == folder
        assert 'role="alert"' in source.folder_shortcuts.notice.object
    finally:
        state.workflow.close()


def test_multiple_mode_adds_displayed_folder_without_list_selection(tmp_path):
    folder = tmp_path / "20260804" / "Au"
    _write_spot(folder, "SPOT A1")
    comparison = ComparisonState()
    intake = ComparisonIntake(comparison)
    try:
        intake._navigate_folder(str(folder))
        assert intake.browser.value == []
        intake.add_current_button.clicks += 1
        worker = intake.loader.workflow._worker
        if worker is not None:
            worker.join(timeout=20)
            assert not worker.is_alive()
        intake.loader.refresh(force=True)
        assert len(intake.items) == 1
        assert sum(len(item.entry.member_paths) for item in intake.items.values()) == 3
    finally:
        intake.close()
        comparison.close()
