"""Server-local default folder and shortcuts shared by intake and export."""

from __future__ import annotations

import os
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import panel as pn

from sers_core.ui_text import tr
from sers_core.folder_defaults import default_data_root

from . import theme


def preferences_path() -> Path:
    override = os.environ.get("SERS_PANEL_PREFERENCES")
    if override:
        return Path(override).expanduser()
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".config")))
    return root / "SERS_analysis" / "default-folder.txt"


def default_folder() -> str:
    """Use the saved folder when available, then the configured data root."""
    try:
        saved = preferences_path().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        saved = ""
    if saved and Path(saved).is_dir():
        return saved
    return str(default_data_root())


def save_default_folder(value: str) -> str:
    """Validate before atomically replacing this user's server-local preference."""
    if not value.strip():
        raise ValueError(tr("Enter a folder path.", "폴더 경로를 입력하세요."))
    folder = Path(value.strip()).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(tr(
            f"The folder does not exist: {folder}",
            f"존재하지 않는 폴더입니다: {folder}",
        ))
    destination = preferences_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(str(folder))
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(folder)


class FolderShortcuts:
    """Navigate without two-list selection; save a default only on explicit click."""

    def __init__(
        self, browser: pn.widgets.FileSelector, navigate: Callable[[str], None],
    ) -> None:
        self.browser = browser
        self.navigate = navigate
        css = [theme.component_css()]
        self.parent_button = pn.widgets.Button(
            label=tr("Parent folder", "상위 폴더"), stylesheets=css,
        )
        self.default_button = pn.widgets.Button(
            label=tr("Go to default", "기본 폴더로"), stylesheets=css,
        )
        self.default_path = pn.widgets.TextInput(
            label=tr("Default folder for new sessions", "새 세션의 기본 폴더"),
            value=default_folder(), sizing_mode="stretch_width", stylesheets=css,
        )
        self.save_button = pn.widgets.Button(
            label=tr("Save default", "기본 경로 저장"), stylesheets=css,
        )
        self.current_button = pn.widgets.Button(
            label=tr("Use current folder as default", "현재 폴더를 기본값으로"),
            stylesheets=css,
        )
        self.notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.parent_button.on_click(
            lambda _event: self._go(str(Path(self.browser.directory).parent))
        )
        self.default_button.on_click(lambda _event: self._go(default_folder()))
        self.save_button.on_click(lambda _event: self._save(self.default_path.value))
        self.current_button.on_click(lambda _event: self._save(self.browser.directory))
        self.layout = pn.Column(
            theme.responsive_row(self.parent_button, self.default_button, stylesheets=css),
            pn.Card(
                self.default_path,
                theme.responsive_row(self.save_button, self.current_button, stylesheets=css),
                title=tr("Default folder", "기본 폴더 설정"), collapsed=True,
                sizing_mode="stretch_width", stylesheets=[*css, theme.SHRINK_CSS],
            ),
            self.notice, sizing_mode="stretch_width", stylesheets=css,
        )

    def _go(self, value: str) -> None:
        folder = Path(value).expanduser().resolve()
        if not folder.is_dir():
            self._error(tr(
                f"The folder does not exist: {folder}",
                f"존재하지 않는 폴더입니다: {folder}",
            ))
            return
        self.navigate(str(folder))
        self.notice.object = ""

    def _save(self, value: str) -> None:
        try:
            saved = save_default_folder(value)
        except (OSError, ValueError) as error:
            self._error(str(error))
            return
        self.default_path.value = saved
        self.notice.object = '<p class="sers-muted-note" role="status">' + escape(tr(
            f"Default saved: {saved}. New sessions start here; loaded data are unchanged.",
            f"기본 경로 저장: {saved}. 새 세션에서 적용되며 불러온 자료는 바뀌지 않습니다.",
        )) + "</p>"

    def _error(self, message: str) -> None:
        self.notice.object = '<div class="sers-error" role="alert">' + escape(message) + "</div>"
