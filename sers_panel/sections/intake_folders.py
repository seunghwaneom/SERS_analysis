"""Server-local folder browsing and step-one selection controls."""
from __future__ import annotations

from html import escape
from typing import Any, TYPE_CHECKING

import panel as pn

from sers_core.ui_text import tr

from .. import theme
from ..folder_preferences import FolderShortcuts
from .intake_items import MembershipSelection, _error_html
from .source import (
    apply_typed_browse_path, browse_root, browse_roots, default_source, localize_file_selector,
    navigate_browse_folder, show_browse_root,
)

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def build_selection(self: ComparisonIntake, css: list[str]) -> None:
    self.mode = pn.widgets.RadioButtonGroup(
        label=tr("Analysis mode", "분석 모드"),
        options={tr("Single dataset", "단일 자료"): "single",
                 tr("Multiple datasets", "여러 자료"): "multiple"},
        value="single", stylesheets=css,
    )
    self.folder = pn.widgets.TextInput(
        label=tr("Dataset folder (server-local)", "자료 폴더 (서버 로컬)"),
        value=default_source(),
        placeholder=tr("Dataset folder (server-local)", "자료 폴더 (서버 로컬)"),
        sizing_mode="stretch_width", stylesheets=css,
    )
    self.add_button = pn.widgets.Button(label=tr("Add folder", "폴더 추가"), stylesheets=css)
    self.add_button.on_click(self._add)
    # Browsing lists the analysis server's own disk; nothing is uploaded.
    # An empty file pattern lists no files, so only folders can be chosen.
    self.browser = pn.widgets.FileSelector(
        directory=browse_root(), only_files=False, show_hidden=False, file_pattern="",
        label=tr("Server-local dataset folders (one or more · not an upload)",
                 "서버 로컬 자료 폴더 (하나 이상 · 업로드 아님)"),
        sizing_mode="stretch_width", stylesheets=[*css, theme.SCROLL_X_CSS],
    )
    # Panel names the browser's path field after its ``directory`` parameter;
    # its list headings and hints are internal, so the notice explains them.
    self.browser._directory.name = tr("Directory", "폴더 경로")
    localize_file_selector(self.browser)
    roots = browse_roots()
    self.browse_root_select = pn.widgets.Select(
        label=tr("Browse root", "탐색 허용 루트"), options=roots,
        value=self.browser.root_directory if self.browser.root_directory in roots else roots[0],
        stylesheets=css,
    )
    self.browse_root_select.param.watch(self._on_browse_root, "value")
    self.browse_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    # FileSelector silently reverts a path outside its root; follow the
    # single-dataset browser: re-root at an existing folder, or say why not.
    self.browser._directory.param.watch(self._on_browse_path, "value")
    self.add_selected_button = pn.widgets.Button(
        label=tr("Add selected folders", "선택한 폴더 추가"), stylesheets=css,
    )
    self.add_selected_button.on_click(self._add_selected)
    self.folder_shortcuts = FolderShortcuts(self.browser, self._navigate_folder)
    self.add_current_button = pn.widgets.Button(
        label=tr("Add this folder", "현재 폴더 추가"), stylesheets=css,
    )
    self.add_current_button.on_click(
        lambda _event: self._start([self.browser.directory])
    )
    self._render_browse_notice()
    self.load_status = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
    #: Folders still waiting to be added; one loads at a time.
    self._queue = []
    #: The folder being loaded was cancelled, so its load is not added.
    self._load_cancelled = False
    #: Why folders of the current add were refused, shown together.
    self._errors = []
    self.selection = MembershipSelection()
    self.selection.param.watch(self._on_selection, "value")
    #: One checkbox per item, keyed by its stable id, in the order added.
    self.item_checks = {}
    self._syncing = False
    # Cohorts first; references (OCV, non-EC) in their own section, since
    # they carry no applied potential and are never compared as 0 V.
    self.cohort_rows = pn.Column(sizing_mode="stretch_width", stylesheets=css)
    self.reference_rows = pn.Column(sizing_mode="stretch_width", stylesheets=css)
    self.reference_heading = pn.pane.HTML('<h4 class="sers-heading">' + escape(tr(
        "References · OCV / non-EC · no applied potential",
        "참조 · OCV / 비전기화학 · 인가 전위 없음",
    )) + "</h4>", visible=False, sizing_mode="stretch_width", stylesheets=css)
    self.items_list = pn.Column(
        self.cohort_rows, self.reference_heading, self.reference_rows,
        sizing_mode="stretch_width", stylesheets=css,
    )
    self._no_items = pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
        "Add a dataset folder to list its cohorts and references.",
        "자료 폴더를 추가하면 코호트와 참조가 여기에 나옵니다.",
    )) + "</p>", sizing_mode="stretch_width", stylesheets=css)
    self.confirm_button = pn.widgets.Button(
        label=tr("Confirm comparison membership", "비교 구성 확정"),
        color="primary", stylesheets=css,
    )
    self.confirm_button.on_click(self._confirm)
    self.notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
    self.sif_exclusions = pn.Column(sizing_mode="stretch_width", stylesheets=css)
    self.members = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")


def selection_layout(self: ComparisonIntake, css: list[str]) -> pn.Column:
    return pn.Column(
        self.folder, self.add_button,
        pn.Card(
            pn.Column(
                self.browse_root_select, self.folder_shortcuts.layout,
                self.browser, self.browse_notice,
                theme.responsive_row(
                    self.add_current_button, self.add_selected_button, stylesheets=css,
                ),
                sizing_mode="stretch_width", stylesheets=css,
            ),
            title=tr("Browse server folders", "서버 폴더 찾아보기"), collapsed=True,
            sizing_mode="stretch_width", stylesheets=[*css, theme.SHRINK_CSS],
        ),
        self.load_status, self.notice, self.sif_exclusions,
        pn.pane.HTML('<h3 class="sers-heading">' + escape(tr(
            "Cohorts and references to compare", "비교할 코호트와 참조",
        )) + "</h3>", stylesheets=css),
        self._no_items, self.items_list, self.confirm_button, self.members,
        theme.wrapping_prose(tr(
            "Folder labels are unconfirmed metadata. References remain separate; "
            "no applied potential is assigned to OCV or non-EC records.",
            "폴더 표기는 미확인 메타데이터입니다. OCV·비전기화학 참조는 인가 전위 없이 별도로 유지합니다.",
        ), sizing_mode="stretch_width", stylesheets=css),
        sizing_mode="stretch_width", stylesheets=css,
    )


def add(self: ComparisonIntake, _event: Any = None) -> None:
    self._start([self.folder.value])
    if not self._errors:
        # Queued: clear the box so a second click cannot re-add the same folder.
        self.folder.value = ""


def add_selected(self: ComparisonIntake, _event: Any = None) -> None:
    chosen = [str(path) for path in self.browser.value]
    if not chosen:
        self._errors = [tr("Select one or more folders in the browser first.",
                           "먼저 브라우저에서 폴더를 하나 이상 선택하세요.")]
        self._show_errors()
        return
    self._start(chosen)


def on_browse_root(self: ComparisonIntake, event: Any) -> None:
    show_browse_root(self.browser, event.new)
    self._render_browse_notice()


def navigate_folder(self: ComparisonIntake, path: str) -> None:
    navigate_browse_folder(self.browse_root_select, self.browser, path)
    self._render_browse_notice()


def on_browse_path(self: ComparisonIntake, event: Any) -> None:
    """A typed existing folder outside the root becomes the browse root."""
    rerooted, error = apply_typed_browse_path(self.browse_root_select, self.browser, event.new)
    if error is not None:
        self._render_browse_notice(error)
    elif not rerooted:
        self._render_browse_notice()


def render_browse_notice(self: ComparisonIntake, reason: str | None = None) -> None:
    root = self.browser.root_directory
    add = self.add_selected_button.label
    field = self.browser._directory.name
    text = '<p class="sers-muted-note">' + escape(tr(
        f"Current browse root: {root}. Pick folders in the File Browser list, move "
        f"them to Selected files with the arrow button, then press '{add}'. For a "
        f"folder outside this root, type its path in the {field} field and press Enter.",
        f"현재 탐색 루트: {root}. 왼쪽 '폴더 목록'에서 폴더를 골라 화살표 버튼으로 "
        f"오른쪽 '선택한 폴더'에 옮긴 뒤 '{add}'를 누르세요. 이 루트 밖의 폴더는 "
        f"'{field}' 칸에 경로를 적고 Enter를 누르면 그 폴더로 이동합니다.",
    )) + "</p>"
    if reason:
        text = _error_html(reason) + text
    self.browse_notice.object = text
