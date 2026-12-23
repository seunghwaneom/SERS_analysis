"""One-at-a-time admission queue, cancellation, and explicit SIF exclusion review."""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

import panel as pn

from sers_core.io import AdmissionResult, InputAdmissionError
from sers_core.ui_text import tr

from .. import theme
from .intake_items import _error_html, comparison_items, display_label

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def start(self: ComparisonIntake, paths: list[str]) -> None:
    """Queue folders; each passes the same checks, and one loads at a time."""
    if self.loader.busy or self.comparison.busy or self._queue or self._loading is not None:
        self._errors = [tr(
            "Finish the running operation before adding a folder.",
            "실행 중인 작업이 끝난 뒤 폴더를 추가하세요.",
        )]
        self._show_errors()
        return
    self._errors = []
    self._queue = list(paths)
    self._next()


def cancel_intake(self: ComparisonIntake) -> None:
    """Stop the folder being loaded and retire every folder still queued.

    Nothing of a cancelled add is admitted: the folder being loaded is not
    added even when its load finishes first, and the queue is dropped.
    """
    if not self.intake_busy:
        return
    dropped, self._queue = len(self._queue), []
    loading = self._loading
    self._load_cancelled = loading is not None
    if self.loader.busy:
        self.loader.workflow.cancel()
    self._errors.append(tr(
        f"Folder loading cancelled; {dropped} queued folders were not added.",
        f"폴더 불러오기를 취소했습니다. 대기 중이던 폴더 {dropped}개는 추가하지 않았습니다.",
    ) + ("" if loading is None else tr(
        f" The folder being loaded was not added: {loading}",
        f" 불러오던 폴더도 추가하지 않았습니다: {loading}",
    )))
    self._show_errors()
    self._notify()


def validated_folder(self: ComparisonIntake, text: str) -> Path:
    if not text.strip():
        raise ValueError(tr("Choose a dataset folder.", "데이터셋 폴더를 선택하세요."))
    folder = Path(text.strip()).expanduser().resolve(strict=True)
    if not folder.is_dir():
        raise ValueError(tr("Choose a folder containing ASC files.",
                            "ASC 파일이 들어 있는 폴더를 선택하세요."))
    for old in sorted(self.folders):
        if folder == old:
            raise ValueError(tr(
                f"This folder overlaps an already added dataset: it is the same folder ({old}). "
                "Nothing new was added.",
                f"이미 추가한 자료와 겹칩니다: 같은 폴더입니다 ({old}). 새로 추가한 항목은 없습니다.",
            ))
        if folder.is_relative_to(old):
            raise ValueError(tr(
                f"This folder overlaps an already added dataset: it is inside {old}, "
                "whose records are already listed.",
                f"이미 추가한 자료와 겹칩니다: {old} 안의 폴더이며, 그 기록은 이미 목록에 있습니다.",
            ))
        if old.is_relative_to(folder):
            raise ValueError(tr(
                f"This folder overlaps an already added dataset: it contains {old}. "
                "Add its other subfolders one by one instead.",
                f"이미 추가한 자료와 겹칩니다: {old}를 포함합니다. 나머지 하위 폴더를 하나씩 추가하세요.",
            ))
    return folder


def load_next(self: ComparisonIntake) -> None:
    """Start loading the next queued folder, or report once none is left."""
    while self._queue:
        text = self._queue.pop(0).strip()
        try:
            folder = self._validated_folder(text)
        except (OSError, ValueError, RuntimeError) as exc:
            self._errors.append(f"{text}: {exc}" if text else str(exc))
            continue
        self._loading = folder
        # A refused start publishes at once, and _loaded continues the queue.
        self.loader.execute(
            lambda folder=folder: self._load_folder(folder),
            tr("Load dataset folder", "자료 폴더 불러오기"),
        )
        self.loader.start_polling()
        return
    self._show_errors()
    self._notify()


def show_errors(self: ComparisonIntake) -> None:
    self.notice.object = "".join(_error_html(message) for message in self._errors)


def load_folder(self: ComparisonIntake, folder: Path) -> None:
    self.loader.workflow.configure(str(folder), 2200.0, 2280.0)
    self.loader.workflow.load_native_records()


def loaded(self: ComparisonIntake) -> None:
    if self.loader.busy or self._loading is None:
        self.render()
        return
    folder, self._loading = self._loading, None
    if self._load_cancelled:
        # cancel_intake already reported this folder as not added: nothing
        # its load published is admitted, and no second refusal is shown.
        self._load_cancelled = False
        self._next()
        return
    try:
        error = self.loader.notice or self.loader.workflow.error
        if error:
            raise ValueError(error)
        admission = self.loader.workflow.native_admission
        if admission is None or admission is self._admission:
            raise ValueError(tr(
                "The load finished without a new admission ledger.",
                "불러오기가 새 입수 원장 없이 끝났습니다.",
            ))
        self._admission = admission
        if admission.loaded and admission.skipped and all(
            entry.reason is not None and entry.reason.startswith("sif_missing_asc:")
            for entry in admission.skipped
        ):
            self._review_sif_exclusions(folder, admission)
        else:
            self._add_admission(folder, admission)
    except (ValueError, TypeError, KeyError, InputAdmissionError) as exc:
        self._errors.append(f"{folder}: {exc}")
    self._next()


def add_admission(
    self: ComparisonIntake, folder: Path, admission: AdmissionResult, *, acknowledged: bool = False,
) -> None:
    items = comparison_items(admission, acknowledged=acknowledged)
    for old in self.items.values():
        shared = set(old.entry.member_paths).intersection(
            path for item in items for path in item.entry.member_paths)
        if shared:
            raise ValueError(tr(
                f"{len(shared)} files are already in {display_label(old.entry)}; "
                "the folder was not added.",
                f"파일 {len(shared)}개가 이미 {display_label(old.entry)}에 있어 이 폴더는 "
                "추가하지 않았습니다.",
            ))
    self.items.update((item.item_id, item) for item in items)
    self.admissions.update((item.item_id, admission) for item in items)
    self.folders.add(folder)
    self._add_rows(items)
    self.selection.value = [*self.selection.value, *(item.item_id for item in items)]


def review_sif_exclusions(self: ComparisonIntake, folder: Path, admission: AdmissionResult) -> None:
    """Keep the excluded sources visible and require a folder-specific decision."""
    css = [theme.component_css()]
    message = pn.pane.HTML(
        '<p class="sers-muted-note">' + escape(tr(
            f"{folder}: {len(admission.loaded)} ASC files loaded; "
            f"{len(admission.skipped)} SIF files have no verified ASC correspondence. "
            "Review the exclusions below. Only the loaded ASC files will be analyzed; "
            "SIF files will not be converted or matched by guessed names.",
            f"{folder}: ASC {len(admission.loaded)}개를 불러왔으며 "
            f"SIF {len(admission.skipped)}개는 ASC와의 대응을 확인할 수 없습니다. "
            "아래 제외 내역을 확인하세요. 불러온 ASC만 분석하며 "
            "SIF는 변환하거나 이름을 추측해 연결하지 않습니다.",
        )) + "</p><ul>" + "".join(
            "<li><code>" + escape(entry.filepath) + "</code><br>"
            + escape(entry.reason or "") + "</li>" for entry in admission.skipped
        ) + "</ul>",
        sizing_mode="stretch_width", stylesheets=css,
    )
    accept = pn.widgets.Button(
        label=tr("Confirm exclusions; add ASC only", "제외 확인 후 ASC만 추가"),
        stylesheets=css,
    )

    def acknowledge(_event) -> None:
        if self.intake_busy or self.comparison.busy:
            return
        try:
            self._validated_folder(str(folder))
            self._add_admission(folder, admission, acknowledged=True)
        except (OSError, ValueError, TypeError, KeyError, InputAdmissionError) as exc:
            self._errors.append(f"{folder}: {exc}")
            self._show_errors()
            return
        accept.disabled = True
        accept.label = tr("ASC added; SIF excluded", "ASC 추가 완료 · SIF 제외")
        self._notify()

    accept.on_click(acknowledge)
    self.sif_exclusions.append(pn.Column(
        message, accept, sizing_mode="stretch_width", stylesheets=css,
    ))
