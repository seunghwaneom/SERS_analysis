"""Save a single fit in step 4; compare saved result packages from step 1."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path

import panel as pn

from sers_core.ui_text import tr
from .. import theme
from ..folder_preferences import default_folder
from ..saved_fit_state import SavedFitLibrary


def default_fit_folder() -> str:
    root = Path(default_folder()) / "output" / "fitted-results"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return str(root / ("fit-" + stamp))


class SavedFitsSection:
    def __init__(self, state, comparison) -> None:
        self.state = state
        if not hasattr(state, "saved_fit_library"):
            state.saved_fit_library = SavedFitLibrary(state, comparison)
        self.library = state.saved_fit_library
        self.open_comparison = lambda: None
        css = [theme.component_css()]
        self.save_path = pn.widgets.TextInput(
            label=tr("Single-fit save folder", "단일 피팅 결과 저장 폴더"),
            value=default_fit_folder(), sizing_mode="stretch_width", stylesheets=css,
        )
        self.save_button = pn.widgets.Button(
            label=tr("Save fitted data", "피팅 데이터 저장"), color="primary", stylesheets=css,
            description=tr(
                "Available after the single fit finishes.",
                "단일 피팅 완료 후 저장할 수 있습니다.",
            ),
        )
        self.save_status = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.load_paths = pn.widgets.TextAreaInput(
            label=tr("Saved result folders (one per line)", "저장 데이터 폴더 (한 줄에 하나)"),
            value="\n".join(self.library.paths), height=100, sizing_mode="stretch_width", stylesheets=css,
        )
        self.load_button = pn.widgets.Button(
            label=tr("Compare saved data", "저장 데이터 비교"), color="primary", stylesheets=css,
            description=tr(
                "Wait for the current run to finish.",
                "실행 중인 작업이 끝난 뒤 불러오세요.",
            ),
        )
        # Keep submit actions bound to the visible edit, including pasted text
        # whose blur/change event has not arrived before the button click.
        for widget in (self.save_path, self.load_paths):
            widget.param.watch(lambda event: setattr(event.obj, "value", event.new), "value_input")
        self.load_status = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self._save_layout = pn.Card(
            pn.pane.Markdown(tr(
                "Keep fitted data for later plots and comparisons. Model decisions, curves, "
                "uncertainties and warnings are retained. This saves a plot archive; figure review "
                "and publication approvals remain in step 6.",
                "피팅 결과를 보관해 나중에 플롯을 다시 그리거나 다른 결과와 비교합니다. "
                "모델 결정·곡선·불확도·경고를 함께 저장합니다. 그림 검토와 보고서 승인은 6단계에서 진행합니다.",
            )), self.save_path, self.save_button, self.save_status,
            title=tr("Save fitted data for later", "나중에 쓸 피팅 데이터 저장"),
            collapsed=False, sizing_mode="stretch_width", stylesheets=css,
        )
        self._load_layout = pn.Card(
            pn.pane.Markdown(tr(
                "Paste saved result folders below, one per line. Single fits and multi-dataset "
                "comparison folders can be mixed. All saved datasets open together without "
                "reading ASC files or fitting again; original windows, references and warnings remain.",
                "저장 데이터 폴더를 한 줄씩 넣으세요. 단일 피팅 저장본과 여러 데이터셋 비교 저장본을 "
                "함께 넣을 수 있습니다. 저장본 안의 데이터셋을 한 화면에서 선택해 비교하며, 원본 ASC를 "
                "다시 읽거나 재피팅하지 않습니다. 기존 피팅 영역·참조·경고는 유지합니다.",
            )), self.load_paths, self.load_button, self.load_status,
            title=tr("Replot / compare saved data", "저장 데이터로 다시 그리기·비교"),
            collapsed=False, sizing_mode="stretch_width", stylesheets=css,
        )
        self.save_button.on_click(self._save)
        self.load_button.on_click(self._load)
        state.subscribe(self.render)
        comparison.subscribe(self.render)
        self.render()

    def save_layout(self):
        return self._save_layout

    def load_layout(self):
        return self._load_layout

    def _save(self, _event=None) -> None:
        path = self.save_path.value

        def action():
            self.library.save(path)
            paths = tuple(line.strip() for line in self.load_paths.value.splitlines() if line.strip())
            self.load_paths.value = "\n".join(dict.fromkeys((*paths, self.library.last_saved)))
            self.save_path.value = default_fit_folder()

        self.state.execute(action, tr("Save fitted data", "피팅 데이터 저장"), background=False, defer=True)

    def _load(self, _event=None) -> None:
        paths = tuple(
            cleaned
            for line in self.load_paths.value.splitlines()
            if (cleaned := line.strip().strip('"').strip("'"))
        )

        def action():
            self.library.compare(paths)
            self.open_comparison()

        self.state.execute(action, tr("Compare saved data", "저장 데이터 비교"), background=False, defer=True)

    def render(self) -> None:
        result = self.state.workflow.result
        self.save_button.disabled = bool(
            self.state.busy or result is None or result.plan is None or result.draft is not None
        )
        self.load_button.disabled = self.state.busy or self.library.comparison.busy
        self.save_status.object = (
            '<p role="status">' + escape(tr(
                f"Saved: {self.library.last_saved}", f"저장 완료: {self.library.last_saved}",
            )) + "</p>" if self.library.last_saved else
            '<p class="sers-muted-note">' + escape(tr(
                "Ready to save this fitted result.", "현재 피팅 결과를 저장할 수 있습니다.",
            )) + "</p>" if not self.save_button.disabled else
            '<p class="sers-muted-note">' + escape(tr(
                "Available after the single fit finishes.", "단일 피팅 완료 후 저장할 수 있습니다.",
            )) + "</p>"
        )
        self.load_status.object = (
            '<p role="status">' + escape(tr(
                f"{len(self.library.paths)} saved folder(s). Compare saved data opens the plots in step 5.",
                f"저장 폴더 {len(self.library.paths)}개. ‘저장 데이터 비교’를 누르면 5단계에서 플롯이 열립니다.",
            )) + "</p>" if self.library.paths else ""
        )
