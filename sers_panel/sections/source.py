"""Stage 1: the source form, discovery, and the raw record preview.

The form is submit-gated. Discovery runs on the submitted snapshot, never on
whatever the inputs hold at the moment the button is pressed, because the
search window and baseline choice are part of the analysis record.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import panel as pn

from .. import theme
from ..state import SessionState, SubmitForm

BASELINES = {"arPLS (기본)": "arpls", "Endpoint": "endpoint"}


def default_source() -> str:
    project = Path(__file__).resolve().parents[2]
    return os.environ.get("SERS_DATA_ROOT", str(project / "Data"))


class SourceSection:
    """Source path, search window, baseline, and the discovery action."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]

        self.form = SubmitForm(
            {
                "source": pn.widgets.TextInput(
                    label="ASC 파일 또는 폴더 경로", value=default_source(),
                    sizing_mode="stretch_width", stylesheets=css,
                ),
                "low": pn.widgets.FloatInput(
                    label="탐색 시작 (cm⁻¹)", value=2200.0, stylesheets=css),
                "high": pn.widgets.FloatInput(
                    label="탐색 끝 (cm⁻¹)", value=2280.0, stylesheets=css),
                "baseline": pn.widgets.Select(
                    label="배경 보정", options=BASELINES, value="arpls",
                    stylesheets=css),
                "endpoint_leveling": pn.widgets.Checkbox(
                    label="끝점 기반 선형 기울기 제거 (선택사항 · 강도 정규화 아님)",
                    value=False, stylesheets=css),
                "assessment_fit_attempts": pn.widgets.IntInput(
                    label="선별 시작점 수", value=2, start=1, step=1, stylesheets=css),
                "assessment_fit_maxfev": pn.widgets.IntInput(
                    label="선별 평가 한도", value=1200, start=1, step=1, stylesheets=css),
            },
            submit_label="설정 적용",
            stylesheets=css,
        )
        self.form.subscribe(self._sync)

        self.discover_button = pn.widgets.Button(
            label="1 · 자료 불러오기 / 후보 탐색", color="success",
            disabled=True, stylesheets=css,
            description="설정을 적용해야 활성화됩니다.",
        )
        self.discover_button.on_click(self._on_discover)

        self.record_select = pn.widgets.Select(
            label="원본 기록", options={}, stylesheets=css,
            sizing_mode="stretch_width",
        )
        self.record_select.param.watch(lambda _e: self.render_preview(), "value")
        self.preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.state.subscribe(self.render)
        self.render()

    # -- actions -------------------------------------------------------

    def _on_discover(self, _event: Any) -> None:
        settings = self.form.value
        if settings is None:
            return

        def action() -> None:
            self.state.workflow.configure(**settings)
            self.state.workflow.discover()

        self.state.execute(action, "자료 불러오기 · 후보 탐색")

    def _sync(self) -> None:
        self.render()

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        workflow = self.state.workflow
        self.discover_button.disabled = self.form.value is None or workflow.busy

        options = {
            f"{index + 1} · {os.path.basename(record.filepath)} · {record.spot_folder}": index
            for index, record in enumerate(workflow.records)
        }
        if options != self.record_select.options:
            self.record_select.options = options
            if self.record_select.value not in options.values():
                self.record_select.value = next(iter(options.values()), None)
        self.render_preview()

    def render_preview(self) -> None:
        workflow = self.state.workflow
        if workflow.busy:
            # A partial worker result is never rendered.
            self.preview.object = (
                '<p class="sers-muted-note">계산 중에는 원본 미리보기를 잠시 쉽니다.</p>'
            )
            return
        index = self.record_select.value
        records = workflow.records
        if index is None or not (0 <= index < len(records)):
            self.preview.object = ""
            return
        from sers_core.preview_views import raw_preview

        try:
            png = raw_preview(records[index], workflow.draft)
        except (ValueError, RuntimeError) as error:
            self.preview.object = f'<div class="sers-error" role="alert">{error}</div>'
            return
        import base64

        encoded = base64.b64encode(png).decode("ascii")
        self.preview.object = (
            f'<img src="data:image/png;base64,{encoded}" '
            'alt="원 스펙트럼과 후보 피크·선택 영역" style="width:100%;height:auto;">'
        )

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML('<h2 class="sers-heading">1 · 자료와 분석 범위</h2>',
                         stylesheets=css),
            *self.form.widgets.values(),
            self.form.submit_button,
            self.discover_button,
            pn.pane.HTML(
                '<p class="sers-muted-note">설정을 적용한 뒤 후보 탐색을 누르세요. '
                '폴더 아래 ASC 파일을 함께 불러옵니다.</p>', stylesheets=css),
            self.record_select,
            self.preview,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
