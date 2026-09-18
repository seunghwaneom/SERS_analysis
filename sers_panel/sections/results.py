"""Stages 4 and 5: the final run, the result gallery, and export.

The export gate is the notebook's triple: a result exists, it carries a plan,
and it no longer carries a draft. A draft still attached means the result was
superseded by a later edit and must not be written out.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import panel as pn

from .. import theme
from ..state import SessionState


def default_export_dir() -> str:
    project = Path(__file__).resolve().parents[2]
    return str(project / "output" / "panel-result")


class ResultSection:
    """Final analysis, gallery preview and the two export actions."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self._registry: Any = None
        css = [theme.component_css()]

        self.final_button = pn.widgets.Button(
            label="4 · 최종 분석 실행", color="success", disabled=True,
            stylesheets=css,
            description="선택한 모든 영역의 적격 모델을 확정해야 합니다.")
        self.final_button.on_click(lambda _e: self.state.execute(
            self.state.workflow.run_final, "최종 피팅 · 기울기 분석"))

        self.summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.region_select = pn.widgets.Select(label="결과 영역", options={},
                                               stylesheets=css)
        self.category_select = pn.widgets.Select(label="그림 종류", options={},
                                                 stylesheets=css)
        self.figure_select = pn.widgets.Select(label="그림", options={},
                                               sizing_mode="stretch_width",
                                               stylesheets=css)
        self.spot_select = pn.widgets.Select(label="Spot", options={}, stylesheets=css)
        self.voltage_select = pn.widgets.Select(label="전위", options={},
                                                stylesheets=css)
        for widget in (self.region_select, self.category_select):
            widget.param.watch(lambda _e: self._sync_gallery_options(), "value")
        for widget in (self.figure_select, self.spot_select, self.voltage_select):
            widget.param.watch(lambda _e: self.render_preview(), "value")

        self.preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.export_path = pn.widgets.TextInput(
            label="새 저장 폴더", value=default_export_dir(),
            sizing_mode="stretch_width", stylesheets=css)
        self.export_button = pn.widgets.Button(
            label="분석 결과 저장", disabled=True, stylesheets=css,
            description="최종 분석을 완료해야 활성화됩니다.")
        self.export_button.on_click(lambda _e: self.state.execute(
            lambda: self.state.workflow.export_result(self.export_path.value),
            "결과 저장"))
        self.publication_button = pn.widgets.Button(
            label="출판 패키지 저장", disabled=True, stylesheets=css,
            description="최종 분석을 완료해야 활성화됩니다.")
        self.publication_button.on_click(lambda _e: self.state.execute(
            lambda: self.state.workflow.export_publication(self.export_path.value),
            "출판 패키지 · 민감도 분석"))
        self.export_paths = pn.pane.HTML(sizing_mode="stretch_width",
                                         stylesheets=css)

        self.state.subscribe(self.render)
        self.render()

    # -- gates ---------------------------------------------------------

    def _export_blocked(self) -> bool:
        workflow = self.state.workflow
        result = workflow.result
        return (
            workflow.busy or result is None
            or result.plan is None or result.draft is not None
        )

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        workflow = self.state.workflow
        draft = workflow.draft
        ready = (
            draft is not None and bool(draft.selected_regions)
            and len(draft.partial_decisions) == len(draft.selected_regions)
        )
        self.final_button.disabled = workflow.busy or not ready

        self._refresh_registry()
        blocked = self._export_blocked()
        self.export_button.disabled = blocked
        self.publication_button.disabled = blocked

        paths = []
        if workflow.last_export:
            paths.append(str(workflow.last_export))
        if workflow.publication_package is not None:
            paths.append(str(workflow.publication_package.output_dir))
        self.export_paths.object = (
            "".join(f'<p class="sers-evidence">{path}</p>' for path in paths)
            if paths else ""
        )

    def _refresh_registry(self) -> None:
        from sers_core.gallery_rendering import AnalysisGalleryRegistry

        workflow = self.state.workflow
        result = workflow.result
        if result is not None and result.plan is not None and result.draft is None:
            package = workflow.publication_package
            self._registry = AnalysisGalleryRegistry(
                result,
                publication_context=package.context if package is not None else None,
            )
            fits = sum(len(region.fits) for region in result.region_results)
            self.summary.object = (
                f'<p class="sers-muted-note"><b>최종 결과:</b> '
                f"{len(result.raw_records)}개 스펙트럼 · {fits}개 피팅</p>"
            )
        else:
            self._registry = None
            self.summary.object = (
                '<p class="sers-muted-note">최종 분석을 완료하면 피팅·잔차·'
                '전위별 변화·출판 검토 그림이 표시됩니다.</p>'
            )
        self._sync_gallery_options()

    def _sync_gallery_options(self) -> None:
        from sers_core.gallery_rendering import GALLERY_CATEGORIES

        registry = self._registry
        if registry is None:
            for widget in (self.region_select, self.category_select,
                           self.figure_select, self.spot_select,
                           self.voltage_select):
                widget.options = {}
                widget.value = None
            self.render_preview()
            return

        regions = {label: key for key, label in registry.region_labels.items()}
        if regions != self.region_select.options:
            self.region_select.options = regions
            if self.region_select.value not in regions.values():
                self.region_select.value = next(iter(regions.values()), None)

        categories = {label: key for key, label in GALLERY_CATEGORIES}
        if categories != self.category_select.options:
            self.category_select.options = categories
            if self.category_select.value not in categories.values():
                self.category_select.value = next(iter(categories.values()), None)

        region = self.region_select.value
        if region:
            figures = {
                label: name
                for name, label in registry.choices(self.category_select.value, region)
            }
            self.figure_select.options = figures
            if self.figure_select.value not in figures.values():
                self.figure_select.value = next(iter(figures.values()), None)
            self.spot_select.options = {
                "전체 spot": None,
                **{spot: spot for spot in registry.spots(region)},
            }
            self.voltage_select.options = {
                "전체 전위": None,
                **{f"{value:g} V": value
                   for value in registry.voltages(region, self.spot_select.value)},
            }
        self.render_preview()

    def render_preview(self) -> None:
        from sers_core.gallery_rendering import GallerySelection
        from sers_core.preview_views import gallery_preview

        if self.state.workflow.busy:
            self.preview.object = (
                '<p class="sers-muted-note">계산 중에는 결과 그림 미리보기를 '
                '잠시 쉽니다.</p>'
            )
            return
        registry = self._registry
        if registry is None or not self.region_select.value or not self.figure_select.value:
            self.preview.object = ""
            return
        try:
            selection = GallerySelection(
                self.region_select.value, self.category_select.value,
                self.figure_select.value, self.spot_select.value,
                self.voltage_select.value,
            )
            png, caption = gallery_preview(registry, selection)
        except (ValueError, RuntimeError) as error:
            self.preview.object = f'<div class="sers-error" role="alert">{error}</div>'
            return
        encoded = base64.b64encode(png).decode("ascii")
        self.preview.object = (
            f'<img src="data:image/png;base64,{encoded}" '
            'alt="선택한 분석 결과 그림" style="width:100%;height:auto;">'
            f'<p class="sers-muted-note">{caption}</p>'
        )

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML('<h2 class="sers-heading">4 · 최종 분석</h2>',
                         stylesheets=css),
            self.final_button,
            pn.pane.HTML(
                '<p class="sers-muted-note">선택한 모든 영역의 적격 모델을 '
                '확정해야 실행할 수 있습니다.</p>', stylesheets=css),
            pn.pane.HTML('<h2 class="sers-heading">5 · 결과와 출판 검토</h2>',
                         stylesheets=css),
            self.summary,
            pn.pane.HTML(
                '<p class="sers-muted-note">기울기는 선택한 전위 구간의 경험적 '
                '결과입니다. 조건부 피팅 오차, 독립 실험 재현성, 분석 선택의 '
                '민감도를 구분해 해석하세요.</p>', stylesheets=css),
            pn.Row(self.region_select, self.category_select, stylesheets=css),
            pn.Row(self.figure_select, self.spot_select, self.voltage_select,
                   stylesheets=css),
            self.preview,
            self.export_path,
            pn.pane.HTML(
                '<p class="sers-muted-note">각 내보내기에는 새 폴더 이름을 '
                '지정하세요. 출판 패키지는 민감도 재피팅을 포함하여 시간이 더 '
                '걸릴 수 있습니다.</p>', stylesheets=css),
            pn.Row(self.export_button, self.publication_button, stylesheets=css),
            self.export_paths,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
