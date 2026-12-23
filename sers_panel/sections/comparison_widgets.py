"""Comparison result panes and controls in their initial, unpopulated state."""

from __future__ import annotations

from html import escape
from typing import Any

import panel as pn

from sers_core.ui_text import tr

from .. import theme
from ..widgets import AccessibleCheckbox
from .comparison_responsive import FIGURE_TABS_WRAP_CSS, OVERVIEW_KEY_CSS
from .folder_gallery import FolderPlotGallery


class ComparisonWidgets:
    """Build the independent groups of controls before attaching their watchers."""

    def _build_result_widgets(self, css: list[str]) -> None:
        #: Independence statement and shown / not-shown / reference counts.
        self.summary = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.cohort_table = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.references = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        #: One row per literal molecule; the per-item audit stays folded below it.
        self.window_summary = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.window_note = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.full_record = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.drafts = pn.Column(sizing_mode="stretch_width")
        self.window_details = pn.Card(
            self.window_note,
            title=tr("Details · window per item: exact bounds, participants, excluded items",
                     "상세 · 항목별 창: 정확한 경계, 참여 항목, 제외 항목"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.record_card = pn.Card(
            self.full_record, self.drafts,
            title=tr("Full record · original windows, source bindings, draft files",
                     "전체 기록 · 원래 창, 원본 연결, 초안 파일"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.metal = pn.widgets.Select(label=tr("Metal folder group", "금속 폴더 그룹"), options=[])
        self.molecule = pn.widgets.Select(
            label=tr("Literal molecule for side by side", "나란히 보기 분자 (파일명 표기)"), options=[])
        self.view_controls = pn.Column(
            self.metal,
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "The metal folder group selects every figure. C slopes, Model-centre slopes, "
                "and Mean shape show all molecules of that group; Side by side shows "
                "the one molecule chosen inside its tab. View choices change only what is displayed, "
                "never the confirmed cohorts or any molecule's common window.",
                "금속 폴더 그룹은 모든 그림에 적용됩니다. C 기울기·모델 중심 기울기·평균 "
                "스펙트럼 모양은 그 그룹의 모든 분자를 보여 주고, 나란히 보기는 그 탭 안에서 고른 분자 "
                "하나를 보여 줍니다. 보기 선택은 표시만 바꾸며 확정된 코호트나 분자별 공통 창은 바꾸지 "
                "않습니다.",
            )) + "</p>", stylesheets=css, sizing_mode="stretch_width"),
            sizing_mode="stretch_width",
        )
        self.figure_columns = [pn.Column(sizing_mode="stretch_width") for _ in range(4)]
        # The molecule choice sits inside the one figure tab it selects.
        side_by_side = pn.Column(
            self.molecule,
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Selects the molecule for this side-by-side figure only; the other figure tabs show "
                "all molecules of the metal folder group.",
                "이 나란히 보기 그림의 분자만 고릅니다. 다른 그림 탭은 금속 폴더 그룹의 모든 분자를 "
                "보여 줍니다.",
            )) + "</p>", stylesheets=css, sizing_mode="stretch_width"),
            self.figure_columns[3], sizing_mode="stretch_width",
        )
        self.figure_tabs = pn.Tabs(
            *zip((
                tr("C slopes (region-window C)", "C 기울기 (영역 창 C)"),
                tr("Model-centre slopes (fitted centres)", "모델 중심 기울기 (피팅 중심)"),
                tr("Mean shape", "평균 스펙트럼 모양"),
                tr("Side by side · one molecule", "실험별 나란히 · 분자 하나"),
            ), (*self.figure_columns[:3], side_by_side)), dynamic=True, sizing_mode="stretch_width",
            stylesheets=[FIGURE_TABS_WRAP_CSS],
        )
        #: The full single-analysis plots, one folder at a time, from this session's run.
        self.folder_gallery = FolderPlotGallery(css)
        self.named_peak_shifts = pn.Column(sizing_mode="stretch_width")
        self._named_peak_key: tuple[Any, ...] | None = None
        self.named_peak_card = pn.Card(
            self.named_peak_shifts,
            title=tr("Named peaks · all regions and folders",
                     "이름 붙인 피크 · 모든 Region과 폴더"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.folder_plots = pn.Card(
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Choose one folder to browse its own single-analysis figures: fits, residuals, "
                "change with potential and evidence. Each folder is drawn alone, never pooled.",
                "폴더 하나를 골라 그 폴더의 단일 분석 그림(피팅·잔차·전위별 변화·근거)을 봅니다. "
                "폴더마다 따로 그리며 합치지 않습니다.",
            )) + "</p>", stylesheets=css, sizing_mode="stretch_width"),
            self.folder_gallery.layout(),
            title=tr("Single-folder analysis plots · one folder at a time",
                     "폴더별 단일 분석 전체 플롯 · 한 번에 한 폴더"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )

    def _build_overview_widgets(self, css: list[str]) -> None:
        #: The N-dataset overview: every requested dataset and reference together,
        #: all literal metal folder groups at once. Its choices change the display only.
        self.dataset_note = pn.pane.HTML(
            '<p class="sers-muted-note"><b>' + escape(tr("Datasets shown", "표시할 자료")) + "</b> · "
            + escape(tr(
                "every requested dataset is listed; clearing all draws none. A hidden dataset keeps "
                "its marker and peak choice. Voltage colours stay fixed in 50 mV steps; "
                "potential axes share the full measured comparison range.",
                "요청한 모든 자료를 나열합니다. 모두 해제하면 아무것도 그리지 않습니다. 숨긴 자료도 "
                "표식·피크 선택을 유지합니다. 전압 색상은 50 mV 간격으로 고정하며, "
                "전압축은 전체 비교 자료의 측정 범위를 공유합니다.",
            )) + "</p>", stylesheets=css, sizing_mode="stretch_width",
        )
        self.dataset_checks = pn.widgets.CheckBoxGroup(
            options={}, value=[], inline=False, sizing_mode="stretch_width", stylesheets=css)
        self.dataset_positions: dict[str, pn.widgets.Select] = {}
        self.dataset_order_controls = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        self.dataset_order_note = theme.wrapping_prose(tr(
            "Choose each dataset's display position (1 = first). Other positions adjust automatically. "
            "The overview, additional plots and their downloads follow this order. Hidden datasets keep "
            "their position; dataset IDs, colours and peak choices stay fixed.",
            "데이터셋별 표시 순번을 선택하세요(1 = 맨 앞). 다른 자료의 순번은 자동으로 조정됩니다. "
            "개요·추가 비교 플롯과 다운로드에 적용됩니다. 숨긴 자료의 순번과 자료 ID·색상·피크 선택은 유지됩니다.",
        ), stylesheets=css)
        self.show_spots = AccessibleCheckbox(
            label=tr("Show per-SPOT detail", "SPOT 상세 보기"), value=False,
            css_classes=["sers-overview-spot-toggle"], stylesheets=css)
        self.spot_state = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.dataset_key = pn.pane.HTML(
            stylesheets=[*css, OVERVIEW_KEY_CSS], sizing_mode="stretch_width")
        self.overview_notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.reference_note = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.reference_checks = pn.widgets.CheckBoxGroup(
            options={}, value=[], inline=False, sizing_mode="stretch_width", stylesheets=css)
        #: Explicit local correspondence; None is unpaired, never an inferred match.
        self.peak_selects: dict[str, pn.widgets.Select] = {}
        self.extra_peak_checks: dict[str, pn.widgets.CheckBoxGroup] = {}
        # Retain the legacy display state for live-session restoration only.
        # Relative plots now resolve each selected dataset/peak's own 0 V mean.
        self.baseline_select = pn.widgets.Select(
            label=tr("Shared Au 0 mV spectral baseline", "공통 Au 0 mV 스펙트럼 기준"),
            options={tr("Select an Au cohort / Region / peak", "Au 코호트 / Region / 피크 선택"): None},
            value=None, visible=False, sizing_mode="stretch_width", stylesheets=css,
            css_classes=["sers-overview-baseline-select"],
        )
        self.peak_controls = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        self.peak_card = pn.Card(
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Each choice is local to its own dataset: a Peak number never matches a component of "
                "another dataset. Select a Region and peak for every comparison member, "
                "within one metal or across Au/Ag. Check additional peaks from any Region below "
                "to view them together. Each peak keeps its own curve and statistics. "
                "Shape shows each selected Region once. An unselected "
                "member stays unpaired; no chemical match is inferred. Relative values subtract "
                "each dataset/peak's own measured 0 V mean. Missing 0 V baselines are reported.",
                "각 선택은 자기 자료 안에서만 뜻이 있습니다. Peak 번호는 다른 자료의 성분과 같지 않습니다. "
                "같은 금속 또는 Au/Ag 사이의 비교 대상을 Region과 피크로 직접 고릅니다. "
                "아래에서 다른 Region의 피크도 추가로 체크해 함께 표시할 수 있습니다. 각 피크의 곡선과 통계는 "
                "별도로 유지하며, 모양은 선택한 각 Region을 한 번씩 표시합니다. 미선택 자료는 미대응으로 남으며 화학적 대응을 "
                "추정하지 않습니다. 상대값은 각 자료·피크의 실측 0V 평균을 빼서 0으로 맞춥니다. "
                "0V 기준값이 없으면 계산할 수 없는 이유를 표시합니다.",
            )) + "</p>", stylesheets=css, sizing_mode="stretch_width"),
            self.peak_controls, self.baseline_select,
            title=tr("Region / peak correspondence", "Region / 피크 대응"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.overview_controls = pn.Column(
            pn.pane.HTML(
                '<h3 class="sers-heading">' + escape(tr("Dataset comparison overview", "자료 비교 개요"))
                + '</h3><p class="sers-muted-note">' + escape(tr(
                    "All datasets and all metal folder groups together. The choices below change "
                    "only what is displayed: nothing is refitted, reloaded or saved.",
                    "모든 자료와 모든 금속 폴더 그룹을 함께 봅니다. 아래 선택은 표시만 바꾸며 다시 "
                    "피팅하거나 다시 읽거나 저장하지 않습니다.",
                )) + "</p>", stylesheets=css, sizing_mode="stretch_width"),
            self.dataset_note, self.dataset_checks, self.dataset_order_note, self.dataset_order_controls,
            self.show_spots, self.spot_state,
            self.dataset_key, self.overview_notice, self.reference_note, self.reference_checks,
            self.peak_card, sizing_mode="stretch_width", stylesheets=css, visible=False,
        )
        self.overview = pn.Column(sizing_mode="stretch_width", stylesheets=css)

    def _build_response_widgets(self, css: list[str]) -> None:
        self.response_choice = pn.widgets.Select(
            label=tr("Additional comparison plot", "추가 비교 플롯"),
            options={
                tr("Full spectrum · background removed, per-potential means", "전체 개형 · 배경 제거 후 전압별 평균, Au/Ag 각각"): "shape_full",
                tr("Full spectrum · background removed, overall mean", "전체 평균 개형 · 배경 제거, Au/Ag 각각"): "shape_full_mean",
                tr("Shape · fitted only", "Shape · 피팅 곡선만"): "shape_fitted",
                tr("Shape map · wavenumber × potential", "Shape 컬러맵 · 파수 × 전압"): "shape_map",
                tr("Shape stacking · compact offsets", "Shape stacking · 촘촘한 간격"): "shape_stacking",
                tr("Response and SPOT slopes", "파수 응답 · SPOT 기울기"): "response_precision",
                tr("Response and SPOT slopes · common potential range", "파수 응답 · SPOT 기울기 · 공통 전압 범위"): "response_precision_common_range",
                tr("Relative force constant · κ(V), own 0 V", "전위별 상대 힘상수 · κ(V), 자체 0 V 기준"): "relative_force_constant",
                tr("Relative force constant rate · dκ/dV, Au/Ag and molecules", "상대 힘상수 변화율 · dκ/dV, Au/Ag·분자 비교"): "relative_force_constant_rate",
                tr("Absolute overlay · all potentials + OLS", "절댓값 겹쳐보기 · 전체 전압 + OLS"): "response_absolute_full_overlay",
                tr("Absolute overlay · common potentials + OLS", "절댓값 겹쳐보기 · 공통 전압 + OLS"): "response_absolute_common_overlay",
                tr("Relative overlay · all potentials + OLS", "상대값 겹쳐보기 · 전체 전압 + OLS"): "response_full_overlay",
                tr("Relative overlay · common potentials + OLS", "상대값 겹쳐보기 · 공통 전압 + OLS"): "response_common_overlay",
                tr("Au / Ag OLS slope ± SPOT SD", "Au/Ag OLS 기울기 ± SPOT SD"): "slope_spot_sd",
                tr("Slope SD vs. Mean Position SD", "Slope SD vs. Mean Position SD · 재현성 비교"): "slope_position_sd",
                tr("First differences · measured intervals", "1차 차분 · 전체 측정 간격"): "first_difference_native",
                tr("First differences · common endpoints", "1차 차분 · 공통 전압 간격"): "first_difference_common",
                tr("Difference spread · measured intervals", "차분 산포 · 전체 측정 간격"): "difference_spread_native",
                tr("Difference spread · common endpoints", "차분 산포 · 공통 전압 간격"): "difference_spread_common",
            }, value="shape_map", sizing_mode="stretch_width", stylesheets=css,
        )
        self.response_plot = pn.Column(sizing_mode="stretch_width", stylesheets=css)
