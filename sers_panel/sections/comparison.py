"""Comparison run and results presentation over published, independent cohort evidence."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import weakref
from dataclasses import replace
from datetime import datetime
from html import escape
from math import isfinite
from pathlib import Path
from typing import Any, Callable

import panel as pn
import param

from sers_core.comparison_plotting import (
    build_dataset_comparison_figure,
    build_dataset_comparison_panel,
    build_shape_figure,
    build_side_by_side_figure,
    build_slope_figure,
    canonical_comparison_peak,
    comparison_peak_aliases,
    comparison_peak_options,
    overview_styles,
)
from sers_core.display_formatting import format_measurement, format_millivolt, format_wavenumber
from sers_core.comparison_response_plotting import RESPONSE_OVERLAYS, build_comparison_response_panel
from sers_core import multicohort
from sers_core.multicohort_types import ComparisonRequest, metal_group
from sers_core.plotting import MATPLOTLIB_LOCK
from sers_core.ui_text import tr

from .. import theme
from ..folder_preferences import default_folder
from ..comparison_state import ComparisonState
from ..cn_local_view import CNLocalCorrectionView
from ..display import comparison_progress_lines
from ..plot_cache import LatestPlot, PlotCache
from ..state import SubmitForm
from ..widgets import AccessibleCheckbox
from .comparison_intake import display_label
from .folder_gallery import FolderPlotGallery


FIGURE_TABS_WRAP_CSS = f"""
@media (max-width: {theme.NARROW_BREAKPOINT_PX - 1}px) {{
  :host(.bk-above) .bk-headers-wrapper {{
    flex-wrap: wrap;
    overflow-x: hidden;
    min-width: 0;
    max-width: 100%;
  }}
  .bk-tab {{
    white-space: normal;
    overflow-wrap: anywhere;
    min-width: 0;
    max-width: 100%;
    box-sizing: border-box;
  }}
}}
"""

OVERVIEW_DPI = 200
OVERVIEW_HEIGHT_IN = 4.5
OVERVIEW_PROFILE_WIDTHS = (300, 342, 388, 442, 502, 572, 652, 742, 844, 962)
OVERVIEW_TICK_PT = 10.8
OVERVIEW_CAPTION = "brief"
OVERVIEW_GRID_CSS = """
.sers-overview-grid {
  display:grid;
  grid-template-columns:repeat(auto-fit, minmax(min(440px, 100%), 1fr));
  gap:16px;
}
.sers-overview-card {
  overflow-wrap:anywhere;
  container: sers-overview-card / inline-size;
}
.sers-overview-images > img { display:block; width:100%; height:auto; max-width:100%; }
.sers-overview-card:first-child { grid-column:1 / -1; }
@media (width > 1060px) {
  .sers-overview-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); }
}
"""


class ResponsiveOverview(pn.reactive.ReactiveHTML):
    """Report actual card-width bins, so the server draws only displayed profiles."""

    content = param.ClassSelector(class_=pn.pane.HTML)
    widths = param.Dict(default={}, precedence=-1)
    _rename = {"widths": None}
    _template = '<div id="host" style="width:100%">${content}</div>'

    def __init__(self, object: str = "", **params: Any) -> None:
        # Literal ReactiveHTML strings strip image sources and layout attributes.
        # Use the HTML pane for our generated markup, as the other previews do.
        content = pn.pane.HTML(object, margin=0, sizing_mode="stretch_width",
                               stylesheets=params.get("stylesheets", []))
        super().__init__(content=content, **params)
        self.on_event("host", "overview-widths", self._widths_changed)

    def _init_params(self) -> dict[str, Any]:
        params = super()._init_params()
        # Live view imports create a new ReactiveHTML DataModel class each time.
        # PATCH-DOC cannot register that class in an already open browser. This
        # component needs only DOM events, so reuse Panel's empty data schema,
        # which is registered when Panel loads, before any browser connects.
        params["data"] = pn.reactive.ReactiveHTML._data_model(name=self.name)
        return params

    def _widths_changed(self, event: Any) -> None:
        self.widths = event.data["detail"]

    @property
    def object(self) -> str:
        return self.content.object

    @object.setter
    def object(self, value: str) -> None:
        self.content.object = value

    _scripts = {
        "render": """
            state.observer?.disconnect();
            clearTimeout(state.timer);
            state.widths = {};
            const profiles = PROFILE_WIDTHS;
            state.measure = () => {
                const widths = {};
                const root = host.firstElementChild?.shadowRoot;
                for (const card of root?.querySelectorAll('[data-overview-panel]') ?? []) {
                    const width = card.getBoundingClientRect().width;
                    if (width <= 0) continue;
                    widths[card.dataset.overviewPanel] = profiles.reduce(
                        (chosen, lower) => width >= lower ? lower : chosen, profiles[0]);
                }
                if (Object.keys(widths).length &&
                    JSON.stringify(widths) !== JSON.stringify(state.widths)) {
                    state.widths = widths;
                    host.dispatchEvent(new CustomEvent('overview-widths', {detail: widths}));
                }
            };
            state.schedule = () => {
                clearTimeout(state.timer);
                state.timer = setTimeout(state.measure, 120);
            };
            state.observer = new ResizeObserver(state.schedule);
            state.observer.observe(host);
            state.schedule();
        """.replace("PROFILE_WIDTHS", str(list(OVERVIEW_PROFILE_WIDTHS))),
        "after_layout": "if (state.schedule) state.schedule();",
        "remove": "state.observer?.disconnect(); clearTimeout(state.timer);",
    }

OVERVIEW_KEY_CSS = """
.sers-key { container: sers-dataset-key / inline-size; }
.sers-key table { width:100%; table-layout:fixed; border-collapse:collapse; }
.sers-key th, .sers-key td {
  text-align:left; vertical-align:top; padding:2px 6px 2px 0;
}
.sers-key__d, .sers-key__marker { width:4.5em; white-space:nowrap; }
.sers-key__metal, .sers-key__date, .sers-key__state { width:6.5em; white-space:nowrap; }
.sers-key__molecule { overflow-wrap:anywhere; }
@container sers-dataset-key (max-width: 559px) {
  .sers-key table, .sers-key tbody { display:block; }
  .sers-key thead {
    position:absolute; width:1px; height:1px; overflow:hidden;
    clip-path:inset(50%); white-space:nowrap;
  }
  .sers-key tbody tr {
    display:grid; grid-template-columns:auto auto minmax(0,1fr) auto;
    column-gap:8px; padding:4px 0; border-bottom:1px solid var(--sers-border);
  }
  .sers-key td { display:block; width:auto; }
  .sers-key__date { grid-column:1 / 3; }
  .sers-key__state { grid-column:3 / 5; }
  .sers-key td::before { content:attr(data-label) ": "; opacity:.75; }
  .sers-key .sers-key__d::before, .sers-key .sers-key__marker::before { content:none; }
}
"""


def default_output_folder(now: datetime | None = None) -> str:
    """A comparison folder under the default data folder that does not exist yet."""
    base = Path(default_folder()) / "output" / "comparisons"
    stem = "comparison-" + (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    folder, suffix = base / stem, 1
    while folder.exists():
        suffix += 1
        folder = base / f"{stem}-{suffix}"
    return str(folder)


def _display_names(*requests: ComparisonRequest | None) -> dict[str, str]:
    """Readable labels by item id; an id no request names shows as itself."""
    names: dict[str, str] = {}
    for request in requests:
        if request is not None:
            names.update((entry.cohort_id, display_label(entry)) for entry in request.cohorts)
            names.update((entry.reference_id, display_label(entry)) for entry in request.references)
    return names


def _named_cell(text: str, ids: str) -> str:
    """A table cell showing a readable label, with the raw ids kept in its title."""
    return '<td title="' + escape(ids, quote=True) + '">' + escape(text) + "</td>"


def _window_reason(code: str) -> str:
    """A readable phrase for a stored C/A window reason code; unknown codes stay as is."""
    texts = {
        "unmatched_multiple_regions": tr(
            "a cohort of this molecule has more than one fitting region; C/A needs exactly "
            "one per cohort",
            "이 분자의 코호트 중 피팅 영역이 2개 이상인 것이 있습니다. C/A는 코호트마다 영역이 "
            "정확히 1개여야 합니다"),
        "empty_intersection": tr("the cohorts' fitting regions do not overlap",
                                 "코호트들의 피팅 영역이 겹치지 않습니다"),
        "no_selected_region": tr("no fitting region selected", "선택한 피팅 영역이 없습니다"),
    }
    return texts.get(code, code)


class ComparisonSection:
    """No fitting, selection policy, or numerical validation lives in the view."""

    def __init__(
        self, state: ComparisonState, *,
        request_builder: Callable[[], ComparisonRequest] | None = None,
        blocked_reason: Callable[[], str | None] | None = None,
        model_reviews: Any = None,
        current_plan_digests: Callable[[], dict[str, str | None]] | None = None,
    ) -> None:
        self.state = state
        self.request_builder = request_builder
        self.blocked_reason = blocked_reason
        #: Current reviewed plan digest by cohort id; None or absent when unresolved.
        self.current_plan_digests = current_plan_digests
        #: The started run's request and its cohorts' plan digests, by cohort id.
        self._run_digests: tuple[ComparisonRequest, dict[str, str | None]] | None = None
        css = [theme.component_css()]
        self.output = pn.widgets.TextInput(
            label=tr("New comparison output folder", "새 비교 저장 폴더"),
            value=default_output_folder(), sizing_mode="stretch_width", stylesheets=css,
        )
        # Live view patches retain the running engine, which may predate this option.
        self._worker_count = getattr(multicohort, "comparison_worker_count", None)
        self.workers = pn.widgets.Select(
            label=tr("Concurrent fitting datasets", "동시 피팅 데이터셋 수"),
            options={
                tr("Automatic (up to 4)", "자동 (최대 4개)"): 0,
                tr("1 (sequential)", "1개 (순차 실행)"): 1,
                "2": 2, "4": 4, "8": 8,
            },
            value=0, visible=self._worker_count is not None,
            sizing_mode="stretch_width", stylesheets=css,
        )
        #: The folder of the started run, until that run has finished.
        self._run_output: str | None = None
        self.form = SubmitForm(
            {"output": self.output, "workers": self.workers},
            submit_label=tr("Fit reviewed cohorts independently", "검토한 코호트 독립 피팅"),
            on_submit=self._run, stylesheets=css,
        )
        self.cancel_button = pn.widgets.Button(
            label=tr("Cancel comparison", "비교 취소"), stylesheets=css,
        )
        self.cancel_button.on_click(lambda _event: state.cancel())
        self.load_path = pn.widgets.TextInput(
            label=tr("Saved comparison folder", "저장된 비교 폴더"),
            placeholder=tr("Saved comparison folder", "저장된 비교 폴더"),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.load_button = pn.widgets.Button(
            label=tr("Load saved comparison", "저장된 비교 불러오기"), stylesheets=css,
        )
        self.load_button.on_click(self._load)
        self.notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.stale_banner = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.saved_banner = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.run_reason = theme.wrapping_prose(sizing_mode="stretch_width", stylesheets=css)
        self._css = css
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
        self.cn_local = CNLocalCorrectionView(is_active=lambda owner=weakref.ref(self):
            (section := owner()) is not None and section.render in section.state._subscribers)
        self.response_card = pn.Card(
            self.response_choice, self.response_plot,
            title=tr("Shape, stacking and potential response", "Shape · stacking · 전압 응답 비교"),
            collapsed=False, visible=False, sizing_mode="stretch_width", stylesheets=css,
        )
        self._response_key = None
        self._plot_jobs: dict[str, LatestPlot] = {}
        self._pending_plots: dict[str, Any] = {}
        self._plot_targets: dict[str, Any] = {}
        self._response_cache = PlotCache()
        self._overview_cache = PlotCache()
        self._plot_source: tuple[Any, dict[str, Any]] | None = None
        self.overview_picture = ResponsiveOverview(
            sizing_mode="stretch_width", stylesheets=[*css, OVERVIEW_GRID_CSS])
        self.overview_picture.param.watch(self._overview_selection_changed, "widths")
        self.response_choice.param.watch(self._response_selection_changed, "value")
        self._overview_key: tuple[Any, ...] | str | None = None
        #: The comparison whose display choices the controls currently hold.
        self._overview_identity: tuple[Any, ...] | None = None
        self._overview_labels: dict[str, str] = {}
        self._peak_signature: tuple[Any, ...] | None = None
        #: The per-metal figures and their controls, folded after the overview.
        self.detail_card = pn.Card(
            self.view_controls, self.figure_tabs,
            title=tr("Detailed comparison · one metal folder group at a time",
                     "상세 비교 · 한 번에 금속 폴더 그룹 하나"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self._figure_key: tuple[Any, ...] | None = None
        self._rendering = False
        self.folder_plots.param.watch(self._folder_fold_changed, "collapsed")
        self.detail_card.param.watch(self._folder_fold_changed, "collapsed")
        self.named_peak_card.param.watch(self._folder_fold_changed, "collapsed")
        self.metal.param.watch(self._selection_changed, "value")
        self.molecule.param.watch(self._selection_changed, "value")
        self.figure_tabs.param.watch(self._selection_changed, "active")
        self.dataset_checks.param.watch(self._overview_selection_changed, "value")
        self.reference_checks.param.watch(self._overview_selection_changed, "value")
        self.show_spots.param.watch(self._overview_selection_changed, "value")
        self.baseline_select.param.watch(self._overview_selection_changed, "value")
        self._run_layout = pn.Column(
            pn.pane.HTML('<h3 class="sers-heading">'
                         + escape(tr("Per-cohort model decisions", "코호트별 모델 확정")) + "</h3>",
                         stylesheets=css),
            model_reviews if model_reviews is not None else pn.Column(),
            theme.wrapping_prose(tr(
                "Applied cohorts require confirmed model decisions. Standalone references use the "
                "existing unambiguous automatic policy; unresolved references remain unavailable.",
                "인가 전위 코호트는 모델 확정이 필요합니다. 독립 참조는 기존의 명확한 자동 정책을 "
                "사용하며 미해결 참조는 비교값을 제공하지 않습니다.",
            ), sizing_mode="stretch_width", stylesheets=css),
            self.output, self.workers,
            theme.wrapping_prose(tr(
                "Fit datasets in separate processes. Automatic uses up to 4, limited by "
                "the available CPUs and number of datasets. More workers use more memory.",
                "데이터셋을 별도 프로세스에서 동시에 피팅합니다. 자동은 CPU와 데이터셋 수에 "
                "맞춰 최대 4개를 실행합니다. 동시 실행 수가 많을수록 메모리를 더 사용합니다.",
            ) if self._worker_count is not None else tr(
                "This server keeps its existing fitting settings. Save results and restart "
                "the server to change concurrent fitting settings.",
                "현재 서버의 기존 피팅 설정을 유지합니다. 동시 피팅 설정을 변경하려면 "
                "결과를 저장한 뒤 서버를 다시 실행하세요.",
            ), sizing_mode="stretch_width", stylesheets=css),
            self.form.submit_button, self.run_reason, self.cancel_button,
            sizing_mode="stretch_width", stylesheets=css,
        )
        # Comparison first: summary, the overview's display choices and figure,
        # then the folded per-metal views, tables, common windows, the folded
        # full record and, last, the folded single-folder plots.
        self._results_layout = pn.Column(
            self.saved_banner, self.stale_banner, self.notice, self.summary,
            self.overview_controls, self.overview, self.response_card,
            self.cn_local.card,
            self.detail_card, self.named_peak_card,
            self.cohort_table, self.references,
            self.window_summary, self.window_details, self.record_card,
            self.folder_plots,
            sizing_mode="stretch_width", stylesheets=css,
        )
        # Single-dataset mode and replay show every part in one tab; the
        # multi-dataset console moves them into steps 1, 4 and 5 instead.
        self._layout = pn.Column(
            self.load_path, self.load_button, self._run_layout, self._results_layout,
            sizing_mode="stretch_width", stylesheets=css,
        )
        state.subscribe(self.render)
        self.render()

    def _run(self, submitted: dict[str, Any]) -> None:
        try:
            if not submitted["output"].strip():
                raise ValueError("Choose a new output folder.")
            if self.request_builder is None:
                raise ValueError("Select and review comparison cohorts in steps 1-3.")
            request = self.request_builder()
            if self._worker_count is not None:
                request = replace(request, workers=self._worker_count(
                    len(request.cohorts), submitted["workers"],
                ))
            self.state.run(request, submitted["output"])
            self._run_output = submitted["output"].strip()
            self._run_digests = (request, {entry.cohort_id: entry.plan_sha256 for entry in request.cohorts})
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.state.notice = str(exc)
            # Every view of this state, a console header included, shows it.
            self.state._notify()

    def _load(self, _event: Any = None) -> None:
        try:
            self.state.load(self.load_path.value)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.state.notice = str(exc)
            self.state._notify()

    def _changed_cohorts(self) -> list[str]:
        """Labels of run cohorts whose current reviewed plan differs from the run's."""
        if self._run_digests is None or self.current_plan_digests is None:
            return []
        request, recorded = self._run_digests
        if self.state.request is not request:
            # A saved load (or no run from this view) is never marked stale.
            return []
        current = self.current_plan_digests()
        return [display_label(entry) for entry in request.cohorts
                if current.get(entry.cohort_id) != recorded[entry.cohort_id]]

    @property
    def results_stale(self) -> bool:
        """Shown run results predate a step 2-4 change to a cohort's reviewed plan."""
        return bool(self._changed_cohorts())

    def _selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._render_figure()

    def render(self) -> None:
        if self._run_output is not None and not self.state.busy:
            # A run that published a result owns its folder; the next run needs a
            # new one. A refused or failed run keeps the analyst's path and notice.
            current = self.output.value.strip()
            if self.state.stored is not None and (
                    current == self._run_output or (current and Path(current).exists())):
                self.output.value = default_output_folder()
            self._run_output = None
        self._rendering = True
        try:
            reason = self.blocked_reason() if self.blocked_reason is not None else (
                None if self.request_builder is not None else
                tr("Select and review comparison cohorts in steps 1-3.",
                   "1~3단계에서 비교 코호트를 선택하고 검토하세요.")
            )
            running = tr(
                f"Running comparison · up to {self.state.request.workers} datasets at once",
                f"비교 실행 중 · 최대 {self.state.request.workers}개 데이터셋 동시 피팅",
            ) if self.state.busy and self.state.request is not None else ""
            running_html = '<p role="status">' + escape(running) + "</p>" if running else ""
            progress = comparison_progress_lines(self.state.workflow.snapshot, self.state.request)
            if progress:
                running_html += "<p>" + "<br>".join(escape(line) for line in progress) + "</p>"
            self.run_reason.object = theme.prose_html(reason or "") + running_html
            changed = ", ".join(self._changed_cohorts())
            self.stale_banner.object = (
                '<div class="sers-error" role="alert">' + escape(tr(
                    f"These results are from before a change in step 2-4 (cohorts: {changed}). "
                    "Fit the reviewed cohorts again to update them.",
                    f"이 결과는 2~4단계 변경 이전의 결과입니다 (코호트: {changed}). "
                    "검토한 코호트를 다시 피팅해 갱신하세요.",
                )) + "</div>" if changed else ""
            )
            root = self.state.root
            self.saved_banner.object = (
                '<p class="sers-muted-note" role="status"><b>' + escape(tr(
                    "Saved comparison · read-only.", "저장된 비교 · 읽기 전용.",
                )) + "</b> " + escape(tr(
                    f"Shows the cohorts, model decisions and common windows recorded in {root}. "
                    "Nothing here refits or reloads spectra; to change anything, set up a new "
                    "comparison in steps 1-4.",
                    f"{root}에 기록된 코호트·모델 결정·공통 창을 보여 줍니다. 여기서는 다시 피팅하거나 "
                    "스펙트럼을 다시 읽지 않습니다. 바꾸려면 1~4단계에서 새 비교를 구성하세요.",
                )) + "</p>"
                if self.state.saved and self.state.stored is not None and root is not None else ""
            )
            saved_fits = getattr(self.state, "saved_fit_paths", ())
            if self.state.saved and self.state.stored is not None and root is None and saved_fits:
                dataset_count = len(self.state.stored.request.cohorts)
                self.saved_banner.object = '<p class="sers-muted-note" role="status">' + escape(tr(
                    f"Comparing {dataset_count} datasets from {len(saved_fits)} saved folders. "
                    "Original curves, fitting windows, references and warnings are retained; "
                    "no spectra are reloaded or refitted.",
                    f"저장 폴더 {len(saved_fits)}개의 데이터셋 {dataset_count}개를 비교합니다. "
                    "원래 곡선·피팅 영역·참조·경고를 유지하며 원본 스펙트럼을 다시 읽거나 재피팅하지 않습니다.",
                )) + "</p><ol>" + "".join("<li>" + escape(str(path)) + "</li>" for path in saved_fits) + "</ol>"
            self.form.submit_button.disabled = self.state.busy or reason is not None
            self.workers.disabled = self.state.busy
            self.cancel_button.disabled = not self.state.busy
            self.load_button.disabled = self.state.busy
            self.notice.object = (
                '<div class="sers-error" role="alert">' + escape(self.state.notice) + "</div>"
                if self.state.notice else
                running_html
            )
            request, stored = self.state.request, self.state.stored
            counts = ""
            if stored is not None:
                shown = sum(entry.cohort_id in stored.cohorts for entry in stored.request.cohorts)
                not_shown = len(stored.request.cohorts) - shown
                reference_rows = sum(len(rows) for rows in stored.references.values())
                counts = (
                    '<ul class="sers-facts" aria-label="'
                    + escape(tr("Comparison counts", "비교 개수"), quote=True)
                    + f'" data-shown="{shown}" data-not-shown="{not_shown}" '
                    f'data-reference-rows="{reference_rows}">' + "".join(
                        f'<li class="sers-fact"><span class="sers-fact__value">{value}</span> '
                        + escape(label) + "</li>" for value, label in (
                            (shown, tr("cohorts with results shown", "결과를 표시하는 코호트")),
                            (not_shown, tr("cohorts without results (reason in the table)",
                                           "결과가 없는 코호트 (이유는 표에)")),
                            (reference_rows, tr("reference rows, no applied potential",
                                                "참조 기록, 인가 전위 없음")),
                        )
                    ) + "</ul>"
                )
            self.summary.object = (
                '<h3 class="sers-heading">' + escape(tr("Comparison summary", "비교 요약")) + "</h3><p><b>"
                + escape(tr("Independent analysis per cohort · no pooled estimate across cohorts",
                            "코호트별 독립 분석 · 코호트 간 통합 추정 없음"))
                + "</b></p>" + counts + '<p class="sers-muted-note">' + escape(tr(
                    "Descriptive comparison only. No pooling across SPOTs, cohorts, metals or molecules. "
                    "Metal from folder name, unconfirmed. References have no applied potential. "
                    "Current-cohort review and publication approvals remain separate.",
                    "기술적 비교 전용입니다. SPOT·코호트·금속·분자 간 통합 추정은 하지 않습니다. "
                    "금속은 폴더명이며 미확인입니다. 참조에는 인가 전위가 없습니다. "
                    "현재 코호트 검토·출판 승인은 별개입니다.",
                )) + "</p>"
            )
            entries = () if request is None else request.cohorts
            names = _display_names(request, stored.request if stored else None)
            statuses = {s.item_id: s for s in self.state.statuses}
            rows = []
            for entry in entries:
                status = statuses.get(entry.cohort_id)
                projection = stored.cohorts.get(entry.cohort_id) if stored else None
                spots = len({s.spot_id for r in projection.regions for s in r.spots}) if projection else None
                rows.append(
                    '<tr data-cohort-id="' + escape(entry.cohort_id, quote=True) + '">'
                    + _named_cell(display_label(entry), entry.cohort_id)
                    + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                        entry.molecule, entry.date,
                        f"{metal_group(entry.metal_folder_label)} "
                        f"({tr('folder name, unconfirmed', '폴더명, 미확인')})",
                        len(entry.member_paths), spots if spots is not None else tr("unavailable", "없음"),
                        entry.plan_source, status.state if status else "pending",
                        "; ".join(status.reasons) if status else "",
                    )) + "</tr>"
                )
            self.cohort_table.object = (
                '<h3 class="sers-heading">' + escape(tr("Cohort states and counts", "코호트 상태와 개수")) + "</h3>"
                + '<div style="overflow-x:auto"><table><thead><tr>'
                + "".join("<th>" + escape(label) + "</th>" for label in (
                    tr("Cohort", "코호트"), tr("Molecule", "분자"), tr("Date", "날짜"),
                    tr("Metal", "금속"), tr("Members", "파일 수"), tr("SPOTs", "SPOT 수"),
                    tr("Plan", "계획"), tr("State", "상태"), tr("Reason", "이유"),
                )) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
                if entries else "<p>" + tr("Select datasets in step 1 or load a saved comparison.",
                                         "1단계에서 자료를 선택하거나 저장된 비교를 불러오세요.") + "</p>"
            )
            draft_widgets = []
            if self.state.root is not None:
                for status in self.state.statuses:
                    if status.state != "needs_analyst_decision":
                        continue
                    draft = self.state.root / "cohorts" / hashlib.sha256(
                        status.item_id.encode("utf-8")).hexdigest() / "draft.json"
                    if draft.is_file():
                        draft_widgets.extend((
                            theme.wrapping_str(str(draft), sizing_mode="stretch_width"),
                            pn.widgets.FileDownload(
                                callback=lambda path=draft: io.BytesIO(Path(path).read_bytes()),
                                filename="draft.json",
                                label=tr(f"Download draft: {names.get(status.item_id, status.item_id)}",
                                         f"초안 내려받기: {names.get(status.item_id, status.item_id)}"),
                            ),
                        ))
            self.drafts.objects = draft_widgets
            ref_rows = []
            if stored:
                for owner, references in stored.references.items():
                    for row in references:
                        reasons = tuple(dict.fromkeys(
                            reason for reason in (row.reason, row.a_rel_reason) if reason is not None
                        ))
                        ref_rows.append(
                            '<li data-reference-kind="' + escape(row.kind, quote=True)
                            + '" title="' + escape(owner, quote=True) + '">'
                            + escape(f"{names.get(owner, owner)} | {row.spot_id} | {row.label} | "
                                     "no applied potential")
                            + (" | " + escape("; ".join(reasons)) if reasons else "")
                            + "</li>"
                        )
            self.references.object = (
                '<h3 class="sers-heading">'
                + escape(tr("Reference strip (no potential axis)", "참조 (전위 축 없음)")) + "</h3>" + (
                    "<ul>" + "".join(ref_rows) + "</ul>" if ref_rows else
                    '<p data-reference-rows="0">' + escape(tr("No reference data.", "참조 자료 없음.")) + "</p>"
                )
            )
            self.window_note.object = self.window_summary.object = self.full_record.object = ""
            if stored:
                audit_rows = []
                audits_by_molecule: dict[tuple[str, str], list[Any]] = {}
                source_items = getattr(stored, "source_items", {})
                for item_id, audit in stored.comparison_windows.items():
                    source = source_items.get(item_id, ("", ""))[0]
                    # Only displayed IDs change. The full original audit below
                    # remains bound to its source package, including its hashes.
                    ids = {old: key for key, (package, old) in source_items.items() if package == source}
                    audit = {**audit,
                             "contributors": tuple(ids.get(old, old) for old in audit["contributors"]),
                             "excluded_items": tuple({**item, "item_id": ids.get(item["item_id"], item["item_id"])}
                                                     for item in audit["excluded_items"])}
                    audits_by_molecule.setdefault((source, audit["molecule"]), []).append(audit)
                    bounds = audit["common_bounds_cm1"]
                    reason = audit["unavailable_reason"]
                    attributes = (
                        f' data-common-lower="{bounds[0]}" data-common-upper="{bounds[1]}"'
                        if bounds is not None else
                        ' data-unavailable-reason="' + escape(str(reason), quote=True) + '"'
                    )
                    excluded = audit["excluded_items"]
                    exclusions = "; ".join(
                        f'{names.get(item["item_id"], item["item_id"])}: {item["state"]} ({item["reason"]})'
                        for item in excluded
                    )
                    contributors = audit["contributors"]
                    audit_rows.append(
                        '<tr data-window-item-id="' + escape(item_id, quote=True) + '"' + attributes + ">"
                        + _named_cell(names.get(item_id, item_id), item_id)
                        + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                            audit["molecule"],
                            tr(f"{bounds[0]} to {bounds[1]} cm-1", f"{bounds[0]} ~ {bounds[1]} cm-1")
                            if bounds is not None else tr(f"unavailable: {reason}", f"없음: {reason}"),
                        ))
                        + _named_cell(", ".join(str(names.get(item, item)) for item in contributors),
                                      ", ".join(str(item) for item in contributors))
                        + _named_cell(exclusions or tr("none", "없음"),
                                      "; ".join(item["item_id"] for item in excluded))
                        + "</tr>"
                    )
                legacy = "<p>" + escape(tr(
                    "Legacy cohort-selected windows; no shared-window audit.",
                    "이전 형식의 코호트별 선택 창이며 공통 창 감사 기록이 없습니다.",
                )) + "</p>"
                # Exact bounds, raw ids and exclusion details stay in this folded audit.
                self.window_note.object = (
                    '<div data-window-policy="' + escape(stored.window_policy, quote=True) + '">' + (
                        '<div style="overflow-x:auto"><table><thead><tr>'
                        + "".join("<th>" + escape(heading) + "</th>" for heading in (
                            tr("Item", "항목"), tr("Literal molecule", "파일명 분자 표기"),
                            tr("Actual common bounds", "실제 공통 경계"), tr("Participants", "참여 항목"),
                            tr("Excluded items", "제외 항목"),
                        )) + "</tr></thead><tbody>" + "".join(audit_rows) + "</tbody></table></div>"
                        if audit_rows else legacy
                    ) + "</div>"
                )
                # Saved packages retain separate groups and original common windows.
                molecule_rows = []
                for (source, molecule), audits in audits_by_molecule.items():
                    windows = list(dict.fromkeys(
                        tuple(audit["common_bounds_cm1"]) for audit in audits
                        if audit["common_bounds_cm1"] is not None
                    ))
                    participants = list(dict.fromkeys(item for audit in audits for item in audit["contributors"]))
                    left_out = {item["item_id"]: str(item["reason"])
                                for audit in audits for item in audit["excluded_items"]}
                    unavailable = list(dict.fromkeys(
                        str(audit["unavailable_reason"]) for audit in audits
                        if audit["unavailable_reason"] is not None
                    ))
                    limits = []
                    if left_out:
                        why = ", ".join(dict.fromkeys(_window_reason(code) for code in left_out.values()))
                        limits.append(tr(f"{len(left_out)} excluded ({why})", f"{len(left_out)}개 제외 ({why})"))
                    if unavailable:
                        limits.append(tr("C/A unavailable: " + ", ".join(map(_window_reason, unavailable)),
                                         "C/A 없음: " + ", ".join(map(_window_reason, unavailable))))
                    molecule_rows.append(
                        '<tr data-molecule="' + escape(molecule, quote=True)
                        + f'" data-participant-count="{len(participants)}"'
                        + f' data-excluded-count="{len(left_out)}">'
                        + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                            f"{molecule} ({Path(source).name})" if source else molecule,
                            "; ".join(tr(f"{lower} to {upper} cm-1", f"{lower} ~ {upper} cm-1")
                                      for lower, upper in windows) or tr("unavailable", "없음"),
                            len(participants),
                            "; ".join(limits) or tr("none", "없음"),
                        )) + "</tr>"
                    )
                policy, conflicts = stored.window_policy, len(stored.window_conflicts)
                self.window_summary.object = (
                    '<h3 class="sers-heading">'
                    + escape(tr("Common windows and exclusions", "공통 창과 제외 항목")) + "</h3><p>"
                    + escape(tr(
                        f"C/A window policy: {policy}. Relative A: replicate-first. "
                        "Components: rank of median fitted centre; all components retained.",
                        f"C/A 창 정책: {policy}. 상대 A: 반복 측정을 먼저 평균. "
                        "성분: 피팅 중심 중앙값 순위, 모든 성분 유지.",
                    )) + "</p>" + ("<p>" + escape(tr(
                        "Common windows below belong to each original saved package; no new common window was calculated.",
                        "아래 공통 창은 각 원래 저장본의 기록입니다. 저장본 사이의 공통 창을 새로 계산하지 않았습니다.",
                    )) + "</p>" if source_items and stored.comparison_windows else "") + (
                        '<div style="overflow-x:auto"><table><thead><tr>'
                        + "".join("<th>" + escape(heading) + "</th>" for heading in (
                            tr("Molecule", "분자"), tr("Applied common window", "적용 공통 창"),
                            tr("Participating items", "참여 항목 수"), tr("Limitation", "제한 사항"),
                        )) + "</tr></thead><tbody>" + "".join(molecule_rows) + "</tbody></table></div>"
                        if molecule_rows else legacy
                    ) + ("<p>" + escape(tr(
                            f"{conflicts} items have unequal stored windows for their molecule; "
                            "their C/A comparison is withheld.",
                            f"{conflicts}개 항목은 같은 분자의 저장 창이 서로 달라 C/A 비교를 보류합니다.",
                        )) + "</p>" if conflicts else "")
                )
                self.full_record.object = (
                    "<p>" + escape(tr("Original windows, source bindings and unavailable reasons",
                                      "원래 창, 원본 연결, 사용 불가 이유")) + '</p><pre class="sers-evidence">'
                    + escape(str(dict(stored.comparison_windows)) + "\n" + str(dict(stored.window_conflicts))
                             + ("\n" + str(dict(source_items)) if source_items else ""))
                    + "</pre>"
                )
            metals = list(dict.fromkeys(
                [e.metal_group for e in entries]
                + ([metal_group(r.metal_folder_label) for r in request.references] if request else [])
            ))
            self.metal.options = metals
            if self.metal.value not in metals:
                self.metal.value = metals[0] if metals else None
            molecules = list(dict.fromkeys(e.molecule for e in entries))
            self.molecule.options = molecules
            if self.molecule.value not in molecules:
                self.molecule.value = molecules[0] if molecules else None
            plot_labels = {
                entry.cohort_id: f"{Path(entry.source_dir).name} · {entry.molecule} · "
                f"{entry.metal_folder_label or 'unknown'} · {entry.date}"
                for entry in (self.state.request.cohorts if self.state.request else ())
            }
            duplicates = list(plot_labels.values())
            plot_labels = {
                key: f"{label} [{key}]" if duplicates.count(label) > 1 else label
                for key, label in plot_labels.items()
            }
            self.folder_gallery.update(
                self.state.folder_results, plot_labels, saved=self.state.saved, busy=self.state.busy,
                finished=self.state.stored is not None, defer_preview=self.folder_plots.collapsed)
            self._render_named_peak_shifts(self.state.folder_results, plot_labels)
            self._sync_overview_controls(plot_labels)
        finally:
            self._rendering = False
        self._render_overview()
        self._render_figure()

    def _folder_fold_changed(self, event: Any) -> None:
        if not event.new and not self._rendering:
            self.render()

    def _overview_selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._rendering = True
            try:
                self._sync_extra_peak_choices()
            finally:
                self._rendering = False
            self._render_overview()

    def _dataset_order(self) -> tuple[str, ...]:
        """Display positions belong to stable cohort IDs, including hidden datasets."""
        stored = self.state.stored
        if stored is None:
            return ()
        default = {entry.cohort_id: index for index, entry in enumerate(stored.request.cohorts, 1)}
        return tuple(sorted(default, key=lambda key: (
            self.dataset_positions[key].value if key in self.dataset_positions else default[key],
            default[key],
        )))

    def _dataset_position_changed(self, cohort_id: str, event: Any) -> None:
        if self._rendering:
            return
        # Reconstruct the order before this edit, then insert the selected dataset.
        order = sorted(self.dataset_positions, key=lambda key: (
            event.old if key == cohort_id else self.dataset_positions[key].value))
        order.remove(cohort_id)
        order.insert(event.new - 1, cohort_id)
        self._rendering = True
        try:
            for position, key in enumerate(order, 1):
                self.dataset_positions[key].value = position
        finally:
            self._rendering = False
        self._render_overview()

    def _sync_extra_peak_choices(self) -> None:
        """Additional choices retain explicit local keys across all stored Regions."""
        if self.state.stored is None:
            return
        options = comparison_peak_options(self.state.stored, self.state.folder_results)
        for cohort_id, checks in self.extra_peak_checks.items():
            primary = self.peak_selects[cohort_id].value
            choices = {label: key for key, label in options.get(cohort_id, ())
                       if primary is not None and key != primary}
            retained = dict.fromkeys(canonical_comparison_peak(self.state.folder_results.get(cohort_id), key)
                                     for key in checks.value)
            kept = [key for key in retained
                    if primary is not None and key != primary]
            for key in kept:
                if key not in choices.values():
                    choices[tr("Unavailable stored selection", "사용할 수 없는 저장된 선택")
                            + f" ({len(choices) + 1})"] = key
            checks.label = tr("Additional peaks · all Regions", "함께 볼 추가 피크 · 모든 Region")
            checks.options = choices
            checks.value = kept
            checks.visible = bool(choices)

    def _selected_overview_peaks(self) -> dict[str, Any]:
        selected = {}
        for cohort_id, control in self.peak_selects.items():
            primary = control.value
            if primary is None:
                continue
            checks = self.extra_peak_checks.get(cohort_id)
            extras = tuple(key for key in checks.options.values()
                           if key in checks.value and key != primary) if checks else ()
            selected[cohort_id] = (primary, *extras) if extras else primary
        return selected

    def _response_series_label(self, row: dict[str, Any]) -> str:
        cohort_id = row["cohort"]
        label = self._overview_labels.get(cohort_id, cohort_id)
        if self.state.stored is not None and row.get("selected_peak") is not None:
            options = comparison_peak_options(self.state.stored, self.state.folder_results)
            peak = dict(options.get(cohort_id, ())).get(row["selected_peak"], "Unavailable peak")
            label += " · " + peak
        return label

    def _response_selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._render_response()

    def _defer_plot(self, lane, key, build, publish, target) -> bool:
        """Keep live click handlers free of Matplotlib work and lock waits."""
        document = pn.state.curdoc
        if document is None or document.session_context is None:
            return False
        if lane not in self._plot_jobs:
            owner = weakref.ref(self)

            def is_active():
                section = owner()
                return section is not None and section.render in section.state._subscribers

            self._plot_jobs[lane] = LatestPlot(document, is_active)
        if lane not in self._pending_plots:
            target.objects = [pn.pane.HTML(
                '<p role="status" aria-live="polite" data-plot-pending="1">'
                + escape(tr("Updating plot… The previous plot stays visible until ready. "
                            "You can keep changing selections.",
                            "그림 갱신 중에는 이전 그림이 표시됩니다. 다른 항목을 계속 선택할 수 있습니다.")) + "</p>",
                stylesheets=self._css,
            ), *target.objects]
        target.loading = True
        self._pending_plots[lane] = key
        self._plot_targets[lane] = target

        def failed(exc):
            self._pending_plots.pop(lane, None)
            self._plot_targets.pop(lane, None)
            target.loading = False
            target.objects = [pn.pane.HTML(
                '<p role="alert">' + escape(tr("Plot could not be updated: ", "그림 갱신 실패: ")
                                            + str(exc)) + "</p>", stylesheets=self._css,
            )]

        self._plot_jobs[lane].request(key, build, publish, failed)
        return True

    def _finish_plot(self, lane):
        self._pending_plots.pop(lane, None)
        target = self._plot_targets.pop(lane, None)
        if target is not None:
            target.loading = False
        if lane in self._plot_jobs:
            self._plot_jobs[lane].invalidate()

    def _render_response(self, ready=None) -> None:
        stored = self.state.stored
        self.response_card.visible = stored is not None
        if stored is None:
            self._finish_plot("response")
            self._finish_plot("overview")
            self.response_plot.objects = []
            self._response_key = None
            self._response_cache.clear()
            self._overview_cache.clear()
            self._plot_source = None
            return
        results = self.state.folder_results
        previous = self._plot_source
        if (previous is None or previous[0] is not stored or previous[1].keys() != results.keys()
                or any(previous[1][key] is not result for key, result in results.items())):
            self._response_cache.clear()
            self._overview_cache.clear()
            self._plot_source = (stored, dict(results))
        selected = self._selected_overview_peaks()
        visible = tuple(entry.cohort_id for entry in stored.request.cohorts
                        if entry.cohort_id in self.dataset_checks.value)
        baseline = self.baseline_select.value or (None, None)
        panel = self.response_choice.value
        order = self._dataset_order()
        key = (id(stored), tuple((k, id(v)) for k, v in sorted(results.items())), panel,
               tuple(comparison_peak_options(stored, results).items()),
               tuple(sorted(selected.items())), visible, baseline, self.show_spots.value,
               self.folder_gallery.voltage_domain, tuple(sorted(self._overview_labels.items())),
               tr("en", "ko"), OVERVIEW_DPI, order)
        if key == self._response_key:
            return
        kwargs = dict(selected_peaks=selected, visible_cohort_ids=visible,
                      baseline_cohort_id=baseline[0], baseline_peak=baseline[1],
                      show_spots=self.show_spots.value, voltage_domain=self.folder_gallery.voltage_domain)
        if order != tuple(entry.cohort_id for entry in stored.request.cohorts):
            kwargs["cohort_order"] = order
        cached = self._response_cache.get(key)
        if ready is not None and ready[0] == key:
            cached = ready[1]
        if cached is None:
            def build():
                images = []
                with MATPLOTLIB_LOCK:
                    for width in (3.75, 11.0):
                        figure, ledger = build_comparison_response_panel(
                            stored, results, panel, width_in=width, **kwargs)
                        display_width_px = round(figure.get_figwidth() * 120)
                        image = io.BytesIO()
                        try:
                            figure.savefig(image, format="png", dpi=OVERVIEW_DPI)
                        finally:
                            figure.clear()
                        images.append(image.getvalue())
                return images, ledger, display_width_px

            if self._defer_plot("response", key, build,
                                lambda value: self._render_response((key, value)), self.response_plot):
                self._response_key = None
                return
            cached = build()
        self._finish_plot("response")
        self._response_cache.put(key, cached, sum(map(len, cached[0])))
        images, ledger, display_width_px = cached
        encoded = [base64.b64encode(data).decode("ascii") for data in images]
        plot_title = next(label for label, value in self.response_choice.options.items() if value == panel)
        image_style = "width:100%;height:auto"
        if panel in ("shape_stacking", "relative_force_constant"):
            image_style += f";max-width:{display_width_px}px;display:block;margin:0 auto"
        picture = pn.pane.HTML(
            f'<picture data-response-panel="{escape(panel, quote=True)}">'
            f'<source media="(max-width: 650px)" srcset="data:image/png;base64,{encoded[0]}">'
            f'<img style="{image_style}" src="data:image/png;base64,{encoded[1]}" '
            f'alt="{escape(plot_title, quote=True)}"></picture>',
            sizing_mode="stretch_width", stylesheets=self._css,
        )
        download = pn.widgets.FileDownload(
            callback=lambda: io.BytesIO(images[1]), filename=f"comparison-{panel}.png", embed=True,
            label=tr("Download this plot", "이 플롯 내려받기"), stylesheets=self._css,
        )
        notes = tr(
            "Dots show means; error bars show sample SD across SPOTs. Repeats are averaged within "
            "each SPOT and potential. Differences pair the same SPOT at measured endpoints. "
            "Common endpoints are shared by every displayed dataset; no interpolation. "
            "Slopes are descriptive OLS of stored centres, not calibrated Stark coefficients. "
            "Shape uses one min-max scale across all observed/fitted potentials per dataset and Region. "
            "The shape map uses continuous intensity colours and adjacent potential cells within each dataset's "
            "measured range on a shared axis spanning all compared measurements. Ticks are spaced at "
            "50 mV when measurements include 50 mV steps, otherwise at 100 mV. "
            "Voltage colours are fixed from −1000 to +1000 mV in 50 mV steps "
            "(nearest step for colour only; outside this range: grey).",
            "평균은 점, 오차막대는 SPOT 간 표본 SD입니다. 반복 측정은 SPOT·전압별로 먼저 평균내고, "
            "같은 SPOT의 실측 전압끼리 차분을 계산합니다. 공통 간격은 표시한 모든 자료가 공유하는 "
            "실측 전압 기준이며 보간하지 않습니다. 기울기는 저장된 중심값의 기술적 OLS이며 보정된 "
            "Stark 계수가 아닙니다. Shape는 자료·Region별 전체 전압의 관측·피팅값에 공통 최소-최대 "
            "정규화를 적용합니다. Shape 맵은 연속형 세기 색상과 빈틈없이 맞닿는 전위 셀을 사용하며, "
            "모든 비교 자료의 측정 범위를 합친 공통 전압축을 사용합니다. 50 mV 간격 측정이 있으면 "
            "눈금도 50 mV 간격으로, 그 외에는 100 mV 간격으로 표시합니다. "
            "전압 색상은 −1000~+1000 mV에서 50 mV 간격으로 고정합니다 "
            "(색상만 가장 가까운 단계 적용, 범위 밖은 회색).",
        )
        if panel in ("shape_full", "shape_full_mean"):
            notes = tr(
                "Each dataset has its own full-range spectrum panel, independent of the selected Regions/peaks. "
                "Each stored spectrum has its full-range background removed using that dataset's saved "
                "background settings before averaging. This correction is for display only. Repeats are averaged within "
                "SPOT/potential, then available SPOTs are weighted equally at each potential; the overall mean "
                "weights all measured potentials equally. One 0–1 min-max scale across potential means is used "
                "for both views of each dataset, so its overall mean need not reach 1. OCV is excluded. "
                "Datasets are not pooled; differing native grids are reported as unavailable. "
                "Native observed coordinates are retained; only baseline estimation may use an interpolated grid. "
                "Nonconverged corrections are included with a warning. Original data and peak fits are unchanged.",
                "선택한 Region·피크와 무관하게 전체 파수 범위의 개형을 자료별 별도 패널에 표시합니다. "
                "각 스펙트럼의 전체 범위에 자료별로 저장된 배경 보정 설정을 적용한 뒤 평균냅니다. "
                "이 보정은 그래프 표시용입니다. 반복 측정을 SPOT·전압별로 먼저 평균낸 뒤 "
                "각 전압에서 측정된 SPOT을 동일 가중치로 평균합니다. 전체 평균은 모든 실측 전압을 동일 가중치로 "
                "평균한 값입니다. 두 보기 모두 자료별 전압 평균 전체에 공통 0–1 최소-최대 정규화를 적용하므로 "
                "전체 평균의 최댓값은 1보다 작을 수 있습니다. OCV는 제외하며 자료를 서로 합산하지 않습니다. "
                "원래 파수 좌표가 다른 경우 미산출 사유를 표시합니다. 관측 좌표는 유지하며 필요한 경우 "
                "배경 추정에만 보간을 사용합니다. 미수렴 보정은 경고와 함께 포함하며 원본과 피팅 결과는 유지합니다.",
            )
        elif panel == "shape_fitted":
            notes = tr(
                "Stored fitted curves only, shown as solid lines without shading. "
                "Au keeps its observed/fitted min-max scale across all potentials. At each exact shared voltage, "
                "the Ag selected-Region curve is multiplied to match the normalized maximum of the one visible "
                "Au dataset of the same molecule. Voltages without a valid Au match keep their own Shape scale; "
                "selecting multiple Regions also keeps each Region's own scale. "
                "the Ag legend reports the matched count. This display scaling removes Ag/Au amplitude differences. "
                "Voltage colours progress smoothly in fixed 50 mV steps; the same potential has the same colour "
                "across datasets. No refitting or interpolation.",
                "저장된 피팅 곡선만 음영 없이 실선으로 표시합니다. Au는 전체 전압의 관측·피팅값 기준 "
                "최소-최대 정규화를 유지합니다. 같은 분자의 표시된 Au가 하나이면, 정확히 같은 실측 전압에서 "
                "Ag의 선택 Region 곡선 최대 높이를 Au의 정규화된 최대 높이에 맞춰 배율 조정합니다. "
                "유효한 Au 대응값이 없는 전압은 기존 Shape 정규화를 유지하며, Ag 범례에 적용 개수를 표시합니다. "
                "여러 Region을 선택한 경우에도 Region별 자체 정규화를 유지합니다. "
                "이 표시 배율은 Ag/Au의 세기 차이를 제거합니다. 전압 색은 고정 50 mV "
                "단계로 부드럽게 이어지며, 같은 전압은 자료에 관계없이 같은 색입니다. 재피팅이나 보간은 하지 않습니다.",
            )
        elif panel in ("response_precision", "response_precision_common_range"):
            notes = tr(
                "Dots show equal-SPOT means; error bars show sample SD of all individual measurements across SPOTs. "
                "A1/A2/B1/B2/B3 contribute five samples from two physical SPOTs. "
                "Slope SD uses every source-identified repeat sweep covering the full measured range. "
                "With one acquisition per SPOT, each slope uses that SPOT's measured range. "
                "SD requires at least two samples; repeat and SPOT counts are distinguished. "
                "Lines are free-intercept descriptive OLS (at least three potentials). Each dataset/peak uses its own "
                "measured 0 V mean; fixed-baseline uncertainty is not propagated.",
                "점은 SPOT 동일 가중치 평균이며, 오차막대는 모든 SPOT의 개별 반복 측정값을 합친 표본 SD입니다. "
                "A1·A2·B1·B2·B3는 반복 n=5, 실제 SPOT n=2로 계산합니다. "
                "기울기 SD는 전체 측정 전위를 포함하는 반복 경로별 기울기를 모두 사용합니다. "
                "SPOT별 측정 경로가 하나씩이면 각 SPOT의 실측 전압 범위를 사용합니다. "
                "SD에는 표본이 최소 2개 필요하며 반복 수와 SPOT 수를 구분해 표시합니다. "
                "직선은 자유절편 OLS입니다(전위 최소 3개). 자료·피크별 실측 0 V 평균을 기준으로 하며 기준 불확도는 전파하지 않습니다.",
            )
            if panel == "response_precision_common_range":
                domain = next((row["range_v"] for row in ledger if row["kind"] == "common_voltage_range"), None)
                range_label = (f"{format_millivolt(domain[0], unit=False)} to {format_millivolt(domain[1])}"
                               if domain is not None else tr("unavailable", "사용 불가"))
                notes = tr(
                    f"Common potential range: {range_label}. All displayed dataset/peak measured ranges must overlap. "
                    "Each series keeps every measured point inside that interval, even when voltage steps differ. "
                    "The OLS and slope SD below use only this range; complete repeat sweeps are checked within it. "
                    "No interpolation. ",
                    f"공통 전압 범위: {range_label}. 표시된 모든 자료·피크의 측정 범위가 겹치는 구간입니다. "
                    "측정 간격이 달라도 구간 안의 실제 측정점을 모두 유지합니다. "
                    "아래 OLS와 기울기 SD는 이 구간만 사용하며 반복 경로의 완전성도 구간 안에서 확인합니다. "
                    "보간하지 않습니다. ",
                ) + notes.replace("full measured range", "displayed common range").replace(
                    "전체 측정 전위", "공통 범위 안의 측정 전위")
        elif panel == "shape_stacking":
            notes = tr(
                "Observed and fitted shapes share one 0–1 min-max scale across all potentials per dataset "
                "and Region, then are stacked using compact offsets proportional to voltage differences. "
                "Within each dataset, Regions with overlapping ranges or gaps up to 10 cm⁻¹ share a panel. "
                "Each Region keeps its own scale and native curve; gaps are not joined. "
                "At each voltage, the observed curve's minimum is shifted to the shared baseline, with its fit "
                "and SD shifted by the same amount (fitted minimum when observations are unavailable). "
                "Peak-to-floor amplitudes and fit residuals are preserved; missing curves leave their slot empty. "
                "Every 100 mV interval has the same spacing; 50 mV has half that spacing. "
                "Solid lines: observed; dashed lines: fitted. Observed SPOT SD is retained in evidence without "
                "shading. The Observed / Fitted legend sits above the plots. "
                "Applied potential is a reference in the right-hand colour key only, including "
                "every 50 mV step when measured.",
                "자료·Region별 전체 전압의 관측·피팅 Shape에 공통 0–1 최소-최대 정규화를 적용해 "
                "표시합니다. 같은 자료에서 표시 범위가 겹치거나 간격이 10 cm⁻¹ 이하인 Region은 한 패널에 묶으며, "
                "각 Region의 정규화와 원래 곡선을 유지하고 빈 구간은 연결하지 않습니다. "
                "실제 전압 차이에 비례하는 좁은 간격으로 쌓습니다. 각 전압에서 관측 곡선의 최솟값을 공통 기준 높이에 "
                "맞추고 피팅값과 SD도 함께 이동합니다(관측값이 없으면 피팅 곡선의 최솟값 기준). "
                "바닥 대비 피크 크기와 관측·피팅 차이는 유지하며, 해당 전압의 곡선이 없는 자료는 그 자리를 비워 둡니다. "
                "100 mV 간격은 항상 일정하며, "
                "50 mV 간격은 그 절반입니다. "
                "실선은 관측값, 점선은 피팅값입니다. 관측 SPOT SD는 근거 데이터에 보존하며 음영은 표시하지 않습니다. "
                "Observed / Fitted 범례는 플롯 위쪽에, 전압은 오른쪽 참고용 색상 범례에만 표시하며, "
                "50 mV 간격 측정이 있으면 "
                "50 mV 간격 라벨을 모두 표시합니다.",
            )
        elif panel == "relative_force_constant":
            notes = tr(
                "κ(V) = [ν(V)/ν(0)]². Each dataset/peak uses its own exact measured applied 0 V; OCV is not 0 V. "
                "Repeats are averaged within SPOT/potential, then SPOTs receive equal weight before squaring "
                "the mean-wavenumber ratio. κ(0) = 1; above 1 means stiffening, below 1 means softening. "
                "This assumes constant effective mode mass and describes normal-mode effective stiffness, "
                "not a local CN bond force constant. Mixed or resonance bands require separate interpretation. "
                "All measured potentials are shown without interpolation or regression. Error bars: sample SD "
                "of squared ratios across SPOTs, or A1/A2/A3 repeat sweeps for a single physical SPOT (n ≥ 2). "
                "All samples use the same fixed dataset/peak ν₀, so spread can remain at 0 V although κ(0) = 1. "
                "Baseline uncertainty is not propagated. Open markers show SPOT means with that same baseline.",
                "κ(V) = [ν(V)/ν(0)]²입니다. 자료·피크별 실제 인가 0 V를 기준으로 하며 OCV는 0 V로 취급하지 않습니다. "
                "반복 측정을 SPOT·전위별로 평균낸 뒤 SPOT을 동일 가중치로 평균한 파수의 비를 제곱합니다. "
                "κ(0) = 1이며, 1보다 크면 경화, 작으면 연화입니다. 유효질량이 일정하다고 가정한 "
                "정상모드의 상대 유효 힘상수이며 CN 결합의 국소 힘상수는 아닙니다. 혼합·공명 밴드는 별도 해석이 필요합니다. "
                "전체 실측 전위를 보간·회귀 없이 표시합니다. 오차막대는 제곱비의 SPOT 간 표본 SD이며, "
                "물리적 SPOT이 하나면 A1/A2/A3 반복 간 SD를 사용합니다(n ≥ 2). 모든 표본에 자료·피크의 "
                "같은 ν₀를 적용하므로 κ(0) = 1이어도 0 V의 산포가 남을 수 있습니다. 기준 불확도는 전파하지 않습니다. "
                "SPOT 상세의 빈 마커도 같은 기준 파수를 사용합니다.",
            )
        elif panel == "relative_force_constant_rate":
            notes = tr(
                "At 0 V, dκ/dV = 2m/ν₀ under a linear wavenumber-response model. Each dataset/peak uses "
                "the free-intercept OLS slope of equal-SPOT mean wavenumbers over its full measured potential "
                "range (at least two potentials), and its own exact measured applied 0 V mean. OCV is excluded. "
                "Au/Ag colours and molecule labels identify separate datasets; they are not pooled. "
                "Error bars are sample SD of 2mᵢ/ν₀ᵢ across SPOTs, or A1/A2/A3 repeat sweeps for one physical SPOT. "
                "Each sample uses its own measured 0 V and full measured range; coverage can differ. "
                "n < 2 means SD unavailable. This is descriptive spread, not SE or CI. Effective mode mass "
                "is assumed constant; the result is not a local CN bond force constant. A potential-independent "
                "multiplicative wavenumber correction cancels from both κ and 2m/ν₀.",
                "파수의 선형 전위 응답을 가정하면 0 V에서 dκ/dV = 2m/ν₀입니다. 각 자료·피크의 전체 측정 "
                "전위 범위에서 SPOT 동일 가중 평균 파수의 자유절편 OLS 기울기 m을 구하고(전위 최소 2개), "
                "자체 실측 인가 0 V 평균 ν₀로 정규화합니다. OCV는 제외합니다. Au/Ag 색상과 분자 라벨로 "
                "자료를 구분하며 합산하지 않습니다. 오차막대는 SPOT별 2mᵢ/ν₀ᵢ의 표본 SD이고, 물리적 SPOT이 "
                "하나면 A1/A2/A3 반복 간 SD입니다. 각 표본의 자체 실측 0 V와 전체 측정 범위를 사용하므로 "
                "측정 범위가 다를 수 있습니다. n < 2이면 SD는 미제공이며, SE나 신뢰구간이 아닙니다. "
                "유효질량이 일정하다는 가정의 정상모드 지표이며 CN 국소 힘상수는 아닙니다. 전위에 무관한 "
                "상수배 파수 보정은 κ와 2m/ν₀의 분자·분모에서 상쇄됩니다.",
            )
        elif panel in RESPONSE_OVERLAYS:
            common_only, relative = RESPONSE_OVERLAYS[panel]
            scope = tr(
                "Au and Ag share one plot at exact measured potentials present in every displayed dataset. "
                if common_only else
                "Au and Ag share one plot using every measured potential of each displayed dataset. ",
                "표시한 모든 Au/Ag 자료에 실제 측정값이 있는 공통 전압만 한 그래프에 겹칩니다. "
                if common_only else
                "각 Au/Ag 자료의 전체 측정 전압을 한 그래프에 겹칩니다. ",
            )
            notes = scope + tr(
                "Points show equal-SPOT means after averaging repeats within each SPOT/potential. "
                "Error bars show sample SD of all individual measurements across SPOTs (n ≥ 2), "
                "so A1/A2/B1/B2/B3 contribute five samples. "
                "Points are not connected. Lines show free-intercept OLS of the displayed means "
                "(at least three distinct potentials), with slope in cm⁻¹ V⁻¹ and R². No interpolation.",
                "점은 반복 측정을 SPOT·전압별로 평균낸 뒤 SPOT을 동일 가중치로 평균한 값입니다. "
                "오차막대는 모든 SPOT의 개별 반복 측정값을 합친 표본 SD입니다(n ≥ 2). "
                "A1·A2·B1·B2·B3는 다섯 표본으로 계산합니다. "
                "점끼리 연결하지 않고 표시된 평균값의 자유절편 OLS 선을 "
                "표시합니다(서로 다른 전압 최소 3개). 기울기는 cm⁻¹ V⁻¹ 단위이며 R²를 함께 표시합니다. 보간하지 않습니다.",
            )
            notes += " " + (tr(
                "Relative values subtract each dataset/peak's own measured 0 V mean. "
                "Baseline uncertainty is not propagated.",
                "상대값은 각 자료·피크의 실측 0V 평균을 빼서 0으로 맞춥니다. 기준 불확도는 전파하지 않습니다.",
            ) if relative else tr(
                "Absolute values show the original fitted wavenumbers without baseline subtraction.",
                "절댓값은 기준값을 빼지 않은 원래 피팅 파수를 표시합니다.",
            ))
        elif panel == "slope_position_sd":
            notes = tr(
                "Each point is one dataset/peak: x = sample SD of individual acquisition OLS slopes (cm⁻¹ V⁻¹), "
                "y = Mean Position SD, the arithmetic mean of per-potential sample SDs of all individual absolute wavenumbers (cm⁻¹), with equal weight per potential. "
                "The metrics remain separate; smaller values indicate less spread, with no combined score or pass threshold. "
                "Each dataset/peak uses its full measured potential range. All repeats across SPOTs contribute separately; "
                "repeated acquisitions need complete sweeps. With one acquisition per SPOT, each free-intercept OLS "
                "uses that SPOT's measured range (at least two potentials). The table reports the mean of individual slopes ± their SD. "
                "Potential ranges and SPOT coverage may differ; counts and missing values are shown below. Mean Position SD requires "
                "at least two distinct measurements at every measured potential; slope SD requires two estimable slopes. "
                "Missing SDs are not zero or omitted from the mean. "
                "No baseline subtraction or interpolation. These are descriptive spreads, not SE or CI.",
                "각 점은 자료·피크 하나입니다. x축은 개별 측정 경로별 OLS 기울기의 표본 SD(cm⁻¹ V⁻¹), "
                "y축은 전압별 모든 개별 측정값의 표본 SD를 동일 가중치로 산술평균한 Mean Position SD(cm⁻¹)입니다. "
                "작을수록 산포가 작으며, 두 지표를 점수로 합치거나 합격 기준을 두지 않습니다. "
                "각 자료·피크의 전체 측정 전압 범위를 사용합니다. 여러 SPOT의 반복 경로를 각각 반영하며, "
                "반복 경로는 전체 측정 전위를 갖춰야 합니다. SPOT별 측정 경로가 하나씩이면 해당 SPOT의 모든 실측 전압(최소 2개)을 사용합니다. "
                "표에는 개별 기울기의 평균 ± SD를 표시합니다. "
                "자료별 전압 범위와 SPOT별 측정 범위, 전압별 SPOT 수가 다를 수 있어 유효 개수와 미산출 값을 함께 표시합니다. "
                "Mean Position SD는 모든 측정 전압에 개별 측정값이 최소 2개 있어야 계산합니다. "
                "기울기 SD에는 계산 가능한 기울기가 최소 2개 필요합니다. 미산출 SD를 0으로 넣거나 "
                "평균에서 제외하지 않습니다. 기준 파수 차감이나 보간은 하지 않습니다. 회귀 표준오차나 신뢰구간이 아닌 기술적 산포입니다.",
            )
        elif panel == "slope_spot_sd":
            notes = tr(
                "Points show the free-intercept OLS slope of the equal-SPOT mean; error bars show the sample "
                "SD of individual acquisition slopes across all SPOTs, not regression SE or CI. "
                "Each dataset uses its full measured potential range; repeated acquisitions need complete sweeps. "
                "With one acquisition per SPOT, each slope uses its measured range (at least two potentials). "
                "n counts estimable slopes; physical SPOT counts are separate. No interpolation or 0 mV baseline is required. "
                "Slopes and SD use one decimal place. "
                "SD requires at least two SPOT slopes or repeat slopes; SPOTs are not independent electrodes.",
                "점은 SPOT을 동일 가중치로 평균한 중심값의 OLS 기울기이며 절편은 자유롭게 추정합니다. "
                "오차막대는 모든 SPOT의 개별 측정 경로별 기울기의 표본 SD로, 회귀 표준오차나 신뢰구간이 아닙니다. "
                "각 자료의 전체 측정 전압 범위를 사용하며, 반복 경로는 전체 측정 전위를 갖춰야 합니다. "
                "SPOT별 측정 경로가 하나씩이면 해당 SPOT의 모든 실측 전압(최소 2개)으로 계산합니다. "
                "n은 기울기를 계산할 수 있는 경로 수이며 실제 SPOT 수와 구분합니다. "
                "보간이나 0 mV 기준값이 필요하지 않습니다. 기울기와 SD는 소수점 첫째 자리까지 "
                "표시합니다. A1·A2·B1·B2·B3가 모두 유효하면 기울기 표본은 5개입니다. "
                "SD에는 SPOT 또는 반복 기울기가 최소 2개 필요하며, SPOT은 독립 전극이 아닙니다.",
            )
        table_rows = []
        for row in ledger:
            if row.get("kind") == "interval":
                table_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in (
                    self._response_series_label(row),
                    f'{format_millivolt(row["low_v"], unit=False)} → {format_millivolt(row["high_v"], unit=False)}',
                    row["count"], format_wavenumber(row["mean"]), format_wavenumber(row["sd"]),
                    format_wavenumber(row["spread"]),
                )) + "</tr>")
        summary = ("<details><summary>" + escape(tr("Interval values", "전압 간격별 값"))
                   + '</summary><div style="overflow-x:auto"><table><thead><tr><th>Dataset</th><th>Interval (mV)</th><th>SPOT n</th>'
                   "<th>Mean (cm⁻¹)</th><th>SD (cm⁻¹)</th><th>Max − min (cm⁻¹)</th>"
                   "</tr></thead><tbody>" + "".join(table_rows) + "</tbody></table></div></details>" if table_rows else "")
        if panel == "relative_force_constant":
            force_rows = []
            for row in ledger:
                if row.get("kind") != "relative_force_constant":
                    continue
                values = (self._response_series_label(row), format_millivolt(row["potential_v"], unit=False),
                          row["spot_count"], format_wavenumber(row["position_cm1"]),
                          format_wavenumber(row["baseline_cm1"]), f'{row["kappa"]:.6f}',
                          format_measurement(row["kappa"], row["kappa_sd"])[1],
                          "repeat" if row["sd_basis"] == "repeat_sweep" else "SPOT", row["sample_count"])
                force_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
            if force_rows:
                summary = ('<details><summary>' + escape(tr("Relative force constant values", "상대 힘상수 값"))
                           + '</summary><div style="overflow-x:auto"><table data-force-constant-summary><thead><tr>'
                           '<th>Dataset / peak</th><th>Potential (mV)</th><th>SPOT n</th>'
                           '<th>ν (cm⁻¹)</th><th>ν(0) (cm⁻¹)</th><th>κ (1)</th>'
                           '<th>κ SD (fixed ν₀)</th><th>SD basis</th><th>SD n</th>'
                           '</tr></thead><tbody>' + "".join(force_rows) + '</tbody></table></div></details>')
        if panel == "relative_force_constant_rate":
            rate_rows = []
            for row in ledger:
                if row.get("kind") != "relative_force_constant_rate":
                    continue
                potentials = row["potentials_v"]
                rate, sd = format_measurement(row["rate_per_v"], row["rate_sd_per_v"])
                values = (self._response_series_label(row),
                          f'{format_millivolt(potentials[0], unit=False)} to {format_millivolt(potentials[-1], unit=False)}',
                          len(potentials), format_wavenumber(row["baseline_cm1"]),
                          f'{row["mean_fit"]["slope_cm1_per_v"]:.6g}', rate, sd,
                          f'{row["rate_percent_per_v"]:.4g}',
                          "repeat" if row["sd_basis"] == "repeat_sweep" else "SPOT", row["sample_count"])
                rate_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
            if rate_rows:
                summary = ('<details><summary>' + escape(tr("Relative force constant rate values", "상대 힘상수 변화율 값"))
                           + '</summary><div style="overflow-x:auto"><table data-force-rate-summary><thead><tr>'
                           '<th>Dataset / peak</th><th>Full range (mV)</th><th>Measured K</th><th>ν(0) (cm⁻¹)</th>'
                           '<th>m (cm⁻¹ V⁻¹)</th><th>dκ/dV (V⁻¹)</th><th>SD (V⁻¹)</th><th>100 × dκ/dV (%/V)</th>'
                           '<th>SD basis</th><th>SD n</th></tr></thead><tbody>' + "".join(rate_rows)
                           + '</tbody></table></div></details>')
        if panel == "slope_position_sd":
            metric_rows, coverage_rows = [], []
            for row in ledger:
                if row.get("kind") != "reproducibility":
                    continue
                label = self._response_series_label(row)
                stats = row["slope_summary"]
                potentials = row["potentials_v"]
                potential_range = (f'{format_millivolt(potentials[0], unit=False)} to '
                                   f'{format_millivolt(potentials[-1], unit=False)}')
                values = (label, format_wavenumber(stats["mean"]), format_wavenumber(stats["sd"]),
                          format_wavenumber(row["position_sd_mean_cm1"]), stats["count"],
                          row["total_spot_count"], potential_range, row["potential_count"],
                          row["position_valid_potential_count"],
                          "repeat" if row["sd_basis"] == "repeat_sweep" else "SPOT")
                metric_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
                for position in row["position_rows"]:
                    values = (label, format_millivolt(position["potential_v"], unit=False),
                              position["count"], format_wavenumber(position["sd"]), position["sd_count"],
                              "repeat" if position["sd_basis"] == "repeat_measurement" else "SPOT")
                    coverage_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
            if metric_rows:
                summary = ('<div style="overflow-x:auto"><table data-reproducibility-summary><thead><tr>'
                           '<th>Dataset</th><th>Mean slope (cm⁻¹ V⁻¹)</th><th>Slope SD (cm⁻¹ V⁻¹)</th>'
                           '<th>Mean Position SD (cm⁻¹)</th><th>Slope sample n</th><th>Total SPOT n</th>'
                           '<th>Full range (mV)</th><th>Measured K</th><th>Position SD valid K</th><th>SD basis</th></tr></thead><tbody>'
                           + "".join(metric_rows) + '</tbody></table></div><details><summary>'
                           + escape(tr("SPOT counts and SD at each measured potential", "전체 측정 전압별 SPOT 수와 SD"))
                           + '</summary><div style="overflow-x:auto"><table><thead><tr><th>Dataset</th>'
                           '<th>Potential (mV)</th><th>SPOT n</th><th>Position SD (cm⁻¹)</th>'
                           '<th>SD sample n</th><th>SD basis</th>'
                           '</tr></thead><tbody>' + "".join(coverage_rows) + '</tbody></table></div></details>')
        unavailable = list(dict.fromkeys((row.get("cohort", ""), row.get("reason", "unavailable"))
                                        for row in ledger if row.get("kind") == "unavailable"))
        reasons = "".join("<p>" + escape(f"{cohort}: {reason}") + "</p>" for cohort, reason in unavailable)
        warnings = list(dict.fromkeys((row.get("cohort", ""), row["reason"])
                                     for row in ledger if row.get("kind") == "warning"))
        reasons += "".join('<p data-response-warning="1">' + escape(
            f"WARN · {cohort}: {reason} · " + tr("Stored values shown.", "저장값을 표시합니다."))
            + "</p>" for cohort, reason in warnings)
        self.response_plot.objects = [theme.wrapping_prose(notes, stylesheets=self._css), picture,
                                      download, pn.pane.HTML(summary+reasons, sizing_mode="stretch_width")]
        self._response_key = key

    def _sync_overview_controls(self, labels: dict[str, str]) -> None:
        """Offer every requested dataset and reference; keep choices unless the comparison changed."""
        stored = self.state.stored
        if stored is None:
            self.overview_controls.visible = False
            return
        identity = (id(stored), stored.request.comparison_id, str(self.state.root))
        fresh = identity != self._overview_identity
        self._overview_identity = identity
        self.overview_controls.visible = True
        names = {**_display_names(stored.request), **labels}
        self._overview_labels = names
        if fresh:
            self.dataset_positions = {}
        for index, entry in enumerate(stored.request.cohorts, 1):
            cohort_id = entry.cohort_id
            label = tr("Display position", "표시 순번") + f" · D{index} · {names.get(cohort_id, cohort_id)}"
            select = self.dataset_positions.get(cohort_id)
            if select is None:
                select = pn.widgets.Select(
                    label=label, options=list(range(1, len(stored.request.cohorts) + 1)), value=index,
                    disabled=len(stored.request.cohorts) < 2, sizing_mode="stretch_width",
                    stylesheets=self._css, css_classes=["sers-dataset-position"],
                )
                select.param.watch(
                    lambda event, key=cohort_id: self._dataset_position_changed(key, event), "value")
                self.dataset_positions[cohort_id] = select
            else:
                select.label = label
        self.dataset_order_controls.objects = list(self.dataset_positions.values())

        def unique(pairs: list[tuple[str, str]]) -> dict[str, str]:
            texts = [text for text, _item in pairs]
            return {f"{text} [{item}]" if texts.count(text) > 1 else text: item for text, item in pairs}

        cohorts = unique([(names.get(e.cohort_id, e.cohort_id), e.cohort_id) for e in stored.request.cohorts])
        references = unique([(names.get(e.reference_id, e.reference_id), e.reference_id)
                             for e in stored.request.references])
        for checks, options in ((self.dataset_checks, cohorts), (self.reference_checks, references)):
            if options != checks.options:
                checks.options = options
            wanted = list(options.values()) if fresh else [v for v in checks.value if v in options.values()]
            if wanted != list(checks.value):
                checks.value = wanted
        self.reference_checks.visible = bool(references)
        self.reference_note.object = (
            '<p class="sers-muted-note" data-overview-references="' + str(len(references)) + '"><b>'
            + escape(tr("References shown", "표시할 참조")) + "</b> · " + escape(
                tr("drawn on separate native Region facets, each independently min-max scaled and no "
                   "applied potential.",
                   "별도 원래 Region 패싯에 그리며 참조마다 독립 최소-최대 변환을 적용합니다. 인가 전위는 없습니다.")
                if references else
                tr("this comparison has no reference items; the spectrum panel shows datasets only.",
                   "이 비교에는 참조 항목이 없습니다. 스펙트럼 패널에는 자료만 표시됩니다.")
            ) + "</p>"
        )
        results = self.state.folder_results
        options = comparison_peak_options(stored, results)
        signature = (identity, tuple(sorted(names.items())), tuple(
            (cohort_id, keys) for cohort_id, keys in options.items()),
            tuple((key, id(result)) for key, result in results.items()),
            self.folder_gallery.voltage_domain, tr("en", "ko"),
            tuple((key, select.value) for key, select in self.peak_selects.items()),
            tuple((key, tuple(checks.value)) for key, checks in self.extra_peak_checks.items()),
            self.baseline_select.value)
        if signature == self._peak_signature:
            return
        self._peak_signature = signature
        # Rebuilt only when the comparison, its stored keys or the labels change; a
        # still-valid choice carries over, so an ordinary refresh keeps every widget.
        existing = {} if fresh else self.peak_selects
        existing_extras = {} if fresh else self.extra_peak_checks
        previous = {cohort_id: select.value for cohort_id, select in existing.items()}
        self.peak_selects = {}
        self.extra_peak_checks = {}
        rows: list[Any] = []
        baseline_options: dict[str, Any] = {
            tr("Select an Au cohort / Region / peak", "Au 코호트 / Region / 피크 선택"): None}
        for index, entry in enumerate(stored.request.cohorts):
            cohort_id = entry.cohort_id
            label = names.get(cohort_id, cohort_id)
            choices = options.get(cohort_id, ())
            readable = {}
            for key, text in choices:
                # A range of saved record centres is a label, not a new baseline
                # estimator. The renderer alone validates/aggregates the baseline.
                centers = [
                    component.center_cm1
                    for region in results[cohort_id].region_results
                    if region.region.region_id == key[0]
                    for component_keys in (comparison_peak_aliases(region, key),)
                    for fit in region.fits
                    if fit.success and fit.is_voltage_applied and fit.voltage == 0.0
                    and fit.model_family == region.final_decision.choice.family
                    and (fit.fit_strategy == "global_voltage_set" or not region.voltage_matrices)
                    for component in fit.components
                    if (component.candidate_id, component.component_id) in component_keys
                    and isfinite(component.center_cm1)
                ]
                zero = (format_wavenumber(min(centers)) + "–" + format_wavenumber(max(centers))
                        + " cm⁻¹" if centers else tr("unavailable", "사용 불가"))
                label_text = text + " · " + tr(
                    f"0 mV centres: {zero}", f"0 mV 중심: {zero}")
                readable[label_text] = key
                if entry.metal_group == "Au":
                    baseline_options[f"D{index + 1} · {text} · 0 mV: {zero} · "
                                     + label] = (cohort_id, key)
            if not choices and previous.get(cohort_id) is None:
                rows.append(pn.pane.HTML(
                    '<p class="sers-muted-note" data-peak-control="unavailable" data-cohort-id="'
                    + escape(cohort_id, quote=True) + '"><b>' + escape(label) + "</b> · " + escape(tr(
                        "no stored fitted centres, so position and shift are withheld for this dataset; "
                        "loading never refits.",
                        "저장된 피팅 중심이 없어 이 자료의 위치·이동은 보류됩니다. 불러오기는 다시 피팅하지 "
                        "않습니다.",
                    )) + "</p>", stylesheets=self._css, sizing_mode="stretch_width"))
                continue
            select_options: dict[str, Any] = {tr("Unpaired · select Region / peak", "미대응 · Region / 피크 선택"): None,
                                              **readable}
            value = canonical_comparison_peak(results.get(cohort_id), previous.get(cohort_id))
            if value is not None and value not in select_options.values():
                select_options[tr("Unavailable stored selection", "사용할 수 없는 저장된 선택")] = value
            select = existing.get(cohort_id)
            if select is None:
                select = pn.widgets.Select(
                    label=label, options=select_options, value=value,
                    sizing_mode="stretch_width", stylesheets=self._css,
                    css_classes=["sers-overview-peak-select", f"sers-overview-peak-{index}"],
                )
                select.param.watch(self._overview_selection_changed, "value")
            else:
                select.label = label
                select.options = select_options
                select.value = value
            self.peak_selects[cohort_id] = select
            checks = existing_extras.get(cohort_id)
            if checks is None:
                checks = pn.widgets.CheckBoxGroup(
                    options={}, value=[], sizing_mode="stretch_width", stylesheets=self._css,
                    css_classes=["sers-overview-extra-peaks", f"sers-overview-extra-peaks-{index}"],
                )
                checks.param.watch(self._overview_selection_changed, "value")
            self.extra_peak_checks[cohort_id] = checks
            rows.extend((select, checks))
        self._sync_extra_peak_choices()
        self.peak_controls.objects = rows
        baseline = None if fresh else self.baseline_select.value
        if baseline is not None and baseline not in baseline_options.values():
            baseline_options[tr("Unavailable stored baseline", "사용할 수 없는 저장된 기준")] = baseline
        self.baseline_select.label = tr(
            "Shared Au 0 mV spectral baseline", "공통 Au 0 mV 스펙트럼 기준")
        self.baseline_select.options = baseline_options
        self.baseline_select.value = baseline

    def _render_overview(self, ready=None) -> None:
        self._render_response()
        stored = self.state.stored
        self.cn_local.update(
            self.state.folder_results if stored is not None else {},
            labels=self._overview_labels,
            styles=overview_styles(stored) if stored is not None else {},
            visible=tuple(self.dataset_checks.value),
            unavailable={status.item_id: "; ".join(status.reasons) or status.state
                         for status in (stored.statuses if stored is not None else ())
                         if status.state != "resolved"},
            busy=self.state.busy,
        )
        if stored is None:
            if self._overview_key != "pending":
                self.overview.objects = [theme.wrapping_prose(tr(
                    "The dataset comparison overview appears after a completed run or load.",
                    "자료 비교 개요는 실행 완료 또는 불러오기 뒤에 표시됩니다.",
                ), stylesheets=self._css)]
                self._overview_key = "pending"
            return
        results = self.state.folder_results
        names = self._overview_labels
        chosen = set(self.dataset_checks.value)
        order = self._dataset_order()
        order_options = ({"cohort_order": order}
                         if order != tuple(entry.cohort_id for entry in stored.request.cohorts) else {})
        visible = tuple(e.cohort_id for e in stored.request.cohorts if e.cohort_id in chosen)
        chosen_references = set(self.reference_checks.value)
        references = tuple(e.reference_id for e in stored.request.references
                           if e.reference_id in chosen_references)
        peaks = self._selected_overview_peaks()
        show_spots = self.show_spots.value
        baseline = self.baseline_select.value
        baseline_cohort_id, baseline_peak = baseline if baseline is not None else (None, None)
        domain = self.folder_gallery.voltage_domain
        spot_label = tr("Show per-SPOT detail", "SPOT 상세 보기")
        self.show_spots.label = spot_label
        self.show_spots.name = spot_label
        self.spot_state.object = (
            f'<p role="status" data-overview-spots="{str(show_spots).lower()}">'
            + escape(tr(
                "SPOT detail shown; summary statistics and axis ranges are unchanged.",
                "SPOT 상세 표시 중; 요약 통계와 축 범위는 바뀌지 않습니다.",
            ) if show_spots else tr(
                "SPOT detail hidden; axes include the full eligible SPOT range. "
                "Show per-SPOT detail to inspect individual evidence.",
                "SPOT 상세 숨김; 축은 적격 SPOT의 전체 범위를 포함합니다. "
                "개별 근거를 보려면 SPOT 상세 보기를 선택하세요.",
            )) + "</p>"
        )
        styles = overview_styles(stored)
        glyphs = dict(zip(("o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "8"),
                          ("●", "■", "▲", "◆", "▼", "✚", "✖", "◀", "▶", "⬟", "⬠", "✦")))
        key_rows = []
        key_fields = (
            ("d", tr("Dataset", "자료")), ("marker", tr("Marker", "표식")),
            ("molecule", tr("Molecule", "분자")), ("metal", tr("Metal", "금속")),
            ("date", tr("Date", "날짜")), ("state", tr("State", "상태")),
        )
        indexed_entries = {entry.cohort_id: (index, entry) for index, entry in enumerate(stored.request.cohorts)}
        for cohort_id in order:
            index, entry = indexed_entries[cohort_id]
            style = styles[entry.cohort_id]
            hidden = entry.cohort_id not in chosen
            values = (
                f"D{index + 1}",
                f'<span aria-hidden="true" '
                'style="display:inline-block;width:12px;height:12px;background:#475569">'
                f'</span> <span style="color:#475569">{glyphs[style["marker"]]}</span>',
                escape(entry.molecule),
                escape((entry.metal_folder_label or tr("unknown", "알 수 없음")) + "†"),
                escape(entry.date), escape(tr("hidden", "숨김") if hidden else tr("shown", "표시")),
            )
            key_rows.append(
                '<tr role="row" data-overview-dataset="' + escape(entry.cohort_id, quote=True)
                + f'" aria-disabled="{str(hidden).lower()}"'
                + (' style="color:#666;background:#eee;"' if hidden else "") + ">"
                + "".join(
                    f'<td role="cell" class="sers-key__{field}" headers="sers-key-{field}" '
                    f'data-label="{escape(label, quote=True)}">{value}</td>'
                    for (field, label), value in zip(key_fields, values)
                ) + "</tr>"
            )
        self.dataset_key.object = (
            '<div class="sers-key"><table role="table" data-overview-key="1">'
            '<thead role="rowgroup"><tr role="row">'
            + "".join(f'<th role="columnheader" scope="col" id="sers-key-{field}" '
                      f'class="sers-key__{field}">' + escape(label) + "</th>"
                      for field, label in key_fields)
            + '</tr></thead><tbody role="rowgroup">' + "".join(key_rows) + "</tbody></table></div><p>"
            + escape(tr("† Metal is an unconfirmed folder label.", "† 금속은 미확인 폴더 표기입니다."))
            + "</p>"
        )
        self.overview_notice.object = '<p data-overview-notice="1">' + escape(tr(
            "Descriptive only: independent datasets, each with its own electrode reference. "
            "Electrode-reference metadata is unconfirmed. No pooling, shared electrode reference, "
            "response calibration, calibrated Stark coefficient, or chemical assignment is implied. "
            "Relative values use each dataset/peak's own applied-0 mV mean, which is not an electrode "
            "reference or recalibration. OCV and non-electrochemical references are not applied 0 mV. "
            "Peak numbers identify components only within their dataset and Region. "
            "Voltage colours: fixed −1000 to +1000 mV, 50 mV steps (nearest step for colour only; "
            "outside range: grey). Potential axes share the full measured range of all compared datasets.",
            "기술적 비교 전용: 독립 자료마다 자체 전극 기준을 사용합니다. 통합, 공통 전극 기준, "
            "응답 보정, 보정된 Stark 계수 또는 화학적 귀속을 뜻하지 않습니다. 전극 기준 메타데이터는 "
            "미확인입니다. 상대값은 각 자료·피크의 인가 0V 평균을 빼서 0으로 맞추며, 이는 전극 "
            "기준이나 재보정이 아닙니다. OCV와 비전기화학 참조는 인가 0 mV가 아닙니다. "
            "Peak 번호는 자기 자료와 Region 안에서만 성분을 식별합니다. "
            "전압 색상: −1000~+1000 mV, 50 mV 간격 고정(색상만 가장 가까운 단계 적용, 범위 밖은 회색). "
            "전압축은 모든 비교 자료의 전체 측정 범위를 동일하게 사용합니다.",
        )) + "</p>"
        # Stored object, published results, canonical visible ids, full local keys,
        # labels and language: anything else is a redraw of the same evidence.
        self.overview_picture.profiles = list(OVERVIEW_PROFILE_WIDTHS)
        widths = {
            panel: (self.overview_picture.widths.get(panel)
                    if self.overview_picture.widths.get(panel) in OVERVIEW_PROFILE_WIDTHS
                    else OVERVIEW_PROFILE_WIDTHS[0])
            for panel in ("position", "shift", "spectrum")
        }
        key = (
            id(stored), tuple((cohort_id, id(results[cohort_id])) for cohort_id in sorted(results)),
            tuple(comparison_peak_options(stored, results).items()),
            visible, references, tuple(sorted(peaks.items())), tuple(sorted(names.items())),
            tr("en", "ko"), show_spots, order,
            (OVERVIEW_PROFILE_WIDTHS, OVERVIEW_HEIGHT_IN, OVERVIEW_DPI,
             OVERVIEW_TICK_PT, OVERVIEW_CAPTION),
            baseline_cohort_id, baseline_peak, domain,
            tuple(widths.items()),
        )
        if key == self._overview_key:
            return
        prepared = {
            panel: self._overview_cache.get((key[:-1], panel, width))
            for panel, width in widths.items()
        }
        if ready is not None and ready[0] == key:
            prepared.update(ready[1])
        missing = {panel: widths[panel] for panel, value in prepared.items() if value is None}
        if missing:
            def build():
                rendered = {}
                with MATPLOTLIB_LOCK:
                    for panel, width in missing.items():
                        figure, panel_rows = build_dataset_comparison_panel(
                            stored, results, panel, width_in=width / 80, height_in=OVERVIEW_HEIGHT_IN,
                            visible_cohort_ids=visible, selected_peaks=peaks,
                            visible_reference_ids=references, show_spots=show_spots,
                            baseline_cohort_id=baseline_cohort_id, baseline_peak=baseline_peak,
                            voltage_domain=domain,
                            caption=OVERVIEW_CAPTION, tick_pt=OVERVIEW_TICK_PT, **order_options)
                        image = io.BytesIO()
                        try:
                            figure.savefig(image, format="png", dpi=OVERVIEW_DPI)
                        finally:
                            figure.clear()
                        rendered[panel] = (image.getvalue(), panel_rows)
                return rendered

            def publish(rendered):
                # Keep cached panels in this snapshot even if the LRU evicts them.
                self._render_overview((key, {**prepared, **rendered}))

            if self._defer_plot("overview", key, build, publish, self.overview):
                self._overview_key = None
                return
            prepared.update(build())
        self._finish_plot("overview")
        for panel, cached in prepared.items():
            self._overview_cache.put((key[:-1], panel, widths[panel]), cached, len(cached[0]))
        cards = []
        rows = []
        for panel, title, definition in (
                ("position", tr("Position", "위치"), tr(
                    "Stored fitted component centres of individual records vs applied potential; "
                    "OCV is not applied 0 mV.",
                    "개별 기록의 저장된 피팅 성분 중심 대 인가 전위; OCV는 인가 0 mV가 아닙니다.")),
                ("shift", tr("Relative position", "상대값"), tr(
                    "Centre minus each dataset/peak's own applied-0 mV mean; mean ± "
                    "between-SPOT sample SD conditional on that fixed scalar, without propagated "
                    "baseline uncertainty.",
                    "각 자료·피크의 인가 0V 평균을 빼서 0으로 맞춘 값; 고정 기준 조건부 "
                    "평균 ± SPOT 간 표본 SD이며 기준 불확도는 전파하지 않습니다.")),
                ("spectrum", tr("Shape", "스펙트럼 모양"), tr(
                    "Separate selected-Region facets on native grids, y = 0..1. Observed (solid) and fitted "
                    "(dashed) curves share one min-max scale across all potentials per dataset and Region; observed SD "
                    "uses the same scale and is retained in evidence without shading.",
                    "선택한 Region별 원래 격자 패싯, y = 0..1. 자료·Region별 전체 전압의 관측(실선)·피팅(점선) "
                    "곡선에 공통 최소-최대 정규화; 관측 SD는 같은 배율로 근거 데이터에 보존하며 음영은 표시하지 않습니다.")),
        ):
            lower_bound = widths[panel]
            png, panel_rows = prepared[panel]
            encoded = base64.b64encode(png).decode("ascii")
            image_html = (
                f'<img data-overview-width="{lower_bound}" src="data:image/png;base64,{encoded}" '
                f'alt="{escape(title, quote=True)}">')
            rows.extend(panel_rows)
            cards.append(
                f'<section class="sers-overview-card" data-overview-panel="{panel}"'
                + (' style="grid-column:1 / -1"' if panel == "shift" and len(visible) >= 2 else "")
                + "><h4>" + escape(title) + '</h4><p class="sers-muted-note" '
                + f'data-overview-definition="{panel}">' + escape(definition)
                + '</p><div class="sers-overview-images">' + image_html
                + "</div></section>"
            )
        def composed_download() -> io.BytesIO:
            image = io.BytesIO()
            with MATPLOTLIB_LOCK:
                figure, _rows = build_dataset_comparison_figure(
                    stored, results, visible_cohort_ids=visible, selected_peaks=peaks,
                    visible_reference_ids=references, show_spots=show_spots,
                    baseline_cohort_id=baseline_cohort_id, baseline_peak=baseline_peak,
                    voltage_domain=domain, **order_options)
                try:
                    figure.savefig(image, format="png", dpi=OVERVIEW_DPI)
                finally:
                    figure.clear()
            image.seek(0)
            return image

        export_task = None

        async def async_composed_download() -> io.BytesIO:
            # FileDownload awaits this callback before transferring its bytes.
            # Only the immutable selection snapshot reaches the worker.
            nonlocal export_task
            if export_task is None:
                export_task = asyncio.create_task(asyncio.to_thread(composed_download))
            download.loading = download.disabled = True
            try:
                result = await asyncio.shield(export_task)
                return io.BytesIO(result.getvalue())
            except Exception:
                export_task = None
                raise
            finally:
                download.loading = download.disabled = False

        document = pn.state.curdoc
        download = pn.widgets.FileDownload(
            callback=(async_composed_download if document is not None and document.session_context is not None
                      else composed_download), filename="dataset-comparison.png",
            label=tr("Download composed figure", "통합 그림 내려받기"), stylesheets=self._css)
        total, total_references = len(stored.request.cohorts), len(stored.request.references)
        reference_rows = sum(len(stored.references.get(item, ())) for item in references)
        caption = pn.pane.HTML(
            '<p class="sers-muted-note" data-overview-caption="1" '
            f'data-visible="{len(visible)}" data-total="{total}" '
            f'data-references="{len(references)}" data-reference-rows="{reference_rows}"><b>'
            + escape(tr(
                f"{len(visible)} of {total} datasets shown · {len(references)} of {total_references} "
                "references · all metal folder groups together (folder name, unconfirmed)",
                f"자료 {total}개 중 {len(visible)}개 표시 · 참조 {total_references}개 중 {len(references)}개 · "
                "모든 금속 폴더 그룹 함께 (폴더명, 미확인)",
            )) + "</b></p><details data-overview-methods=\"1\"><summary>"
            + escape(tr("Method notes", "방법 설명")) + "</summary><p>" + escape(tr(
                "Position: stored fitted component centres of individual records against applied "
                "potential. Relative position: subtract each dataset/peak's own applied-0 mV mean: "
                "average repeats within each SPOT, then average SPOT means equally. The displayed SD "
                "is descriptive between-SPOT spread conditional on that fixed baseline; baseline "
                "uncertainty is not propagated. OCV is not applied 0 mV. "
                "Shape: separate selected-Region native-grid facets at 0..1; observed and fitted curves "
                "share one min-max scale across all potentials per dataset and Region. Observed SD uses the same affine scale "
                "and is retained in evidence without shading. References have separate native Region facets. "
                "Missing curves and constant full-range intensity stay unavailable. The spectral baseline does not confirm "
                "electrode-reference metadata. Descriptive only: no pooling across "
                "datasets, no calibrated response, no chemical assignment.",
                "위치: 개별 기록의 저장된 피팅 성분 중심 대 인가 전위. 상대값: 각 자료·피크의 인가 0V "
                "평균을 뺍니다. SPOT 안의 반복 측정을 평균한 뒤 SPOT 평균들을 같은 "
                "가중치로 평균합니다. SD는 이 고정 기준 조건부 SPOT 간 기술적 퍼짐이며 기준 불확도는 "
                "전파하지 않습니다. OCV는 인가 0 mV가 아닙니다. 모양: 선택한 Region별 원래 격자 "
                "패싯과 0..1 축; 자료·Region별 전체 전압의 관측·피팅 곡선에 공통 최소-최대 정규화를 적용합니다. 관측 SD도 같은 "
                "변환으로 근거 데이터에 보존하며 음영은 표시하지 않습니다. 참조는 별도 원래 Region 패싯에 표시합니다. "
                "누락 곡선과 전체 범위의 세기가 일정한 경우는 사용 불가입니다. 스펙트럼 기준은 전극 기준 메타데이터 확인이 아닙니다. 기술적 비교 "
                "전용: 자료 간 통합 없음, 보정된 응답 없음, 화학적 귀속 없음.",
            )) + "</p></details>", stylesheets=self._css, sizing_mode="stretch_width",
        )
        picture = self.overview_picture
        picture.object = (
            '<div class="sers-overview-grid" data-overview-figure="1">'
            + "".join(cards) + "</div>"
        )
        withheld = list(dict.fromkeys(
            (str(row["cohort"]), str(row["panel"]), str(row.get("SPOT") or ""), str(row["reason"]))
            for row in rows if row["kind"] == "unavailable"
        ))
        if withheld:
            reasons = (
                '<details class="sers-figure-fold" data-overview-reasons="' + str(len(withheld))
                + '" open><summary>' + escape(tr(
                    f"{len(withheld)} withheld items · exact stored reasons",
                    f"보류 항목 {len(withheld)}개 · 저장된 정확한 이유",
                )) + "</summary><ul>" + "".join(
                    '<li data-cohort-id="' + escape(cohort, quote=True) + '" data-panel="'
                    + escape(panel, quote=True) + '" data-reason="' + escape(reason, quote=True) + '">'
                    + escape(" · ".join(filter(None, (names.get(cohort, cohort), panel, spot, reason))))
                    + "</li>" for cohort, panel, spot, reason in withheld
                ) + "</ul></details>"
            )
        else:
            reasons = '<p class="sers-muted-note" data-overview-reasons="0">' + escape(tr(
                "Nothing withheld from the selected evidence. References appear on the spectrum panel only.",
                "선택한 증거에서 보류 항목 없음. 참조는 스펙트럼 패널에만 표시됩니다.",
            )) + "</p>"
        warnings = list(dict.fromkeys((str(row["cohort"]), str(row["reason"]))
                                     for row in rows if row["kind"] == "warning"))
        if warnings:
            reasons += ('<details class="sers-figure-fold" data-overview-warnings="'
                        + str(len(warnings)) + '" open><summary>' + escape(tr(
                            "WARN · Stored values shown with fit warnings",
                            "WARN · 피팅 경고와 함께 저장값 표시")) + "</summary><ul>"
                        + "".join("<li>" + escape(f"{names.get(cohort, cohort)}: {reason}") + "</li>"
                                  for cohort, reason in warnings) + "</ul></details>")
        self.overview.objects = [caption, picture, download, pn.pane.HTML(
            reasons, stylesheets=self._css, sizing_mode="stretch_width")]
        self._overview_key = key

    def _render_named_peak_shifts(self, results: dict[str, Any], labels: dict[str, str], ready=None) -> None:
        key = tuple((cohort, id(result), labels.get(cohort),
                     tuple((region.region.region_id, region.final_decision.peak_names)
                           for region in result.region_results))
                    for cohort, result in results.items())
        if key == self._named_peak_key:
            return
        document = pn.state.curdoc
        if document is not None and document.session_context is not None and self.named_peak_card.collapsed:
            self._finish_plot("named")
            self._named_peak_key = None
            return
        if ready is None and self._pending_plots.get("named") == key:
            return
        payload = None
        if results:
            from sers_core.named_peak_shift_plotting import build_named_peak_comparison_figure

            results, labels = dict(results), dict(labels)

            def build():
                with MATPLOTLIB_LOCK:
                    figure = build_named_peak_comparison_figure(results, labels)
                    try:
                        image = io.BytesIO()
                        figure.savefig(image, format="png", dpi=120)
                        return image.getvalue()
                    finally:
                        figure.clear()

            if ready is not None and ready[0] == key:
                payload = ready[1]
            elif self._defer_plot("named", key, build,
                                 lambda image: self._render_named_peak_shifts(results, labels, (key, image)),
                                 self.named_peak_shifts):
                self._named_peak_key = None
                return
            else:
                payload = build()
        self._finish_plot("named")
        self.named_peak_shifts.clear()
        if not results:
            self.named_peak_shifts.append(theme.wrapping_prose(tr(
                "Stored fitted peak centres are unavailable. Loading does not refit the source.",
                "저장된 피크 중심값이 없습니다. 불러오기 과정에서 다시 피팅하지 않습니다.",
            ), stylesheets=self._css))
        else:
            encoded = base64.b64encode(payload).decode("ascii")
            self.named_peak_shifts.append(pn.pane.HTML(
                '<div class="sers-figure-scroll" style="overflow-x:auto;max-width:100%;">'
                f'<img src="data:image/png;base64,{encoded}" data-named-peak-shifts="1" '
                'alt="Named peak relative shifts across regions and folders" '
                'style="display:block;width:100%;min-width:680px;height:auto;"></div>',
                stylesheets=self._css, sizing_mode="stretch_width",
            ))
        self._named_peak_key = key

    def _render_figure(self, ready=None) -> None:
        stored = self.state.stored
        # The molecule choice, inside the side-by-side tab, selects only that
        # figure; the other tabs always show every molecule of the chosen metal
        # group, and each figure's caption says which.
        key = (id(stored), self.metal.value, self.molecule.value, self.figure_tabs.active)
        if key == self._figure_key:
            return
        document = pn.state.curdoc
        if document is not None and document.session_context is not None and self.detail_card.collapsed:
            self._finish_plot("detail")
            self._figure_key = None
            return
        if ready is None and self._pending_plots.get("detail") == key:
            return
        self._finish_plot("detail")
        for column in self.figure_columns:
            column.clear()
        column = self.figure_columns[self.figure_tabs.active]
        if stored is None or self.metal.value is None:
            column.append(theme.wrapping_prose(tr("Figures appear after a completed run or load.",
                                         "실행 완료 또는 불러오기 뒤에 그림을 표시합니다."),
                                               stylesheets=self._css))
        else:
            metal = self.metal.value
            index = self.figure_tabs.active
            molecule = self.molecule.value
            if index >= 3 and molecule is None:
                column.append(theme.wrapping_prose(tr("No applied cohorts for a side-by-side view.",
                                                    "나란히 볼 인가 전위 코호트가 없습니다."),
                                                   stylesheets=self._css))
                self._figure_key = key
                return
            def build():
                with MATPLOTLIB_LOCK:
                    if index < 2:
                        figure, _rows = build_slope_figure(stored, metal, "Q1" if index == 0 else "Q2")
                    elif index == 2:
                        figure, _rows = build_shape_figure(stored, metal)
                    else:
                        figure, _rows = build_side_by_side_figure(stored, molecule, metal)
                    try:
                        image = io.BytesIO()
                        width_px = round(figure.get_figwidth() * 120)
                        figure.savefig(image, format="png", dpi=120)
                        return image.getvalue(), width_px
                    finally:
                        figure.clear()

            if ready is not None and ready[0] == key:
                payload, width_px = ready[1]
            elif self._defer_plot("detail", key, build, lambda image: self._render_figure((key, image)), column):
                self._figure_key = None
                return
            else:
                payload, width_px = build()
            column.append(self._figure_caption(stored, metal, index))
            # An <img> sized by its width leaves no empty band under the figure; on a
            # phone it keeps a readable width and scrolls inside its own box.
            encoded = base64.b64encode(payload).decode("ascii")
            alt = escape(tr("Comparison figure", "비교 그림"))
            column.append(pn.pane.HTML(
                '<div class="sers-figure-scroll" style="overflow-x:auto;max-width:100%;">'
                f'<img src="data:image/png;base64,{encoded}" alt="{alt}" data-comparison-figure="1" '
                f'style="display:block;width:100%;max-width:{width_px}px;'
                f'min-width:{min(720, width_px)}px;height:auto;"></div>',
                sizing_mode="stretch_width", stylesheets=self._css,
            ))
        self._figure_key = key

    def _figure_caption(self, stored: Any, metal: str, index: int) -> pn.pane.HTML:
        """Which molecules and which quantity the shown figure covers."""
        reference_rows = sum(
            len(stored.references.get(entry.reference_id, ())) for entry in stored.request.references
            if metal_group(entry.metal_folder_label) == metal
        )
        if index < 3:
            molecules = ", ".join(dict.fromkeys(
                [entry.molecule for entry in stored.request.cohorts if entry.metal_group == metal]
                + [entry.molecule for entry in stored.request.references
                   if metal_group(entry.metal_folder_label) == metal]
            ))
            scope = tr(f"{metal} · all molecules ({molecules})", f"{metal} · 전체 분자 ({molecules})")
            attributes = 'data-figure-scope="all-molecules"'
        else:
            molecule = str(self.molecule.value)
            scope = tr(f"{metal} · {molecule} only", f"{metal} · {molecule}만")
            attributes = 'data-figure-scope="selected-molecule" data-molecule="' + escape(molecule, quote=True) + '"'
        meaning = (
            tr("Region-window C: the centroid in the region window, OLS slope per SPOT ±1 SE. "
               "A different quantity from the model centre.",
               "영역 창 C: 영역 창 안의 무게중심, SPOT별 OLS 기울기 ±1 SE. 모델 중심과 다른 양입니다."),
            tr("Model centre: the stored fitted component centres, GLS slope ±1 SE, one row per "
               "component. A different quantity from region-window C.",
               "모델 중심: 저장된 피팅 성분 중심, GLS 기울기 ±1 SE, 성분마다 한 줄. 영역 창 C와 다른 양입니다."),
            tr("Within-SPOT mean shape on native grids; shading is SPOT spread, not SE.",
               "원래 격자의 SPOT 내 평균 모양; 음영은 SE가 아니라 SPOT 간 퍼짐입니다."),
            tr("Experiments are columns; rows are C slope, model-centre slope, relative A and shape.",
               "실험이 열이고, 행은 C 기울기·모델 중심 기울기·상대 A·모양입니다."),
        )[index]
        if index == 0 and not reference_rows:
            meaning += " " + tr("No reference data for this metal group.", "이 금속 그룹의 참조 자료 없음.")
        return pn.pane.HTML(
            f'<p class="sers-muted-note" {attributes} data-quantity="'
            + ("Q1", "Q2", "Q4", "side-by-side")[index]
            + '" data-metal="' + escape(metal, quote=True) + f'" data-reference-rows="{reference_rows}"><b>'
            + escape(scope) + "</b> · " + escape(meaning) + "</p>",
            stylesheets=self._css, sizing_mode="stretch_width",
        )

    def run_layout(self) -> pn.Column:
        """Per-cohort model decisions, the new output folder, run and cancel."""
        return self._run_layout

    def results_layout(self) -> pn.Column:
        """The published or loaded comparison: states, windows, figures, references."""
        return self._results_layout

    def layout(self) -> pn.Column:
        """Loader, run and results together, for the single-dataset compare tab."""
        return self._layout
