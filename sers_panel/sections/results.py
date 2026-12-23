"""Steps 4 and 6: the final run and reviewed export.

The export gate is the notebook's triple: a result exists, it carries a plan,
and it no longer carries a draft. A draft still attached means the result was
superseded by a later edit and must not be written out.
"""

from __future__ import annotations

import base64
from collections import Counter
from html import escape
import io
import re
import json
import time
from pathlib import Path
from typing import Any, cast

import pandas as pd
import panel as pn

from .. import theme
from ..folder_preferences import default_folder
from ..state import SessionState, SubmitForm
from ..display import (
    model_label, potential_sort_value, progress_items, region_names, short_record_names,
    substeps_html,
)
from ..widgets import AccessibleCheckbox
from ..permission_display import center_permission_html
from ..random_refit import RandomRefitControls
from sers_core import workspace_ux as ux
from sers_core.ui_text import count_noun, tr
from sers_core.reference_records import reference_peak_repeat_summary, reference_peak_rows
from sers_core.workspace_ux import (
    format_number_ko, format_path_notice_ko, format_rejection_ko,
    format_review_binding_ko, format_status_ko, format_warning_ko,
    result_intensity_unit,
)


#: Result tabs: summary first, then anomalies, interpretation, evidence and the
#: registered report. Each entry is a (registry category, figure name) pair.
RESULT_TAB_FIGURES: dict[str, tuple[tuple[str, str], ...]] = {
    "overview": (("voltage", "spot-mean-voltage-fit"), ("voltage", "spot-mean-selection"),
                 ("voltage", "voltage-set-mean"),
                 ("voltage", "joint-center-voltage"), ("quality", "reference-fit-residual"),
                 ("voltage", "component-trajectories")),
    "fits": (("quality", "residual-atlas"), ("quality", "representative-fit-residual"),
             ("quality", "reference-fit-residual"),
             ("voltage", "spot-mean-voltage-fit"), ("voltage", "spot-mean-selection"),
             ("voltage", "global-fit-voltage-set"),
             ("voltage", "voltage-set-mean"),
             ("quality", "joint-component-overlay")),
    "dependence": (("voltage", "peak-vs-potential"), ("voltage", "peak-vs-potential-exclude-outlier"),
                   ("voltage", "component-trajectories"),
                   ("voltage", "named-peak-relative-shift"),
                   ("voltage", "protocol-observables"),
                   ("voltage", "spot-slope-small-multiples"),
                   ("voltage", "spot-mean-slope")),
    "evidence": (("evidence", "global-model-evidence"), ("evidence", "shape-summary"),
                 ("evidence", "voltage-matrix-qc")),
    "report": (("voltage", "aggregate-slope-forest"),),
}


def result_tab_labels() -> dict[str, str]:
    return {
        "overview": tr("Overall trend", "전체 흐름"),
        "fits": tr("Fits and anomalies", "피팅·이상 기록"),
        "dependence": tr("Potential dependence", "전위 의존성"),
        "evidence": tr("Model and preprocessing evidence", "모델·전처리 근거"),
        "report": tr("Registered report and publication", "등록 보고서·출판"),
    }


def tab_figures_for_region(registry: Any, region: str, status_rows: Any) -> dict[str, list[tuple[str, str]]]:
    available = {(category, name) for category in ("quality", "voltage", "evidence", "publication")
                 for name, _label in registry.choices(category, region)}
    status = next((row for row in status_rows if row["region_id"] == region), None)
    tabs: dict[str, list[tuple[str, str]]] = {}
    for key, pairs in RESULT_TAB_FIGURES.items():
        chosen = [pair for pair in pairs if pair in available]
        if key == "evidence" and status is not None and status["qc_fully_normal"]:
            chosen = [pair for pair in chosen if pair[1] != "voltage-matrix-qc"]
        if key == "report":
            chosen += [("publication", name) for name, _label in registry.choices("publication", region)]
        if chosen:
            tabs[key] = chosen
    return tabs


def split_figure_choice(value: Any) -> tuple[str | None, str | None]:
    if not value or "|" not in str(value):
        return None, None
    category, name = str(value).split("|", 1)
    return category, name


def _csv_rows(data: bytes | None) -> int | None:
    """Data rows in a prepared CSV (header excluded), or None without one."""
    if data is None:
        return None
    import csv

    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    return max(len(rows) - 1, 0)


def default_export_dir() -> str:
    return str(Path(default_folder()) / "output" / "panel-result")


#: Stable column keys of the per-record result table; display titles follow
#: the interface language through :func:`_column_titles`.
RECORD_COLUMNS: tuple[str, ...] = (
    "region", "record", "spot", "potential_v", "model", "component",
    "center_cm1", "height", "area", "fwhm_cm1", "reduced_chi2", "warnings",
    "center_uncertainty", "height_uncertainty", "area_uncertainty",
    "fwhm_uncertainty", "details",
)

#: Stable column keys of the failed-fit ledger.
FAILED_FIT_COLUMNS: tuple[str, ...] = (
    "region", "record", "spot", "potential_v", "model", "reason", "warnings",
    "details",
)


def _column_titles() -> dict[str, str]:
    """Column headings of both result tables in the active language."""
    return {
        "region": tr("Region", "영역"),
        "record": tr("Record", "기록"),
        "spot": "SPOT",
        "potential_v": tr("Potential (V)", "전위 (V)"),
        "model": tr("Model", "모델"),
        "component": tr("Component", "성분"),
        "center_cm1": tr("Center (cm⁻¹)", "중심 (cm⁻¹)"),
        "height": tr("Height", "높이"),
        "area": tr("Area", "면적"),
        "fwhm_cm1": "FWHM (cm⁻¹)",
        "reduced_chi2": tr("Reduced χ²", "축소 χ²"),
        "warnings": tr("Warnings", "경고"),
        "center_uncertainty": tr("Center uncertainty", "중심 불확도"),
        "height_uncertainty": tr("Height uncertainty", "높이 불확도"),
        "area_uncertainty": tr("Area uncertainty", "면적 불확도"),
        "fwhm_uncertainty": tr("FWHM uncertainty", "FWHM 불확도"),
        "reason": tr("Reason", "사유"),
        "details": tr("Details", "상세"),
    }


class ResultSection:
    """Final analysis, gallery preview and the two export actions."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self._registry: Any = None
        self._registry_key = None
        self._preview_key = None
        self._preview_html = ""
        self._review_syncing = False
        self._prepared_key = None
        css = [theme.component_css()]

        self.final_button = pn.widgets.Button(
            label=tr("Run final analysis", "최종 분석 실행"),
            color="primary", disabled=True,
            stylesheets=css,
            description=tr("Every selected region needs a confirmed fitting model.",
                           "선택한 모든 영역의 피팅 모델을 확정해야 합니다."))
        self.final_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", margin=0, stylesheets=css)
        )

        def _run_final(_event: Any) -> None:
            if not self.state.confirm_discard(("run_final",), self.final_discard_notice):
                return
            self.state.execute(
                self.state.workflow.run_final,
                tr("Final fit · slope analysis", "최종 피팅 · 기울기 분석"),
            )

        self.final_button.on_click(_run_final)
        #: Why the final analysis cannot run yet, or what it will cover.
        self.final_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.random_refit = RandomRefitControls(state)

        self.summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        titles = _column_titles()
        self.per_record_table = pn.widgets.Tabulator(
            pd.DataFrame(columns=list(RECORD_COLUMNS)),
            titles={key: titles[key] for key in RECORD_COLUMNS},
            formatters={"details": {"type": "html"}},
            disabled=True, show_index=False, selectable=False,
            pagination="local", page_size=12,
            sizing_mode="stretch_width", stylesheets=css,
            configuration=theme.tabulator_configuration(),
        )
        self.failed_fit_ledger = pn.widgets.Tabulator(
            pd.DataFrame(columns=list(FAILED_FIT_COLUMNS)),
            titles={key: titles[key] for key in FAILED_FIT_COLUMNS},
            formatters={"details": {"type": "html"}},
            disabled=True, show_index=False, selectable=False,
            pagination="local", page_size=12,
            sizing_mode="stretch_width", stylesheets=css,
            configuration=theme.tabulator_configuration(),
        )
        self.reference_peaks = pn.widgets.Tabulator(
            pd.DataFrame(columns=[
                "region", "record", "center_cm1", "fit_se_cm1",
                "spot", "reference", "model", "component", "reason",
            ]),
            titles={
                "region": tr("Region", "영역"), "record": tr("Record", "기록"),
                "spot": "SPOT", "reference": tr("Reference", "참조"),
                "model": tr("Model", "모델"),
                "component": tr("Component", "성분"),
                "center_cm1": tr("Centre (cm⁻¹)", "피크 위치 (cm⁻¹)"),
                "fit_se_cm1": tr("Fit SE (cm⁻¹)", "피팅 표준오차 (cm⁻¹)"),
                "reason": tr("Unavailable reason", "산출 불가 사유"),
            },
            disabled=True, show_index=False, selectable=False,
            pagination="local", page_size=8, sizing_mode="stretch_width",
            stylesheets=css, configuration=theme.tabulator_configuration(),
        )
        self.reference_repeats = pn.widgets.Tabulator(
            pd.DataFrame(columns=[
                "region", "spot", "n", "mean_cm1", "sd_cm1", "failed", "unavailable",
                "reference", "model", "component", "min_cm1", "max_cm1",
                "range_cm1", "folder",
            ]),
            titles={
                "region": tr("Region", "영역"), "folder": tr("Folder", "폴더"),
                "spot": "SPOT", "reference": tr("Reference", "참조"),
                "model": tr("Model", "모델"),
                "component": tr("Component", "성분"),
                "n": tr("Usable repeats (n)", "유효 반복 수 (n)"),
                "failed": tr("Failed fits", "피팅 실패"),
                "unavailable": tr("Withheld centres", "위치 산출 불가"),
                "mean_cm1": tr("Mean (cm⁻¹)", "평균 위치 (cm⁻¹)"),
                "sd_cm1": tr("Repeat SD (cm⁻¹)", "반복 표준편차 (cm⁻¹)"),
                "min_cm1": tr("Min (cm⁻¹)", "최솟값 (cm⁻¹)"),
                "max_cm1": tr("Max (cm⁻¹)", "최댓값 (cm⁻¹)"),
                "range_cm1": tr("Range (cm⁻¹)", "범위 폭 (cm⁻¹)"),
            },
            disabled=True, show_index=False, selectable=False,
            pagination="local", page_size=8, sizing_mode="stretch_width",
            stylesheets=css, configuration=theme.tabulator_configuration(),
        )
        self.reference_results = pn.Column(
            pn.pane.HTML(
                '<h3 class="sers-heading">' + tr(
                    "OCV / reference peak errors", "OCV / 참조 피크 오차",
                ) + '</h3><p class="sers-muted-note">' + tr(
                    "References are fitted individually, not as 0 V. Fit SE is the "
                    "model-conditional uncertainty of one fitted centre. Repeat SD "
                    "is the sample standard deviation of centres within the same "
                    "folder, SPOT, region and model/component (n ≥ 2). It is not "
                    "a confidence interval or an independent-electrode error. "
                    "Blank values are unavailable, never zero.",
                    "참조 스펙트럼은 0 V로 취급하지 않고 각각 독립 피팅합니다. "
                    "피팅 표준오차는 개별 피크 위치의 모델 조건부 불확도입니다. "
                    "반복 표준편차는 같은 폴더·SPOT·영역·모델/성분의 피크 위치 "
                    "표본 표준편차(n ≥ 2)이며 신뢰구간이나 독립 전극 간 오차가 "
                    "아닙니다. 빈 값은 산출 불가이며 0이 아닙니다.",
                ) + "</p>", stylesheets=css, sizing_mode="stretch_width",
            ),
            self.reference_repeats, self.reference_peaks,
            visible=False, stylesheets=css, sizing_mode="stretch_width",
        )

        self.region_select = pn.widgets.Select(label=tr("Result region", "결과 영역"),
                                               options={}, stylesheets=css)
        self.category_select = pn.widgets.Select(label=tr("Result view", "결과 보기"),
                                                 options={}, stylesheets=css)
        self.figure_select = pn.widgets.Select(label=tr("Figure", "그림"), options={},
                                               sizing_mode="stretch_width",
                                               stylesheets=css)
        self.spot_select = pn.widgets.Select(label="Spot", options={}, stylesheets=css)
        self.voltage_select = pn.widgets.Select(label=tr("Potential", "전위"), options={},
                                                stylesheets=css)
        self.exclude_low_r2 = AccessibleCheckbox(
            label=tr("Highlight low-R² SPOTs (median − 3×MAD · mean unchanged)",
                     "R²가 낮은 SPOT 강조 (중앙값 − 3×MAD · 평균은 그대로)"),
            value=False, visible=False, stylesheets=css)
        # SPOTs averaged in the "checked vs all" view; display only.
        self.spot_checks = pn.widgets.CheckBoxGroup(
            label=tr("SPOTs in the checked mean", "평균에 넣을 SPOT"), options=[], value=[],
            inline=True, visible=False, stylesheets=css)
        self.spot_checks_label = pn.pane.HTML(
            '<p class="sers-muted-note">' + tr(
                "SPOTs in the checked mean (uncheck to leave a SPOT out; the all-SPOT mean stays as reference)",
                "평균에 넣을 SPOT (체크를 풀면 그 SPOT을 뺍니다. 전체 SPOT 평균은 기준선으로 남습니다)",
            ) + '</p>', visible=False, sizing_mode="stretch_width", stylesheets=css)
        # The figure on screen as a vector file; built on demand, display only.
        self.download_pdf = pn.widgets.FileDownload(
            callback=lambda: self._figure_file("pdf"), filename="figure.pdf",
            label=tr("Download PDF", "PDF 내려받기"), color="default", embed=False,
            visible=False, stylesheets=css)
        self.download_svg = pn.widgets.FileDownload(
            callback=lambda: self._figure_file("svg"), filename="figure.svg",
            label=tr("Download SVG", "SVG 내려받기"), color="default", embed=False,
            visible=False, stylesheets=css)
        for widget in (self.region_select, self.category_select):
            widget.param.watch(lambda _e: self._sync_gallery_options(), "value")
        for widget in (self.figure_select, self.spot_select, self.voltage_select,
                       self.exclude_low_r2, self.spot_checks):
            widget.param.watch(lambda _e: self.render_preview(), "value")

        self.preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.status_strip = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.publication_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self._status_rows: list[dict[str, Any]] = []

        self.export_path = pn.widgets.TextInput(
            label=tr("New output folder", "새 저장 폴더"), value=default_export_dir(),
            sizing_mode="stretch_width", stylesheets=css)
        self._ordinary_form = SubmitForm(
            {"destination": self.export_path},
            submit_label=tr("Save analysis results", "분석 결과 저장"),
            on_submit=lambda values: self.state.execute(
                lambda destination=str(values["destination"]):
                    self.state.workflow.export_result(destination),
                tr("Save separate analysis report", "별도 분석 보고서 저장")),
            stylesheets=css)
        self.export_button = self._ordinary_form.submit_button
        self._sensitivity_form = SubmitForm(
            {"destination": self.export_path},
            submit_label=tr("Save publication package", "출판 패키지 저장"),
            on_submit=lambda values: self.state.execute(
                lambda destination=str(values["destination"]):
                    self.state.workflow.export_publication(destination),
                tr("Separate publication package · sensitivity analysis",
                   "별도 출판 패키지 · 민감도 분석")),
            stylesheets=css)
        self.publication_button = self._sensitivity_form.submit_button
        self.export_paths = pn.pane.HTML(sizing_mode="stretch_width",
                                         stylesheets=css)
        self._build_reviewed_controls(css)

        self.state.subscribe(self.render)
        self.render()

    def _build_reviewed_controls(self, css: list[str]) -> None:
        workflow = self.state.workflow
        self.prepare_result_review_button = pn.widgets.Button(
            label=tr("Prepare result review evidence (no refit)",
                     "결과 검토 근거 준비 (재피팅 없음)"), stylesheets=css)
        self.prepare_result_review_button.on_click(lambda _event: self.state.execute(
            workflow.prepare_a_result_review,
            tr("Prepare result and evidence", "결과·근거 준비")))
        self.approve_result_review_button = pn.widgets.Button(
            label=tr("Approve current result and evidence review",
                     "현재 결과·근거 검토 승인"), stylesheets=css)
        self.approve_result_review_button.on_click(lambda _event: self.state.execute(
            workflow.approve_a_result_review, tr("Approve result review", "결과 검토 승인"),
            background=False, defer=True))
        self.result_review_evidence = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)
        #: The next action in the result and evidence review, in words.
        self.review_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.reference_download = pn.widgets.FileDownload(
            label=tr("Check result and evidence JSON", "결과·근거 JSON 확인"),
            filename="a-result-evidence.json",
            callback=self._reference_bytes, disabled=True, stylesheets=css)
        self.figure_type_select = pn.widgets.Select(
            label=tr("Figure to prepare", "준비할 그림"), options={
                tr("Select · figure type", "선택 · 그림 종류"): None,
                tr("Raw-data fit and residual", "원자료 피팅과 잔차"): "native_fit_residual",
                tr("Position · height by potential", "전위별 위치·높이"):
                    "potential_position_intensity",
                tr("ROI area · FWHM by potential", "전위별 ROI 면적·FWHM"): "area_fwhm",
            }, stylesheets=css)
        self.figure_region_select = pn.widgets.Select(
            label=tr("Figure region", "그림 영역"),
            options={tr("Select · region", "선택 · 영역"): None}, stylesheets=css)
        self.figure_record_select = pn.widgets.Select(
            label=tr("Raw-data record", "원자료 기록"),
            options={tr("Select · record", "선택 · 기록"): None},
            sizing_mode="stretch_width", stylesheets=css)
        self.figure_records_select = pn.widgets.MultiChoice(
            label=tr("Records by potential", "전위별 기록"),
            options={}, value=[],
            placeholder=tr("Records by potential", "전위별 기록"),
            sizing_mode="stretch_width",
            # Up to ~45 long record chips: keep the list scrollable instead of a page-long column.
            stylesheets=[*css, ".choices__list--multiple { display: block; max-height: 12rem; "
                         "overflow-y: auto; }"])
        self.figure_components_select = pn.widgets.MultiChoice(
            label=tr("Components", "성분"), options={}, value=[], stylesheets=css,
            placeholder=tr("Components", "성분"))
        self.figure_width_input = pn.widgets.FloatInput(
            label=tr("Figure width (mm)", "그림 폭 (mm)"), value=None, start=0,
            placeholder=tr("Figure width (mm)", "그림 폭 (mm)"), stylesheets=css)
        self.figure_height_input = pn.widgets.FloatInput(
            label=tr("Figure height (mm)", "그림 높이 (mm)"), value=None, start=0,
            placeholder=tr("Figure height (mm)", "그림 높이 (mm)"), stylesheets=css)
        self.figure_svg_checkbox = AccessibleCheckbox(
            label=tr("Add SVG (PDF · 600 dpi PNG always included)",
                     "SVG 추가 (PDF·600 dpi PNG 필수)"), value=False, stylesheets=css)
        self.figure_form = SubmitForm(
            {
                "family": self.figure_type_select, "region": self.figure_region_select,
                "record": self.figure_record_select, "records": self.figure_records_select,
                "components": self.figure_components_select,
                "width": self.figure_width_input, "height": self.figure_height_input,
                "svg": self.figure_svg_checkbox,
            },
            submit_label=tr("Prepare selected figure · CSV (no refit)",
                            "선택 그림·CSV 준비 (재피팅 없음)"),
            on_submit=self._on_prepare_reviewed_figure, stylesheets=css)
        self.prepare_figure_button = self.figure_form.submit_button
        self.figure_approval_form = SubmitForm(
            {"destination": self.export_path},
            submit_label=tr("Approve figure · CSV · new folder (final approval)",
                            "그림·CSV·새 폴더 최종 승인"),
            on_submit=self._on_approve_reviewed_figure, stylesheets=css)
        self.approve_figure_button = self.figure_approval_form.submit_button
        self.reviewed_export_button = pn.widgets.Button(
            label=tr("Save approved PDF · PNG · CSV package",
                     "승인한 PDF·PNG·CSV 패키지 저장"),
            disabled=True, stylesheets=css)
        self.reviewed_export_button.on_click(self._on_save_reviewed)
        self.reviewed_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: Step 6's own three parts, and the words under each gated button.
        self.save_progress = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.approve_gate = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.save_gate = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: A prepared, current figure folds to one line until "Edit" reopens it.
        self._editing_figure = False
        #: While a figure is prepared: its record count and start time, shown in 6.1.
        self._figure_preparing: tuple[int, str] | None = None
        self.figure_progress = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css,
                                            visible=False)
        self.prepared_summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.edit_figure_button = pn.widgets.Button(
            label=tr("Edit figure or size", "그림·크기 수정"), stylesheets=css)
        self.edit_figure_button.on_click(self._on_edit_figure)
        self.select_all_records_button = pn.widgets.Button(
            label=tr("Select all listed records", "목록의 모든 기록 선택"), stylesheets=css)
        self.select_all_records_button.on_click(self._on_select_all_records)
        self.binding_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.prepared_files = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.figure_inputs = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        self.prepared_figure_pane = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css)
        self.data_download = pn.widgets.FileDownload(
            label=tr("Check the figure's exact CSV", "그림의 정확한 CSV 확인"),
            filename="plotted-data.csv",
            callback=self._prepared_data_bytes, disabled=True, stylesheets=css)
        for widget in self.figure_form.widgets.values():
            widget.param.watch(self._on_figure_draft_changed, "value")
        self.export_path.param.watch(self._on_destination_changed, "value")

    def _reference_bytes(self) -> io.BytesIO:
        references = self.state.workflow.a_result_references
        if references is None:
            raise ValueError(tr("Prepare the current result review evidence first.",
                                "현재 결과 검토 근거를 먼저 준비하세요."))
        return io.BytesIO(json.dumps({
            "result": references.result_ref.to_dict(),
            "evidence": references.evidence_ref.to_dict(),
        }, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8"))

    def _prepared_data_bytes(self) -> io.BytesIO:
        data = self.state.workflow.a_prepared_data
        if data is None:
            raise ValueError(tr("Prepare the figure and CSV first.",
                                "그림·CSV를 먼저 준비하세요."))
        return io.BytesIO(data.csv_bytes)

    def _sync_reviewed_scope(self) -> None:
        workflow = self.state.workflow
        result = workflow.result
        self._review_syncing = True
        try:
            regions = (
                result.region_results
                if result is not None and result.plan is not None and result.draft is None
                else ()
            )
            options: dict[str, str | None] = {tr("Select · region", "선택 · 영역"): None}
            names = region_names(region.region.region_id for region in regions)
            options.update({
                f"{names[region.region.region_id]} · "
                f"{region.region.bounds_cm1[0]:,.0f}–{region.region.bounds_cm1[1]:,.0f} cm⁻¹":
                region.region.region_id
                for region in regions
            })
            self.figure_region_select.options = options
            if self.figure_region_select.value not in options.values():
                self.figure_region_select.value = None
            region = next((
                item for item in regions
                if item.region.region_id == self.figure_region_select.value
            ), None)
            records = {}
            if region is not None and result is not None and result.plan is not None:
                for index, fit in enumerate(region.fits, start=1):
                    reference = (
                        "OCV" if fit.voltage_label == "OCV" else
                        tr("no potential recorded", "전위 기록 없음")
                    )
                    label = (
                        f"{index} · {fit.spot_folder}/{Path(fit.filepath).name} · "
                        f"{format_number_ko(fit.voltage, 'voltage') if fit.is_voltage_applied else reference} · "
                        f"{format_status_ko('fit', 'fit_success' if fit.success else 'fit_failed')}"
                    )
                    records[label] = fit.filepath
            self.figure_record_select.options = {
                tr("Select · record", "선택 · 기록"): None, **records}
            if self.figure_record_select.value not in records.values():
                self.figure_record_select.value = None
            self.figure_records_select.options = records
            self.figure_records_select.value = [
                value for value in self.figure_records_select.value if value in records.values()
            ]
            count = 0
            if region is not None and result is not None and result.plan is not None:
                decision = next(
                    item for item in result.plan.final_decisions
                    if item.region_id == region.region.region_id
                )
                count = decision.choice.component_count
            self.figure_components_select.options = {
                tr(f"Component {index + 1}", f"성분 {index + 1}"): index
                for index in range(count)
            }
            self.figure_components_select.value = [
                index for index in self.figure_components_select.value if index < count
            ]
            native = self.figure_type_select.value == "native_fit_residual"
            self.figure_record_select.visible = native
            self.figure_records_select.visible = not native
            self.select_all_records_button.visible = not native and bool(records)
        finally:
            self._review_syncing = False

    def _figure_snapshot(self, values: dict[str, Any]):
        from sers_core.publication_export import FixedPageSpec
        from sers_core.reviewed_a_publication import AFigureSelection

        result = self.state.workflow.result
        if result is None or result.plan is None or result.draft is not None:
            raise ValueError(tr("A step-4 final analysis result is required.",
                                "4단계 최종 분석 결과가 필요합니다."))
        decisions = [
            item for item in result.plan.final_decisions
            if item.region_id == values["region"]
        ]
        if len(decisions) != 1:
            raise ValueError(tr("Select a region of the current result.",
                                "현재 결과의 영역을 선택하세요."))
        choice = decisions[0].choice
        record_ids = (
            (values["record"],) if values["family"] == "native_fit_residual"
            else tuple(values["records"])
        )
        selection = AFigureSelection(
            values["family"], values["region"],
            f"{choice.family}/{choice.component_count}",
            record_ids, tuple(values["components"]),
        )
        spec = FixedPageSpec(
            float(values["width"]), float(values["height"]),
            formats=("pdf", "png", "svg") if values["svg"] else ("pdf", "png"),
        )
        return selection, spec

    def _figure_missing(self) -> list[str]:
        """Inputs the figure still needs, named as the analyst sees them.

        This only gates the button and explains why; the action itself still
        acts on the submitted snapshot.
        """
        missing = []
        family = self.figure_type_select.value
        if family is None:
            missing.append(tr("Figure type", "그림 종류"))
        if self.figure_region_select.value is None:
            missing.append(tr("Figure region", "그림 영역"))
        if family == "native_fit_residual":
            if self.figure_record_select.value is None:
                missing.append(tr("Raw-data record", "원자료 기록"))
        elif family is not None and not self.figure_records_select.value:
            missing.append(tr("Records by potential", "전위별 기록"))
        if not self.figure_components_select.value:
            missing.append(tr("Components (at least one)", "성분 (하나 이상)"))
        for label, widget in ((tr("Figure width", "그림 폭"), self.figure_width_input),
                              (tr("Figure height", "그림 높이"), self.figure_height_input)):
            value = widget.value
            if value is None or not value > 0:
                missing.append(f"{label} (mm)")
        return missing

    def _on_figure_draft_changed(self, _event: Any) -> None:
        if self._review_syncing:
            return
        self._sync_reviewed_scope()
        self.figure_form.invalidate()
        self.figure_approval_form.invalidate()
        workflow = self.state.workflow
        if not workflow.busy and workflow.a_figure_review is not None:
            workflow.clear_a_figure_review()
        self._render_reviewed()

    def _on_destination_changed(self, _event: Any) -> None:
        self.figure_approval_form.invalidate()
        workflow = self.state.workflow
        if not workflow.busy and workflow.a_figure_review is not None:
            workflow.clear_a_figure_review()
        self._render_reviewed()

    def _on_select_all_records(self, _event: Any) -> None:
        """Fill the records choice with every listed record; preparing still needs the analyst."""
        self.figure_records_select.value = list(self.figure_records_select.options.values())

    def _on_edit_figure(self, _event: Any) -> None:
        """Reopen the prepared figure's inputs. Presentation only."""
        self._editing_figure = True
        self._render_save_parts()

    def _on_prepare_reviewed_figure(self, values: dict[str, Any]) -> None:
        self._editing_figure = False
        try:
            selection, spec = self._figure_snapshot(values)
        except (TypeError, ValueError) as error:
            self.state.notice = str(error)
            self.state.notice_label = tr("Prepare selected figure · CSV", "선택 그림·CSV 준비")
            self.state.refresh(force=True)
            return
        self.figure_approval_form.invalidate()
        self._figure_preparing = (len(selection.record_ids), time.strftime("%H:%M:%S"))
        self.state.execute(
            lambda: self.state.workflow.prepare_a_figure(selection, spec),
            tr("Prepare selected figure · CSV", "선택 그림·CSV 준비"))

    def _prepared_matches_submission(self) -> bool:
        prepared = self.state.workflow.a_prepared_figure
        values = self.figure_form.value
        if prepared is None or values is None:
            return False
        try:
            selection, spec = self._figure_snapshot(values)
        except (TypeError, ValueError):
            return False
        return prepared.selection == selection and prepared.spec == spec

    def _on_approve_reviewed_figure(self, values: dict[str, Any]) -> None:
        if not self._prepared_matches_submission():
            self.state.notice = tr(
                "Prepare the figure and CSV for the current selection and size first.",
                "현재 선택·크기의 그림과 CSV를 먼저 준비하세요.")
            self.state.notice_label = tr("Final approval · figure · data · destination",
                                         "그림·데이터·목적지 최종 승인")
            self.state.refresh(force=True)
            return
        destination = str(values["destination"])
        self.state.execute(
            lambda: self.state.workflow.approve_a_figure_review(destination),
            tr("Final approval · figure · data · destination", "그림·데이터·목적지 최종 승인"),
            background=False, defer=True)

    def _on_save_reviewed(self, _event: Any) -> None:
        receipt = self.state.workflow.a_figure_review
        if (
            receipt is None or self.figure_approval_form.value is None
            or not self._prepared_matches_submission()
        ):
            self.state.notice = tr(
                "Give final approval to the current figure · CSV and the new output folder.",
                "현재 그림·CSV와 새 저장 폴더를 최종 승인하세요.")
            self.state.notice_label = tr("Save approved result package", "승인한 결과 패키지 저장")
            self.state.refresh(force=True)
            return
        destination = receipt.destination
        self.state.execute(
            lambda: self.state.workflow.export_reviewed_a_package(destination),
            tr("Save approved result package", "승인한 결과 패키지 저장"))

    def _render_reviewed(self) -> None:
        workflow = self.state.workflow
        if not workflow.busy:
            self._sync_reviewed_scope()
        references = workflow.a_result_references
        result_review = workflow.a_result_review
        self.prepare_result_review_button.disabled = self._export_blocked()
        self.approve_result_review_button.disabled = workflow.busy or references is None
        # Only the next action of the review is filled: prepare, then approve.
        self.prepare_result_review_button.color = (
            "primary" if not self._export_blocked() and references is None else "default")
        self.approve_result_review_button.color = (
            "primary" if references is not None and result_review is None else "default")
        self.reference_download.disabled = workflow.busy or references is None
        binding = {
            "result_sha256": references.result_ref.sha256 if references else None,
            "evidence_sha256": references.evidence_ref.sha256 if references else None,
            "result_review": result_review.to_dict() if result_review else None,
        }
        conclusion = format_review_binding_ko(binding)["conclusion_ko"]
        self.review_reason.object = (
            f'<p class="sers-gate-note" role="status">{escape(self.review_gate_text())}</p>'
        )
        # Before the evidence is prepared there is no binding to check; the gate note
        # above already says what comes first.
        self.result_review_evidence.object = (
            (f'<p class="sers-note">{escape(conclusion)}</p>' if references is not None else "")
            + '<details><summary>'
            + escape(tr("Details · result–evidence binding", "상세 · 결과·근거 연결"))
            + '</summary><pre class="sers-evidence">'
            + escape(json.dumps(binding, ensure_ascii=False, indent=2)) + '</pre></details>'
        )
        for widget in self.figure_form.widgets.values():
            widget.disabled = workflow.busy or result_review is None
        missing = self._figure_missing()
        self.prepare_figure_button.disabled = (
            workflow.busy or result_review is None or bool(missing))
        current = self._prepared_matches_submission()
        self.approve_figure_button.disabled = workflow.busy or not current
        self.reviewed_export_button.disabled = (
            workflow.busy or not current or workflow.a_figure_review is None
            or self.figure_approval_form.value is None
        )
        data = workflow.a_prepared_data
        prepared = workflow.a_prepared_figure
        self.data_download.disabled = workflow.busy or data is None
        if prepared is None:
            self._prepared_key = None
            self.prepared_figure_pane.object = (
                '<p class="sers-muted-note">' + escape(tr(
                    "The prepared figure appears here after 6.1, at its own aspect.",
                    "6.1을 마치면 준비한 그림이 원래 비율로 여기에 나타납니다.")) + "</p>")
        elif prepared.prepared_sha256 != self._prepared_key:
            encoded = base64.b64encode(prepared.asset("png")).decode("ascii")
            metadata = {"prepared": prepared.to_dict(), "data": data.to_dict() if data else None}
            alt = escape(tr("Prepared publication figure", "준비된 출판 그림"))
            summary = escape(tr("Details · figure and numeric data link",
                                "상세 · 그림·수치 데이터 연결 정보"))
            self.prepared_figure_pane.object = (
                f'<img src="data:image/png;base64,{encoded}" alt="{alt}" '
                'style="width:100%;height:auto;">'
                f'<details><summary>{summary}</summary><pre class="sers-evidence">'
                + escape(json.dumps(metadata, ensure_ascii=False, indent=2)) + "</pre></details>"
            )
            self._prepared_key = prepared.prepared_sha256
        listed = ", ".join(missing)
        reason = (
            tr("Review and approve the step-4 result and evidence first.",
               "4단계 결과·근거를 먼저 검토·승인하세요.")
            if result_review is None else
            tr(f"To prepare the figure, set: {listed}.",
               f"그림을 준비하려면 다음을 정하세요: {listed}.")
            if not current and missing else
            tr("Prepare the selected figure and CSV.", "선택한 그림과 CSV를 준비하세요.")
            if not current else
            tr("Check the figure and its exact CSV, then give final approval to the "
               "new output folder.",
               "그림과 정확한 CSV를 확인한 뒤 새 저장 폴더를 최종 승인하세요.")
            if workflow.a_figure_review is None else
            tr("Only the approved bytes are saved. No refit, re-rendering or overwriting.",
               "승인된 바이트만 저장합니다. 재피팅·재렌더링·덮어쓰기는 없습니다.")
        )
        self.reviewed_reason.object = (
            f'<p class="sers-gate-note" role="status">{escape(reason)}</p>')
        self._render_save_parts()

    def save_substeps(self) -> list[dict[str, Any]]:
        """Step 6's three parts for the A result, from published state only."""
        workflow = self.state.workflow
        current = self._prepared_matches_submission()
        approved = (current and workflow.a_figure_review is not None
                    and self.figure_approval_form.value is not None)
        return progress_items([
            ("6.1", tr("Prepare figure and CSV", "그림·CSV 준비"), current, ""),
            ("6.2", tr("Final approval with a new folder", "새 폴더와 함께 최종 승인"),
             approved, ""),
            ("6.3", tr("Save the approved package", "승인한 패키지 저장"),
             approved and workflow.a_reviewed_export is not None, ""),
        ])

    def _prepared_line(self, prepared: Any) -> str:
        """The prepared figure in one line: what, where, which records and size."""
        selection, spec = prepared.selection, prepared.spec
        families = {value: label for label, value in self.figure_type_select.options.items()}
        result = self.state.workflow.result
        regions = getattr(result, "region_results", ()) or ()
        names = region_names(item.region.region_id for item in regions)
        components = ", ".join(str(index + 1) for index in selection.component_indices)
        records = len(selection.record_ids)
        parts = [
            families.get(selection.figure_id, selection.figure_id),
            names.get(selection.region_id, selection.region_id),
            tr(f"Component {components}" if len(selection.component_indices) == 1
               else f"Components {components}", f"성분 {components}"),
            tr(count_noun(records, "record"), f"기록 {records}개"),
            f"{spec.width_mm:g} × {spec.height_mm:g} mm",
        ]
        return " · ".join(parts)

    def _render_save_parts(self) -> None:
        workflow = self.state.workflow
        items = self.save_substeps()
        self.save_progress.object = substeps_html(
            items, tr("Step 6 progress · A result", "6단계 진행 · A 결과"))
        now = next((item["number"] for item in items if item["status"] == "current"), None)
        reviewed = workflow.a_result_review is not None
        for button, part in ((self.prepare_figure_button, "6.1"),
                             (self.approve_figure_button, "6.2"),
                             (self.reviewed_export_button, "6.3")):
            button.color = "primary" if reviewed and now == part else "default"

        if not workflow.busy:
            self._figure_preparing = None
        self.figure_progress.visible = self._figure_preparing is not None
        if self._figure_preparing is not None:
            records, started = self._figure_preparing
            # No progress fraction exists, so say what runs and roughly how long.
            self.figure_progress.object = (
                '<p class="sers-gate-note" role="status" data-figure-progress="1">' + escape(tr(
                    f"Preparing the figure and CSV for {count_noun(records, 'record')} "
                    f"(started {started}). Many records at 600 dpi can take several "
                    "minutes; the status returns to Ready when the figure is shown.",
                    f"기록 {records}개의 그림·CSV를 준비하는 중입니다({started} 시작). 기록이 "
                    "많고 600 dpi이면 몇 분 걸릴 수 있으며, 그림이 나오면 상태가 준비로 "
                    "돌아옵니다.",
                )) + '</p>')
        prepared, data = workflow.a_prepared_figure, workflow.a_prepared_data
        current = self._prepared_matches_submission()
        folded = current and not self._editing_figure and prepared is not None
        self.figure_inputs.visible = not folded
        self.prepared_summary.visible = folded
        self.edit_figure_button.visible = folded
        formats = tuple(getattr(getattr(prepared, "spec", None), "formats", ()) or ())
        files = " + ".join(
            [*(["PDF"] if "pdf" in formats else []),
             *(["600 dpi PNG"] if "png" in formats else []),
             *(["SVG"] if "svg" in formats else []),
             tr("the figure's exact CSV", "그림에 쓰인 정확한 CSV")])
        self.prepared_summary.object = (
            f'<p class="sers-gate-note"><b>{escape(self._prepared_line(prepared))}</b></p>'
            f'<p class="sers-muted-note">{escape(files)} · '
            f'{escape(tr("no refit", "재피팅 없음"))}</p>'
            if folded else ""
        )
        rows = _csv_rows(getattr(data, "csv_bytes", None))
        row_text = (tr(count_noun(rows, "row"), f"{rows}행") if rows is not None
                    else tr("its rows after 6.1", "행 수는 6.1 뒤에"))
        saved_files = (f"{files} + manifest" if prepared is not None
                       else tr("listed after 6.1", "6.1 뒤에 표시"))
        self.binding_note.object = (
            '<div class="sers-checklist sers-binding"><p><b>'
            + escape(tr("This approval binds", "이 승인에 묶이는 것")) + "</b></p><ul>"
            + f'<li>{escape(tr("The prepared figure (preview on the right)", "준비된 그림 (오른쪽 미리보기)"))}</li>'
            + f'<li>{escape(tr("The exact CSV used by the figure", "그림에 쓰인 정확한 CSV"))} · {escape(row_text)}</li>'
            + f'<li>{escape(tr("Files saved in the new folder", "새 폴더에 저장되는 파일"))}: {escape(saved_files)}</li>'
            + f'<li>{escape(tr("The new output folder entered below", "아래에 적는 새 저장 폴더"))}</li></ul>'
            + '<p>' + escape(tr(
                "The result and evidence review (4.4) is approved separately. This "
                "approval does not certify convergence or scientific validity. The "
                "separate report and publication package under Other save options "
                "are different outputs, not this approved package.",
                "결과·근거 검토(4.4)는 따로 승인합니다. 이 승인은 수렴이나 과학적 타당성을 "
                "보증하지 않습니다. '다른 저장 방식'의 별도 보고서·출판 패키지는 "
                "승인한 이 패키지와 다른 출력입니다.")) + "</p></div>"
        )
        self.approve_gate.object = (
            "" if not self.approve_figure_button.disabled else
            f'<p class="sers-gate-note">{escape(tr("Prepare the figure and CSV first (6.1).", "그림·CSV를 먼저 준비하세요 (6.1)."))}</p>'
        )
        self.save_gate.object = (
            "" if not self.reviewed_export_button.disabled else
            f'<p class="sers-gate-note">{escape(tr("Available after the final approval (6.2).", "최종 승인(6.2) 뒤에 저장할 수 있습니다."))}</p>'
        )
        if prepared is None:
            self.prepared_files.object = (
                '<p class="sers-muted-note">' + escape(tr(
                    "Figure ID, files and the exact CSV appear after 6.1.",
                    "그림 ID, 파일, 정확한 CSV는 6.1 뒤에 나타납니다.")) + "</p>")
        else:
            self.prepared_files.object = (
                '<ul class="sers-facts sers-facts--stack">'
                f'<li class="sers-fact">{escape(tr("Figure ID", "그림 ID"))} '
                f'<span class="sers-fact__value">{escape(prepared.prepared_sha256[:12])}</span></li>'
                f'<li class="sers-fact">{escape(tr("Files", "파일"))}: '
                f'{escape(files)} · manifest</li>'
                f'<li class="sers-fact">CSV · {escape(row_text)} · '
                f'{escape(tr("the values the figure uses", "그림에 쓰인 값 그대로"))}</li></ul>'
            )

    # -- gates ---------------------------------------------------------

    def final_gate_text(self) -> str:
        """What stands between the analyst and the final analysis, in words."""
        workflow = self.state.workflow
        draft = workflow.draft
        regions = tuple(draft.selected_regions) if draft is not None else ()
        if workflow.busy:
            return tr("Available after the running operation finishes.",
                      "진행 중인 작업이 끝나면 실행할 수 있습니다.")
        if draft is None or not regions:
            return tr("Select fitting regions in step 3 first.",
                      "3단계에서 피팅 영역을 먼저 지정하세요.")
        names = region_names(region.region_id for region in regions)
        decided = {item.region_id for item in draft.partial_decisions}
        missing = [names[region.region_id] for region in regions
                   if region.region_id not in decided]
        if missing:
            listed = ", ".join(missing)
            return tr(f"Confirm a model for {listed} first.",
                      f"{listed}의 모델을 먼저 확정하세요.")
        result = workflow.result
        if result is not None and result.plan is not None and result.draft is None:
            return tr("Final analysis done; the result is below. Running it again replaces "
                      "this result and its review approval.",
                      "최종 분석 완료. 결과는 아래에 있습니다. 다시 실행하면 이 결과와 "
                      "검토 승인이 교체됩니다.")
        count = len(regions)
        return tr(
            f"Ready to fit: the confirmed models of {count_noun(count, 'region')} will be "
            "fitted across the records included in step 2.",
            f"피팅 실행 준비 완료: 확정한 영역 {count}개의 모델을 2단계에 포함한 기록 전체에 "
            "피팅합니다.",
        )

    def review_gate_text(self) -> str:
        """The next action in the result and evidence review, in words."""
        workflow = self.state.workflow
        if workflow.a_result_review is not None:
            return tr("Approved. The result and its evidence are bound; review step 5 or "
                      "continue to step 6 to prepare figures and save.",
                      "승인됨. 결과와 근거가 연결되었습니다. 5단계를 검토하거나 6단계에서 "
                      "그림 준비 및 저장을 진행하세요.")
        if self._export_blocked():
            if workflow.busy:
                return tr("Available after the running operation finishes.",
                          "진행 중인 작업이 끝나면 실행할 수 있습니다.")
            return tr("Run the final analysis first.", "최종 분석을 먼저 실행하세요.")
        if workflow.a_result_references is None:
            return tr("Prepare the review evidence, then check it and approve.",
                      "검토 근거를 준비한 뒤 확인하고 승인하세요.")
        return tr("Check the result and evidence below, then approve.",
                  "아래 결과와 근거를 확인한 뒤 승인하세요.")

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
        self.final_reason.object = (
            f'<p class="sers-gate-note" role="status">{escape(self.final_gate_text())}</p>'
        )
        self.random_refit.render()

        self._refresh_registry()
        blocked = self._export_blocked()
        # Filled while it is the next action; a finished run is not offered again.
        self.final_button.color = "primary" if ready and blocked else "default"
        self.export_button.disabled = blocked
        self.publication_button.disabled = blocked

        paths = []
        if workflow.last_export:
            paths.append(str(workflow.last_export))
        package = cast(Any, workflow.publication_package)
        if package is not None:
            paths.append(str(package.output_dir))
        if workflow.a_reviewed_export:
            paths.append(str(workflow.a_reviewed_export))
        path_summary = escape(tr("Details · save path", "상세 · 저장 경로"))
        self.export_paths.object = (
            "".join(
                f'<p class="sers-evidence">{escape(format_path_notice_ko(path))}</p>'
                f'<details><summary>{path_summary}</summary>'
                f'<pre class="sers-evidence">{escape(path)}</pre></details>'
                for path in paths
            ) if paths else ""
        )
        self._render_reviewed()

    def _refresh_registry(self) -> None:
        from sers_core.gallery_rendering import AnalysisGalleryRegistry

        workflow = self.state.workflow
        result = workflow.result
        key = (id(result), id(workflow.publication_package))
        if key == self._registry_key:
            self.render_preview()
            return
        self._registry_key = key
        if result is not None and result.plan is not None and result.draft is None:
            package = cast(Any, workflow.publication_package)
            self._registry = AnalysisGalleryRegistry(
                result,
                publication_context=package.context if package is not None else None,
            )
            fits = sum(len(region.fits) for region in result.region_results)
            spectra = len(result.raw_records)
            self.summary.object = (
                '<p class="sers-muted-note">' + tr(
                    f"<b>Final result:</b> {spectra} "
                    f"{'spectrum' if spectra == 1 else 'spectra'} · "
                    f"{fits} {'fit' if fits == 1 else 'fits'}",
                    f"<b>최종 결과:</b> {spectra}개 스펙트럼 · {fits}개 피팅",
                ) + "</p>"
            )
        else:
            self._registry = None
            self.summary.object = (
                '<p class="sers-muted-note">' + tr(
                    "Fit, residual, change-with-potential and publication review "
                    "figures appear once the final analysis is complete.",
                    "최종 분석을 완료하면 피팅·잔차·"
                    "전위별 변화·출판 검토 그림이 표시됩니다.",
                ) + "</p>"
            )
        self._render_result_rows()
        self._render_reference_errors()
        self._sync_gallery_options()

    def _render_reference_errors(self) -> None:
        result = self.state.workflow.result
        resolved_result = result if (result is not None and result.plan is not None and result.draft is None) else None
        rows = (
            tuple(
                row
                for region in resolved_result.region_results
                for row in reference_peak_rows(resolved_result, region.region.region_id, owner_id="session")
            )
            if resolved_result is not None
            else ()
        )
        self.reference_results.visible = bool(rows)
        names = short_record_names([row.record_id for row in rows])
        regions = region_names(row.region_id for row in rows)
        decisions = {item.region.region_id: item.final_decision
                     for item in (getattr(resolved_result, "region_results", ()) if resolved_result is not None else ())}
        component_labels = {}
        for region_id in dict.fromkeys(row.region_id for row in rows):
            ids = dict.fromkeys(row.component_id for row in rows if row.region_id == region_id)
            for index, component_id in enumerate(ids, start=1):
                component_labels[region_id, component_id] = (
                    (decisions[region_id].peak_name(component_id)
                     or tr(f"Component {index}", f"성분 {index}")) if component_id is not None
                    else tr("Unavailable", "산출 불가")
                )
        self.reference_peaks.value = pd.DataFrame(({
            "region": regions.get(row.region_id, row.region_id),
            "record": names[row.record_id], "spot": row.spot_folder,
            "reference": "OCV" if row.kind == "ocv" else tr("No potential", "전위 없음"),
            "model": model_label(row.model_family, row.component_count),
            "component": component_labels[row.region_id, row.component_id],
            "center_cm1": row.centre_cm1, "fit_se_cm1": row.centre_se_cm1,
            "reason": row.reason or row.centre_se_reason or "",
        } for row in rows), columns=self.reference_peaks.value.columns)
        self.reference_repeats.value = pd.DataFrame(({
            "region": regions.get(item.group.region_id, item.group.region_id),
            "folder": item.group.source_folder, "spot": item.group.spot_folder,
            "reference": "OCV" if item.group.kind == "ocv" else tr("No potential", "전위 없음"),
            "model": model_label(item.group.model_family, item.group.component_count),
            "component": component_labels[item.group.region_id, item.group.component_id],
            "n": item.n, "failed": item.n_failed, "unavailable": item.n_unavailable,
            "mean_cm1": item.mean_centre_cm1, "sd_cm1": item.sample_sd_cm1,
            "min_cm1": item.min_centre_cm1, "max_cm1": item.max_centre_cm1,
            "range_cm1": item.range_cm1,
        } for item in reference_peak_repeat_summary(rows)),
            columns=self.reference_repeats.value.columns)

    def _render_result_rows(self) -> None:
        workflow = self.state.workflow
        result = workflow.result
        resolved_result = result if (result is not None and result.plan is not None and result.draft is None) else None
        # Rows read by region, SPOT and applied potential (the order of step 5), not
        # by file name, where "+0.40 V" sorts before "-0.20 V". A file's components
        # keep their order, since the sort is stable.
        rows = sorted(
            workflow.staged_result_rows if resolved_result is not None else (),
            key=lambda row: (str(row.region_id), str(row.spot),
                             potential_sort_value(row.potential_v), str(row.filepath)),
        )
        failures = workflow.staged_result_failures if resolved_result is not None else ()
        records = resolved_result.raw_records if resolved_result is not None else ()
        # The stored unit is a data value; only its display follows the language.
        intensity_unit = ux.display_intensity_unit(
            result_intensity_unit(records, (row.filepath for row in rows)))
        area_unit = f"{intensity_unit}·cm⁻¹"
        none_label = tr("none", "없음")
        details_label = escape(tr("Details", "상세"))

        def warning_labels(codes: tuple[str, ...]) -> str:
            labels = []
            for code in codes:
                rejection = format_rejection_ko(code)
                if code not in rejection.headline_ko:
                    labels.append(rejection.detail_ko)
                else:
                    warning = format_warning_ko(code)
                    labels.append(f"{warning.headline_ko}: {warning.detail_ko}")
            return " · ".join(labels) or none_label

        def detail(row: Any) -> str:
            return (
                f'<details><summary>{details_label}</summary><pre class="sers-evidence">'
                + escape(json.dumps({
                    "filepath": row.filepath,
                    "warnings": row.warnings,
                    **({"reason": row.reason} if hasattr(row, "reason") else {}),
                }, ensure_ascii=False, indent=2)) + '</pre></details>'
            )

        # Full paths stay in each row's details; the table shows what differs.
        names = short_record_names(
            [row.filepath for row in rows] + [row.filepath for row in failures])
        regions = region_names(
            item.region.region_id
            for item in (getattr(resolved_result, "region_results", ()) if resolved_result is not None else ()))
        counts: dict[tuple[str, str], int] = {}
        decisions = {item.region.region_id: item.final_decision
                     for item in (getattr(resolved_result, "region_results", ()) if resolved_result is not None else ())}
        displayed_rows = []
        for row in rows:
            key = (row.region_id, row.filepath)
            counts[key] = counts.get(key, 0) + 1
            errors = dict(row.standard_errors or ())
            component_key = f"component_{counts[key] - 1}"

            center, center_error = ux.format_measurement_ko(
                row.center_cm1, errors.get(f"{component_key}.center_cm1"), "cm⁻¹")
            height, height_error = ux.format_measurement_ko(
                row.height, errors.get(f"{component_key}.height"), intensity_unit)
            area, area_error = ux.format_measurement_ko(row.area, errors.get("area"), area_unit)
            width, width_error = ux.format_measurement_ko(
                row.fwhm_cm1, errors.get("fwhm_cm1"), "cm⁻¹")

            displayed_rows.append({
                "region": regions.get(row.region_id, row.region_label),
                "record": names[row.filepath],
                "spot": row.spot,
                "potential_v": format_number_ko(row.potential_v, "voltage"),
                "model": model_label(row.model_family, row.component_count),
                "component": (
                    decisions[row.region_id].peak_name(row.component_id)
                    if row.region_id in decisions else ""
                ) or tr(f"Component {counts[key]}", f"성분 {counts[key]}"),
                "center_cm1": center,
                "height": height,
                "area": area,
                "fwhm_cm1": width,
                "reduced_chi2": format_number_ko(row.reduced_chi2, "chi2"),
                "warnings": warning_labels(row.warnings) if row.warnings else none_label,
                "center_uncertainty": center_error,
                "height_uncertainty": height_error,
                "area_uncertainty": area_error,
                "fwhm_uncertainty": width_error,
                "details": detail(row),
            })
        self.per_record_table.value = pd.DataFrame(
            displayed_rows, columns=self.per_record_table.value.columns)
        self.failed_fit_ledger.value = pd.DataFrame(({
            "region": regions.get(row.region_id, row.region_label),
            "record": names[row.filepath],
            "spot": row.spot,
            "potential_v": format_number_ko(row.potential_v, "voltage"),
            "model": model_label(row.model_family, row.component_count),
            "reason": (format_status_ko("fit", "fit_failed") if row.reason == "fit_failed"
                       else tr("The fit did not complete. See Details for the reason.",
                               "피팅을 완료하지 못했습니다. 사유는 상세에서 확인하세요.")),
            "warnings": warning_labels(row.warnings) if row.warnings else none_label,
            "details": detail(row),
        } for row in failures), columns=self.failed_fit_ledger.value.columns)

    def _tab_figures(self, registry: Any, region: str) -> dict[str, list[tuple[str, str]]]:
        return tab_figures_for_region(registry, region, self._status_rows)

    def _reml_slope_summary_html(self, region: str | None) -> str:
        from sers_core.analysis import summarize_spot_slopes_reml

        result = getattr(self.state.workflow, "result", None)
        region_results = getattr(result, "region_results", ()) if result is not None else ()
        if not region_results or not region:
            return ""
        matching = (
            tuple(region_results)
            if region == "all-regions"
            else tuple(item for item in region_results if item.region.region_id == region)
        )
        items_html: list[str] = []
        region_labels = region_names(item.region.region_id for item in matching)
        for reg_result in matching:
            spot_slopes = getattr(reg_result, "spot_slopes", ())
            if not spot_slopes:
                continue
            reml_rows = summarize_spot_slopes_reml(
                spot_slopes, getattr(reg_result, "slope_covariance", None),
            )
            gls_by_key = {
                (gls.candidate_id, gls.component_id): gls
                for gls in getattr(reg_result, "aggregate_slopes", ())
            }
            decision = getattr(reg_result, "final_decision", None)
            reg_prefix = (
                f"{region_labels.get(reg_result.region.region_id, reg_result.region.region_id)} · "
                if len(matching) > 1 or region == "all-regions"
                else ""
            )
            for row in reml_rows:
                if row.status != "available":
                    continue
                comp_label = (
                    decision.peak_name(row.component_id)
                    if decision is not None and hasattr(decision, "peak_name")
                    else ""
                ) or row.component_id
                mean_txt = format_number_ko(row.reml_mean_slope, "cm1_per_v")
                se_txt = format_number_ko(row.reml_standard_error, "cm1_per_v")
                tau_txt = format_number_ko(row.between_spot_tau, "cm1_per_v")
                ci_low, ci_high = row.reml_interval_95 or (None, None)
                ci_txt = (
                    f"{format_number_ko(ci_low, 'cm1_per_v')} – {format_number_ko(ci_high, 'cm1_per_v')}"
                )
                gls = gls_by_key.get((row.candidate_id, row.component_id))
                gls_part = ""
                if gls is not None and gls.mean_slope is not None:
                    gls_mean = format_number_ko(gls.mean_slope, "cm1_per_v")
                    if gls.standard_error is not None:
                        gls_se = format_number_ko(gls.standard_error, "cm1_per_v")
                        gls_part = tr(
                            f"Conditional GLS {gls_mean} ± {gls_se} · ",
                            f"조건부 GLS {gls_mean} ± {gls_se} · ",
                        )
                    else:
                        gls_part = tr(
                            f"Conditional GLS {gls_mean} · ",
                            f"조건부 GLS {gls_mean} · ",
                        )
                line = (
                    f"{reg_prefix}{comp_label} ({row.valid_spot_count}/{row.total_spot_count} SPOTs): "
                    + gls_part
                    + tr(
                        f"REML {mean_txt} ± {se_txt} (95% CI {ci_txt}, τ̂={tau_txt})",
                        f"REML {mean_txt} ± {se_txt} (95% CI {ci_txt}, τ̂={tau_txt})",
                    )
                )
                items_html.append(f"<li>{escape(line)}</li>")
        if not items_html:
            return ""
        heading = tr(
            "Descriptive multi-SPOT heterogeneity summary (REML beside conditional GLS; not calibrated Stark evidence)",
            "다중 SPOT 이질성 기술 요약 (조건부 GLS 병기 REML; 보정된 Stark 근거 아님)",
        )
        return (
            '<div class="sers-evidence" data-reml-slope-summary="1">'
            f"<strong>{escape(heading)}</strong>"
            f"<ul>{''.join(items_html)}</ul></div>"
        )

    def _render_status_strip(self, region: str | None) -> None:
        reml_html = self._reml_slope_summary_html(region)
        row = next((item for item in self._status_rows if item["region_id"] == region), None)
        if row is None:
            self.status_strip.object = reml_html
            return
        quant = (tr("descriptive centre use allowed", "진단용 중심 사용 허용")
                 if row["center_quantification"] == "allowed"
                 else tr("centre quantification withheld", "중심 정량 보류")
                 + (f" ({', '.join(dict.fromkeys(row['quantification_reasons']))})"
                    if row["quantification_reasons"] else ""))
        parts = [
            tr("Applied-potential fit counts", "인가 전위 피팅 집계"),
            tr(f"observed {row['observed']}", f"관측 {row['observed']}"),
            tr(f"fitted {row['fitted']}/{row['observed']}", f"피팅 {row['fitted']}/{row['observed']}"),
            tr(f"failed {row['failed']}", f"실패 {row['failed']}"),
            tr(f"duplicates {row['duplicates']}", f"중복 {row['duplicates']}"),
            tr(f"cohort baseline criterion unmet {row['baseline_criterion_unmet']}/{row['baseline_records']}",
               f"코호트 baseline 종료 기준 미충족 {row['baseline_criterion_unmet']}/{row['baseline_records']}"),
            quant,
            tr(f"selected model {row['selected_model']}", f"선택 모델 {row['selected_model']}"),
            tr(f"lowest AICc {row['lowest_aicc_model']}", f"AICc 최저 {row['lowest_aicc_model']}"),
        ]
        if not row["qc_applicable"]:
            parts = [tr("Applied-potential fit QC not applicable: no applied-potential fits",
                        "인가 전위 피팅 QC 해당 없음: 인가 전위 피팅이 없습니다"),
                     tr(f"selected model {row['selected_model']}", f"선택 모델 {row['selected_model']}")]
        if row["reference_observed"]:
            parts.append(tr(
                f"individual references {row['reference_observed']} · fitted {row['reference_fitted']}"
                f" · failed {row['reference_failed']} (outside applied-potential fit counts)",
                f"개별 참조 기록 {row['reference_observed']} · 피팅 {row['reference_fitted']}"
                f" · 실패 {row['reference_failed']} (인가 전위 피팅 집계 대상 아님)",
            ))
        folded = (tr(" · Displayed QC checks clear: QC figure folded",
                     " · 표시된 QC 확인 항목 충족: QC 그림을 접었습니다")
                  if row["qc_fully_normal"] else "")
        self.status_strip.object = (
            '<p class="sers-evidence" data-status-strip="1" '
            f'data-qc-applicable="{str(row["qc_applicable"]).lower()}" '
            f'data-reference-observed="{row["reference_observed"]}">'
            + escape(" · ".join(parts) + folded) + "</p>"
            + center_permission_html(row["trend_permissions"])
            + reml_html)

    def _sync_gallery_options(self) -> None:
        from sers_core.plotting import final_status_rows

        registry = self._registry
        if registry is None:
            for widget in (self.region_select, self.category_select,
                           self.figure_select, self.spot_select,
                           self.voltage_select):
                widget.options = {}
                widget.value = None
            self._status_rows = []
            self.status_strip.object = ""
            self.publication_status.object = ""
            self.render_preview()
            return
        result = self.state.workflow.result
        self._status_rows = final_status_rows(result) if result is not None else []

        bounds_by_region = {
            item.region.region_id: item.region.bounds_cm1
            for item in (result.region_results if result is not None else ())
        }
        regions = {
            (tr("All regions", "모든 영역") if key == "all-regions" else
             tr(f"Region {index} · ", f"영역 {index} · ") + "–".join(
                 format_number_ko(bound, "cm1") for bound in bounds_by_region[key]
             )): key
            for index, key in enumerate(registry.selectable_region_ids, start=1)
        }
        if regions != self.region_select.options:
            self.region_select.options = regions
            if self.region_select.value not in regions.values():
                self.region_select.value = next(iter(regions.values()), None)

        region = self.region_select.value
        tab_figures = self._tab_figures(registry, region) if region else {}
        tab_labels = result_tab_labels()
        categories = {tab_labels[key]: key for key in RESULT_TAB_FIGURES if key in tab_figures}
        if categories != self.category_select.options:
            self.category_select.options = categories
            if self.category_select.value not in categories.values():
                self.category_select.value = next(iter(categories.values()), None)
        self._render_status_strip(region)
        publication_error = registry.publication_unavailable_reason
        self.publication_status.object = (
            '<div class="sers-gate-note" data-publication-unavailable="1" role="status">'
            + escape(tr(
                "Publication inference figures are unavailable. Fit and residual figures remain available.",
                "출판 추론 그림을 사용할 수 없습니다. 피팅·잔차 그림은 확인할 수 있습니다.",
            )) + '<pre>' + escape(publication_error) + '</pre></div>'
            if publication_error is not None else ""
        )

        if region:
            figure_names = {
                "residual-atlas": tr("Residual map · all records", "전체 기록 잔차 지도"),
                "spot-mean-voltage-fit": tr("Fits by potential · SPOT mean", "전위별 피팅 · SPOT 평균"),
                "spot-mean-selection": tr("Checked SPOTs vs all SPOTs · mean",
                                          "선택 SPOT 평균 vs 전체 SPOT 평균"),
                "representative-fit-residual": tr("Selected record: observed · fit · residual",
                                                  "선택 기록: 관측·피팅·잔차"),
                "reference-fit-residual": tr("Individual reference: observed · fit · residual",
                                              "개별 참조 기록: 관측·피팅·잔차"),
                "global-fit-voltage-set": tr("Fits by potential", "전위별 피팅"),
                "voltage-set-mean": tr("Fits by potential · overall mean", "전위별 피팅 · 전체 평균"),
                "component-trajectories": tr("Component trajectories · mean and SD",
                                             "성분별 궤적 · 평균과 SD"),
                "peak-vs-potential": tr("Peak centre vs potential · all SPOTs",
                                        "피크 중심 vs 전위 · 전체 SPOT"),
                "peak-vs-potential-exclude-outlier": tr("Peak centre vs potential · outlier SPOT excluded",
                                                        "피크 중심 vs 전위 · 이탈 SPOT 제외"),
                "named-peak-relative-shift": tr("Named peaks · shift vs applied 0 V",
                                                "이름 붙인 피크 · 적용 0 V 대비 변화"),
                "spot-slope-small-multiples": tr("Model center by SPOT", "SPOT별 모델 중심"),
                "aggregate-slope-forest": tr("Registered aggregate slope (GLS)", "등록 집계 기울기 (GLS)"),
                "spot-mean-slope": tr("All SPOT slopes", "전체 SPOT 기울기"),
                "protocol-observables": tr("C(V) · A(V) band observables", "C(V)·A(V) 밴드 관측량"),
                "shape-summary": tr("Shape summary", "형상 요약"),
                "global-model-evidence": tr("Model comparison", "모델 비교"),
                "voltage-matrix-qc": tr("Potential · preprocessing quality",
                                        "전위·전처리 품질"),
                "joint-component-overlay": tr("Component overlay by region",
                                              "영역별 성분 중첩"),
                "joint-center-voltage": tr("Change with potential by region",
                                           "영역별 전위 변화"),
            }
            publication_labels = dict(registry.choices("publication", region)) if region != "all-regions" else {}
            figures = {}
            for category, name in tab_figures.get(self.category_select.value, []):
                if category == "publication":
                    label = publication_labels.get(name, name)
                    if registry.diagnostics_not_run(region, name):
                        label = tr("M4 · diagnostics not run (status)", "M4 · 진단 미실행 (상태)")
                    else:
                        label = tr(f"Publication · {label}", f"출판 · {label}")
                else:
                    label = figure_names.get(name, name)
                figures[label] = f"{category}|{name}"
            self.figure_select.options = figures
            if self.figure_select.value not in figures.values():
                self.figure_select.value = next(iter(figures.values()), None)
            self.spot_select.options = {
                tr("All spots", "전체 spot"): None,
                **{spot: spot for spot in registry.spots(region)},
            }
            spots = list(registry.spots(region)) if region != "all-regions" else []
            if spots != self.spot_checks.options:
                kept = [spot for spot in self.spot_checks.value if spot in spots]
                self.spot_checks.options = spots
                self.spot_checks.value = kept or list(spots)
            voltages = registry.voltages(region, self.spot_select.value)
            labels = [format_number_ko(value, "voltage") for value in voltages]
            label_counts = Counter(labels)
            self.voltage_select.options = {
                tr("All potentials", "전체 전위"): None,
                **{(f"{float(value)!r} V" if label_counts[label] > 1 else label): value
                   for value, label in zip(voltages, labels)},
            }
        self.render_preview()

    def _figure_file(self, fmt: str) -> io.BytesIO:
        """Rebuild the selected figure and save it as a vector file (white background)."""
        from sers_core.gallery_rendering import GallerySelection
        from sers_core.plotting import MATPLOTLIB_LOCK

        category, name = self._selected_figure()
        registry = self._registry
        buffer = io.BytesIO()
        if registry is None or category is None or not name or not self.region_select.value:
            return buffer
        selection = GallerySelection(
            self.region_select.value, category, name, self.spot_select.value,
            self.voltage_select.value, highlight_low_r2_spots=bool(self.exclude_low_r2.value),
            spot_ids=self._checked_spots(name),
        )
        figure = registry.build(selection)
        with MATPLOTLIB_LOCK:
            try:
                figure.savefig(buffer, format=fmt, facecolor="white", bbox_inches="tight")
            finally:
                figure.clear()
        buffer.seek(0)
        return buffer

    def _checked_spots(self, name: str | None) -> tuple[str, ...] | None:
        """The checked SPOTs for the checked-vs-all view; None for every other figure."""
        if name != "spot-mean-selection":
            return None
        return tuple(sorted(self.spot_checks.value or ()))

    def _selected_figure(self) -> tuple[str | None, str | None]:
        return split_figure_choice(self.figure_select.value)

    def render_preview(self) -> None:
        from sers_core.gallery_rendering import GallerySelection
        from sers_core.preview_views import gallery_preview

        self.download_pdf.visible = self.download_svg.visible = False
        if self.state.workflow.busy:
            self.preview.object = (
                '<p class="sers-muted-note">' + tr(
                    "The result figure preview pauses while a calculation is running.",
                    "계산 중에는 결과 그림 미리보기를 잠시 쉽니다.",
                ) + '</p>'
            )
            return
        registry = self._registry
        category, name = self._selected_figure()
        self.exclude_low_r2.visible = name == "spot-mean-slope"
        self.spot_checks.visible = self.spot_checks_label.visible = name == "spot-mean-selection"
        if registry is None or not self.region_select.value or not name or category is None:
            self.preview.object = ""
            self.download_pdf.visible = self.download_svg.visible = False
            return
        if (category == "publication" and registry.publication_unavailable_reason is None
                and registry.diagnostics_not_run(self.region_select.value, name)):
            self.preview.object = (
                '<div class="sers-gate-note" data-status-card="m4" role="status">' + escape(tr(
                    "M4 · diagnostics not run. This is not a zero sensitivity: the variant, "
                    "leave-one-potential-out, trend-residual and decomposition diagnostics were "
                    "never computed. Run the frozen diagnostic settings to populate M4.",
                    "M4 · 진단 미실행. 민감도가 0이라는 뜻이 아닙니다. 변형·전위 하나 제외·추세 잔차·"
                    "분해 진단을 계산하지 않았습니다. 고정 진단 설정을 실행하면 M4가 채워집니다.",
                )) + '</div>'
            )
            self._preview_key = None
            return
        try:
            selection = GallerySelection(
                self.region_select.value, category, name, self.spot_select.value,
                self.voltage_select.value,
                highlight_low_r2_spots=bool(self.exclude_low_r2.value),
                spot_ids=self._checked_spots(name),
            )
            key = (
                id(registry), self.region_select.value, category,
                name, self.spot_select.value, self.voltage_select.value,
                bool(self.exclude_low_r2.value), self._checked_spots(name),
            )
            if key == self._preview_key:
                self.preview.object = self._preview_html
                self.download_pdf.visible = self.download_svg.visible = True
                return
            png, caption = gallery_preview(registry, selection)
        except (ValueError, RuntimeError) as error:
            self.preview.object = (
                '<div class="sers-error" role="alert">' + tr(
                    "The figure could not be prepared. See Details below for the cause.",
                    "그림을 준비하지 못했습니다. 아래 상세에서 원인을 확인하세요.",
                ) + '</div>'
                '<details><summary>' + tr("Details", "상세") + '</summary><pre>'
                + escape(str(error)) + '</pre></details>'
            )
            return
        encoded = base64.b64encode(png).decode("ascii")
        alt = escape(tr("Selected analysis result figure", "선택한 분석 결과 그림"))
        image = f'<img src="data:image/png;base64,{encoded}" alt="{alt}" style="width:100%;height:auto;">'
        if name == "global-model-evidence":
            scroll_label = escape(tr(
                "Model comparison and score details; scroll horizontally to read all columns",
                "모델 비교와 점수 상세; 모든 열을 읽으려면 가로로 스크롤하세요",
            ))
            image = (
                f'<div class="sers-figure-scroll" role="region" tabindex="0" aria-label="{scroll_label}" '
                'style="overflow-x:auto;max-width:100%;">'
                f'<img src="data:image/png;base64,{encoded}" alt="{alt}" '
                'style="display:block;width:100%;min-width:1100px;height:auto;"></div>'
            )
        self.preview.object = (
            image + '<p class="sers-muted-note">'
            + tr("Selected result figure.", "선택한 결과 그림입니다.") + '</p>'
            + ('<details><summary>' + tr("Details · figure record", "상세 · 그림 기록")
               + '</summary><pre>' + escape(caption) + '</pre></details>' if caption else '')
        )
        self._preview_key = key
        self._preview_html = self.preview.object
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{self.region_select.value}_{name}")[:90]
        self.download_pdf.filename, self.download_svg.filename = f"{stem}.pdf", f"{stem}.svg"
        self.download_pdf.visible = self.download_svg.visible = True

    def review_layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML('<h3 class="sers-heading">'
                         + tr("Final analysis", "최종 분석")
                         + '</h3>', stylesheets=css),
            self.final_button,
            self.final_discard_notice,
            self.final_reason,
            self.summary,
            self.status_strip,
            self.random_refit.layout,
            self.publication_status,
            self.reference_results,
            theme.responsive_row(self.region_select, self.category_select, stylesheets=css),
            theme.responsive_row(self.figure_select, self.spot_select, self.voltage_select,
                   stylesheets=css),
            self.exclude_low_r2,
            self.spot_checks_label,
            self.spot_checks,
            self.preview,
            theme.responsive_row(self.download_pdf, self.download_svg, stylesheets=css),
            pn.pane.HTML('<h3 class="sers-heading">'
                         + tr("Component results by record", "기록별 성분 결과")
                         + '</h3>', stylesheets=css),
            self.per_record_table,
            pn.pane.HTML('<h3 class="sers-heading">'
                         + tr("Failed fit records", "피팅 실패 기록")
                         + '</h3>', stylesheets=css),
            self.failed_fit_ledger,
            pn.pane.HTML('<h3 class="sers-heading">'
                         + tr("Result and evidence review", "결과·근거 검토")
                         + '</h3>', stylesheets=css),
            self.review_reason,
            theme.responsive_row(self.prepare_result_review_button, self.approve_result_review_button,
                   self.reference_download, stylesheets=css),
            self.result_review_evidence,
            sizing_mode="stretch_width",
            stylesheets=css,
        )

    def save_layout(self) -> pn.Column:
        """Step 6, A result: prepare, approve with a new folder, save."""
        css = [theme.component_css()]
        action_css = [*css, theme.ACTION_BUTTON_CSS]
        for button in (self.prepare_figure_button, self.approve_figure_button,
                       self.reviewed_export_button):
            button.stylesheets = action_css

        def part(text: str) -> pn.pane.HTML:
            return pn.pane.HTML(f'<h4 class="sers-part-heading">{escape(text)}</h4>',
                                stylesheets=css)

        self.figure_inputs.objects = [
            theme.responsive_row(self.figure_type_select, self.figure_region_select, stylesheets=css),
            self.figure_record_select, self.figure_records_select,
            self.select_all_records_button, self.figure_components_select,
            theme.responsive_row(self.figure_width_input, self.figure_height_input, stylesheets=css),
            self.figure_svg_checkbox, self.prepare_figure_button,
        ]
        left = pn.Column(
            part(tr("6.1 · Prepare figure and CSV", "6.1 · 그림·CSV 준비")),
            self.prepared_summary, self.edit_figure_button, self.figure_inputs,
            self.figure_progress,
            part(tr("6.2 · Final approval", "6.2 · 최종 승인")),
            self.binding_note,
            self.export_path,
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "A new folder that does not exist yet, outside the input data folder. "
                "Existing folders are never overwritten.",
                "아직 없는 새 폴더여야 하며 입력 자료 폴더 밖에 있어야 합니다. 기존 폴더는 "
                "덮어쓰지 않습니다.")) + "</p>", stylesheets=css),
            self.approve_figure_button, self.approve_gate,
            part(tr("6.3 · Save", "6.3 · 저장")),
            self.reviewed_export_button, self.save_gate,
            self.export_paths,
            pn.Accordion((tr("Other save options · optional · not the reviewed path",
                             "다른 저장 방식 · 선택 · 검토 승인 경로가 아님"), pn.Column(
                pn.pane.HTML(
                    '<p class="sers-muted-note">' + tr(
                        "Give each export a new folder name. The existing publication "
                        "package below includes a separate sensitivity refit. It is a "
                        "different action from saving the approved figure and CSV above.",
                        "각 내보내기에는 새 폴더 이름을 "
                        "지정하세요. 아래 기존 출판 패키지는 별도 민감도 재피팅을 포함합니다. "
                        "위의 승인된 그림·CSV 저장과 다른 작업입니다.",
                    ) + '</p>', stylesheets=css),
                theme.responsive_row(self.export_button, self.publication_button, stylesheets=css),
            )), sizing_mode="stretch_width", stylesheets=css),
            styles={"flex": "1.3 1 460px", "min-width": "0"},
            sizing_mode="stretch_width", stylesheets=css,
        )
        right = pn.Column(
            pn.pane.HTML('<h4 class="sers-heading">'
                         + escape(tr("Prepared figure · original aspect",
                                     "준비된 그림 · 원래 비율")) + "</h4>", stylesheets=css),
            self.prepared_figure_pane,
            pn.pane.HTML('<h4 class="sers-heading">'
                         + escape(tr("Prepared files", "준비된 파일")) + "</h4>",
                         stylesheets=css),
            self.prepared_files, self.data_download,
            pn.pane.HTML(
                '<h4 class="sers-heading">'
                + escape(tr("If you change something, where do you restart?",
                            "바꾸면 어디부터 다시 하나요?")) + "</h4>"
                '<ul class="sers-muted-note sers-restart">'
                + "".join(
                    f"<li><b>{escape(what)}</b> → {escape(where)}</li>"
                    for what, where in (
                        (tr("Figure type, region, records or size", "그림 종류·영역·기록·크기"),
                         tr("prepare again (6.1)", "6.1 준비부터")),
                        (tr("Only the output folder", "저장 폴더만"),
                         tr("approve again (6.2)", "6.2 승인만")),
                        (tr("Raw data, regions, models or the result", "원자료·영역·모델·결과"),
                         tr("from that step", "해당 단계부터")),
                    ))
                + "</ul>", stylesheets=css),
            styles={"flex": "1 1 320px", "min-width": "0"},
            sizing_mode="stretch_width", stylesheets=css,
        )
        self._render_save_parts()
        return pn.Column(
            self.save_progress, self.reviewed_reason,
            pn.FlexBox(left, right, flex_wrap="wrap", gap="24px",
                       align_items="flex-start", sizing_mode="stretch_width",
                       stylesheets=css),
            sizing_mode="stretch_width",
            stylesheets=css,
        )

    def layout(self) -> pn.Column:
        """Keep direct section users working; the unified page places the blocks apart."""
        return pn.Column(self.review_layout(), self.save_layout(),
                         sizing_mode="stretch_width", stylesheets=[theme.component_css()])
