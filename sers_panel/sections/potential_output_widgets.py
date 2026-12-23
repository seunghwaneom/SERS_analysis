"""Input approval, joint results and reviewed figure forms."""
from __future__ import annotations

from typing import TYPE_CHECKING

import panel as pn

from sers_core.potential_response_form import new_potential_response_form
from sers_core.ui_text import tr

from .. import theme
from ..state import SubmitForm
from ..widgets import AccessibleCheckbox
from .potential_figure_options import (
    figure_group_placeholder,
    figure_model_placeholder,
    figure_record_placeholder,
    figure_type_placeholder,
    preparable_figures,
)
from .potential_labels import (
    APPLIED_COLUMNS,
    MODEL_COLUMNS,
    _component_placeholder,
    _frame,
    applied_column_titles,
    default_export_dir,
    model_column_titles,
)
from .potential_settings import _json_bytes

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def build_run_controls(self: PotentialResponseSection, css: list[str]) -> None:
    self.applied_table = pn.widgets.Tabulator(
        _frame((), APPLIED_COLUMNS), titles=applied_column_titles(),
        show_index=False, page_size=12, disabled=True,
        sizing_mode="stretch_width", stylesheets=css, visible=False,
        configuration=theme.tabulator_configuration())
    self.applied_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.form_download = pn.widgets.FileDownload(
        callback=self._form_json_bytes, filename="potential-response-form.json",
        label=tr("Download the applied form JSON (lossless)",
                 "현재 적용된 폼 JSON 내려받기 (손실 없음)"), disabled=True,
        stylesheets=css)
    self.settings_download = pn.widgets.FileDownload(
        callback=self._settings_json_bytes, filename="potential-response-settings.json",
        label=tr("Download settings JSON for the existing CLI · Tk",
                 "기존 CLI·Tk용 설정 JSON 내려받기"), disabled=True, stylesheets=css)
    self.template_download = pn.widgets.FileDownload(
        callback=lambda: _json_bytes(new_potential_response_form()),
        filename="potential-response-form-template.json",
        label=tr("Download a blank settings form (dataclass defaults)",
                 "빈 설정 양식 내려받기 (dataclass 기본값)"), stylesheets=css)
    self.approve_button = pn.widgets.Button(
        label=tr("Approve current source · review · roles/settings",
                 "현재 source·review·역할/설정 승인"), disabled=True,
        stylesheets=css,
        description=tr("Apply roles · settings before approving.",
                       "승인 전에 역할·설정을 적용하세요."))
    self.approve_button.on_click(lambda _e: self.state.execute(
        self.state.workflow.approve_potential_response,
        tr("Approve potential-response", "Potential-response 승인"), background=False))
    self.approval_evidence = pn.pane.HTML(sizing_mode="stretch_width",
                                          stylesheets=css)
    self.run_button = pn.widgets.Button(
        label=tr("Run with approved settings", "승인된 설정으로 실행"),
        disabled=True, stylesheets=css,
        description=tr("Explicitly approve the current source · review · roles/settings "
                       "before running.",
                       "실행 전에 현재 source·review·역할/설정을 명시적으로 승인하세요."))
    self.run_button.on_click(self._on_run)
    self.run_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)


def build_result_review(self: PotentialResponseSection, css: list[str]) -> None:
    self.result_summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.model_table = pn.widgets.Tabulator(
        _frame((), MODEL_COLUMNS), titles=model_column_titles(), show_index=False, page_size=12,
        disabled=True, sizing_mode="stretch_width", stylesheets=css, visible=False,
        configuration={"columnDefaults": {"headerSort": False}, **theme.tabulator_configuration()})
    self.result_warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.result_figures = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.result_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.prepare_result_review_button = pn.widgets.Button(
        label=tr("Prepare result review reference (no refit)",
                 "결과 검토 reference 준비 (no refit)"),
        disabled=True, stylesheets=css,
        description=tr("A current approved result is needed to prepare the reference.",
                       "현재 승인된 결과가 있어야 reference를 준비할 수 있습니다."))
    self.prepare_result_review_button.on_click(self._on_prepare_result_review)
    self.approve_result_review_button = pn.widgets.Button(
        label=tr("Approve current result and evidence review", "현재 결과·근거 검토 승인"),
        disabled=True, stylesheets=css,
        description=tr("Prepare the current result and evidence references first.",
                       "먼저 현재 결과와 근거 reference를 준비하세요."))
    self.approve_result_review_button.on_click(self._on_approve_result_review)
    self.result_review_reason = pn.pane.HTML(
        sizing_mode="stretch_width", stylesheets=css)
    self.result_review_evidence = pn.pane.HTML(
        sizing_mode="stretch_width", stylesheets=css)


def build_figure_form(self: PotentialResponseSection, css: list[str]) -> None:
    # These controls are deliberately separate from the ordinary report
    # figures above.  Values are captured by _on_prepare_figure before
    # SessionWorkflow.start() creates its private worker snapshot.
    self._figure_scope_syncing = False
    self.figure_type_select = pn.widgets.Select(
        label=tr("Figure type to prepare (explicit choice)", "준비할 그림 종류 (명시적 선택)"),
        options={
            figure_type_placeholder(): None,
            **{label: figure_id for figure_id, label in preparable_figures().items()},
        },
        value=None, sizing_mode="stretch_width", stylesheets=css)
    self.figure_group_select = pn.widgets.Select(
        label=tr("Group ID (from the published result)", "그룹 ID (published result에서 선택)"),
        options={figure_group_placeholder(): None},
        value=None, sizing_mode="stretch_width", stylesheets=css)
    self.figure_model_select = pn.widgets.Select(
        label=tr("Model ID (from the published result)", "모형 ID (published result에서 선택)"),
        options={figure_model_placeholder(): None},
        value=None, sizing_mode="stretch_width", stylesheets=css)
    self.figure_record_select = pn.widgets.Select(
        label=tr("Record ID (from the published result)",
                 "record ID (published result에서 선택)"),
        options={figure_record_placeholder(): None},
        value=None, sizing_mode="stretch_width", stylesheets=css)
    self.figure_records_select = pn.widgets.MultiChoice(
        label=tr("Records by potential (individual IDs · selection order kept)",
                 "전위별 records (개별 ID · 선택 순서 유지)"), options={}, value=[],
        placeholder=tr("Records by potential", "전위별 기록"),
        sizing_mode="stretch_width", stylesheets=css)
    self.figure_component_select = pn.widgets.Select(
        label=tr("Component role · candidate ID", "성분 role · candidate ID"),
        options={_component_placeholder(): None},
        value=None, sizing_mode="stretch_width", stylesheets=css)
    for widget in (
        self.figure_type_select, self.figure_group_select, self.figure_model_select,
        self.figure_record_select, self.figure_records_select, self.figure_component_select,
    ):
        widget.param.watch(self._on_figure_scope_changed, "value")
    self.figure_width_preset = pn.widgets.Select(
        label=tr("Figure width preset (mm, optional)", "그림 폭 preset (mm, 선택 사항)"),
        options={tr("Custom", "사용자 지정"): None, "85 mm": 85.0, "180 mm": 180.0},
        value=None, stylesheets=css)
    self.figure_width_preset.param.watch(self._on_figure_width_preset, "value")
    self.figure_width_input = pn.widgets.FloatInput(
        label=tr("Figure width (mm, required)", "그림 폭 (mm, 필수)"), value=None,
        start=0.0,
        sizing_mode="stretch_width", stylesheets=css)
    self.figure_height_input = pn.widgets.FloatInput(
        label=tr("Figure height (mm, required)", "그림 높이 (mm, 필수)"), value=None,
        start=0.0,
        sizing_mode="stretch_width", stylesheets=css)
    self.figure_dpi_input = pn.widgets.IntInput(
        label=tr("DPI (fixed)", "DPI (고정)"), value=600, disabled=True, start=600,
        end=600,
        stylesheets=css)
    self.figure_svg_checkbox = AccessibleCheckbox(
        label=tr("Add SVG companion (PDF · PNG always required)",
                 "SVG companion 추가 (PDF·PNG는 항상 필수)"), value=False,
        stylesheets=css)
    for widget in (
        self.figure_width_input, self.figure_height_input, self.figure_svg_checkbox,
    ):
        widget.param.watch(self._on_figure_draft_changed, "value")
    self.figure_form = SubmitForm(
        {
            "family": self.figure_type_select, "group": self.figure_group_select,
            "model": self.figure_model_select, "record": self.figure_record_select,
            "records": self.figure_records_select, "component": self.figure_component_select,
            "width": self.figure_width_input, "height": self.figure_height_input,
            "svg": self.figure_svg_checkbox,
        },
        submit_label=tr("Prepare figure from the selected snapshot (no refit)",
                        "선택 snapshot 그림 준비 (no refit)"),
        on_submit=self._on_figure_submitted, stylesheets=css)
    self.prepare_figure_button = self.figure_form.submit_button
    self.figure_prepare_reason = pn.pane.HTML(
        sizing_mode="stretch_width", stylesheets=css)
    #: Step 6's three parts for the joint result, and the folded 6.1.
    self.save_progress = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.approve_gate = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self._editing_figure = False
    self.prepared_summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.edit_figure_button = pn.widgets.Button(
        label=tr("Edit figure or size", "그림·크기 수정"), stylesheets=css)
    self.edit_figure_button.on_click(self._on_edit_figure)
    self.figure_inputs = pn.Column(sizing_mode="stretch_width", stylesheets=css)
    self._prepared_figure_key = None
    self.prepared_figure_pane = pn.pane.HTML(
        sizing_mode="stretch_width", stylesheets=css)


def build_exports(self: PotentialResponseSection, css: list[str]) -> None:
    self.export_path = pn.widgets.TextInput(
        label=tr("New review package folder", "새 검토 패키지 폴더"),
        value=default_export_dir(),
        sizing_mode="stretch_width", stylesheets=css)
    self._ordinary_export_form = SubmitForm(
        {"destination": self.export_path},
        submit_label=tr("Save potential-response report (no refit)",
                        "Potential-response report 저장 (no refit)"),
        on_submit=lambda values: self.state.execute(
            lambda destination=str(values["destination"]).strip():
                self.state.workflow.export_potential_response(destination),
            tr("Separate potential-response report export",
               "별도 Potential-response report export")),
        stylesheets=css)
    self.export_button = self._ordinary_export_form.submit_button
    self.figure_approval_form = SubmitForm(
        {"destination": self.export_path},
        submit_label=tr("Approve figure · CSV · new folder (final approval)",
                        "그림·CSV·새 폴더 최종 승인"),
        on_submit=self._on_approve_figure, stylesheets=css)
    self.approve_figure_button = self.figure_approval_form.submit_button
    self.reviewed_export_button = pn.widgets.Button(
        label=tr("Save approved PDF · PNG · CSV package", "승인한 PDF·PNG·CSV 패키지 저장"),
        disabled=True, stylesheets=css)
    self.reviewed_export_button.on_click(self._on_reviewed_export)
    self.reviewed_export_reason = pn.pane.HTML(
        sizing_mode="stretch_width", stylesheets=css)
    self.data_download = pn.widgets.FileDownload(
        label=tr("Check the figure's exact CSV", "그림의 정확한 CSV 확인"),
        filename="plotted-data.csv",
        callback=self._prepared_data_bytes, disabled=True, stylesheets=css)
    self.export_path.param.watch(self._on_reviewed_destination_changed, "value")
    self.export_paths = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
