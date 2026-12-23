"""Summary, raw intake and guided role controls."""
from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr

from .. import theme
from ..cn_local_view import CNLocalCorrectionView
from ..state import SubmitForm
from .potential_labels import (
    CANDIDATE_COLUMNS,
    SOURCE_COLUMNS,
    SUMMARY_COLUMNS,
    _frame,
    _region_placeholder,
    candidate_column_titles,
    default_source,
    source_column_titles,
    summary_column_titles,
)
from .potential_roles import RoleRow

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def build_summary(self: PotentialResponseSection, css: list[str]) -> None:
    self.summary_table = pn.widgets.Tabulator(
        _frame((), SUMMARY_COLUMNS), titles=summary_column_titles(),
        show_index=False, pagination="local", page_size=12, disabled=True,
        sizing_mode="stretch_width", stylesheets=css,
        configuration=theme.tabulator_configuration())
    self.summary_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.summary_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.summary_region = pn.widgets.Select(
        label=tr("Region", "영역"), options={_region_placeholder(): None}, value=None,
        stylesheets=css)
    self.summary_family = pn.widgets.Select(
        label=tr("Figure by potential", "전위별 그림"), options={
            tr("Center · height", "중심·높이"): "potential_position_intensity",
            tr("Area · FWHM", "면적·FWHM"): "area_fwhm",
        }, value="potential_position_intensity", stylesheets=css)
    self.summary_plot = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.convergence_pane = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self._convergence_result = None
    self._convergence_traces = None
    self._summary_plot_key = None
    self.summary_spot_mean = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.cn_local = CNLocalCorrectionView(is_active=lambda owner=weakref.ref(self):
        (section := owner()) is not None and section.render in section.state._subscribers)
    self._summary_spot_mean_key = None
    for widget in (self.summary_region, self.summary_family):
        widget.param.watch(lambda _event: self.render_summary_plot(), "value")
    # Optional, so never the step's primary action: "Next" is.
    self.joint_button = pn.widgets.Button(
        label=tr("Start joint fit from the confirmed regions",
                 "확정한 영역으로 결합 피팅 시작"),
        disabled=True, stylesheets=[*css, theme.ACTION_BUTTON_CSS])
    self.joint_button.on_click(self._on_joint)
    #: Why the joint fit cannot start, or what starting it means.
    self.joint_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    #: The joint fit's own five parts, shown once it has started.
    self.joint_progress = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.apply_discard_notice, self.import_discard_notice, self.run_discard_notice = (
        self.state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", margin=0, stylesheets=css)
        )
        for _ in range(3)
    )
    #: One card per role, grouped by confirmed region.
    self.joint_groups = pn.Column(sizing_mode="stretch_width", stylesheets=css)
    #: What still stops "Apply", from the same path the apply runs.
    self.role_check = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self._joint_role_names = {}
    self._role_issue_count = 0


def build_intake(self: PotentialResponseSection, css: list[str]) -> None:
    metadata_widgets = {
        f"meta_{field}": pn.widgets.TextInput(
            label=tr(f"Optional · acquisition metadata {field}",
                     f"선택 · 획득 메타데이터 {field}")
            + (tr(" (number)", " (숫자)") if kind == "number" else ""),
            value="", sizing_mode="stretch_width", stylesheets=css)
        for field, kind in ux.METADATA_OVERRIDE_FIELDS.items()
    }
    self.form = SubmitForm(
        {
            "source": pn.widgets.TextInput(
                label=tr("Potential-response ASC file or folder (server-local)",
                         "Potential-response ASC 파일 또는 폴더 (서버 로컬)"),
                value=default_source(), sizing_mode="stretch_width",
                stylesheets=css),
            "window_low": pn.widgets.FloatInput(
                label=tr("Observed window start (cm⁻¹)", "관측 창 시작 (cm⁻¹)"),
                value=1700.0, stylesheets=css),
            "window_high": pn.widgets.FloatInput(
                label=tr("Observed window end (cm⁻¹)", "관측 창 끝 (cm⁻¹)"),
                value=2400.0, stylesheets=css),
            "settings_path": pn.widgets.TextInput(
                label=tr("Optional · pre-bound settings JSON file path",
                         "선택 · 사전 바인딩 설정 JSON 파일 경로"), value="",
                sizing_mode="stretch_width", stylesheets=css),
            "metadata_path": pn.widgets.TextInput(
                label=tr("Optional · metadata override JSON file path",
                         "선택 · 메타데이터 override JSON 파일 경로"), value="",
                sizing_mode="stretch_width", stylesheets=css),
            **metadata_widgets,
        },
        submit_label=tr("Apply potential-response source · window · metadata",
                        "Potential-response source·창·메타데이터 적용"),
        on_submit=self._on_form_submitted,
        stylesheets=css,
    )
    self.form.subscribe(self.render)

    self.load_button = pn.widgets.Button(
        label=tr("Load raw data (no candidate search)", "원자료 불러오기 (후보 탐색 없음)"),
        disabled=True, stylesheets=css,
        description=tr("Apply the source first.", "먼저 source를 적용하세요."))
    self.load_button.on_click(lambda _e: self.state.execute(
        self.state.workflow.load_potential_response_records,
        tr("Load potential-response raw data", "Potential-response 원자료 불러오기")))
    self.experiment_select = pn.widgets.Select(
        label=tr("Choose experiment", "실험(experiment) 선택"), options={},
        sizing_mode="stretch_width",
        stylesheets=css)
    self.experiment_select.param.watch(lambda _e: self._sync_buttons(), "value")
    self.experiment_button = pn.widgets.Button(
        label=tr("Apply selected experiment", "선택한 실험 적용"), disabled=True,
        stylesheets=css,
        description=tr("Enabled after raw data are loaded and an experiment is chosen.",
                       "원자료를 불러온 뒤 실험을 고르면 활성화됩니다."))
    self.experiment_button.on_click(self._on_experiment)
    self.experiment_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.intake_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.review_button = pn.widgets.Button(
        label=tr("Review raw data · candidates (no automatic fit)",
                 "원자료·후보 검토 (자동 피팅 없음)"),
        disabled=True, stylesheets=css,
        description=tr("Enabled once settings are applied and an experiment is chosen.",
                       "설정을 적용하고 실험을 선택해야 활성화됩니다."))
    self.review_button.on_click(lambda _e: self.state.execute(
        self.state.workflow.review_potential_response,
        tr("Review potential-response raw data · candidates",
           "Potential-response 원자료·후보 검토")))
    self.review_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

    # -- raw review -------------------------------------------------
    self.record_select = pn.widgets.Select(
        label=tr("Observed raw spectrum", "관측 원 스펙트럼"), options={},
        sizing_mode="stretch_width",
        stylesheets=css)
    self.record_select.param.watch(lambda _e: self.render_preview(), "value")
    self.preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.review_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.source_table = pn.widgets.Tabulator(
        _frame((), SOURCE_COLUMNS), titles=source_column_titles(), show_index=False, page_size=10,
        disabled=True, sizing_mode="stretch_width", stylesheets=css, visible=False,
        configuration=theme.tabulator_configuration())
    self.review_warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.review_table = pn.widgets.Tabulator(
        _frame((), CANDIDATE_COLUMNS), titles=candidate_column_titles(), show_index=False, page_size=12,
        disabled=True, sizing_mode="stretch_width", stylesheets=css,
        configuration=theme.tabulator_configuration())


def build_roles(self: PotentialResponseSection, css: list[str]) -> None:
    self.roles = {
        role: RoleRow(role, meaning, css) for role, meaning in ux.role_catalog()
    }
    self._role_order = ()
    self.custom_roles = []
    self.custom_role_layout = pn.Column(stylesheets=css)
    self.advanced_role_modes = pn.Column(stylesheets=css)
    self.advanced_role_rows = pn.Column(stylesheets=css)
    self.add_role_button = pn.widgets.Button(
        label=tr("Add role", "역할 추가"), stylesheets=css)

    def add_role(_event: Any) -> None:
        self._add_custom_role()

    self.add_role_button.on_click(add_role)
    self.settings_controls = self._build_settings_controls(css)
    # A changed setting can lift or cause the apply refusal, so the role
    # check follows the settings too.
    for widget in self.settings_controls.values():
        widget.param.watch(lambda _event: self._render_role_check(), "value")
    self.settings_import_path = pn.widgets.TextInput(
        label=tr("Settings JSON file path (existing settings or form/v1)",
                 "설정 JSON 파일 경로 (기존 settings 또는 form/v1)"), value="",
        sizing_mode="stretch_width", stylesheets=css)

    self.apply_button = pn.widgets.Button(
        label=tr("Apply roles · settings (no re-review)", "역할·설정 적용 (재검토 없이)"),
        disabled=True, stylesheets=css,
        description=tr("Run the raw data · candidate review before applying roles.",
                       "역할 적용 전에 원자료·후보 검토를 먼저 실행하세요."))
    self.apply_button.on_click(self._on_apply_roles)
    self.hydrate_button = pn.widgets.Button(
        label=tr("Refill the form from applied settings", "적용된 설정으로 폼 다시 채우기"),
        disabled=True, stylesheets=css,
        description=tr("Enabled once settings have been applied.",
                       "적용된 설정이 있어야 활성화됩니다."))
    self.hydrate_button.on_click(lambda _e: self.state.execute(
        self._hydrate, tr("Fill the form from applied settings", "적용된 설정으로 폼 채우기"),
        background=False))
    self.import_button = pn.widgets.Button(
        label=tr("Apply settings file", "설정 파일 적용"), disabled=True, stylesheets=css,
        description=tr("Run the raw data · candidate review before applying roles.",
                       "역할 적용 전에 원자료·후보 검토를 먼저 실행하세요."))
    self.import_button.on_click(self._on_apply_json)
    self.apply_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.window_evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
