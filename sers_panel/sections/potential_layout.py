"""Step 5 layout for the read-only summary and optional joint fit."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import panel as pn

from sers_core.ui_text import tr

from .. import theme

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def summary_layout(self: PotentialResponseSection) -> pn.Column:
    """Step 5: the no-fit summary by potential, then the optional joint fit."""
    css = [theme.component_css()]
    action_css = [*css, theme.ACTION_BUTTON_CSS]
    for button in (self.apply_button, self.approve_button, self.run_button,
                   self.prepare_result_review_button,
                   self.approve_result_review_button):
        button.stylesheets = action_css

    def part(text: str) -> pn.pane.HTML:
        return pn.pane.HTML(f'<h4 class="sers-part-heading">{escape(text)}</h4>',
                            stylesheets=css)

    def heading(text: str) -> pn.pane.HTML:
        return pn.pane.HTML(f'<h3 class="sers-heading">{escape(text)}</h3>',
                            stylesheets=css)

    self.lane_details = pn.Card(
        self.review_evidence, self.source_table, self.review_table,
        title=tr("Details · source records, candidates and review identity",
                 "상세 · 원자료 기록, 후보, 검토 식별값"),
        collapsed=True, sizing_mode="stretch_width", stylesheets=css)
    self.applied_fold = pn.Card(
        self.applied_table,
        title=tr("Applied roles and settings", "적용한 역할과 설정"),
        collapsed=True, visible=self.applied_table.visible,
        sizing_mode="stretch_width", stylesheets=css)
    self.result_folds = pn.Card(
        self.model_table, self.result_details,
        title=tr("Details · per-model table, audits and diagnostics",
                 "상세 · 모형별 표, 감사 기록, 진단"),
        collapsed=True, sizing_mode="stretch_width", stylesheets=css)
    self.settings_files = pn.Card(
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "Optional: apply a saved settings file instead of the form, refill the "
            "form from the applied settings, or download them.",
            "선택: 폼 대신 저장한 설정 파일을 적용하거나, 적용한 설정으로 폼을 다시 "
            "채우거나, 설정을 내려받습니다.")) + '</p>', stylesheets=css),
        self.settings_import_path,
        theme.responsive_row(self.import_button, self.hydrate_button, stylesheets=css),
        self.import_discard_notice,
        theme.responsive_row(self.form_download, self.settings_download, self.template_download,
               stylesheets=css),
        title=tr("Settings files", "설정 파일"),
        collapsed=True, sizing_mode="stretch_width", stylesheets=css)
    self._joint_lane = pn.Column(
        self.joint_progress,
        part(tr("1 · Raw data and candidates", "1 · 원자료와 후보")),
        self.intake_evidence,
        self.record_select, self.preview,
        self.review_warnings,
        self.lane_details,
        part(tr("2 · Component roles", "2 · 성분 역할")),
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "Each component of a confirmed region becomes a role. Check its candidate "
            "and bounds, then enter the reviewer; a manual role also needs a "
            "rationale. How centre and width follow potential is under Advanced "
            "settings.",
            "확정한 영역의 성분마다 역할이 하나씩 만들어집니다. 후보와 경계를 확인한 "
            "뒤 검토자를 입력하세요. 수동 역할에는 근거도 필요합니다. 중심과 폭이 "
            "전위에 따라 변하는 방식은 고급 설정에 있습니다.")) + '</p>',
            stylesheets=css),
        self.joint_groups,
        self.window_evidence,
        self.role_check,
        self.apply_button, self.apply_discard_notice, self.apply_reason,
        self.applied_note, self.applied_fold,
        self.settings_files,
        part(tr("3 · Approve and run", "3 · 승인과 실행")),
        self.approve_button, self.approval_evidence,
        self.run_button, self.run_discard_notice, self.run_reason,
        part(tr("4 · Joint result", "4 · 결합 결과")),
        self.result_summary, self.result_warnings, self.result_figures,
        self.result_folds,
        part(tr("5 · Result and evidence review", "5 · 결과·근거 검토")),
        self.result_review_reason,
        theme.responsive_row(self.prepare_result_review_button,
               self.approve_result_review_button, stylesheets=css),
        self.result_review_evidence,
        part(tr("Optional · bootstrap validation", "선택 · bootstrap 검증")),
        self.model_hint, self.validate_button,
        visible=bool(self.state.workflow.joint_role_proposals),
        sizing_mode="stretch_width", stylesheets=css,
    )
    joint_card = pn.Column(
        heading(tr("Optional · joint fit across potentials", "선택 · 전위 전체 결합 피팅")),
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "Fits each confirmed region across all potentials together, with "
            "component roles that you confirm. It reuses the confirmed raw records "
            "and leaves the summary above unchanged. It is not a calibrated "
            "chemical-species assignment.",
            "확정한 영역마다 모든 전위를 한꺼번에 피팅하며, 성분 역할은 분석자가 "
            "확인합니다. 확정한 원자료를 그대로 쓰고 위 요약은 바꾸지 않습니다. "
            "보정된 화학종 판정이 아닙니다.")) + '</p>', stylesheets=css),
        pn.FlexBox(self.joint_button, self.joint_reason, flex_wrap="wrap",
                   gap="12px", align_items="center", stylesheets=css),
        self._joint_lane,
        styles={
            "background": theme.COLORS["white"],
            "border": f"1px solid {theme.COLORS['border']}",
            "border-radius": "8px",
            "padding": theme.SPACE["space-4"],
            "margin-top": theme.SPACE["space-5"],
            "box-sizing": "border-box",
        },
        sizing_mode="stretch_width", stylesheets=css,
    )
    # The shell prints the step title above this column.
    return pn.Column(
        heading(tr("Summary by potential", "전위별 요약")),
        self.summary_note,
        theme.responsive_row(self.summary_region, self.summary_family, stylesheets=css),
        self.summary_plot,
        self.summary_spot_mean,
        self.cn_local.card,
        pn.pane.HTML('<h4 class="sers-heading">'
                     + escape(tr("Component rows by record", "기록별 성분 행"))
                     + '</h4>', stylesheets=css),
        self.summary_table, self.summary_details,
        pn.Card(
            self.convergence_pane,
            title=tr("Optimizer convergence (per iteration)",
                     "최적화 수렴 곡선 (반복별)"),
            collapsed=False, sizing_mode="stretch_width", stylesheets=css),
        joint_card,
        sizing_mode="stretch_width", stylesheets=css,
    )


def layout(self: PotentialResponseSection) -> pn.Column:
    """Compatibility with callers that have not yet composed the six steps."""
    return self.summary_layout()
