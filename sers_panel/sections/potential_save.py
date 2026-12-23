"""Step 6 controls and progress for reviewed joint-figure publication."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core.ui_text import count_noun, tr

from .. import theme
from ..display import progress_items, substeps_html
from .potential_figure_options import preparable_figures

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def _sync_reviewed_save(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    current = self._prepared_matches_submission()
    self.approve_figure_button.disabled = workflow.busy or not current
    self.reviewed_export_button.disabled = (
        workflow.busy or not current or workflow.potential_figure_review is None
        or self.figure_approval_form.value is None
    )
    self.data_download.disabled = workflow.busy or workflow.potential_prepared_data is None
    reason = (
        tr("Prepare the selected figure · CSV and check what the raw data, status "
           "and uncertainty mean.",
           "선택한 그림·CSV를 준비하고 원자료·상태·불확실성 의미를 확인하세요.")
        if not current else
        tr("After checking the figure and CSV, give final approval to a new output "
           "folder outside the input folder.",
           "그림과 CSV를 확인한 뒤 입력 폴더 밖의 새 저장 폴더를 최종 승인하세요.")
        if workflow.potential_figure_review is None else
        tr("Only the approved bytes are saved. No refit, re-rendering or overwriting.",
           "승인된 바이트만 저장합니다. 재피팅·재렌더링·덮어쓰기는 없습니다.")
    )
    self.reviewed_export_reason.object = f'<p class="sers-muted-note">{escape(reason)}</p>'
    self._render_save_parts()


def save_substeps(self: PotentialResponseSection) -> list[dict[str, Any]]:
    """Step 6's three parts for the joint result, from published state only."""
    workflow = self.state.workflow
    current = self._prepared_matches_submission()
    approved = (current and workflow.potential_figure_review is not None
                and self.figure_approval_form.value is not None)
    return progress_items([
        ("6.1", tr("Prepare figure and CSV", "그림·CSV 준비"), current, ""),
        ("6.2", tr("Final approval with a new folder", "새 폴더와 함께 최종 승인"),
         approved, ""),
        ("6.3", tr("Save the approved package", "승인한 패키지 저장"),
         approved and workflow.potential_reviewed_export is not None, ""),
    ])


def _render_save_parts(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    items = self.save_substeps()
    self.save_progress.object = substeps_html(
        items, tr("Step 6 progress · joint fit", "6단계 진행 · 결합 피팅"))
    now = next((item["number"] for item in items if item["status"] == "current"), None)
    reviewed = workflow.potential_result_review is not None
    for button, part in ((self.prepare_figure_button, "6.1"),
                         (self.approve_figure_button, "6.2"),
                         (self.reviewed_export_button, "6.3")):
        button.color = "primary" if reviewed and now == part else "default"
    prepared = workflow.potential_prepared_figure
    current = self._prepared_matches_submission()
    folded = current and not self._editing_figure and prepared is not None
    self.figure_inputs.visible = not folded
    self.prepared_summary.visible = folded
    self.edit_figure_button.visible = folded
    if folded and prepared is not None:
        selection, page = prepared.selection, prepared.spec.page
        families = preparable_figures()
        records = len(selection.record_ids) or (1 if selection.record_id else 0)
        line = " · ".join(part for part in (
            families.get(selection.figure_id, selection.figure_id),
            selection.model_id,
            selection.component_role or "",
            tr(count_noun(records, "record"), f"기록 {records}개") if records else "",
            f"{page.width_mm:g} × {page.height_mm:g} mm",
        ) if part)
        formats = tuple(page.formats)
        files = " + ".join(
            [*(["PDF"] if "pdf" in formats else []),
             *(["600 dpi PNG"] if "png" in formats else []),
             *(["SVG"] if "svg" in formats else []),
             tr("the figure's exact CSV", "그림에 쓰인 정확한 CSV")])
        self.prepared_summary.object = (
            f'<p class="sers-gate-note"><b>{escape(line)}</b></p>'
            f'<p class="sers-muted-note">{escape(files)} · '
            f'{escape(tr("no refit", "재피팅 없음"))}</p>'
        )
    else:
        self.prepared_summary.object = ""
    self.approve_gate.object = (
        "" if not self.approve_figure_button.disabled else
        f'<p class="sers-gate-note">{escape(tr("Prepare the figure and CSV first (6.1).", "그림·CSV를 먼저 준비하세요 (6.1)."))}</p>'
    )


def save_layout(self: PotentialResponseSection) -> pn.Column:
    """Step 6, joint result: its own prepare, approval with a new folder, save."""
    css = [theme.component_css()]
    action_css = [*css, theme.ACTION_BUTTON_CSS]
    for button in (self.prepare_figure_button, self.approve_figure_button,
                   self.reviewed_export_button):
        button.stylesheets = action_css

    def part(text: str) -> pn.pane.HTML:
        return pn.pane.HTML(f'<h4 class="sers-part-heading">{escape(text)}</h4>',
                            stylesheets=css)

    self.figure_inputs.objects = [
        theme.responsive_row(self.figure_type_select, self.figure_group_select, stylesheets=css),
        theme.responsive_row(self.figure_model_select, self.figure_record_select, stylesheets=css),
        self.figure_records_select, self.figure_component_select,
        theme.responsive_row(self.figure_width_preset, self.figure_width_input,
               self.figure_height_input, self.figure_dpi_input, stylesheets=css),
        self.figure_svg_checkbox, self.prepare_figure_button,
        self.figure_prepare_reason,
    ]
    left = pn.Column(
        part(tr("6.1 · Prepare figure and CSV", "6.1 · 그림·CSV 준비")),
        self.prepared_summary, self.edit_figure_button, self.figure_inputs,
        part(tr("6.2 · Final approval", "6.2 · 최종 승인")),
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "This approval covers the prepared joint figure and its exact CSV "
            "(summary in 6.1, preview on the right) and the new folder below.",
            "이 승인에는 준비된 결합 그림과 정확한 CSV(6.1 요약, 오른쪽 미리보기), "
            "그리고 아래의 새 저장 폴더가 포함됩니다.")) + "</p>", stylesheets=css),
        self.export_path,
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "A new folder that does not exist yet, outside the input data folder. "
            "The joint approval is separate from the A approval.",
            "아직 없는 새 폴더여야 하며 입력 자료 폴더 밖에 있어야 합니다. 결합 승인은 "
            "A 승인과 별개입니다.")) + "</p>", stylesheets=css),
        self.approve_figure_button, self.approve_gate,
        part(tr("6.3 · Save", "6.3 · 저장")),
        self.reviewed_export_button, self.reviewed_export_reason,
        self.export_paths,
        pn.Accordion((tr("Optional · separate full diagnostic report",
                         "선택 · 별도 전체 진단 보고서"), self.export_button),
                     stylesheets=css),
        styles={"flex": "1.3 1 460px", "min-width": "0"},
        sizing_mode="stretch_width", stylesheets=css,
    )
    right = pn.Column(
        pn.pane.HTML('<h4 class="sers-heading">'
                     + escape(tr("Prepared figure · original aspect",
                                 "준비된 그림 · 원래 비율")) + "</h4>", stylesheets=css),
        self.prepared_figure_pane, self.data_download,
        styles={"flex": "1 1 320px", "min-width": "0"},
        sizing_mode="stretch_width", stylesheets=css,
    )
    self._render_save_parts()
    self._save_lane = pn.Column(
        self.save_progress,
        pn.FlexBox(left, right, flex_wrap="wrap", gap="24px",
                   align_items="flex-start", sizing_mode="stretch_width",
                   stylesheets=css),
        visible=(self.state.workflow.potential_result is not None
                 and bool(self.state.workflow.joint_role_proposals)),
        sizing_mode="stretch_width", stylesheets=css,
    )
    return self._save_lane
