"""Determine available actions and progress from published joint-fit state."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr

from ..display import progress_items, substeps_html

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def load_blocked_reason(self: PotentialResponseSection) -> str | None:
    workflow = self.state.workflow
    if workflow.busy:
        return tr("Data can be loaded once the calculation finishes.",
                  "계산이 끝난 뒤 불러올 수 있습니다.")
    if workflow.potential_form_blocked:
        return tr("Settings changed during the calculation, so the evidence was "
                  "discarded. Submit the settings again.",
                  "계산 중 설정이 바뀌어 근거가 폐기되었습니다. 설정을 다시 제출하세요.")
    if not workflow.potential_source:
        return tr("Apply the source first.", "먼저 source를 적용하세요.")
    return None


def review_blocked_reason(self: PotentialResponseSection) -> str | None:
    workflow = self.state.workflow
    return ux.review_blocked_reason(
        busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
        source=workflow.potential_source,
        experiment_id=workflow.potential_experiment_id)


def apply_blocked_reason(self: PotentialResponseSection) -> str | None:
    workflow = self.state.workflow
    return ux.apply_blocked_reason(
        busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
        review=workflow.potential_review)


def approve_blocked_reason(self: PotentialResponseSection) -> str | None:
    workflow = self.state.workflow
    return ux.approve_blocked_reason(
        busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
        review=workflow.potential_review, settings=workflow.potential_settings)


def run_blocked_reason(self: PotentialResponseSection) -> str | None:
    workflow = self.state.workflow
    return ux.run_blocked_reason(
        busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
        review=workflow.potential_review, settings=workflow.potential_settings,
        approved=workflow.potential_approved)


def prepare_result_review_blocked_reason(self: PotentialResponseSection) -> str | None:
    workflow = self.state.workflow
    if workflow.busy:
        return tr("The result review reference cannot be prepared while busy.",
                  "계산 중에는 결과 검토 reference를 준비할 수 없습니다.")
    if workflow.potential_form_blocked:
        return tr("A settings change discarded the evidence. Submit the settings again.",
                  "설정 변경으로 근거가 폐기되었습니다. 설정을 다시 제출하세요.")
    if not workflow.potential_approved:
        return tr("Approve the current source · review · roles/settings first.",
                  "현재 source·review·역할/설정을 먼저 승인하세요.")
    if workflow.potential_result is None:
        return tr("Run the result with the approved settings first.",
                  "먼저 승인된 설정으로 결과를 실행하세요.")
    return None


def approve_result_review_blocked_reason(self: PotentialResponseSection) -> str | None:
    workflow = self.state.workflow
    reason = self.prepare_result_review_blocked_reason()
    if reason is not None:
        return reason
    if workflow.potential_result_ref is None or workflow.potential_evidence_ref is None:
        return tr("Prepare the result/evidence references for the current result first.",
                  "먼저 현재 결과의 result/evidence reference를 준비하세요.")
    return None


def joint_gate_text(self: PotentialResponseSection) -> str:
    """Why the joint fit cannot start, or what to do with it, in words."""
    workflow = self.state.workflow
    if workflow.joint_role_proposals:
        return tr("Started from the confirmed regions. Work through the parts below.",
                  "확정한 영역으로 시작했습니다. 아래 순서대로 진행하세요.")
    if workflow.busy:
        return tr("Available after the running operation finishes.",
                  "진행 중인 작업이 끝나면 시작할 수 있습니다.")
    if not self._resolved_a():
        return tr("Available after the final analysis in step 4.",
                  "4단계 최종 분석을 마치면 시작할 수 있습니다.")
    return tr("Optional. If the summary above is all you need, continue to step 6.",
              "선택 사항입니다. 위 요약만 필요하면 6단계로 넘어가세요.")


def joint_substeps(self: PotentialResponseSection) -> list[dict[str, Any]]:
    """The joint fit's five parts and their state, from published state only."""
    workflow = self.state.workflow
    used = sum(1 for row in self.joint_roles.values() if row.use.value)
    missing = self._role_issue_count
    settings = workflow.potential_settings is not None
    return progress_items([
        ("5.1", tr("Review raw data and candidates", "원자료·후보 검토"),
         workflow.potential_review is not None, ""),
        ("5.2", tr("Confirm roles and apply settings", "역할 확인·설정 적용"), settings,
         tr(f"{used - missing} of {used} roles complete",
            f"역할 {used - missing}/{used} 완료")
         if used and not settings else ""),
        ("5.3", tr("Approve the inputs", "입력 승인"), bool(workflow.potential_approved), ""),
        ("5.4", tr("Run the joint fit", "결합 피팅 실행"),
         workflow.potential_result is not None, ""),
        ("5.5", tr("Approve result and evidence review", "결과·근거 검토 승인"),
         workflow.potential_result_review is not None, ""),
    ])


def _render_joint_progress(self: PotentialResponseSection) -> None:
    """The strip, and the one button that is the next action, in primary."""
    workflow = self.state.workflow
    if not workflow.joint_role_proposals:
        self.joint_progress.object = ""
        return
    items = self.joint_substeps()
    self.joint_progress.object = substeps_html(
        items, tr("Joint fit progress", "결합 피팅 진행"))
    current = next((item["number"] for item in items if item["status"] == "current"),
                   None)
    prepared = (workflow.potential_result_ref is not None
                and workflow.potential_evidence_ref is not None)
    emphasis = {
        self.apply_button: current == "5.2",
        self.approve_button: current == "5.3",
        self.run_button: current == "5.4",
        self.prepare_result_review_button: current == "5.5" and not prepared,
        self.approve_result_review_button: current == "5.5" and prepared,
    }
    for button, primary in emphasis.items():
        button.color = "primary" if primary else "default"


def _sync_buttons(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    load_reason = self.load_blocked_reason()
    self.load_button.disabled = load_reason is not None
    if load_reason:
        self.load_button.description = load_reason
    select_reason = load_reason or (
        tr("Choose an experiment.", "실험을 고르세요.")
        if self.experiment_select.value is None else None)
    self.experiment_button.disabled = select_reason is not None
    if select_reason:
        self.experiment_button.description = select_reason
    review_reason = self.review_blocked_reason()
    self.review_button.disabled = review_reason is not None
    self.review_reason.object = (
        f'<p class="sers-muted-note">{escape(review_reason)}</p>' if review_reason else "")
    apply_reason = self.apply_blocked_reason()
    self.apply_button.disabled = apply_reason is not None
    self.import_button.disabled = apply_reason is not None
    self.apply_reason.object = (
        f'<p class="sers-muted-note">{escape(apply_reason)}</p>' if apply_reason else "")
    self.hydrate_button.disabled = workflow.potential_settings is None
    approve_reason = self.approve_blocked_reason()
    self.approve_button.disabled = approve_reason is not None
    if approve_reason:
        self.approve_button.description = approve_reason
    run_reason = self.run_blocked_reason()
    self.run_button.disabled = run_reason is not None
    self.run_reason.object = (
        f'<p class="sers-muted-note">{escape(run_reason)}</p>' if run_reason else "")
    prepare_reason = self.prepare_result_review_blocked_reason()
    self.prepare_result_review_button.disabled = prepare_reason is not None
    self.prepare_result_review_button.description = (
        prepare_reason or tr("Prepares the reference from the current approved result. "
                             "No refit.",
                             "현재 승인된 결과에서 reference를 준비합니다. no refit."))
    approve_result_reason = self.approve_result_review_blocked_reason()
    self.approve_result_review_button.disabled = approve_result_reason is not None
    self.approve_result_review_button.description = (
        approve_result_reason
        or tr("Approves the review of the current published result/evidence pair.",
              "현재 published result/evidence pair를 검토 승인합니다."))
    result_review_reason = approve_result_reason or prepare_reason
    self.result_review_reason.object = (
        f'<p class="sers-muted-note">{escape(result_review_reason)}</p>'
        if result_review_reason else "")
    destination = str(self.export_path.value or "").strip()
    self.export_button.disabled = (
        workflow.busy or workflow.potential_form_blocked
        or workflow.potential_result is None or not destination
    )
    self.export_paths.object = "".join(
        f'<p class="sers-evidence">{escape(str(path))}</p>'
        for path in (workflow.potential_last_export, workflow.potential_reviewed_export)
        if path is not None
    )
    self._sync_figure_button()
    self._sync_reviewed_save()
