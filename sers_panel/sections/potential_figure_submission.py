"""Validate explicit figure scope and approve or export the submitted snapshot."""
from __future__ import annotations

import io
import math
from typing import TYPE_CHECKING, Any

from sers_core.potential_response_reporting import (
    PotentialFigureSelection,
    PotentialFigureSpec,
)
from sers_core.publication_export import FixedPageSpec
from sers_core.ui_text import tr

from .potential_figure_options import (
    MULTI_RECORD_FIGURES,
    _figure_group_options,
    _figure_model_options,
    _figure_record_options,
    preparable_figures,
)

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def _figure_dimension_reason(value: Any, label: str) -> str | None:
    reason = tr(f"Enter a positive finite value for {label}.",
                f"{label}을(를) 양의 수로 명시하세요 (positive finite value required).")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return reason
    if not math.isfinite(float(value)) or float(value) <= 0:
        return reason
    return None


def prepare_figure_blocked_reason(self: PotentialResponseSection) -> str | None:
    """Return the first missing authority for reviewed preparation."""
    workflow = self.state.workflow
    if workflow.busy:
        return tr("The selected figure cannot be prepared while busy.",
                  "계산 중에는 선택 그림을 준비할 수 없습니다.")
    if workflow.potential_form_blocked:
        return tr("A settings change discarded the evidence. Submit the settings again.",
                  "설정 변경으로 근거가 폐기되었습니다. 설정을 다시 제출하세요.")
    if not workflow.potential_approved:
        return tr("Approve the current source · review · roles/settings first "
                  "(current approval required).",
                  "현재 source·review·역할/설정을 먼저 승인하세요 (current approval required).")
    result = workflow.potential_result
    result_ref = workflow.potential_result_ref
    evidence_ref = workflow.potential_evidence_ref
    receipt = workflow.potential_result_review
    if result is None:
        return tr("Run the result with the approved settings first.",
                  "먼저 승인된 설정으로 결과를 실행하세요.")
    if result_ref is None or evidence_ref is None or receipt is None:
        return tr("Prepare the current result and evidence references and approve "
                  "Stage 2 first.",
                  "먼저 현재 결과·근거 reference를 준비하고 Stage 2를 승인하세요.")
    if (
        getattr(receipt, "result_sha256", None) != getattr(result_ref, "sha256", None)
        or getattr(receipt, "evidence_sha256", None)
        != getattr(evidence_ref, "sha256", None)
    ):
        return tr("The Stage 2 receipt does not match the current published "
                  "result/evidence.",
                  "Stage 2 receipt가 현재 published result/evidence와 다릅니다.")
    if workflow.potential_settings is None or workflow.potential_review is None:
        return tr("The currently submitted source · review · settings are required.",
                  "현재 제출된 source·review·설정이 필요합니다.")
    receipt_identity = getattr(receipt, "pre_run_approval_identity", None)
    if not isinstance(receipt_identity, str) or not receipt_identity.strip():
        return tr("No pre-run approval is bound to the current result.",
                  "현재 결과에 bound 된 pre-run approval이 없습니다.")
    if self.figure_type_select.value not in preparable_figures():
        return tr("Explicitly choose the figure type to prepare.",
                  "준비할 그림 종류를 명시적으로 선택하세요.")
    scope_values = (self.figure_group_select.value, self.figure_model_select.value)
    if any(not isinstance(value, str) or not value.strip() for value in scope_values):
        return tr("Explicitly choose the group and model IDs.",
                  "group·model ID를 명시적으로 선택하세요.")
    payload = self._figure_payload()
    group_options = _figure_group_options(payload)
    model_options = _figure_model_options(payload, scope_values[0])
    record_options = _figure_record_options(
        payload, scope_values[0], scope_values[1])
    if (
        scope_values[0] not in group_options.values()
        or scope_values[1] not in model_options.values()
    ):
        return tr("The selected group · model is not in the current published "
                  "result scope.",
                  "선택한 group·model이 현재 published result scope에 없습니다.")
    multiple = self.figure_type_select.value in MULTI_RECORD_FIGURES
    records = (
        self.figure_records_select.value if multiple
        else [self.figure_record_select.value]
    )
    if not records or any(
        value is None or value not in record_options.values() for value in records
    ):
        return tr("Explicitly choose record IDs from the current model.",
                  "현재 model의 record ID를 명시적으로 선택하세요.")
    if (
        multiple or self.figure_type_select.value == "area_widths"
    ) and self.figure_component_select.value is None:
        return tr("Choose the component role and candidate ID.",
                  "성분 role과 candidate ID를 선택하세요.")
    for value, label in (
        (self.figure_width_input.value, tr("the figure width", "width (그림 폭)")),
        (self.figure_height_input.value, tr("the figure height", "height (그림 높이)")),
    ):
        reason = self._figure_dimension_reason(value, label)
        if reason is not None:
            return reason
    return None


def _figure_snapshot(
    self: PotentialResponseSection, values: dict[str, Any] | None = None,
) -> tuple[PotentialFigureSelection, PotentialFigureSpec]:
    """Project a submission, or inspect the current draft without running work."""
    if values is None:
        values = {name: widget.value for name, widget in self.figure_form.widgets.items()}
    family = values["family"]
    multiple = family in MULTI_RECORD_FIGURES
    component = values["component"]
    component_scope = multiple or family == "area_widths"
    selection = PotentialFigureSelection(
        "voltage_trajectories" if multiple else family,
        values["group"], values["model"],
        record_id=None if multiple else values["record"],
        record_ids=tuple(values["records"]) if multiple else (),
        component_role=component[0] if component_scope and component else None,
        component_candidate_id=component[1] if component_scope and component else None,
        trajectory_content="component_metrics" if family == "component_metrics" else None,
    )
    formats = ("pdf", "png", "svg") if values["svg"] else ("pdf", "png")
    page = FixedPageSpec(
        float(values["width"]), float(values["height"]),
        dpi=600,
        formats=formats,
    )
    return selection, PotentialFigureSpec.for_figure(selection.figure_id, page=page)


def _on_prepare_figure(self: PotentialResponseSection, _event: Any) -> None:
    self.figure_form._submit()


def _on_edit_figure(self: PotentialResponseSection, _event: Any) -> None:
    """Reopen the prepared joint figure's inputs. Presentation only."""
    self._editing_figure = True
    self._render_save_parts()


def _on_figure_submitted(self: PotentialResponseSection, values: dict[str, Any]) -> None:
    self._editing_figure = False
    reason = self.prepare_figure_blocked_reason()
    if reason is not None:
        self.state.notice = reason
        self.state.refresh(force=True)
        return
    try:
        selection, spec = self._figure_snapshot(values)
    except (TypeError, ValueError) as error:
        self.state.notice = str(error)
        self.state.refresh(force=True)
        return
    workflow = self.state.workflow
    self.figure_approval_form.invalidate()
    # selection/spec are immutable and captured now; the worker never reads
    # mutable widgets after this point.
    self.state.execute(
        lambda selection=selection, spec=spec: workflow.prepare_potential_figure(
            selection, spec
        ),
        tr("Potential-response selected figure preparation",
           "Potential-response 선택 그림 준비"),
    )


def _prepared_matches_submission(self: PotentialResponseSection) -> bool:
    prepared = self.state.workflow.potential_prepared_figure
    values = self.figure_form.value
    if prepared is None or values is None:
        return False
    try:
        selection, spec = self._figure_snapshot(values)
    except (TypeError, ValueError):
        return False
    return prepared.selection == selection and prepared.spec == spec


def _on_approve_figure(self: PotentialResponseSection, values: dict[str, Any]) -> None:
    if not self._prepared_matches_submission():
        self.state.notice = tr(
            "Prepare the figure · CSV for the current selection and size first.",
            "현재 선택과 크기의 그림·CSV를 먼저 준비하세요.")
        self.state.refresh(force=True)
        return
    destination = str(values["destination"])
    self.state.execute(
        lambda: self.state.workflow.approve_potential_figure_review(destination),
        tr("Final approval of C figure · data · destination",
           "C 그림·데이터·목적지 최종 승인"), background=False, defer=True)


def _on_reviewed_export(self: PotentialResponseSection, _event: Any) -> None:
    receipt = self.state.workflow.potential_figure_review
    if (
        receipt is None or self.figure_approval_form.value is None
        or not self._prepared_matches_submission()
    ):
        self.state.notice = tr(
            "Give final approval to the current figure · CSV and the new output folder.",
            "현재 그림·CSV와 새 저장 폴더를 최종 승인하세요.")
        self.state.refresh(force=True)
        return
    destination = receipt.destination
    self.state.execute(
        lambda: self.state.workflow.export_reviewed_potential_package(destination),
        tr("Save approved C package", "승인한 C 패키지 저장"))


def _prepared_data_bytes(self: PotentialResponseSection) -> io.BytesIO:
    data = self.state.workflow.potential_prepared_data
    if data is None:
        raise ValueError(tr("Prepare the current figure · CSV first.",
                            "현재 그림·CSV를 먼저 준비하세요."))
    return io.BytesIO(data.csv_bytes)
