"""Joint result summary, model warnings and published review evidence."""
from __future__ import annotations

import json
from html import escape
from typing import TYPE_CHECKING, Any

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr

from .potential_audit import _audit_text, _model_audit_html
from .potential_bootstrap import valid_bootstrap_models
from .potential_labels import MODEL_COLUMNS, _frame
from .potential_result_figures import result_figures_html

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def _paused_figures_html() -> str:
    message = tr("Result figures pause while busy.", "계산 중에는 결과 그림을 잠시 쉽니다.")
    return f'<p class="sers-muted-note">{message}</p>'


def _render_result(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    result = workflow.potential_result
    if result is None:
        self._result_key = None
        self._result_figures_key = None
        self._result_figures_html = None
        self.result_summary.object = (
            '<p class="sers-muted-note">'
            + tr("Diagnostics and result figures appear after the run.",
                 "실행 후 진단과 결과 그림이 표시됩니다.")
            + '</p>')
        self.model_table.visible = False
        self.result_warnings.object = ""
        self.result_figures.object = ""
        self.result_details.object = ""
        return
    key = id(result)
    if key == self._result_key and workflow.busy:
        self.result_figures.object = _paused_figures_html()
        return
    if key == self._result_key and key == self._result_figures_key:
        if self._result_figures_html is not None:
            self.result_figures.object = self._result_figures_html
        return
    self._result_key = key
    from .. import potential_views as views

    payload = result.to_payload()
    validation = payload.get("validation", {})
    config = validation.get("configuration", {}) if isinstance(validation, dict) else {}
    groups = payload.get("groups", ()) or ()
    models = valid_bootstrap_models(result, None)
    model_rows = ux.potential_model_rows(payload)
    provenance = payload.get("provenance", {})
    provenance = provenance if isinstance(provenance, dict) else {}
    audit = payload.get("audit", {})
    audit = audit if isinstance(audit, dict) else {}
    summary = [
        (tr("status", "상태"), payload.get("status") or tr("unavailable", "없음")),
        ("calibration_status", "observed_profile_uncalibrated"),
        (tr("groups", "그룹 수"), len(groups)),
        (tr("raw data record count", "원자료 record 수"),
         len(audit.get("records", ()) or ())),
        (tr("fitted models", "적합 모형"), ", ".join(models) or tr("none", "없음")),
        (tr("validation_status", "검증 상태"), validation.get("status", "not_requested")
         if isinstance(validation, dict) else tr("unavailable", "없음")),
        (tr("bootstrap_replicates", "bootstrap 반복 수"),
         config.get("n_replicates", tr("not recorded", "기록 없음"))
         if isinstance(config, dict) else tr("not recorded", "기록 없음")),
    ]
    declared_window = (
        payload.get("settings", {}).get("window_cm1", "unavailable")
        if isinstance(payload.get("settings"), dict)
        else "unavailable"
    )
    summary.append(("declared_window_cm1", declared_window))
    diagnostics = payload.get("diagnostics", {})
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    scope = diagnostics.get("voltage_scope", {})
    scope = scope if isinstance(scope, dict) else {}
    scope_rows = [
        (label, _audit_text(scope.get(key)))
        for label, key in (
            (tr("Au/Ag comparison status", "Au/Ag 비교 상태"), "status"),
            (tr("Full measured potential range per metal (V)",
                "금속별 전체 측정 전위 범위 (V)"), "full_ranges"),
            (tr("Potential range intersection (V)", "전위 범위 교집합 (V)"),
             "overlap_au_ag_range"),
            (tr("Actual common measured potentials (V)", "실제 공통 측정 전위 (V)"),
             "actual_common_au_ag_voltages"),
            (tr("Range of the actual common measured potentials (V)",
                "실제 공통 측정 전위의 범위 (V)"), "actual_common_au_ag_range"),
        )
    ]

    def table(caption: str, pairs: list[tuple[str, Any]]) -> str:
        body = "".join(
            f"<tr><td>{escape(str(k))}</td><td>{escape(_audit_text(v))}</td></tr>"
                       for k, v in pairs)
        return (f'<table class="sers-evidence"><caption>{caption}</caption>'
                f"<tbody>{body}</tbody></table>")

    self.result_summary.object = (
        table(tr("Result summary (observed profile · uncalibrated)",
                 "결과 요약 (관측 profile · 보정 없음)"), summary)
        + table(tr("Au/Ag potential range comparison · the intersection is not a set "
                   "of common measured points",
                   "Au/Ag 전위 범위 비교 · 교집합은 공통 측정점이 아닙니다"), scope_rows)
        + '<details><summary>' + tr("Details", "상세")
        + '</summary><pre class="sers-evidence">'
        + escape(json.dumps({
            "input_sha256": provenance.get("input_sha256"),
            "settings_sha256": payload.get("settings_sha256"),
        }, ensure_ascii=False, sort_keys=True, allow_nan=False))
        + '</pre></details>'
    )
    self.model_table.value = _frame(model_rows, MODEL_COLUMNS)
    self.model_table.visible = bool(model_rows)
    flagged = [f"{row['group_id']} / {row['model_id']}: {row['status']} · {row['flags']}"
               for row in model_rows if row["has_recorded_flags"]]
    self.result_warnings.object = (
        '<div class="sers-error" role="alert">'
        + tr("Check the numerical warnings. A completed run does not mean model "
             "convergence or validated uncertainty.\n",
             "수치 경고를 확인하세요. 실행 완료는 모형 "
             "수렴이나 불확도 검증을 뜻하지 않습니다.\n")
        + "\n".join(escape(line) for line in flagged) + "</div>" if flagged else ""
    )
    self.result_details.object = (
        _model_audit_html(model_rows)
        + "<details><summary>"
        + tr("Details · diagnostics · exclusions · interpretation scope",
             "상세 진단·제외·해석 범위")
        + "</summary><p class=\"sers-muted-note\">"
        + tr("Entries for roles the Panel does not offer are left out here; "
             "the saved report keeps them.",
             "Panel이 제공하지 않는 역할의 항목은 여기서 빠집니다. "
             "저장 보고서에는 남습니다.")
        + "</p>"
        '<pre class="sers-evidence">' + escape(json.dumps(
            {key: views.without_cc(payload.get(key)) for key in
             ("exclusions", "failures", "interpretation_scope", "diagnostics")},
            ensure_ascii=False, indent=2, allow_nan=False, default=str))
        + "</pre></details>"
    )

    if workflow.busy:
        self.result_figures.object = _paused_figures_html()
        return
    self.result_figures.object = result_figures_html(payload)
    self._result_figures_key = key
    self._result_figures_html = self.result_figures.object


def _render_result_review(self: PotentialResponseSection) -> None:
    """Render only published C reference and review-receipt state.

    Reference preparation and approval are explicit handlers.  Rendering
    this pane is deliberately read-only so a result or save-path refresh
    cannot start either action.
    """
    workflow = self.state.workflow
    result_ref = workflow.potential_result_ref
    evidence_ref = workflow.potential_evidence_ref
    receipt = workflow.potential_result_review
    receipt_payload = (
        receipt.to_dict() if receipt is not None else None
    )
    binding = {
        "result_sha256": result_ref.sha256 if result_ref is not None else None,
        "evidence_sha256": evidence_ref.sha256 if evidence_ref is not None else None,
        "potential_result_review": receipt_payload,
    }
    self.result_review_evidence.object = (
        f'<p class="sers-evidence">{escape(ux.format_review_binding_ko(binding)["conclusion_ko"])}</p>'
        '<details><summary>' + tr("Details", "상세")
        + '</summary><pre class="sers-evidence">'
        + escape(json.dumps(binding, ensure_ascii=False, sort_keys=True, allow_nan=False))
        + '</pre></details>'
    )
