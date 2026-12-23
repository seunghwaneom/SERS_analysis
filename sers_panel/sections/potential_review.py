"""Render published intake, raw record review and input approval evidence."""
from __future__ import annotations

import base64
import json
import os
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from sers_core import workspace_ux as ux
from sers_core.ui_text import count_noun, tr

from .potential_labels import APPLIED_COLUMNS, CANDIDATE_COLUMNS, SOURCE_COLUMNS, _frame

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def _render_intake(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    available = tuple(workflow.potential_experiments)
    labels = {f"{Path(value).name or value} · {value}": value for value in available}
    if labels != self._experiment_options:
        self._experiment_options = labels
        self.experiment_select.options = labels
        current = workflow.potential_experiment_id
        if current in labels.values():
            self.experiment_select.value = current
        elif len(labels) == 1:
            self.experiment_select.value = next(iter(labels.values()))
        else:
            self.experiment_select.value = None
    mixed = len(labels) > 1 and workflow.potential_experiment_id is None
    self.experiment_notice.object = (
        '<div class="sers-error" role="alert">'
        + tr("Several experiments are mixed. Explicitly choose one before the "
             "candidate review.",
             "여러 실험이 섞여 있습니다. 후보 검토 전에 하나를 명시적으로 선택하세요.")
        + "</div>" if mixed else ""
    )
    window = workflow.potential_window_cm1
    none = tr("none", "없음")
    source = escape(workflow.potential_source or none)
    experiment = escape(workflow.potential_experiment_id or none)
    count = len(workflow.potential_records)
    self.intake_evidence.object = (
        '<p class="sers-muted-note">'
        + tr(f"{count_noun(count, 'raw record')} · observed window "
             f"{window[0]:g}–{window[1]:g} cm⁻¹",
             f"원자료 기록 {count}개 · 관측 창 {window[0]:g}–{window[1]:g} cm⁻¹")
        + '</p><details><summary>' + escape(tr("Details · source and experiment",
                                               "상세 · source와 실험"))
        + '</summary><p class="sers-evidence">'
        + tr(f"source: {source} · selected experiment {experiment}",
             f"source: {source} · 선택 실험 {experiment}")
        + "</p></details>"
    )
    options = {
        f"{index + 1} · {os.path.basename(record.filepath)}": index
        for index, record in enumerate(workflow.potential_records)
    }
    if options != self.record_select.options:
        self.record_select.options = options
        if self.record_select.value not in options.values():
            self.record_select.value = next(iter(options.values()), None)


def _render_review(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    review = workflow.potential_review
    rows = ux.candidate_rows(review)
    if rows != self._candidate_rows:
        self._candidate_rows = rows
        self._candidate_bounds = {
            str(row["candidate_id"]): row["bounds_cm1"] for row in rows}
        self.review_table.value = _frame(
            ({**row, "bounds": (f"{row['bounds_cm1'][0]:g}–{row['bounds_cm1'][1]:g}"
                                if row["bounds_cm1"] else "")} for row in rows),
            CANDIDATE_COLUMNS)
        labels = ux.candidate_choice_labels(rows)
        for row in self.roles.values():
            row.set_candidates(labels)
    source_rows = ux.source_review_rows(review)
    if source_rows != self._source_rows:
        self._source_rows = source_rows
        self.source_table.value = _frame(source_rows, SOURCE_COLUMNS)
    self.source_table.visible = bool(source_rows)
    digest = (f"input_sha256: {escape(str(review.get('input_sha256')))}" if review
              else tr("No candidate review yet.", "후보 review가 아직 없습니다."))
    self.review_evidence.object = f'<p class="sers-evidence">{digest}</p>'
    warnings = tuple(workflow.potential_warnings)
    if warnings:
        folded = ux.warning_digest(warnings)
        detail = ""
        if folded["abbreviated"]:
            detail = (
                "<details><summary>"
                + tr(f"Details · {folded['count']} review warnings",
                     f"검토 경고 상세 {folded['count']}건")
                + "</summary>"
                f"<pre class=\"sers-evidence\">{escape(chr(10).join(warnings))}</pre>"
                "</details>"
            )
        self.review_warnings.object = (
            '<div class="sers-error" role="alert">'
            + tr(f'{folded["count"]} raw data review warnings '
                 "(including exclusions · OCV · duplicates)\n",
                 f'원자료 검토 경고 {folded["count"]}건 '
                 "(제외·OCV·중복 포함)\n")
            + "\n".join(escape(line) for line in folded["headlines"]) + "</div>" + detail
        )
    else:
        self.review_warnings.object = ""
    self.render_preview()


def render_preview(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    if workflow.busy:
        self.preview.object = (
            '<p class="sers-muted-note">'
            + tr("The observed spectrum preview pauses while busy.",
                 "계산 중에는 관측 스펙트럼 미리보기를 잠시 쉽니다.")
            + '</p>')
        return
    index = self.record_select.value
    records = workflow.potential_records
    if index is None or not (0 <= index < len(records)):
        self.preview.object = (
            '<p class="sers-muted-note">'
            + tr("The observed spectrum appears first once raw data are loaded.",
                 "원자료를 불러오면 관측 스펙트럼이 먼저 표시됩니다.")
            + '</p>')
        return
    from sers_core.preview_views import potential_raw_preview

    marks = tuple(
        (role, row.low.value if not row.use_candidate_bounds.value else
         self._candidate_bounds.get(str(row.candidate.value), (None, None))[0],
         row.high.value if not row.use_candidate_bounds.value else
         self._candidate_bounds.get(str(row.candidate.value), (None, None))[1])
        for role, row in self.roles.items() if row.use.value
    )
    bounds = tuple((role, (low, high)) for role, low, high in marks
                   if low is not None and high is not None)
    try:
        png = potential_raw_preview(records[index], workflow.potential_window_cm1, bounds)
    except (ValueError, RuntimeError) as error:
        self.preview.object = f'<div class="sers-error" role="alert">{escape(str(error))}</div>'
        return
    encoded = base64.b64encode(png).decode("ascii")
    self.preview.object = (
        f'<img src="data:image/png;base64,{encoded}" '
        f'alt="{escape(tr("Observed raw spectrum and review window", "관측 원 스펙트럼과 검토 창"))}" '
        'style="width:100%;height:auto;">'
    )


def _render_approval(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    settings = workflow.potential_settings
    # cc_window_cm1 has no Panel control (it follows the observed window),
    # so its row stays in the downloaded settings, not on screen.
    rows = tuple(row for row in ux.applied_settings_rows(settings)
                 if row["항목"] != "cc_window_cm1")
    self.applied_table.value = _frame(rows, APPLIED_COLUMNS)
    self.applied_table.visible = bool(rows)
    if getattr(self, "applied_fold", None) is not None:
        self.applied_fold.visible = bool(rows)
    self.applied_note.object = (
        "" if rows else '<p class="sers-muted-note">'
        + tr("No roles · settings applied yet.", "아직 적용된 역할·설정이 없습니다.")
        + '</p>')
    self.form_download.disabled = settings is None
    self.settings_download.disabled = settings is None
    summary = ux.approval_summary(workflow.potential_approved)
    self.approval_evidence.object = (
        '<p class="sers-evidence">'
        + (tr("Current raw data · settings approved", "현재 원자료·설정 승인됨")
           if summary["approved"]
           else tr("Raw data · settings not yet approved", "원자료·설정 승인 전"))
        + '</p>'
        '<details><summary>' + tr("Details", "상세")
        + '</summary><pre class="sers-evidence">'
        + escape(json.dumps({
            **summary,
            "review_input_sha256": self._review_hash(),
            "settings_sha256": None if settings is None else settings.settings_hash,
        }, ensure_ascii=False, sort_keys=True, allow_nan=False)) + "</pre></details>"
    )
