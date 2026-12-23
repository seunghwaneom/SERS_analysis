"""Present batch outcomes, applied ranges, and membership status."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

from sers_core.multicohort_types import CohortEntry
from sers_core.ui_text import tr

from ..display import format_refusal_text, format_status_text
from .intake_items import _error_html, _outcome_word, display_label, short_label
from .intake_tabs import applied_range

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def outcome_html(self: ComparisonIntake, actions: tuple[str, ...]) -> str:
    labels = {
        "settings": self.shared_form.submit_button.label,
        "discovery": self.discover_all_button.label,
        "copy": self.copy_regions_button.label,
        "align": self.align_regions_button.label,
        "assess": self.assess_all_button.label,
        "accept": self.accept_all_button.label,
    }
    parts = []
    for action in actions:
        if self._alerts[action]:
            parts.append(_error_html(f"{labels[action]}: {self._alerts[action]}"))
        items = []
        for key in self._tab_keys:
            if key not in self.outcomes[action]:
                continue
            code, text = self.outcomes[action][key]
            state = self.reviews[key].state
            now = state.notice or state.workflow.error or format_status_text(
                state.workflow.status
            )
            # A started action's own text only repeats its word; show the now-state.
            said = "" if code == "started" else f": {text}"
            items.append(
                f'<li data-cohort="{escape(key)}" data-outcome="{code}">' + escape(
                    f"{self._label(key)} · {_outcome_word(code)}{said} · "
                    f"{tr('now', '현재')}: {now}"
                ) + "</li>"
            )
        if items:
            parts.append('<h4 class="sers-heading">' + escape(labels[action])
                         + '</h4><ul role="status">' + "".join(items) + "</ul>")
    return "".join(parts)


def render_batch(self: ComparisonIntake) -> None:
    reviews = self._applied_reviews()
    self.assessment_workers.disabled = any(review.state.busy for _key, review in reviews)
    self.align_before_assessment.disabled = self.assessment_workers.disabled
    try:
        changes = self._alignment_changes()
        self.align_regions_button.disabled = not changes
        self.alignment_preview.object = '<p class="sers-muted-note">' + escape(tr(
            "Align actual fitting regions of the same molecule to their union. "
            "Changed cohorts need model reassessment and refitting.",
            "같은 분자의 겹치는 실제 피팅 Region을 가장 넓은 경계로 맞춥니다. "
            "변경된 코호트는 모델 재평가·재피팅이 필요합니다.",
        )) + "</p>" + ("<ul>" + "".join(
            "<li>" + escape(self._alignment_text(change)) + "</li>" for change in changes
        ) + "</ul>" if changes else "")
    except ValueError as error:
        self.align_regions_button.disabled = True
        self.alignment_preview.object = _error_html(format_refusal_text(str(error)))
    self.shared_form.submit_button.disabled = not reviews or any(
        review.state.busy for _key, review in reviews
    )
    self.discover_all_button.disabled = all(
        self._discover_skip_reason(review) is not None for _key, review in reviews
    )
    self.assess_all_button.disabled = all(
        self._assess_skip_reason(review) is not None for _key, review in reviews
    )
    self.accept_all_button.disabled = all(
        self._accept_skip_reason(review) is not None
        and not self._unambiguous_regions(review) for _key, review in reviews
    )
    copy_reason = self._copy_blocked_reason()
    source_key = self._copy_source_key()
    self.copy_regions_button.disabled = copy_reason is not None
    self.copy_source.object = '<p class="sers-muted-note">' + escape(
        (copy_reason or "") if copy_reason is not None or source_key is None else tr(
            f"Copies the regions of the open tab ({self._label(source_key)}) to: ",
            f"열린 탭({self._label(source_key)})의 영역을 복사할 대상: ",
        ) + "; ".join(self._label(key) for key in self._copy_targets(source_key))
    ) + "</p>" + self._ca_window_html()
    pending = [(key, review) for key, review in reviews if review.settings_pending()]
    notice = "" if not pending else _error_html(tr(
        "Pending settings: " + "; ".join(self._label(key) for key, _r in pending)
        + ". The Per-cohort override has edits that are not applied. Those tabs "
        "still use the last applied settings, and the batch actions skip these "
        "cohorts until you apply the pending settings with "
        f"'{pending[0][1].source.form.submit_button.label}' in that override.",
        "보류 중인 설정: " + "; ".join(self._label(key) for key, _r in pending)
        + ". 코호트별 개별 설정에 적용하지 않은 변경이 있습니다. 해당 탭은 마지막으로 "
        "적용한 설정을 그대로 쓰며, 그 개별 설정에서 "
        f"'{pending[0][1].source.form.submit_button.label}'로 보류 중인 설정을 적용할 "
        "때까지 일괄 작업은 이 코호트를 건너뜁니다.",
    ))
    for pane in self.pending_notices:
        pane.object = notice
    self.settings_status.object = self._outcome_html(("settings",))
    self.discovery_status.object = self._outcome_html(("discovery", "copy", "align"))
    self.models_status.object = self._outcome_html(("align", "assess", "accept"))
    rows = self._decision_rows()
    heading = '<h3 class="sers-heading">' + escape(tr(
        "Needs your decision", "결정이 필요한 항목",
    )) + "</h3>"
    if not self._tab_keys:
        body = '<p class="sers-muted-note">' + escape(tr(
            "Confirm comparison membership first.", "먼저 비교 구성을 확정하세요.",
        )) + "</p>"
    elif not rows:
        body = '<p role="status">' + escape(tr(
            "Every region of every cohort has a model decision.",
            "모든 코호트의 모든 영역에 모델이 확정되었습니다.",
        )) + "</p>"
    else:
        body = "<ul>" + "".join(
            f'<li data-cohort="{escape(key)}" data-region="{escape(region_id)}" '
            f'data-reasons="{escape(" ".join(reasons))}">'
            + escape(f"{self._label(key)} · {text}") + "</li>"
            for key, region_id, reasons, text in rows
        ) + "</ul>"
    self.decision_list.object = heading + body
    self._render_accept_scope()
    self._render_run_readiness()
    self._render_range()
    for bar in self.bars.values():
        bar.render()


def render_range(self: ComparisonIntake) -> None:
    """Manual edits the shared bounds; Auto lists each cohort's applied ones."""
    self.bounds_row.visible = not self.shared_form.widgets["auto_range"].value
    items = []
    for key, review in self._applied_reviews():
        mode, text = applied_range(review)
        items.append(
            f'<li data-cohort="{escape(key)}" data-mode="{mode}">'
            + escape(f"{short_label(self.items[key].entry)}: {text}") + "</li>"
        )
    self.applied_ranges.object = "" if not items else (
        '<p class="sers-muted-note">' + escape(tr(
            "Applied candidate search range of each cohort (read-only)",
            "코호트별 적용된 후보 탐색 범위 (읽기 전용)",
        )) + '</p><ul class="sers-muted-note">' + "".join(items) + "</ul>"
    )


def render(self: ComparisonIntake) -> None:
    busy = self.loader.busy or self.comparison.busy
    membership_busy = busy or any(review.state.busy for review in self.reviews.values())
    self.add_button.disabled = busy
    self.add_selected_button.disabled = busy
    self.add_current_button.disabled = busy
    chosen = [self.items[key].entry for key in self.selection.value if key in self.items]
    cohorts = sum(1 for entry in chosen if isinstance(entry, CohortEntry))
    references = len(chosen) - cohorts
    # The button names exactly what it will confirm.
    self.confirm_button.label = (
        tr(f"Confirm {cohorts} cohorts and {references} references for comparison",
           f"코호트 {cohorts}개와 참조 {references}개를 비교 대상으로 확정")
        if references else
        tr(f"Confirm {cohorts} selected cohorts for comparison",
           f"선택한 코호트 {cohorts}개를 비교 대상으로 확정")
        if cohorts else tr("Confirm comparison membership", "비교 구성 확정")
    )
    self.confirm_button.disabled = membership_busy or not cohorts
    for box in self.item_checks.values():
        box.disabled = membership_busy
    for spots in self.spot_selections.values():
        spots.disabled = membership_busy
    queued = len(self._queue)
    self.load_status.object = "" if self._loading is None else (
        '<p role="status">' + escape(
            (tr(f"Cancelling the load of {self._loading}",
                f"불러오기 취소 중: {self._loading}") if self._load_cancelled
             else tr(f"Loading {self._loading}", f"불러오는 중: {self._loading}"))
            + (tr(f" · {queued} more queued", f" · 대기 {queued}개") if queued else "")
            + ("" if self._load_cancelled else " · " + format_status_text(self.loader.workflow.status))
        ) + "</p>"
    )
    self._no_items.visible = not self.items
    rows = []
    for key in self.selection.value:
        item = self.items[key]
        paths = (self.spot_selections[key].value if key in self.spot_selections
                 else item.entry.member_paths)
        rows.append(
            "<details><summary>" + escape(display_label(item.entry)) + "</summary><pre>"
            + escape("\n".join(paths)) + "</pre></details>"
        )
    self.members.object = (
        '<p role="status">' + tr("Membership confirmed", "비교 구성 확정됨")
        + "</p>" if self.membership_current else
        "<p>" + tr("Membership not confirmed", "비교 구성 미확정") + "</p>"
    ) + "".join(rows)
    self._render_batch()
