"""Counts, blocked decisions, and readiness for a comparison run."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

from sers_core.multicohort_types import ReferenceEntry
from sers_core.ui_text import count_noun, tr

from ..display import region_names
from .intake_assessment import auto_accept_blockers
from .intake_items import _busy_reason
from .intake_tabs import cohort_step_status

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def accept_scope_counts(self: ComparisonIntake) -> dict[str, int]:
    """What the accept button would take now, before it is pressed.

    A cohort is in scope exactly when ``_accept_skip_reason``, the rule
    ``_accept_all`` applies, gives no reason; its undecided regions are the
    keys of ``auto_accept_blockers``. Of the cohorts left out, a running,
    settings-pending or unassessed one is not ready; an assessed one with
    undecided regions waits for the analyst's decision on its blocked ones.
    """
    counts: dict[str, int] = dict.fromkeys(("cohorts", "regions", "decision_cohorts",
                            "decision_regions", "waiting_cohorts"), 0)
    for _key, review in self._applied_reviews():
        draft = review.state.workflow.draft
        if self._accept_skip_reason(review) is None:
            counts["cohorts"] += 1
            counts["regions"] += len(auto_accept_blockers(draft))
        elif (review.state.busy or review.settings_pending() or draft is None
              or draft.lifecycle not in {"assessed", "awaiting_decisions"}):
            counts["waiting_cohorts"] += 1
        elif blockers := auto_accept_blockers(draft):
            if unambiguous := self._unambiguous_regions(review):
                counts["cohorts"] += 1
                counts["regions"] += len(unambiguous)
            counts["decision_cohorts"] += 1
            counts["decision_regions"] += (
                sum(1 for reasons in blockers.values() if reasons) or len(blockers))
    return counts


def run_readiness_counts(self: ComparisonIntake) -> dict[str, int]:
    """Confirmed cohorts by whether the comparison run can fit them now.

    Ready means ``resolved_plan`` succeeds, the check the run itself makes:
    every region has a decided model and the plan resolves. That is neither
    "models decided" alone nor "fitted"; nothing is fitted before the run.
    """
    counts: dict[str, int] = dict.fromkeys(("ready", "decision", "running", "blocked"), 0)
    for _key, review in self._applied_reviews():
        try:
            review.resolved_plan()
        except (ValueError, RuntimeError):
            code, _text = cohort_step_status(review, "review")
            counts["running" if code == "running" else
                   "blocked" if code in {"error", "pending"} else "decision"] += 1
        else:
            counts["ready"] += 1
    counts["references"] = sum(
        1 for key in self.confirmed if isinstance(self.items[key].entry, ReferenceEntry))
    return counts


def render_accept_scope(self: ComparisonIntake) -> None:
    if not self._tab_keys:
        self.accept_scope.object = ""
        return
    counts = self.accept_scope_counts()
    facts = (
        (tr("Accepts", "수락 대상"), tr(
            f"{count_noun(counts['regions'], 'undecided region')} in "
            f"{count_noun(counts['cohorts'], 'cohort')}",
            f"코호트 {counts['cohorts']}개의 미결정 영역 {counts['regions']}개")),
        (tr("Not included · needs your decision", "제외 · 분석자 결정 필요"), tr(
            f"{count_noun(counts['decision_regions'], 'region')} in "
            f"{count_noun(counts['decision_cohorts'], 'cohort')}; their other unambiguous "
            "regions are still accepted",
            f"코호트 {counts['decision_cohorts']}개의 영역 {counts['decision_regions']}개 · "
            "같은 코호트의 명확한 영역은 수락됨")),
        (tr("Not included · not ready", "제외 · 준비 전"), tr(
            f"{count_noun(counts['waiting_cohorts'], 'cohort')} (models not assessed, "
            "running or settings not applied)",
            f"코호트 {counts['waiting_cohorts']}개 (모델 평가 전, 실행 중 또는 설정 "
            "미적용)")),
    )
    self.accept_scope.object = (
        '<h4 class="sers-heading">' + escape(tr(
            f"Scope of '{self.accept_all_button.label}' before you press it",
            f"'{self.accept_all_button.label}' 범위 (누르기 전)",
        )) + "</h4>"
        '<ul class="sers-facts sers-facts--stack" role="status" ' + " ".join(
            f'data-{name.replace("_", "-")}="{value}"' for name, value in counts.items()
        ) + ">" + "".join(
            f'<li class="sers-fact">{escape(name)}: '
            f'<span class="sers-fact__value">{escape(value)}</span></li>'
            for name, value in facts
        ) + '</ul><p class="sers-muted-note">' + escape(tr(
            "Pressing it records each accepted model as your decision.",
            "누르면 수락한 각 모델이 분석자 결정으로 기록됩니다.",
        )) + "</p>"
    )


def ca_window_html(self: ComparisonIntake) -> str:
    """Warn before step 5 when a molecule's C/A window cannot be formed.

    Step 5 forms one region-window C/A per literal molecule only when every
    cohort of that molecule has exactly one fitting region; otherwise it
    withholds C and relative A(V) for that molecule. Read-only display.
    """
    several: dict[str, list[str]] = {}
    for key in self._tab_keys:
        draft = self.reviews[key].state.workflow.draft
        count = 0 if draft is None else len(draft.selected_regions)
        if count > 1:
            several.setdefault(self.items[key].entry.molecule, []).append(
                tr(f"{self._label(key)} has {count_noun(count, 'region')}",
                   f"{self._label(key)} 영역 {count}개"))
    if not several:
        return ""
    listed = " · ".join(f"{molecule}: " + "; ".join(rows) for molecule, rows in several.items())
    return '<div class="sers-attention" role="status">' + escape(tr(
        "Step 5 compares region-window C and relative A(V) only when every cohort of a "
        "molecule has exactly one fitting region. " + listed + ". Step 5 will withhold C "
        "and relative A(V) for this molecule; model-centre slopes and mean shape are "
        "not affected.",
        "5단계는 한 분자의 모든 코호트에 피팅 영역이 정확히 1개일 때만 영역 창 C와 상대 "
        "A(V)를 비교합니다. " + listed + ". 5단계에서 이 분자의 C와 상대 A(V)는 표시하지 "
        "않습니다. 모델 중심 기울기와 평균 모양은 영향을 받지 않습니다.",
    )) + "</div>"


def render_run_readiness(self: ComparisonIntake) -> None:
    if not self._tab_keys:
        self.run_readiness.object = ""
        return
    counts = self.run_readiness_counts()
    total = len(self._tab_keys)
    facts = [
        (tr("Cohorts ready to fit", "피팅 준비된 코호트"),
         tr(f"{counts['ready']} of {total}", f"{total}개 중 {counts['ready']}개")),
        (tr("Need a model decision or an earlier step", "모델 결정 또는 이전 단계 필요"),
         tr(count_noun(counts["decision"], "cohort"), f"코호트 {counts['decision']}개")),
    ]
    if counts["running"]:
        facts.append((tr("Running", "실행 중"), tr(
            count_noun(counts["running"], "cohort"), f"코호트 {counts['running']}개")))
    if counts["blocked"]:
        facts.append((tr("Error or settings not applied", "오류 또는 설정 미적용"), tr(
            count_noun(counts["blocked"], "cohort"), f"코호트 {counts['blocked']}개")))
    facts.append((tr("References · handled separately", "참조 · 별도 처리"), tr(
        count_noun(counts["references"], "reference"), f"참조 {counts['references']}개")))
    if self.comparison.busy:
        facts.append((tr("Comparison run", "비교 실행"), tr("running", "실행 중")))
    notes = [tr(
        "Ready to fit: every region has a decided model and the cohort's run plan "
        "resolves. Nothing is fitted until the comparison runs, and it runs only when "
        "every confirmed cohort is ready. References carry no applied potential and "
        "are handled separately by the run; this step asks no decision for them.",
        "피팅 준비됨: 모든 영역의 모델이 결정되고 코호트 실행 계획이 완성된 상태입니다. "
        "비교를 실행하기 전에는 아무것도 피팅하지 않으며, 확정한 모든 코호트가 준비되어야 "
        "실행됩니다. 참조는 인가 전위가 없으며 실행에서 별도로 처리하므로 이 단계에서 결정할 "
        "것이 없습니다.",
    ), tr(
        "Cancel: a cohort tab's cancel stops only that cohort's operation; the "
        "comparison run below has its own cancel; the header Cancel stops everything "
        "running.",
        "취소: 코호트 탭의 취소는 그 코호트 작업만 멈추고, 아래 비교 실행에는 별도 취소 버튼이 "
        "있으며, 상단 취소는 실행 중인 모든 작업을 멈춥니다.",
    )]
    if not self.membership_current:
        notes.insert(0, tr("The selection changed after confirmation; confirm the "
                           "comparison membership again in step 1.",
                           "확정 뒤 선택이 바뀌었습니다. 1단계에서 비교 구성을 다시 확정하세요."))
    self.run_readiness.object = (
        '<h4 class="sers-heading">' + escape(tr("Run readiness", "실행 준비 요약")) + "</h4>"
        f'<ul class="sers-facts" role="status" data-total="{total}" ' + " ".join(
            f'data-{name}="{value}"' for name, value in counts.items()
        ) + ">" + "".join(
            f'<li class="sers-fact">{escape(name)}: '
            f'<span class="sers-fact__value">{escape(value)}</span></li>'
            for name, value in facts
        ) + "</ul>" + self._ca_window_html() + "".join(
            '<p class="sers-muted-note">' + escape(note) + "</p>" for note in notes
        )
    )


def decision_rows(self: ComparisonIntake) -> list[tuple[str, str, tuple[str, ...], str]]:
    """Every undecided cohort or region, with why it is still open."""
    rows: list[tuple[str, str, tuple[str, ...], str]] = []
    for key in self._tab_keys:
        review = self.reviews[key]
        draft = review.state.workflow.draft
        if review.state.busy:
            rows.append((key, "", (), _busy_reason()))
        elif draft is None or not draft.selected_regions:
            rows.append((key, "", (), tr("No fitting regions yet (step 3).",
                                         "아직 피팅 영역이 없습니다 (3단계).")))
        elif draft.lifecycle == "regions_selected":
            rows.append((key, "", (), tr("Models are not assessed yet.",
                                         "아직 모델을 평가하지 않았습니다.")))
        else:
            blockers = auto_accept_blockers(draft)
            names = region_names(region.region_id for region in draft.selected_regions)
            spans = {region.region_id: region.bounds_cm1 for region in draft.selected_regions}
            for region_id, reasons in blockers.items():
                if reasons:
                    why = tr("Not automatic: ", "자동 수락 불가: ") + ", ".join(reasons)
                else:
                    why = tr("Recommended model has no blocking warning; ready for ",
                             "권장 모델에 차단 경고 없음 · 다음 버튼으로 수락: ") + (
                        self.accept_all_button.label)
                low, high = spans[region_id]
                rows.append((key, region_id, reasons,
                             f"{names[region_id]} ({low:g}–{high:g} cm⁻¹): {why}"))
    return rows
