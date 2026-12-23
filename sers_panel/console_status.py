"""Project published single- and multi-dataset state onto the step list."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import panel as pn

from sers_core import workspace_ux as ux
from sers_core.ui_text import count_noun, tr

from .console_progress import step_label, unified_progress_flags
from .display import baseline_label
from .state import SessionState


#: Which published flag opens each step. ``None`` is always open; the index
#: points into ``unified_progress_flags``. Steps 5 and 6 open with a resolved
#: final A result, which is what flag 4 reports.
_STEP_PREREQUISITE = {
    "source": None,
    "background": 0,
    "discovery": 1,
    "review": 2,
    "potential": 4,
    "save": 4,
}


class StepStatus:
    """Navigation prerequisites and summaries shared by the rail and step frame."""

    def __init__(
        self, state: SessionState, steps: dict[str, pn.Column], comparison_intake: Any = None,
        comparison: Any = None,
    ) -> None:
        self.state = state
        self.steps = steps
        self.comparison_intake = comparison_intake
        #: The comparison view; its stale marker keeps step 5 from reading done.
        self.comparison = comparison
        self.keys = tuple(steps)
        self.current = self.keys[0]
        self.flags = unified_progress_flags(state.workflow)
        #: The mode of the last render; a mode switch never finishes a step.
        self._rendered_multiple = self.multiple
        #: The comparison result last seen; a new one moves the view to step 5.
        self._stored = (
            comparison_intake.comparison.stored if comparison_intake is not None else None
        )

    # -- state ---------------------------------------------------------

    @property
    def multiple(self) -> bool:
        """Whether the multi-dataset comparison steps are shown."""
        return self.comparison_intake is not None and self.comparison_intake.multiple

    @property
    def labels(self) -> dict[str, str]:
        """Each step's number and title, in the active language."""
        return {key: step_label(key, self.multiple) for key in self.keys}

    @property
    def results_stale(self) -> bool:
        """Step 5 shows comparison results from before a step 2-4 change."""
        return bool(self.multiple and self.comparison is not None
                    and self.comparison.results_stale)

    def is_open(self, key: str) -> bool:
        intake = self.comparison_intake
        if intake is not None and intake.multiple:
            if key == "source":
                return True
            if key in {"background", "discovery"}:
                return intake.membership_current
            if key == "review":
                # Model decisions and the run follow every cohort's regions.
                return intake.membership_current and self.flags[2]
            if key == "potential":
                # A finished run or a loaded saved comparison, never a draft.
                return intake.comparison.stored is not None
            return False
        index = _STEP_PREREQUISITE[key]
        return index is None or self.flags[index]

    def _neighbour(self, offset: int) -> str:
        index = self.keys.index(self.current) + offset
        return self.keys[max(0, min(index, len(self.keys) - 1))]

    def _prerequisite_label(self, key: str) -> str:
        """The step that must finish first; flag 4 is the final analysis."""
        index = _STEP_PREREQUISITE[key]
        assert index is not None
        return self.labels["review" if index == 4 else self.keys[index]]

    def _unlock_hint(self, key: str) -> str:
        if self.multiple and key == "potential":
            return tr(
                "Run the comparison in step 4, or load a saved comparison in step 1.",
                "4단계에서 비교를 실행하거나 1단계에서 저장된 비교를 불러오세요.",
            )
        if self.multiple and key == "save":
            return tr(
                "Comparison packages are saved in step 4. Switch to Single dataset for "
                "optional joint fitting and reviewed publication.",
                "비교 패키지는 4단계에서 저장합니다. 선택적 결합 피팅과 검토된 출판은 "
                "단일 자료 모드에서 진행하세요.",
            )
        needed = self._prerequisite_label(key)
        if _STEP_PREREQUISITE[key] == 4:
            return tr(
                f"Run the final analysis in {needed} first.",
                f"먼저 {needed}의 최종 분석을 실행하세요.",
            )
        return tr(f"Finish {needed} first.", f"먼저 {needed}을(를) 마치세요.")

    def _waiting_note(self, key: str) -> str:
        """An open step held by the step-4 review approval says so, not "Ready".

        After the final analysis step 4 is not done until its result review is
        approved, and step 6 opens but cannot prepare anything before that.
        """
        if self.multiple or not self.flags[4] or self.flags[3]:
            return ""
        if key == "review":
            return tr("Final analysis done · approve the review (4.4)",
                      "최종 분석 완료 · 검토 승인(4.4) 필요")
        if key == "save":
            return tr("After the step-4 review approval", "4단계 검토 승인 후")
        return ""

    def _done_note(self, key: str) -> str:
        """A short, factual summary of a finished step from published state."""
        workflow = self.state.workflow
        # Each finished step names what finished; the bare word says nothing.
        done = {
            "source": tr("Data loaded", "자료 불러옴"),
            "background": tr("Background done", "배경 완료"),
            "discovery": tr("Regions chosen", "영역 선택됨"),
            "review": tr("Final analysis done", "최종 분석 완료"),
            "potential": tr("Summary available", "정리 확인 가능"),
        }.get(key) or tr("Step done", "단계 완료")
        intake = self.comparison_intake
        if intake is not None and intake.multiple:
            stored = intake.comparison.stored
            items, cohorts = len(intake.confirmed), len(intake.reviews)
            if key == "potential" and stored is not None:
                return tr(f"Result ready to review · {len(stored.statuses)} items",
                          f"결과 검토 가능 · 항목 {len(stored.statuses)}개")
            if key == "source":
                return tr(f"Members confirmed · {items} comparison items",
                          f"구성 확정 · 비교 항목 {items}개")
            if key == "review":
                return tr(f"Comparison fitted · {items} comparison items",
                          f"비교 피팅 완료 · 비교 항목 {items}개")
            return tr(f"All {cohorts} cohorts done", f"코호트 {cohorts}개 모두 완료")
        try:
            if key == "source":
                from sers_core.spot_combination import spot_record_id

                records = tuple(workflow.records)
                spots = len(ux.spot_rows(records, spot_record_id))
                return tr(
                    f"{done} · {count_noun(len(records), 'record')} · "
                    f"{count_noun(spots, 'SPOT')}",
                    f"{done} · 기록 {len(records)} · SPOT {spots}",
                )
            if key == "background":
                background = workflow.background
                if background is None:
                    return done
                method = baseline_label(background.method)
                unconverged = sum(
                    1 for trace in background.traces if trace.converged is False
                )
                if unconverged:
                    return tr(
                        f"{done} · {method} · {unconverged} not converged",
                        f"{done} · {method} · 수렴 경고 {unconverged}건",
                    )
                return f"{done} · {method}"
            if key == "discovery":
                draft = workflow.draft
                if draft is None or draft.candidates is None:
                    return done
                candidates = len(draft.candidates.candidates)
                regions = len(draft.selected_regions)
                return tr(
                    f"{done} · {count_noun(candidates, 'candidate')} · "
                    f"{count_noun(regions, 'region')}",
                    f"{done} · 후보 {candidates} · 영역 {regions}",
                )
            if key == "potential":
                rows = tuple(workflow.potential_summary_rows)
                potentials = len({row.potential_v for row in rows
                                  if row.potential_v is not None})
                joint = (
                    tr("joint fit reviewed", "결합 피팅 검토됨")
                    if workflow.potential_result_review is not None else
                    tr("joint fit run", "결합 피팅 실행됨")
                    if workflow.potential_result is not None else
                    tr("joint fit started", "결합 피팅 시작됨")
                    if workflow.joint_role_proposals else
                    tr("no joint fit", "결합 피팅 안 함")
                )
                return tr(f"{done} · {count_noun(potentials, 'potential')} · {joint}",
                          f"{done} · 전위 {potentials} · {joint}")
            if key == "save":
                saved = workflow.a_reviewed_export
                # The workflow publishes the manifest path; name its folder.
                folder = Path(str(saved)).parent.name if saved is not None else ""
                return (
                    tr(f"Saved to {folder}", f"저장됨: {folder}")
                    if saved is not None else
                    tr("Approved · not saved yet", "승인됨 · 저장 전")
                )
        except (AttributeError, TypeError, ValueError):
            # Partially published or placeholder state: the plain word is true.
            return done
        return done

    @property
    def showing_saved(self) -> bool:
        """Step 5 shows a comparison loaded from disk, read-only."""
        intake = self.comparison_intake
        return bool(self.multiple and intake is not None and intake.comparison.saved
                    and intake.comparison.stored is not None)

    def cohort_progress(self, key: str) -> tuple[int, int] | None:
        """How many confirmed cohorts finished a per-cohort step (2-4), of all."""
        intake = self.comparison_intake
        if not self.multiple or intake is None or key not in {"background", "discovery", "review"}:
            return None
        reviews = tuple(intake.reviews.values())
        if not reviews:
            return None

        def finished(workflow: Any) -> bool:
            if key == "background":
                return workflow.background is not None
            draft = workflow.draft
            if draft is None or not draft.selected_regions:
                return False
            if key == "discovery":
                return True
            decided = {item.region_id for item in draft.partial_decisions}
            return all(region.region_id in decided for region in draft.selected_regions)

        return sum(1 for review in reviews if finished(review.state.workflow)), len(reviews)
