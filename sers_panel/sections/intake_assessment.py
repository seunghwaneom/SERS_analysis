"""Assess cohort models and apply only unambiguous recommendations."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

from sers_core.assessment_parallel import AssessmentPool
from sers_core.config import can_accept_recommended_decisions
from sers_core.multicohort import comparison_worker_count
from sers_core.pipeline import auto_confirm_blocking_codes
from sers_core.ui_text import count_noun, tr

from .intake_items import _busy_reason, _pending_reason, _unsaved_reason
from .intake_review import CohortReview

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def auto_accept_blockers(draft: Any) -> dict[str, tuple[str, ...]]:
    """Each undecided region and why its recommendation is not accepted unattended.

    This is the CLI automatic rule that ``sers_core.multicohort.run_item``
    reports: only a ``recommended`` status with a model and no
    ``auto_confirm_blocking_codes`` qualifies. An empty tuple means unambiguous.
    """
    decided = {item.region_id for item in draft.partial_decisions}
    recommendations = {item.region_id: item for item in draft.recommendations}
    blockers: dict[str, tuple[str, ...]] = {}
    for region in draft.selected_regions:
        if region.region_id in decided:
            continue
        recommendation = recommendations.get(region.region_id)
        if recommendation is None:
            blockers[region.region_id] = ("not_assessed",)
            continue
        if recommendation.status != "recommended":
            reasons = [recommendation.status]
        elif recommendation.recommendation is None:
            reasons = ["no_recommended_model"]
        else:
            reasons = []
        reasons.extend(auto_confirm_blocking_codes(recommendation))
        blockers[region.region_id] = tuple(reasons)
    return blockers


def assess_skip_reason(review: CohortReview) -> str | None:
    if review.state.busy:
        return _busy_reason()
    if review.settings_pending():
        return _pending_reason()
    draft = review.state.workflow.draft
    if draft is None or not draft.selected_regions:
        return tr("No fitting regions yet (step 3).", "아직 피팅 영역이 없습니다 (3단계).")
    if draft.lifecycle != "regions_selected":
        return tr("Its regions are already assessed.", "영역이 이미 평가되었습니다.")
    return None


def assess_all(self: ComparisonIntake, _event: Any = None) -> None:
    outcomes: dict[str, tuple[str, str]] = {}
    reviews = self._applied_reviews()
    submitted = self.assessment_form.value or {"workers": 0, "align_regions": True}
    if submitted.get("align_regions", True) and not self._align_regions():
        self._finish("assess", {
            key: ("skipped", self._alerts["align"]) for key, _review in reviews
        })
        return
    pending = []
    for key, review in reviews:
        reason = self._assess_skip_reason(review)
        if reason is None and not review.state.confirm_discard(
            ("assess",), review.models.assess_discard_notice,
        ):
            reason = _unsaved_reason()
        if reason is not None:
            outcomes[key] = ("skipped", reason)
            continue
        # The cohort tab's own fit options, exactly as its assess button uses them.
        covariance = review.models.covariance_conditioning_select.value
        width = review.models.width_parametrization_select.value
        solver = review.models.voltage_solver_select.value
        noise = review.models.noise_model_select.value
        pending.append((key, review, covariance, width, solver, noise))

    if not pending:
        self._finish("assess", outcomes)
        return
    workers = comparison_worker_count(len(reviews), submitted["workers"])
    pool = self._assessment_pool
    # An additional ready cohort joins the existing limit while others run.
    if pool is None or (pool.workers != workers and not any(
        review.state.busy for _key, review in reviews
    )):
        if pool is not None:
            pool.close()
        self._assessment_pool = pool = AssessmentPool(workers)

    for key, review, covariance, width, solver, noise in pending:
        workflow = review.state.workflow

        def assess(workflow: Any = workflow, covariance: str = covariance,
                   width: str = width, solver: str = solver,
                   noise: str = noise, runner: AssessmentPool = pool) -> None:
            workflow.set_fit_options(
                covariance_conditioning=covariance, width_parametrization=width,
                voltage_solver=solver, noise_model=noise,
            )
            workflow.assess(runner=runner)

        label = tr(
            f"Model assessment · up to {pool.workers} datasets at once",
            f"모델 평가 · 최대 {pool.workers}개 데이터셋 동시 실행",
        )
        review.state.execute(assess, label)
        outcomes[key] = self._started(review, label)
    self._finish("assess", outcomes)


def accept_skip_reason(review: CohortReview) -> str | None:
    if review.state.busy:
        return _busy_reason()
    if review.settings_pending():
        return _pending_reason()
    draft = review.state.workflow.draft
    if draft is None or draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        return tr("Models are not assessed yet.", "아직 모델을 평가하지 않았습니다.")
    blockers = auto_accept_blockers(draft)
    if not blockers:
        return tr("Every region is already decided.", "모든 영역이 이미 확정되었습니다.")
    if any(blockers.values()) or not can_accept_recommended_decisions(draft):
        return tr("At least one region needs your decision; see Needs your decision.",
                  "결정이 필요한 영역이 있습니다. 결정이 필요한 항목을 보세요.")
    return None


def unambiguous_regions(review: CohortReview) -> tuple[str, ...]:
    """Undecided regions whose recommendation carries no blocking reason.

    Used when another region of the same cohort still needs the analyst:
    these regions are then accepted one at a time through ``decide``, which
    records the recommended choice as an analyst acceptance.
    """
    if review.state.busy or review.settings_pending():
        return ()
    draft = review.state.workflow.draft
    if draft is None or draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        return ()
    recommended = {
        item.region_id: item.recommendation for item in draft.recommendations
        if item.status == "recommended" and item.recommendation is not None
    }
    return tuple(region_id for region_id, reasons in auto_accept_blockers(draft).items()
                 if not reasons and region_id in recommended)


def accept_all(self: ComparisonIntake, _event: Any = None) -> None:
    """Accept every unambiguous recommendation, region by region.

    A cohort whose undecided regions are all unambiguous is accepted in one
    step; otherwise its unambiguous regions are decided one at a time and
    the blocked ones stay the analyst's decision.
    """
    outcomes: dict[str, tuple[str, str]] = {}
    for key, review in self._applied_reviews():
        reason = self._accept_skip_reason(review)
        partial = self._unambiguous_regions(review) if reason is not None else ()
        if partial:
            reason = None
        if reason is None and not review.state.confirm_discard(
            ("accept",), review.models.accept_discard_notice,
        ):
            reason = _unsaved_reason()
        if reason is not None:
            outcomes[key] = ("skipped", reason)
            continue
        if partial:
            workflow = review.state.workflow
            draft = workflow.draft
            choices = {item.region_id: item.recommendation
                       for item in (draft.recommendations if draft is not None else ())
                       if item.recommendation is not None}
            for region_id in partial:
                review.state.execute(
                    lambda region_id=region_id, workflow=workflow, choices=choices: workflow.decide(
                        region_id, choices[region_id],
                    ),
                    tr("Accepting recommended models", "권장 모델 수락"), background=False,
                )
                if review.state.notice:
                    break
            left = sum(1 for reasons in auto_accept_blockers(workflow.draft).values()
                       if reasons)
            outcomes[key] = ("failed", review.state.notice) if review.state.notice else (
                "accepted", tr(
                    f"Accepted {count_noun(len(partial), 'unambiguous region')}; "
                    f"{count_noun(left, 'region')} still need{'s' if left == 1 else ''} your decision.",
                    f"명확한 영역 {len(partial)}개를 수락했습니다. 영역 {left}개는 직접 "
                    "결정해야 합니다.",
                ),
            )
            continue
        review.state.execute(
            review.state.workflow.accept_recommendations,
            tr("Accepting recommended models", "권장 모델 수락"), background=False,
        )
        outcomes[key] = ("failed", review.state.notice) if review.state.notice else (
            "accepted", tr("Recommended models accepted.", "권장 모델을 수락했습니다."),
        )
    self._finish("accept", outcomes)
