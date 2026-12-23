"""Batch settings, candidate discovery, and preflight of aligned cohort regions."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

from sers_core.region_alignment import RegionExpansion, plan_region_alignment
from sers_core.ui_text import tr

from ..display import format_refusal_text, region_names
from .intake_items import (
    SHARED_SETTINGS, _bounds_text, _busy_reason, _pending_reason, _unsaved_reason,
)
from .intake_review import CohortReview

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def before_apply_all(self: ComparisonIntake, _values: dict[str, Any]) -> bool:
    """All or nothing: no cohort takes the settings while any cohort is busy."""
    reviews = self._applied_reviews()
    busy = [self._label(key) for key, review in reviews if review.state.busy]
    if reviews and not busy:
        return True
    self._finish("settings", {}, tr(
        "Confirm comparison membership first.", "먼저 비교 구성을 확정하세요.",
    ) if not reviews else tr(
        "Nothing was applied. Wait for the running operations: ",
        "적용하지 않았습니다. 실행 중인 작업을 기다리세요: ",
    ) + "; ".join(busy))
    return False


def apply_all(self: ComparisonIntake, values: dict[str, Any]) -> None:
    """Submit one reviewed snapshot through each cohort's own source form."""
    # An automatic range shows each cohort's own resolved bounds after submit.
    compared = [name for name in SHARED_SETTINGS
                if not (values["auto_range"] and name in {"low", "high"})]
    outcomes: dict[str, tuple[str, str]] = {}
    for key, review in self._applied_reviews():
        form = review.source.form
        for name in SHARED_SETTINGS:
            form.widgets[name].value = values[name]
        form.submit()
        submitted = form.value
        if review.state.notice:
            outcomes[key] = ("failed", review.state.notice)
        elif submitted is None or any(submitted[name] != values[name] for name in compared):
            outcomes[key] = ("skipped", tr(
                "This cohort's form did not take the settings; see its tab.",
                "이 코호트의 폼이 설정을 받지 않았습니다. 탭을 확인하세요.",
            ))
        else:
            outcomes[key] = ("applied", tr(
                "Settings submitted; loading started.", "설정 제출 · 불러오기 시작",
            ))
    self._finish("settings", outcomes)


def discover_skip_reason(review: CohortReview) -> str | None:
    if review.state.busy:
        return _busy_reason()
    if review.settings_pending():
        return _pending_reason()
    reason = review.source.discover_blocked_reason()
    if reason:
        return reason
    draft = review.state.workflow.draft
    if draft is not None and draft.candidates is not None:
        # A batch search never retires regions or decisions already made.
        return tr(
            "Candidates were already found; search again in this cohort's tab.",
            "이미 후보를 찾았습니다. 다시 탐색하려면 이 코호트 탭에서 하세요.",
        )
    return None


def discover_all(self: ComparisonIntake, _event: Any = None) -> None:
    outcomes: dict[str, tuple[str, str]] = {}
    for key, review in self._applied_reviews():
        reason = self._discover_skip_reason(review)
        if reason is None and not review.state.confirm_discard(
            ("discover",), review.source.discover_discard_notice,
        ):
            reason = _unsaved_reason()
        if reason is not None:
            outcomes[key] = ("skipped", reason)
            continue
        review.state.execute(review.state.workflow.discover, tr("Candidate search", "후보 탐색"))
        outcomes[key] = self._started(review, tr("Candidate search started.", "후보 탐색 시작"))
    self._finish("discovery", outcomes)


def alignment_changes(self: ComparisonIntake) -> tuple[RegionExpansion, ...]:
    groups: dict[str, dict[str, Any]] = {}
    for key, review in self._applied_reviews():
        draft = review.state.workflow.draft
        if draft is not None and draft.selected_regions:
            molecule = self.items[key].entry.molecule
            groups.setdefault(molecule, {})[key] = draft.selected_regions
    changes = tuple(change for group in groups.values()
                    for change in plan_region_alignment(group))
    if changes and not self.membership_current:
        raise ValueError(tr("Confirm comparison membership first.", "먼저 비교 구성을 확정하세요."))
    participants = {member.cohort_id for change in changes for member in change.matched_regions}
    for key in sorted(participants):
        review = self.reviews[key]
        reason = (_busy_reason() if review.state.busy else
                  _pending_reason() if review.settings_pending() else None)
        if reason:
            raise ValueError(f"{self._label(key)}: {reason}")
    return changes


def alignment_text(self: ComparisonIntake, change: RegionExpansion) -> str:
    review = self.reviews[change.source.cohort_id]
    draft = review.state.workflow.draft
    assert draft is not None
    name = region_names(region.region_id for region in
                        draft.selected_regions)[change.source.region_id]
    return (f"{self._label(change.source.cohort_id)} · {name}: "
            f"{_bounds_text(change.source.bounds_cm1)} → {_bounds_text(change.bounds_cm1)} cm⁻¹")


def align_regions(self: ComparisonIntake, _event: Any = None) -> bool:
    """Preflight every cohort before applying any actual fit-domain change."""
    try:
        changes = self._alignment_changes()
        by_cohort: dict[str, tuple[RegionExpansion, ...]] = {
            key: tuple(change for change in changes if change.source.cohort_id == key)
            for key in dict.fromkeys(change.source.cohort_id for change in changes)
        }
        hashes = {}
        for key, updates in by_cohort.items():
            workflow = self.reviews[key].state.workflow
            workflow.preview_region_alignment(updates)
            assert workflow.draft is not None
            hashes[key] = workflow.draft.content_sha256
    except (ValueError, RuntimeError) as error:
        self._finish("align", {}, format_refusal_text(str(error)))
        return False
    # Keep the existing unsaved-result confirmation, bound to the entire
    # proposed change so a modified counterpart cannot reuse old consent.
    approved = True
    for key, updates in by_cohort.items():
        review = self.reviews[key]
        approved = review.state.confirm_discard(
            ("align_regions", hashes[key], updates), review.candidates.manual_discard_notice,
        ) and approved
    if not approved:
        self._finish("align", {}, _unsaved_reason())
        return False
    outcomes = {}
    for key, updates in by_cohort.items():
        review = self.reviews[key]
        text = "; ".join(self._alignment_text(change) for change in updates)
        workflow = review.state.workflow
        review.state.execute(
            lambda workflow=workflow, updates=updates, key=key: workflow.align_regions(
                updates, expected_plan_sha256=hashes[key],
            ), self.align_regions_button.label, background=False,
        )
        if review.state.notice:
            outcomes[key] = ("failed", review.state.notice)
            self._finish("align", outcomes, review.state.notice)
            return False
        outcomes[key] = ("applied", text + tr(
            ". Reassess models and refit.", ". 모델 재평가·재피팅이 필요합니다.",
        ))
    self._finish("align", outcomes)
    return True
