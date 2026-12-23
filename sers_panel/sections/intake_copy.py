"""Copy fitting regions using candidates from each matching target cohort."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

from sers_core.config import (
    RegionProposal, RegionSelectionConflict, assert_region_selection_allowed,
)
from sers_core.ui_text import tr

from ..display import region_names
from .intake_items import _bounds_text, _busy_reason, _pending_reason, _unsaved_reason
from .intake_review import CohortReview

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def copy_source_key(self: ComparisonIntake) -> str | None:
    index = self.discovery_tabs.active
    return self._tab_keys[index] if 0 <= index < len(self._tab_keys) else None


def copy_targets(self: ComparisonIntake, source_key: str) -> tuple[str, ...]:
    """Other confirmed applied cohorts with exactly the same literal molecule."""
    molecule = self.items[source_key].entry.molecule
    return tuple(key for key in self._tab_keys
                 if key != source_key and self.items[key].entry.molecule == molecule)


def copy_blocked_reason(self: ComparisonIntake) -> str | None:
    key = self._copy_source_key()
    if key is None:
        return tr("Confirm comparison membership first.", "먼저 비교 구성을 확정하세요.")
    review = self.reviews[key]
    if review.state.busy:
        return tr("Wait for the running operation in the source cohort.",
                  "원본 코호트의 작업이 끝나기를 기다리세요.")
    if review.settings_pending():
        return tr("Source cohort: ", "원본 코호트: ") + _pending_reason()
    draft = review.state.workflow.draft
    if draft is None or not draft.selected_regions:
        return tr("Create fitting regions in the open cohort tab first.",
                  "열린 코호트 탭에서 먼저 피팅 영역을 만드세요.")
    if not self._copy_targets(key):
        return tr("No other confirmed cohort has the same molecule.",
                  "같은 분자의 다른 확정 코호트가 없습니다.")
    return None


def copy_regions(self: ComparisonIntake, _event: Any = None) -> None:
    reason = self._copy_blocked_reason()
    source_key = self._copy_source_key()
    if reason is not None or source_key is None:
        self._finish("copy", {}, reason or "")
        return
    draft = self.reviews[source_key].state.workflow.draft
    if draft is None:
        return
    bounds = tuple(region.bounds_cm1 for region in draft.selected_regions)
    self._finish("copy", {
        key: self._copy_into(self.reviews[key], bounds)
        for key in self._copy_targets(source_key)
    })


def copy_into(
    review: CohortReview, bounds: tuple[tuple[float, float], ...],
) -> tuple[str, str]:
    """Add every copyable region at once, or say why this cohort was left as it is.

    Each region is rebuilt around this cohort's own candidates inside the
    source bounds, so its bounds can differ; the outcome lists both. A bound
    with no candidate inside is not copied: a bounds-only region has no
    starting peaks and its fits fail. The regions are checked together
    before the first is added, so a copy never stops halfway.
    """
    state = review.state
    workflow = state.workflow
    if state.busy:
        return "skipped", _busy_reason()
    if review.settings_pending():
        return "skipped", _pending_reason()
    draft = workflow.draft
    if draft is not None and draft.lifecycle in {"assessed", "awaiting_decisions"}:
        return "skipped", tr(
            "Its regions are already assessed; copying would replace them.",
            "영역이 이미 평가되었습니다. 복사하면 기존 영역이 바뀝니다.",
        )
    if (draft is None or draft.candidates is None
            or draft.lifecycle not in {"discovered", "regions_selected"}):
        return "skipped", tr(
            "No ready draft; find candidates in this cohort first.",
            "준비된 초안이 없습니다. 이 코호트에서 먼저 후보를 탐색하세요.",
        )
    assigned = {cid for region in draft.selected_regions for cid in region.candidate_ids}
    proposals: list[tuple[tuple[float, float], RegionProposal]] = []
    not_added: list[str] = []
    for low, high in bounds:
        span = f"{_bounds_text((low, high))} cm⁻¹"
        within = tuple(
            item.candidate_id for item in draft.candidates.candidates
            if low <= float(item.center_cm1) <= high
        )
        inside = tuple(cid for cid in within if cid not in assigned)
        if not within:
            not_added.append(tr(
                f"no candidate inside {span} in this cohort; a bounds-only region "
                "has no starting peaks",
                f"이 코호트에는 {span} 안에 후보가 없습니다. 경계만 있는 영역에는 "
                "시작 피크가 없습니다",
            ))
        elif not inside:
            return "skipped", tr(
                f"An existing region already holds the candidates inside {span}; "
                "existing regions were kept.",
                f"{span} 안의 후보는 이미 기존 영역에 있습니다. 기존 영역을 그대로 두었습니다.",
            )
        else:
            proposals.append(((low, high), RegionProposal(
                "candidates", inside, merge=len(inside) > 1,
            )))
    skipped = " ".join(tr(f"Not added: {why}.", f"추가하지 않음: {why}.") for why in not_added)
    if not proposals:
        return "skipped", skipped
    # The workflow's own read-only check of each region against this cohort...
    previews = []
    for (low, high), proposal in proposals:
        preview = workflow.preview_region_proposal(proposal)
        if preview is not None and preview.allowed:
            previews.append(preview)
            continue
        span = f"{_bounds_text((low, high))} cm⁻¹"
        conflict = None if preview is None else preview.conflict
        if conflict is not None and conflict.reason_code == "overlap":
            return "skipped", tr(
                f"An existing region overlaps {span}; existing regions were kept.",
                f"기존 영역이 {span}와 겹칩니다. 기존 영역을 그대로 두었습니다.",
            )
        why = _busy_reason() if preview is None else str(conflict or preview.error)
        return "skipped", tr(f"{span} cannot be added: {why}",
                             f"{span}를 추가할 수 없습니다: {why}")
    # ...and of all of them together, with the core's duplicate and overlap
    # rules: a region rebuilt around one candidate can reach the next one.
    built = tuple(region for preview in previews for region in preview.proposed)
    try:
        assert_region_selection_allowed(
            previews[0].retained, built, candidates=draft.candidates.candidates,
        )
    except RegionSelectionConflict:
        planned = "; ".join(
            tr(f"source {_bounds_text(source)} → target "
               f"{_bounds_text(region.bounds_cm1)} cm⁻¹",
               f"원본 {_bounds_text(source)} → 대상 {_bounds_text(region.bounds_cm1)} cm⁻¹")
            for (source, _proposal), preview in zip(proposals, previews)
            for region in preview.proposed
        )
        return "skipped", tr(
            "No region was added: rebuilt around this cohort's candidates, the copied "
            f"regions would overlap each other ({planned}). Add them in this cohort's "
            "tab, or group them into one region in the source tab.",
            "영역을 추가하지 않았습니다: 이 코호트 후보로 다시 만들면 복사할 영역끼리 "
            f"겹칩니다 ({planned}). 이 코호트 탭에서 직접 지정하거나 원본 탭에서 한 "
            "영역으로 묶으세요.",
        ) + (" " + skipped if skipped else "")
    if not state.confirm_discard(("copy_regions", bounds), review.candidates.manual_discard_notice):
        return "skipped", _unsaved_reason()
    added: list[str] = []
    for index, (source, proposal) in enumerate(proposals):
        before = {region.region_id for region in (workflow.draft.selected_regions if workflow.draft else ())}
        state.execute(
            lambda p=proposal: workflow.add_candidate_regions(p.candidate_ids, merge=p.merge),
            tr("Copied region", "복사한 영역"), background=False,
        )
        if state.notice:
            return "failed", tr(
                f"Stopped after {index} of {len(proposals)} regions: {state.notice}",
                f"영역 {len(proposals)}개 중 {index}개 뒤 중단: {state.notice}",
            )
        regions = workflow.draft.selected_regions if workflow.draft else ()
        names = region_names(region.region_id for region in regions)
        added.extend(
            tr(f"{names[region.region_id]}: source {_bounds_text(source)} → target "
               f"{_bounds_text(region.bounds_cm1)} cm⁻¹",
               f"{names[region.region_id]}: 원본 {_bounds_text(source)} → 대상 "
               f"{_bounds_text(region.bounds_cm1)} cm⁻¹")
            for region in regions if region.region_id not in before
        )
    return "copied", tr(
        f"Added {len(added)} regions, each rebuilt around this cohort's own candidates "
        "inside the copied bounds: ",
        f"영역 {len(added)}개 추가 (복사한 경계 안의 이 코호트 후보로 다시 만든 영역): ",
    ) + "; ".join(added) + "." + (" " + skipped if skipped else "")
