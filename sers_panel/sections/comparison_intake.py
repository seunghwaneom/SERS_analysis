"""Step-1 comparison membership and independent, existing cohort review views."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from html import escape
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import panel as pn
import param

from sers_core.assessment_parallel import AssessmentPool
from sers_core.config import (
    RegionProposal, RegionSelectionConflict, assert_region_selection_allowed,
    built_in_acquisition_profile, can_accept_recommended_decisions, resolve_analysis_plan,
)
from sers_core.io import AdmissionResult, InputAdmissionError
from sers_core.multicohort import comparison_worker_count
from sers_core.multicohort_types import CohortEntry, ComparisonRequest, ReferenceEntry
from sers_core.pipeline import auto_confirm_blocking_codes
from sers_core.region_alignment import RegionExpansion, plan_region_alignment
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.spot_summary import summary_cohort_id
from sers_core.types import AnalysisPlanDraft, ResolvedAnalysisPlan, canonical_json_bytes
from sers_core.ui_text import count_noun, tr

from .. import theme
from ..comparison_state import ComparisonState
from ..display import format_refusal_text, format_status_text, region_names
from ..state import SessionState, SubmitForm
from ..spot_selection import SpotSelection
from ..widgets import AccessibleCheckbox
from .candidates import CandidateSection
from .models import ModelSection
from .source import (
    SourceSection, baselines, browse_root, browse_roots, default_source, localize_file_selector, show_browse_root,
)
from ..folder_preferences import FolderShortcuts
from .summary import SummarySection


#: Settings the shared step-2 form submits through every cohort's own form.
#: ``auto_range`` comes last because a cohort's own form turns it off when a
#: bound is edited, and the submitted range mode must have the final say.
SHARED_SETTINGS = (
    "low", "high", "baseline", "endpoint_leveling",
    "assessment_fit_attempts", "assessment_fit_maxfev", "auto_range",
)


@dataclass(frozen=True)
class IntakeItem:
    entry: CohortEntry | ReferenceEntry
    folder_id: str

    @property
    def item_id(self) -> str:
        return self.entry.cohort_id if isinstance(self.entry, CohortEntry) else self.entry.reference_id


def comparison_items(
    admission: AdmissionResult, *, acknowledged: bool = False,
) -> tuple[IntakeItem, ...]:
    """Use admitted literal metadata and the same navigational cohort as step 1."""
    admission.require_complete(acknowledged=acknowledged)
    grouped: dict[tuple[str, str, str, str | None], list[Any]] = {}
    for record in admission.records:
        metadata = record.metadata
        metal = metadata["metal_group_path"]
        key = (summary_cohort_id(record), metadata["sam_compound"],
               metadata["date_dir"], None if metal == "Unknown" else metal)
        grouped.setdefault(key, []).append(record)
    items = []
    for (folder, molecule, date, metal), records in sorted(grouped.items()):
        members = tuple(sorted(record.filepath for record in records))
        identity = hashlib.sha256(canonical_json_bytes(
            [folder, molecule, date, metal]
        )).hexdigest()[:16]
        applied = any(record.metadata["is_voltage_applied"] for record in records)
        item_id = f"{date}|{metal or 'Unknown'}|{molecule}|{identity}"
        if applied:
            entry = CohortEntry(item_id, molecule, metal, date, folder, members, "automatic")
        else:
            kinds = {record.filepath: record.metadata["voltage_kind"] for record in records}
            entry = ReferenceEntry(
                item_id, molecule, metal, date, folder, members,
                tuple(kinds[path] for path in members),
            )
        items.append(IntakeItem(entry, folder))
    if not items:
        raise ValueError("The folder contains no admitted ASC records.")
    return tuple(items)


def display_label(entry: CohortEntry | ReferenceEntry) -> str:
    """A readable name for a comparison item, for display only.

    ``<date> · <metal> (unconfirmed) · <molecule> · <n> records · cohort|reference``.
    It is built from the entry's literal fields and never parsed from its id,
    so ids stay the stable keys and saved stores with an older id format
    (``20250911|BN EG|Au|NO_SERIES_FOLDER``) render the same way.
    """
    label = entry.metal_folder_label
    metal = (tr("no metal folder", "금속 폴더 없음") if label is None
             else tr(f"{label} (unconfirmed)", f"{label} (미확인)"))
    count = len(entry.member_paths)
    records = tr(f"{count} record" + ("" if count == 1 else "s"), f"기록 {count}개")
    kind = (tr("reference", "참조") if isinstance(entry, ReferenceEntry)
            else tr("cohort", "코호트"))
    return " · ".join((entry.date, metal, entry.molecule, records, kind))


def _error_html(message: str) -> str:
    """The console's alert style, as the comparison notice renders it."""
    return '<div class="sers-error" role="alert">' + escape(message) + "</div>"


class MembershipSelection(param.Parameterized):
    """Step-1 item ids chosen for the comparison, in the order items were added.

    Each item's own checkbox writes here, and setting ``value`` ticks the boxes.
    """

    value = param.List(default=[], item_type=str)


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


def _busy_reason() -> str:
    return tr("An operation is running in this cohort.", "이 코호트에서 작업이 실행 중입니다.")


def _unsaved_reason() -> str:
    return tr("Unsaved results would be discarded; see this cohort's tab.",
              "저장하지 않은 결과가 폐기됩니다. 이 코호트 탭을 확인하세요.")


def _pending_reason() -> str:
    return tr("Apply the pending settings first.", "보류 중인 설정을 먼저 적용하세요.")


def _bounds_text(bounds: tuple[float, float]) -> str:
    low, high = bounds
    return f"{low:g}–{high:g}"


def _outcome_word(code: str) -> str:
    return {
        "applied": tr("Applied", "적용"), "started": tr("Started", "시작"),
        "copied": tr("Copied", "복사"), "accepted": tr("Accepted", "수락"),
        "skipped": tr("Skipped", "건너뜀"), "failed": tr("Failed", "실패"),
    }[code]


def search_bound_labels() -> tuple[str, str]:
    """The bounds' labels: they are the candidate search range, nothing wider."""
    return (tr("Candidate search start (cm⁻¹)", "후보 탐색 시작 (cm⁻¹)"),
            tr("Candidate search end (cm⁻¹)", "후보 탐색 끝 (cm⁻¹)"))


def range_mode(value: bool, css: list[str]) -> pn.widgets.RadioButtonGroup:
    """The explicit two-option range mode; its value is the ``auto_range`` sent on.

    Auto is ``True`` and Manual is ``False``, the same booleans the former
    checkbox submitted, so each mode reaches the engine unchanged.
    """
    return pn.widgets.RadioButtonGroup(
        label=tr("Range", "범위 설정"),
        options={tr("Auto", "자동"): True, tr("Manual", "직접 지정"): False},
        value=value, stylesheets=css,
    )


def range_mode_field(mode: pn.widgets.RadioButtonGroup, css: list[str]) -> pn.Column:
    """The range mode under a visible label; a button group shows no name."""
    return pn.Column(
        pn.pane.HTML('<p class="sers-muted-note"><strong>' + escape(tr(
            "Range (candidate search)", "범위 설정 (후보 탐색)",
        )) + "</strong></p>", sizing_mode="stretch_width", stylesheets=css),
        mode, sizing_mode="stretch_width", stylesheets=css,
    )


def area_heading(text: str, css: list[str], level: int = 4) -> pn.pane.HTML:
    return pn.pane.HTML(
        f'<h{level} class="sers-heading">' + escape(text) + f"</h{level}>",
        sizing_mode="stretch_width", stylesheets=css,
    )


def short_label(entry: CohortEntry | ReferenceEntry) -> str:
    """``<molecule> · <metal> · <date>``: the cohort selector's name, display only."""
    return " · ".join((entry.molecule, entry.metal_group, entry.date))


class CohortReview:
    """One independently published cohort, with the existing step-2/3/4 controls."""

    def __init__(
        self, item: IntakeItem, changed: Callable[[], None], *,
        acknowledged_exclusions: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.item = item
        self._resolved_plan_cache: tuple[AnalysisPlanDraft, ResolvedAnalysisPlan | str] | None = None
        self.state = SessionState()
        self.source = SourceSection(
            self.state, cohort_id=item.folder_id, member_paths=item.entry.member_paths,
            acknowledged_exclusions=acknowledged_exclusions,
        )
        self.summary = SummarySection(self.state)
        self.candidates = CandidateSection(self.state)
        self.models = ModelSection(self.state, cohort=short_label(item.entry))
        self.state.subscribe(changed)
        self.statuses = [pn.pane.HTML(sizing_mode="stretch_width") for _ in range(3)]
        self.cancels = [
            pn.widgets.Button(
                label=tr("Cancel cohort operation", "코호트 작업 취소"),
                stylesheets=[theme.component_css()],
            )
            for _ in range(3)
        ]
        for button in self.cancels:
            button.on_click(lambda _event: self.state.workflow.cancel())
        # Step 4's cancel names its scope: this cohort's operation, nothing else.
        self.cancels[2].label = tr("Cancel this cohort's operation only", "이 코호트 작업만 취소")
        self.cancels[2].description = tr(
            f"Stops only the operation running in {short_label(item.entry)}. Other cohorts "
            "and the comparison run keep going; the header Cancel stops everything running.",
            f"{short_label(item.entry)}에서 실행 중인 작업만 멈춥니다. 다른 코호트와 비교 "
            "실행은 계속되며, 상단 취소는 실행 중인 모든 작업을 멈춥니다.",
        )
        self.state.subscribe(self.render)
        # The all-cohort buttons carry the emphasis; this cohort's own copies are the
        # deliberate single-cohort alternative, so they stay unfilled.
        self.source.form.submit_button.color = "default"
        self.source.discover_button.color = "default"
        widgets = self.source.form.widgets
        widgets["source"].value = item.entry.source_dir
        widgets["source_mode"].value = "text"
        css = [theme.component_css()]
        # The bounds are named as the candidate search range, and the explicit
        # range mode stands in for the form's checkbox, whose value it sets.
        widgets["low"].label, widgets["high"].label = search_bound_labels()
        self.range_mode = range_mode(bool(widgets["auto_range"].value), css)
        self.range_mode.param.watch(self._on_range_mode, "value")
        widgets["auto_range"].param.watch(self._on_auto_range, "value")
        self._sync_range_mode()
        # The shared step-2 form covers the usual case; this cohort's own form
        # stays reachable, folded, for a deliberate per-cohort change.
        self.override = pn.Card(
            range_mode_field(self.range_mode, css),
            theme.responsive_row(widgets["low"], widgets["high"], widgets["baseline"]),
            widgets["endpoint_leveling"],
            widgets["assessment_fit_attempts"], widgets["assessment_fit_maxfev"],
            self.source.form.submit_button,
            title=tr("Per-cohort override", "코호트별 개별 설정"), collapsed=True,
            sizing_mode="stretch_width", stylesheets=css,
        )
        #: Step 2 of this cohort: its preprocessing first, then its spectrum preview.
        self.settings_area = pn.Column(
            area_heading(tr("Preprocessing settings · this cohort",
                            "전처리 설정 · 이 코호트"), css),
            theme.wrapping_str(item.entry.source_dir),
            self.statuses[0], self.cancels[0],
            self.override, self.source.load_discard_notice,
            self.source.intake_state, self.source.range_reason,
            self.source.range_proposal, self.source.range_confirm_button,
            self.source.range_discard_notice, self.source.cohort_notice,
            sizing_mode="stretch_width", stylesheets=[*css, theme.AREA_CSS],
        )
        self.preview_area = pn.Column(
            area_heading(tr("Spectrum preview · this cohort", "스펙트럼 미리보기 · 이 코호트"), css),
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Changing the SPOT selection below only changes the displayed technical "
                "mean; no fitting input changes.",
                "아래에서 SPOT 선택을 바꾸면 표시되는 기술적 평균만 바뀌며 피팅 입력은 "
                "바뀌지 않습니다.",
            )) + "</p>", sizing_mode="stretch_width", stylesheets=css),
            self.summary.layout(),
            sizing_mode="stretch_width", stylesheets=[*css, theme.AREA_CSS],
        )
        self.background = pn.Column(
            self.settings_area, self.preview_area,
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.discovery = pn.Column(
            self.statuses[1], self.cancels[1],
            self.source.discovery_layout(), self.candidates.layout(),
            sizing_mode="stretch_width", stylesheets=css,
        )
        # The cohort's step-4 summary line first, then its status and cancel.
        self.model_review = pn.Column(
            self.models.layout(self.statuses[2], self.cancels[2]),
            sizing_mode="stretch_width", stylesheets=css,
        )
        for key in ("baseline", "endpoint_leveling", "assessment_fit_attempts",
                    "assessment_fit_maxfev", "auto_range", "low", "high"):
            widgets[key].param.watch(lambda _event: changed(), "value")
        self.source.form.submit()
        self.state.start_polling()

    def _on_range_mode(self, event: Any) -> None:
        self.source.form.widgets["auto_range"].value = bool(event.new)
        self._sync_range_mode()

    def _on_auto_range(self, event: Any) -> None:
        self.range_mode.value = bool(event.new)
        self._sync_range_mode()

    def _sync_range_mode(self) -> None:
        """Auto shows the applied bounds read-only; only Manual edits them."""
        widgets = self.source.form.widgets
        widgets["low"].disabled = widgets["high"].disabled = bool(widgets["auto_range"].value)

    def render(self) -> None:
        error = self.state.notice or self.state.workflow.error
        text = (
            _error_html(error) if error else
            '<p role="status">' + escape(format_status_text(self.state.workflow.status)) + "</p>"
        )
        for pane, button in zip(self.statuses, self.cancels):
            pane.object = text
            button.disabled = not self.state.busy

    def settings_pending(self) -> bool:
        """This cohort's own form holds edits that were never applied.

        Until they are, every action of this cohort uses the last applied
        settings, and ``resolved_plan`` refuses for the same reason.
        """
        submitted = self.source.form.value
        return submitted is None or any(
            self.source.form.widgets[key].value != submitted[key]
            for key in ("baseline", "endpoint_leveling", "assessment_fit_attempts",
                        "assessment_fit_maxfev", "auto_range", "low", "high")
        )

    def resolved_plan(self) -> ResolvedAnalysisPlan:
        item_id = self.item.item_id
        if self.state.busy:
            raise ValueError(tr(f"Finish the running review: {item_id}",
                                f"실행 중인 검토를 마치세요: {item_id}"))
        workflow = self.state.workflow
        if self.state.notice or workflow.error:
            raise ValueError(self.state.notice or workflow.error)
        if set(record.filepath for record in workflow.records) != set(self.item.entry.member_paths):
            raise ValueError(tr(f"Apply the confirmed membership: {item_id}",
                                f"확정한 비교 구성을 적용하세요: {item_id}"))
        if workflow.draft is None:
            raise ValueError(tr(f"Review candidates and models: {item_id}",
                                f"후보와 모델을 검토하세요: {item_id}"))
        if self.settings_pending():
            raise ValueError(tr(f"Apply the edited background settings: {item_id}",
                                f"수정한 배경 설정을 적용하세요: {item_id}"))
        # Published drafts are immutable. Revalidate each replacement, while
        # avoiding full evidence hashing on every unchanged view notification.
        draft = workflow.draft
        cached = self._resolved_plan_cache
        if cached is None or cached[0] is not draft:
            self._resolved_plan_cache = None
            result: ResolvedAnalysisPlan | str
            try:
                result = resolve_analysis_plan(draft)
            except ValueError as exc:
                # Undecided immutable drafts are checked just as frequently.
                # Retain only the refusal text, never an exception traceback.
                result = str(exc)
            cached = self._resolved_plan_cache = (draft, result)
        if isinstance(cached[1], str):
            raise ValueError(cached[1])
        return cached[1]

    def close(self) -> None:
        self._resolved_plan_cache = None
        self.state.close()


#: Selector-bar status codes the "needs a decision" button moves to; ``done``
#: and ``running`` ask nothing of the analyst now.
ATTENTION_CODES = frozenset({"open", "pending", "error"})


def cohort_step_status(review: CohortReview, step: str) -> tuple[str, str]:
    """``(code, text)`` of one cohort in step 2, 3 or 4, read from published state.

    ``done`` follows the step rail's per-cohort rule: a background view (step
    2), at least one fitting region (step 3), a model decision for every
    region (step 4). Running work, an error or unapplied settings come first.
    """
    state, workflow = review.state, review.state.workflow
    if state.busy:
        return "running", tr("Running", "실행 중")
    if state.notice or workflow.error:
        return "error", tr("Error · see its tab", "오류 · 탭 확인")
    if review.settings_pending():
        return "pending", tr("Settings not applied", "설정 미적용")
    draft = workflow.draft
    if step == "background":
        if workflow.background is not None:
            return "done", tr("Background ready", "배경 준비됨")
        if workflow.native_range_status.code == "confirmation_required":
            return "open", tr("Range needs confirmation", "범위 확인 필요")
        return "open", tr("Background not ready", "배경 준비 전")
    regions = () if draft is None else draft.selected_regions
    if step == "discovery":
        if regions:
            count = len(regions)
            return "done", tr(f"{count} region" + ("" if count == 1 else "s"), f"영역 {count}개")
        if draft is not None and draft.candidates is not None:
            return "open", tr("No region chosen", "영역 선택 전")
        return "open", tr("Candidates not searched", "후보 탐색 전")
    if draft is None or not regions:
        return "open", tr("No regions yet (step 3)", "아직 영역 없음 (3단계)")
    decided = {item.region_id for item in draft.partial_decisions}
    count = sum(1 for region in regions if region.region_id in decided)
    text = tr(f"Models decided {count}/{len(regions)}", f"모델 결정 {count}/{len(regions)}")
    if count == len(regions):
        return "done", text
    if draft.lifecycle == "regions_selected":
        return "open", tr("Models not assessed", "모델 평가 전")
    return "open", text


def applied_range(review: CohortReview) -> tuple[str, str]:
    """``(mode, text)``: the candidate search range this cohort last applied.

    Read-only, from the submitted settings and the published draft. An
    automatic range shows bounds only once the cohort's range status is
    ready, the condition under which its own form shows them too.
    """
    workflow = review.state.workflow
    submitted, draft = review.source.form.value, workflow.draft
    if review.state.busy:
        return "running", tr("Loading", "불러오는 중")
    if submitted is None or draft is None:
        return "none", tr("Not applied yet", "아직 적용하지 않음")
    status = workflow.native_range_status
    observed = "" if status.shared_low is None or status.shared_high is None else tr(
        " · observed range ", " · 관측 범위 ",
    ) + f"{_bounds_text((status.shared_low, status.shared_high))} cm⁻¹"
    search = f"{_bounds_text(draft.acquisition_profile.region_search.search_range_cm1)} cm⁻¹"
    if not submitted["auto_range"]:
        return "manual", search + tr(" · Manual", " · 직접 지정") + observed
    if workflow.native_cohort_id and status.code == "ready" and status.interval is not None:
        return "auto", search + tr(" · Auto", " · 자동") + observed
    if status.code == "confirmation_required":
        return "auto", tr("Auto · confirm the narrowed range in this cohort's tab",
                          "자동 · 이 코호트 탭에서 좁아진 범위를 확인하세요") + observed
    if status.code == "no_common_coverage":
        return "auto", tr("Auto · the records share no observed range",
                          "자동 · 기록의 공통 관측 범위가 없습니다") + observed
    return "auto", tr("Auto · not resolved yet", "자동 · 아직 정해지지 않음")


class CohortBar:
    """The cohort selector at the top of step 2, 3 or 4, in step with its tabs.

    The step's ``pn.Tabs`` still holds each cohort's content; the bar reads
    and sets only its ``active`` index, so a tab click moves the bar and the
    bar moves the tab. Statuses come from published state, never a new rule.
    """

    def __init__(self, intake: ComparisonIntake, step: str, tabs: pn.Tabs) -> None:
        self.intake, self.step, self.tabs = intake, step, tabs
        css = [theme.component_css()]
        self.current = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.previous_button = pn.widgets.Button(
            label=tr("Previous cohort", "이전 코호트"), stylesheets=css,
        )
        self.next_button = pn.widgets.Button(label=tr("Next cohort", "다음 코호트"), stylesheets=css)
        self.select = pn.widgets.Select(
            label=tr("Cohort and its status in this step", "코호트와 이 단계 상태"),
            options={}, sizing_mode="stretch_width", min_width=280,
            stylesheets=[*css, theme.GROW_FIELD_CSS],
        )
        self.attention_button = pn.widgets.Button(
            label=tr("Next cohort needing a decision", "결정이 필요한 다음 코호트"),
            stylesheets=css,
        )
        self._syncing = False
        self.previous_button.on_click(lambda _event: self.show(self.index - 1))
        self.next_button.on_click(lambda _event: self.show(self.index + 1))
        self.attention_button.on_click(lambda _event: self.show(self.attention_index()))
        self.select.param.watch(self._on_select, "value")
        tabs.param.watch(lambda _event: self.render(), "active")
        self._layout = pn.Column(
            self.current,
            theme.responsive_row(
                self.previous_button, self.select, self.next_button, self.attention_button,
            ),
            visible=False, sizing_mode="stretch_width", stylesheets=[*css, theme.AREA_CSS],
        )

    @property
    def keys(self) -> tuple[str, ...]:
        return self.intake._tab_keys

    @property
    def index(self) -> int:
        """The open tab's position, or the first cohort if it is out of range."""
        active = self.tabs.active
        return active if 0 <= active < len(self.keys) else 0

    def statuses(self) -> list[tuple[str, str]]:
        return [cohort_step_status(self.intake.reviews[key], self.step) for key in self.keys]

    def attention_index(self) -> int | None:
        """The next cohort after the open one, wrapping, that needs a decision."""
        statuses, start = self.statuses(), self.index
        for offset in range(1, len(statuses)):
            position = (start + offset) % len(statuses)
            if statuses[position][0] in ATTENTION_CODES:
                return position
        return None

    def show(self, position: int | None) -> None:
        if position is not None and 0 <= position < len(self.keys):
            self.tabs.active = position

    def _on_select(self, event: Any) -> None:
        if not self._syncing and event.new in self.keys:
            self.show(self.keys.index(event.new))

    def render(self) -> None:
        keys = self.keys
        self._layout.visible = bool(keys)
        if not keys:
            return
        index, statuses = self.index, self.statuses()
        options = {
            # Status first: a narrow native select clips the end of its label, and the
            # full cohort name is repeated in the "Current cohort" fact above it.
            f"{number}. {text} · {short_label(self.intake.items[key].entry)}": key
            for number, (key, (_code, text)) in enumerate(zip(keys, statuses), start=1)
        }
        self._syncing = True
        try:
            if self.select.options != options:
                self.select.options = options
            if self.select.value != keys[index]:
                self.select.value = keys[index]
        finally:
            self._syncing = False
        self.previous_button.disabled = index == 0
        self.next_button.disabled = index == len(keys) - 1
        self.attention_button.disabled = self.attention_index() is None
        waiting = sum(1 for code, _text in statuses if code in ATTENTION_CODES)
        running = sum(1 for code, _text in statuses if code == "running")
        code, text = statuses[index]
        facts = (
            (tr("Current cohort", "현재 코호트"), short_label(self.intake.items[keys[index]].entry)),
            (tr("Position", "위치"),
             tr(f"{index + 1} of {len(keys)}", f"{len(keys)}개 중 {index + 1}번째")),
            (tr("This step", "이 단계"), text),
            (tr("Needing a decision", "결정 필요"),
             tr(f"{waiting} of {len(keys)} cohorts", f"코호트 {len(keys)}개 중 {waiting}개")
             # While cohorts run, 0 needing a decision is not yet an answer.
             + (tr(f" · {running} still running", f" · {running}개 실행 중") if running else "")),
        )
        self.current.object = (
            f'<ul class="sers-facts" role="status" data-cohort="{escape(keys[index])}" '
            f'data-position="{index + 1}" data-count="{len(keys)}" data-status="{code}" '
            f'data-attention="{waiting}">' + "".join(
                f'<li class="sers-fact">{escape(name)}: '
                f'<span class="sers-fact__value">{escape(value)}</span></li>'
                for name, value in facts
            ) + "</ul>"
        )

    def layout(self) -> pn.Column:
        return self._layout


class ComparisonIntake:
    """Build requests from explicitly confirmed membership and reviewed drafts."""

    def __init__(self, comparison: ComparisonState) -> None:
        self.comparison = comparison
        self.items: dict[str, IntakeItem] = {}
        self.spot_selections: dict[str, SpotSelection] = {}
        self.admissions: dict[str, AdmissionResult] = {}
        self._confirmed_items: dict[str, IntakeItem] = {}
        self.folders: set[Path] = set()
        self.confirmed: tuple[str, ...] = ()
        self.reviews: dict[str, CohortReview] = {}
        self._plan_digest_cache: dict[str, tuple[ResolvedAnalysisPlan, str]] = {}
        self._assessment_pool: AssessmentPool | None = None
        self.loader = SessionState()
        self._loading: Path | None = None
        self._admission: AdmissionResult | None = None
        self._subscribers: list[Callable[[], None]] = []
        self._plans = TemporaryDirectory(prefix="sers-panel-comparison-")
        css = [theme.component_css()]
        self.mode = pn.widgets.RadioButtonGroup(
            label=tr("Analysis mode", "분석 모드"),
            options={tr("Single dataset", "단일 자료"): "single",
                     tr("Multiple datasets", "여러 자료"): "multiple"},
            value="single", stylesheets=css,
        )
        self.folder = pn.widgets.TextInput(
            label=tr("Dataset folder (server-local)", "자료 폴더 (서버 로컬)"),
            value=default_source(),
            placeholder=tr("Dataset folder (server-local)", "자료 폴더 (서버 로컬)"),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.add_button = pn.widgets.Button(label=tr("Add folder", "폴더 추가"), stylesheets=css)
        self.add_button.on_click(self._add)
        # Browsing lists the analysis server's own disk; nothing is uploaded.
        # An empty file pattern lists no files, so only folders can be chosen.
        self.browser = pn.widgets.FileSelector(
            directory=browse_root(), only_files=False, show_hidden=False, file_pattern="",
            label=tr("Server-local dataset folders (one or more · not an upload)",
                     "서버 로컬 자료 폴더 (하나 이상 · 업로드 아님)"),
            sizing_mode="stretch_width", stylesheets=[*css, theme.SCROLL_X_CSS],
        )
        # Panel names the browser's path field after its ``directory`` parameter;
        # its list headings and hints are internal, so the notice explains them.
        self.browser._directory.name = tr("Directory", "폴더 경로")
        localize_file_selector(self.browser)
        roots = browse_roots()
        self.browse_root_select = pn.widgets.Select(
            label=tr("Browse root", "탐색 허용 루트"), options=roots,
            value=self.browser.root_directory if self.browser.root_directory in roots else roots[0],
            stylesheets=css,
        )
        self.browse_root_select.param.watch(self._on_browse_root, "value")
        self.browse_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        # FileSelector silently reverts a path outside its root; follow the
        # single-dataset browser: re-root at an existing folder, or say why not.
        self.browser._directory.param.watch(self._on_browse_path, "value")
        self.add_selected_button = pn.widgets.Button(
            label=tr("Add selected folders", "선택한 폴더 추가"), stylesheets=css,
        )
        self.add_selected_button.on_click(self._add_selected)
        self.folder_shortcuts = FolderShortcuts(self.browser, self._navigate_folder)
        self.add_current_button = pn.widgets.Button(
            label=tr("Add this folder", "현재 폴더 추가"), stylesheets=css,
        )
        self.add_current_button.on_click(
            lambda _event: self._start([self.browser.directory])
        )
        self._render_browse_notice()
        self.load_status = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        #: Folders still waiting to be added; one loads at a time.
        self._queue: list[str] = []
        #: The folder being loaded was cancelled, so its load is not added.
        self._load_cancelled = False
        #: Why folders of the current add were refused, shown together.
        self._errors: list[str] = []
        self.selection = MembershipSelection()
        self.selection.param.watch(self._on_selection, "value")
        #: One checkbox per item, keyed by its stable id, in the order added.
        self.item_checks: dict[str, AccessibleCheckbox] = {}
        self._syncing = False
        # Cohorts first; references (OCV, non-EC) in their own section, since
        # they carry no applied potential and are never compared as 0 V.
        self.cohort_rows = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        self.reference_rows = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        self.reference_heading = pn.pane.HTML('<h4 class="sers-heading">' + escape(tr(
            "References · OCV / non-EC · no applied potential",
            "참조 · OCV / 비전기화학 · 인가 전위 없음",
        )) + "</h4>", visible=False, sizing_mode="stretch_width", stylesheets=css)
        self.items_list = pn.Column(
            self.cohort_rows, self.reference_heading, self.reference_rows,
            sizing_mode="stretch_width", stylesheets=css,
        )
        self._no_items = pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "Add a dataset folder to list its cohorts and references.",
            "자료 폴더를 추가하면 코호트와 참조가 여기에 나옵니다.",
        )) + "</p>", sizing_mode="stretch_width", stylesheets=css)
        self.confirm_button = pn.widgets.Button(
            label=tr("Confirm comparison membership", "비교 구성 확정"),
            color="primary", stylesheets=css,
        )
        self.confirm_button.on_click(self._confirm)
        self.notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.sif_exclusions = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        self.members = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        #: Confirmed applied cohorts in tab order: tab ``i`` shows ``_tab_keys[i]``.
        self._tab_keys: tuple[str, ...] = ()
        #: The last run of each batch action: cohort key -> (outcome code, text).
        self.outcomes: dict[str, dict[str, tuple[str, str]]] = {
            action: {} for action in ("settings", "discovery", "copy", "align", "assess", "accept")
        }
        self._alerts: dict[str, str] = {action: "" for action in self.outcomes}
        # The same widgets and starting values as each cohort's source form.
        self.shared_form = SubmitForm(
            {
                "low": pn.widgets.FloatInput(
                    label=search_bound_labels()[0], value=2200.0, stylesheets=css,
                ),
                "high": pn.widgets.FloatInput(
                    label=search_bound_labels()[1], value=2280.0, stylesheets=css,
                ),
                "auto_range": range_mode(True, css),
                "baseline": pn.widgets.Select(
                    label=tr("Baseline correction", "배경 보정"),
                    options=baselines(), value="arpls", stylesheets=css,
                ),
                "endpoint_leveling": AccessibleCheckbox(
                    label=tr(
                        "Remove the linear endpoint slope (optional · not an "
                        "intensity normalization)",
                        "끝점 기반 선형 기울기 제거 (선택사항 · 강도 정규화 아님)",
                    ),
                    value=False, stylesheets=css,
                ),
                "assessment_fit_attempts": pn.widgets.IntInput(
                    label=tr("Screening starts", "선별 시작점 수"),
                    value=2, start=1, step=1, stylesheets=css,
                ),
                "assessment_fit_maxfev": pn.widgets.IntInput(
                    label=tr("Screening evaluation limit", "선별 평가 한도"),
                    value=1200, start=1, step=1, stylesheets=css,
                ),
            },
            submit_label=tr("Apply to all cohorts", "모든 코호트에 적용"),
            on_submit=self._apply_all, before_submit=self._before_apply_all,
            stylesheets=css,
        )
        shared = self.shared_form.widgets
        # Manual edits the bounds; Auto lists each cohort's applied ones instead.
        shared["auto_range"].param.watch(lambda _event: self._render_range(), "value")
        #: The same pending-settings notice at the top of steps 2, 3 and 4.
        self.pending_notices = tuple(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css) for _ in range(3)
        )
        self.settings_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.background_tabs = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
        #: One cohort selector bar per per-cohort step, each driving that step's tabs.
        self.bars: dict[str, CohortBar] = {
            "background": CohortBar(self, "background", self.background_tabs),
        }
        self.bounds_row = theme.responsive_row(shared["low"], shared["high"])
        self.applied_ranges = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: Step 2's settings for every cohort, above each cohort's tab and preview.
        self.settings_area = pn.Column(
            area_heading(tr("Preprocessing settings · all cohorts",
                            "전처리 설정 · 모든 코호트"), css, level=3),
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Apply to all cohorts submits these values through each cohort's own "
                "settings form and reloads every cohort; they become part of each "
                "cohort's analysis plan. The candidate search range limits the step-3 "
                "candidate search. Baseline correction and endpoint slope removal set the "
                "corrected spectra behind this step's preview, the step-3 candidate search "
                "and the step-4 region fits. Screening starts and the evaluation limit apply "
                "only to step-4 model screening. Each cohort is still processed on its own; "
                "nothing is pooled. Open Per-cohort override in a cohort tab to change one "
                "cohort.",
                "'모든 코호트에 적용'은 이 값을 각 코호트의 설정 폼으로 제출하고 모든 코호트를 "
                "다시 불러오며, 값은 각 코호트의 분석 계획에 들어갑니다. 후보 탐색 범위는 3단계 "
                "후보 탐색을 제한합니다. 배경 보정과 끝점 기울기 제거는 이 단계의 미리보기, "
                "3단계 후보 탐색, 4단계 영역 피팅에 쓰는 보정 스펙트럼을 정합니다. 선별 시작점 "
                "수와 선별 평가 한도는 4단계 모델 선별에만 쓰입니다. 코호트는 각각 따로 "
                "처리하며 합치지 않습니다. 한 코호트만 바꾸려면 탭의 코호트별 개별 설정을 여세요.",
            )) + "</p>", sizing_mode="stretch_width", stylesheets=css),
            range_mode_field(shared["auto_range"], css),
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Candidate search range: step 3 keeps only candidates whose centre lies "
                "inside it. Auto uses each cohort's shared observed range (the wavenumbers "
                "every record of that cohort covers) and lists the applied bounds below, "
                "read-only; Manual searches between the start and end you enter. It is "
                "neither the observed range of the spectra nor the common window step 5 "
                "uses to compare cohorts.",
                "후보 탐색 범위: 3단계는 중심이 이 범위 안에 있는 후보만 남깁니다. 자동은 각 "
                "코호트의 공통 관측 범위(그 코호트의 모든 기록이 덮는 파수)를 쓰며 적용된 "
                "경계를 아래에 읽기 전용으로 보여 줍니다. 직접 지정은 입력한 시작과 끝 "
                "사이에서 탐색합니다. 스펙트럼의 관측 범위도, 5단계 비교에 쓰는 공통 창도 "
                "아닙니다.",
            )) + "</p>", sizing_mode="stretch_width", stylesheets=css),
            self.bounds_row, self.applied_ranges,
            shared["baseline"], shared["endpoint_leveling"],
            theme.responsive_row(shared["assessment_fit_attempts"], shared["assessment_fit_maxfev"]),
            self.shared_form.submit_button, self.settings_status,
            sizing_mode="stretch_width", stylesheets=[*css, theme.AREA_CSS],
        )
        self.background = pn.Column(
            self.pending_notices[0], self.bars["background"].layout(),
            self.settings_area, self.background_tabs,
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.discover_all_button = pn.widgets.Button(
            label=tr("Find candidates in all cohorts", "모든 코호트에서 후보 탐색"),
            color="primary", stylesheets=css,
        )
        self.discover_all_button.on_click(self._discover_all)
        self.copy_regions_button = pn.widgets.Button(
            label=tr("Copy regions to other cohorts of the same molecule",
                     "같은 분자의 다른 코호트로 영역 복사"),
            stylesheets=css,
        )
        self.copy_regions_button.on_click(self._copy_regions)
        self.align_regions_button = pn.widgets.Button(
            label=tr("Align overlapping regions to the wider bounds", "겹치는 Region을 넓은 범위로 맞추기"),
            stylesheets=css,
        )
        self.align_regions_button.on_click(self._align_regions)
        self.alignment_preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.copy_source = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.discovery_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.discovery_tabs = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
        self.discovery_tabs.param.watch(lambda _event: self.render(), "active")
        self.bars["discovery"] = CohortBar(self, "discovery", self.discovery_tabs)
        self.discovery = pn.Column(
            self.pending_notices[1], self.bars["discovery"].layout(),
            theme.responsive_row(self.discover_all_button, self.copy_regions_button, self.align_regions_button),
            self.copy_source, self.alignment_preview, self.discovery_status, self.discovery_tabs,
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.assessment_workers = pn.widgets.Select(
            label=tr("Concurrent assessment datasets", "동시 모델 평가 데이터셋 수"),
            options={
                tr("Automatic (up to 4)", "자동 (최대 4개)"): 0,
                tr("1 (sequential)", "1개 (순차 실행)"): 1,
                "2": 2, "4": 4, "8": 8,
            },
            value=0, sizing_mode="stretch_width", stylesheets=css,
        )
        self.align_before_assessment = AccessibleCheckbox(
            label=tr("Align overlapping same-molecule regions before batch assessment",
                     "일괄 평가 전 같은 분자의 겹치는 Region을 넓은 범위로 맞추기"),
            value=True, stylesheets=css,
        )
        self.assessment_form = SubmitForm(
            {"workers": self.assessment_workers, "align_regions": self.align_before_assessment},
            submit_label=tr("Assess models in all cohorts", "모든 코호트 모델 평가"),
            on_submit=self._assess_all, stylesheets=css,
        )
        self.assess_all_button = self.assessment_form.submit_button
        self.accept_all_button = pn.widgets.Button(
            label=tr("Accept recommended models where unambiguous",
                     "명확한 권장 모델만 수락"),
            stylesheets=css,
        )
        self.accept_all_button.on_click(self._accept_all)
        #: What the accept button covers now, from the rule it applies.
        self.accept_scope = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: Below the review: which cohorts the comparison run can fit.
        self.run_readiness = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=[*css, theme.AREA_CSS])
        self.models_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.decision_list = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.model_tabs = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
        self.bars["review"] = CohortBar(self, "review", self.model_tabs)
        #: Step 4 as app.py places it: batch controls, open decisions, cohort tabs.
        self.models = pn.Column(
            self.pending_notices[2], self.bars["review"].layout(),
            self.assessment_workers, self.align_before_assessment,
            theme.responsive_row(self.assess_all_button, self.accept_all_button),
            self.accept_scope,
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Each undecided region whose recommended model has no blocking warning is "
                "accepted, region by region. Regions with a blocking warning stay your "
                "decision in the cohort tab.",
                "차단 경고 없는 권장 모델이 있는 미결정 영역을 영역별로 수락합니다. 차단 경고가 "
                "있는 영역은 코호트 탭에서 직접 정하세요.",
            )) + "</p>", sizing_mode="stretch_width", stylesheets=css),
            self.models_status, self.decision_list, self.model_tabs, self.run_readiness,
            sizing_mode="stretch_width", stylesheets=css,
        )
        self._layout = pn.Column(
            self.folder, self.add_button,
            pn.Card(
                pn.Column(
                    self.browse_root_select, self.folder_shortcuts.layout,
                    self.browser, self.browse_notice,
                    theme.responsive_row(
                        self.add_current_button, self.add_selected_button, stylesheets=css,
                    ),
                    sizing_mode="stretch_width", stylesheets=css,
                ),
                title=tr("Browse server folders", "서버 폴더 찾아보기"), collapsed=True,
                sizing_mode="stretch_width", stylesheets=[*css, theme.SHRINK_CSS],
            ),
            self.load_status, self.notice, self.sif_exclusions,
            pn.pane.HTML('<h3 class="sers-heading">' + escape(tr(
                "Cohorts and references to compare", "비교할 코호트와 참조",
            )) + "</h3>", stylesheets=css),
            self._no_items, self.items_list, self.confirm_button, self.members,
            theme.wrapping_prose(tr(
                "Folder labels are unconfirmed metadata. References remain separate; "
                "no applied potential is assigned to OCV or non-EC records.",
                "폴더 표기는 미확인 메타데이터입니다. OCV·비전기화학 참조는 인가 전위 없이 별도로 유지합니다.",
            ), sizing_mode="stretch_width", stylesheets=css),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.loader.subscribe(self._loaded)
        self.mode.param.watch(lambda _event: self._notify(), "value")
        self.comparison.subscribe(self._notify)
        self.render()

    @property
    def multiple(self) -> bool:
        return self.mode.value == "multiple"

    @property
    def membership_current(self) -> bool:
        return (
            bool(self.confirmed) and set(self.selection.value) == set(self.confirmed)
            and all(
                key not in self.spot_selections
                or set(self.spot_selections[key].value) == set(
                    self._confirmed_items.get(key, self.items[key]).entry.member_paths
                )
                for key in self.confirmed
            )
        )

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._subscribers.append(callback)

    def _notify(self) -> None:
        self.render()
        for callback in self._subscribers:
            callback()

    def _add(self, _event: Any = None) -> None:
        self._start([self.folder.value])
        if not self._errors:
            # Queued: clear the box so a second click cannot re-add the same folder.
            self.folder.value = ""

    def _add_selected(self, _event: Any = None) -> None:
        chosen = [str(path) for path in self.browser.value]
        if not chosen:
            self._errors = [tr("Select one or more folders in the browser first.",
                               "먼저 브라우저에서 폴더를 하나 이상 선택하세요.")]
            self._show_errors()
            return
        self._start(chosen)

    def _on_browse_root(self, event: Any) -> None:
        show_browse_root(self.browser, event.new)
        self._render_browse_notice()

    def _navigate_folder(self, path: str) -> None:
        if path not in self.browse_root_select.options:
            self.browse_root_select.options = [*self.browse_root_select.options, path]
        self.browse_root_select.value = path
        show_browse_root(self.browser, path)
        self._render_browse_notice()

    def _on_browse_path(self, event: Any) -> None:
        """A typed existing folder outside the root becomes the browse root."""
        path = os.path.abspath(os.path.expanduser(str(event.new or "")))
        root = str(self.browser.root_directory)
        inside = os.path.normcase(path) == os.path.normcase(root) or os.path.normcase(
            path
        ).startswith(os.path.normcase(os.path.join(root, "")))
        if not os.path.isdir(path):
            self._render_browse_notice(tr(
                f"Not moved: the folder does not exist: {path}",
                f"존재하지 않는 폴더라 이동하지 않았습니다: {path}",
            ))
            return
        if not inside:
            # As in the single-dataset browser: this server listens on loopback
            # and a typed path can already be added, so re-root, never refuse.
            if path not in self.browse_root_select.options:
                self.browse_root_select.options = [*self.browse_root_select.options, path]
            self.browse_root_select.value = path
            return
        self._render_browse_notice()

    def _render_browse_notice(self, reason: str | None = None) -> None:
        root = self.browser.root_directory
        add = self.add_selected_button.label
        field = self.browser._directory.name
        text = '<p class="sers-muted-note">' + escape(tr(
            f"Current browse root: {root}. Pick folders in the File Browser list, move "
            f"them to Selected files with the arrow button, then press '{add}'. For a "
            f"folder outside this root, type its path in the {field} field and press Enter.",
            f"현재 탐색 루트: {root}. 왼쪽 '폴더 목록'에서 폴더를 골라 화살표 버튼으로 "
            f"오른쪽 '선택한 폴더'에 옮긴 뒤 '{add}'를 누르세요. 이 루트 밖의 폴더는 "
            f"'{field}' 칸에 경로를 적고 Enter를 누르면 그 폴더로 이동합니다.",
        )) + "</p>"
        if reason:
            text = _error_html(reason) + text
        self.browse_notice.object = text

    def _start(self, paths: list[str]) -> None:
        """Queue folders; each passes the same checks, and one loads at a time."""
        if self.loader.busy or self.comparison.busy or self._queue or self._loading is not None:
            self._errors = ["Finish the running operation before adding a folder."]
            self._show_errors()
            return
        self._errors = []
        self._queue = list(paths)
        self._next()

    @property
    def intake_busy(self) -> bool:
        """A dataset folder is loading or still waiting in the add queue."""
        return bool(self.loader.busy or self._loading is not None or self._queue)

    def cancel_intake(self) -> None:
        """Stop the folder being loaded and retire every folder still queued.

        Nothing of a cancelled add is admitted: the folder being loaded is not
        added even when its load finishes first, and the queue is dropped.
        """
        if not self.intake_busy:
            return
        dropped, self._queue = len(self._queue), []
        loading = self._loading
        self._load_cancelled = loading is not None
        if self.loader.busy:
            self.loader.workflow.cancel()
        self._errors.append(tr(
            f"Folder loading cancelled; {dropped} queued folders were not added.",
            f"폴더 불러오기를 취소했습니다. 대기 중이던 폴더 {dropped}개는 추가하지 않았습니다.",
        ) + ("" if loading is None else tr(
            f" The folder being loaded was not added: {loading}",
            f" 불러오던 폴더도 추가하지 않았습니다: {loading}",
        )))
        self._show_errors()
        self._notify()

    def _validated_folder(self, text: str) -> Path:
        if not text.strip():
            raise ValueError("Choose a dataset folder.")
        folder = Path(text.strip()).expanduser().resolve(strict=True)
        if not folder.is_dir():
            raise ValueError("Choose a folder containing ASC files.")
        for old in sorted(self.folders):
            if folder == old:
                raise ValueError(tr(
                    f"This folder overlaps an already added dataset: it is the same folder ({old}). "
                    "Nothing new was added.",
                    f"이미 추가한 자료와 겹칩니다: 같은 폴더입니다 ({old}). 새로 추가한 항목은 없습니다.",
                ))
            if folder.is_relative_to(old):
                raise ValueError(tr(
                    f"This folder overlaps an already added dataset: it is inside {old}, "
                    "whose records are already listed.",
                    f"이미 추가한 자료와 겹칩니다: {old} 안의 폴더이며, 그 기록은 이미 목록에 있습니다.",
                ))
            if old.is_relative_to(folder):
                raise ValueError(tr(
                    f"This folder overlaps an already added dataset: it contains {old}. "
                    "Add its other subfolders one by one instead.",
                    f"이미 추가한 자료와 겹칩니다: {old}를 포함합니다. 나머지 하위 폴더를 하나씩 추가하세요.",
                ))
        return folder

    def _next(self) -> None:
        """Start loading the next queued folder, or report once none is left."""
        while self._queue:
            text = self._queue.pop(0).strip()
            try:
                folder = self._validated_folder(text)
            except (OSError, ValueError, RuntimeError) as exc:
                self._errors.append(f"{text}: {exc}" if text else str(exc))
                continue
            self._loading = folder
            # A refused start publishes at once, and _loaded continues the queue.
            self.loader.execute(
                lambda folder=folder: self._load_folder(folder),
                tr("Load dataset folder", "자료 폴더 불러오기"),
            )
            self.loader.start_polling()
            return
        self._show_errors()
        self._notify()

    def _show_errors(self) -> None:
        self.notice.object = "".join(_error_html(message) for message in self._errors)

    def _load_folder(self, folder: Path) -> None:
        self.loader.workflow.configure(str(folder), 2200.0, 2280.0)
        self.loader.workflow.load_native_records()

    def _loaded(self) -> None:
        if self.loader.busy or self._loading is None:
            self.render()
            return
        folder, self._loading = self._loading, None
        if self._load_cancelled:
            # cancel_intake already reported this folder as not added: nothing
            # its load published is admitted, and no second refusal is shown.
            self._load_cancelled = False
            self._next()
            return
        try:
            error = self.loader.notice or self.loader.workflow.error
            if error:
                raise ValueError(error)
            admission = self.loader.workflow.native_admission
            if admission is None or admission is self._admission:
                raise ValueError("The load finished without a new admission ledger.")
            self._admission = admission
            if admission.loaded and admission.skipped and all(
                entry.reason.startswith("sif_missing_asc:") for entry in admission.skipped
            ):
                self._review_sif_exclusions(folder, admission)
            else:
                self._add_admission(folder, admission)
        except (ValueError, TypeError, KeyError, InputAdmissionError) as exc:
            self._errors.append(f"{folder}: {exc}")
        self._next()

    def _add_admission(
        self, folder: Path, admission: AdmissionResult, *, acknowledged: bool = False,
    ) -> None:
        items = comparison_items(admission, acknowledged=acknowledged)
        for old in self.items.values():
            shared = set(old.entry.member_paths).intersection(
                path for item in items for path in item.entry.member_paths)
            if shared:
                raise ValueError(tr(
                    f"{len(shared)} files are already in {display_label(old.entry)}; "
                    "the folder was not added.",
                    f"파일 {len(shared)}개가 이미 {display_label(old.entry)}에 있어 이 폴더는 "
                    "추가하지 않았습니다.",
                ))
        self.items.update((item.item_id, item) for item in items)
        self.admissions.update((item.item_id, admission) for item in items)
        self.folders.add(folder)
        self._add_rows(items)
        self.selection.value = [*self.selection.value, *(item.item_id for item in items)]

    def _review_sif_exclusions(self, folder: Path, admission: AdmissionResult) -> None:
        """Keep the excluded sources visible and require a folder-specific decision."""
        css = [theme.component_css()]
        message = pn.pane.HTML(
            '<p class="sers-muted-note">' + escape(tr(
                f"{folder}: {len(admission.loaded)} ASC files loaded; "
                f"{len(admission.skipped)} SIF files have no verified ASC correspondence. "
                "Review the exclusions below. Only the loaded ASC files will be analyzed; "
                "SIF files will not be converted or matched by guessed names.",
                f"{folder}: ASC {len(admission.loaded)}개를 불러왔으며 "
                f"SIF {len(admission.skipped)}개는 ASC와의 대응을 확인할 수 없습니다. "
                "아래 제외 내역을 확인하세요. 불러온 ASC만 분석하며 "
                "SIF는 변환하거나 이름을 추측해 연결하지 않습니다.",
            )) + "</p><ul>" + "".join(
                "<li><code>" + escape(entry.filepath) + "</code><br>"
                + escape(entry.reason) + "</li>" for entry in admission.skipped
            ) + "</ul>",
            sizing_mode="stretch_width", stylesheets=css,
        )
        accept = pn.widgets.Button(
            label=tr("Confirm exclusions; add ASC only", "제외 확인 후 ASC만 추가"),
            stylesheets=css,
        )

        def acknowledge(_event) -> None:
            if self.intake_busy or self.comparison.busy:
                return
            try:
                self._validated_folder(str(folder))
                self._add_admission(folder, admission, acknowledged=True)
            except (OSError, ValueError, TypeError, KeyError, InputAdmissionError) as exc:
                self._errors.append(f"{folder}: {exc}")
                self._show_errors()
                return
            accept.disabled = True
            accept.label = tr("ASC added; SIF excluded", "ASC 추가 완료 · SIF 제외")
            self._notify()

        accept.on_click(acknowledge)
        self.sif_exclusions.append(pn.Column(
            message, accept, sizing_mode="stretch_width", stylesheets=css,
        ))

    def _add_rows(self, items: tuple[IntakeItem, ...]) -> None:
        """One readable row per new item: its checkbox, then its folder and id on demand."""
        css = [theme.component_css()]
        for item in items:
            box = AccessibleCheckbox(label=display_label(item.entry), value=True, stylesheets=css)
            box.param.watch(self._on_check, "value")
            self.item_checks[item.item_id] = box
            spots = SpotSelection()
            paths = set(item.entry.member_paths)
            spots.set_records(tuple(
                record for record in self.admissions[item.item_id].records
                if record.filepath in paths
            ))
            spots.subscribe(self._on_spots)
            self.spot_selections[item.item_id] = spots
            details = (
                f'<details class="sers-muted-note" data-item-id="{escape(item.item_id)}">'
                "<summary>" + escape(tr("Folder and ID", "폴더와 ID")) + "</summary>"
                "<div>" + escape(tr("Folder: ", "폴더: ")) + "<code>"
                + escape(item.entry.source_dir) + "</code></div>"
                "<div>ID: <code>" + escape(item.item_id) + "</code></div></details>"
            )
            rows = (self.reference_rows if isinstance(item.entry, ReferenceEntry)
                    else self.cohort_rows)
            self.reference_heading.visible |= rows is self.reference_rows
            rows.append(pn.Column(
                box, spots.layout,
                pn.pane.HTML(details, sizing_mode="stretch_width", stylesheets=css),
                sizing_mode="stretch_width", stylesheets=css,
            ))

    def _on_check(self, _event: Any) -> None:
        if not self._syncing:
            self.selection.value = [key for key, box in self.item_checks.items() if box.value]

    def _on_selection(self, _event: Any) -> None:
        for review in self.reviews.values():
            review.state.clear_discard()
        self._syncing = True
        try:
            for key, box in self.item_checks.items():
                box.value = key in self.selection.value
        finally:
            self._syncing = False
        self._notify()

    def _on_spots(self) -> None:
        for review in self.reviews.values():
            review.state.clear_discard()
        self._notify()

    def _selected_item(self, key: str) -> IntakeItem:
        item = self.items[key]
        if key not in self.spot_selections:
            return item
        selected = set(self.spot_selections[key].value)
        members = tuple(path for path in item.entry.member_paths if path in selected)
        if not members:
            raise ValueError(tr(
                f"Select at least one SPOT in {display_label(item.entry)}.",
                f"{display_label(item.entry)}에서 SPOT을 하나 이상 선택하세요.",
            ))
        changes: dict[str, Any] = {"member_paths": members}
        if isinstance(item.entry, ReferenceEntry):
            changes["voltage_kinds"] = tuple(
                kind for path, kind in zip(item.entry.member_paths, item.entry.voltage_kinds)
                if path in selected
            )
        return replace(item, entry=replace(item.entry, **changes))

    def _confirm(self, _event: Any = None) -> None:
        try:
            selected = tuple(self.selection.value)
            if (self.loader.busy or self.comparison.busy
                    or any(review.state.busy for review in self.reviews.values())):
                raise ValueError("Finish the running operation before changing membership.")
            if not any(isinstance(self.items[key].entry, CohortEntry) for key in selected):
                raise ValueError("Select at least one applied-potential cohort.")
            items = {key: self._selected_item(key) for key in selected}
            retiring = [
                (key, review) for key, review in self.reviews.items()
                if key not in items or review.item != items[key]
            ]
            confirmation = ("comparison_membership", tuple(
                (key, item.entry.member_paths) for key, item in items.items()
            ))
            warnings = []
            for key, review in retiring:
                if not review.state.confirm_discard(confirmation, self.notice):
                    warnings.append(f"{self._label(key)}: {review.state.unsaved_result_warning()}")
            if warnings:
                raise ValueError("\n".join(warnings))
            replacements = {
                key: CohortReview(
                    item, self._notify,
                    acknowledged_exclusions=tuple(
                        (entry.filepath, entry.reason) for entry in self.admissions[key].skipped
                    ) if key in self.admissions else (),
                ) for key, item in items.items()
                if isinstance(item.entry, CohortEntry)
                and (key not in self.reviews or self.reviews[key].item != item)
            }
            for key in tuple(self.reviews):
                if key not in items or self.reviews[key].item != items[key]:
                    self.reviews.pop(key).close()
            self.confirmed = selected
            self._plan_digest_cache.clear()
            self._confirmed_items = items
            self.reviews.update(replacements)
            self._tab_keys = tuple(key for key in selected if key in self.reviews)
            for tabs, attribute in ((self.background_tabs, "background"),
                                    (self.discovery_tabs, "discovery"),
                                    (self.model_tabs, "model_review")):
                tabs[:] = [
                    (self._label(key), getattr(self.reviews[key], attribute))
                    for key in self._tab_keys
                ]
                # A shorter list keeps the open tab inside it, where the bar points.
                tabs.active = min(tabs.active, max(len(self._tab_keys) - 1, 0))
            self._errors = []
            self._show_errors()
            self._notify()
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self._errors = [str(exc)]
            self._show_errors()

    def _label(self, key: str) -> str:
        # One cohort name across steps 3-5: the selector's short label, with the
        # folder added only when two items would otherwise read the same.
        entry = self.items[key].entry
        label = short_label(entry)
        if any(other != key and short_label(item.entry) == label
               for other, item in self.items.items()):
            label += f" · {Path(entry.source_dir).name}"
        return label

    def blocked_reason(self) -> str | None:
        if not self.membership_current:
            return tr("Confirm comparison membership in step 1.", "1단계에서 비교 구성을 확정하세요.")
        for key in self.confirmed:
            if key not in self.reviews:
                if isinstance(self.items[key].entry, CohortEntry):
                    return tr("Apply the selected cohort first.", "선택한 코호트를 먼저 적용하세요.")
                continue
            try:
                self.reviews[key].resolved_plan()
            except (ValueError, RuntimeError) as exc:
                return f"{self._label(key)}: {format_refusal_text(str(exc))}"
        return None

    def build_request(self) -> ComparisonRequest:
        reason = self.blocked_reason()
        if reason:
            raise ValueError(reason)
        cohorts, references = [], []
        for key in self.confirmed:
            item = self._confirmed_items.get(key, self.items[key])
            entry = item.entry
            if isinstance(entry, ReferenceEntry):
                references.append(entry)
                continue
            self.reviews[key].models.apply_pending_peak_names()
            plan = self.reviews[key].resolved_plan()
            payload = canonical_json_bytes(analysis_plan_to_dict(plan))
            digest = hashlib.sha256(payload).hexdigest()
            self._plan_digest_cache[key] = (plan, digest)
            path = Path(self._plans.name) / f"{digest}.json"
            if not path.exists():
                path.write_bytes(payload)
            cohorts.append(replace(
                entry, plan_source="decided_file", plan_path=str(path), plan_sha256=digest,
            ))
            records = {record.filepath: record for record in self.reviews[key].state.workflow.records}
            ref_paths = tuple(path for path in entry.member_paths
                              if not records[path].metadata["is_voltage_applied"])
            if ref_paths:
                references.append(ReferenceEntry(
                    key + "|references", entry.molecule, entry.metal_folder_label,
                    entry.date, entry.source_dir, ref_paths,
                    tuple(records[path].metadata["voltage_kind"] for path in ref_paths),
                    in_cohort_id=key,
                ))
        return ComparisonRequest(
            "panel-" + hashlib.sha256(canonical_json_bytes([
                entry.to_dict() for entry in cohorts
            ])).hexdigest()[:16],
            built_in_acquisition_profile().profile_id, tuple(cohorts), tuple(references),
            auto_policy="cli_auto_unambiguous", reviewed_per_cohort_profiles=True,
        )

    def plan_digests(self) -> dict[str, str | None]:
        """Each confirmed cohort's current reviewed-plan identity.

        The SHA-256 of the canonical resolved plan, the identity ``build_request``
        binds; ``None`` while a cohort has no review or its plan does not resolve.
        """
        digests: dict[str, str | None] = {}
        current_cache: dict[str, tuple[ResolvedAnalysisPlan, str]] = {}
        for key in self.confirmed:
            if not isinstance(self.items[key].entry, CohortEntry):
                continue
            review = self.reviews.get(key)
            try:
                plan = None if review is None else review.resolved_plan()
            except (ValueError, RuntimeError):
                plan = None
            if plan is None:
                digests[key] = None
                continue
            cached = self._plan_digest_cache.get(key)
            if cached is None or cached[0] is not plan:
                cached = (plan, hashlib.sha256(
                    canonical_json_bytes(analysis_plan_to_dict(plan))
                ).hexdigest())
            current_cache[key] = cached
            digests[key] = cached[1]
        # Keep only the latest resolvable plan for each confirmed cohort; no
        # serialized payloads or previous plan generations remain in memory.
        self._plan_digest_cache = current_cache
        return digests

    # -- batch actions over every confirmed cohort ------------------------

    def _applied_reviews(self) -> tuple[tuple[str, CohortReview], ...]:
        return tuple((key, self.reviews[key]) for key in self._tab_keys)

    def _finish(self, action: str, outcomes: dict[str, tuple[str, str]], alert: str = "") -> None:
        self.outcomes[action] = outcomes
        self._alerts[action] = alert
        self._notify()

    @staticmethod
    def _started(review: CohortReview, text: str) -> tuple[str, str]:
        return ("failed", review.state.notice) if review.state.notice else ("started", text)

    def _before_apply_all(self, _values: dict[str, Any]) -> bool:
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

    def _apply_all(self, values: dict[str, Any]) -> None:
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

    @staticmethod
    def _discover_skip_reason(review: CohortReview) -> str | None:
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

    def _discover_all(self, _event: Any = None) -> None:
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

    def _copy_source_key(self) -> str | None:
        index = self.discovery_tabs.active
        return self._tab_keys[index] if 0 <= index < len(self._tab_keys) else None

    def _copy_targets(self, source_key: str) -> tuple[str, ...]:
        """Other confirmed applied cohorts with exactly the same literal molecule."""
        molecule = self.items[source_key].entry.molecule
        return tuple(key for key in self._tab_keys
                     if key != source_key and self.items[key].entry.molecule == molecule)

    def _copy_blocked_reason(self) -> str | None:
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

    def _copy_regions(self, _event: Any = None) -> None:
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

    @staticmethod
    def _copy_into(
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

    def _alignment_changes(self) -> tuple[RegionExpansion, ...]:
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

    def _alignment_text(self, change: RegionExpansion) -> str:
        review = self.reviews[change.source.cohort_id]
        name = region_names(region.region_id for region in
                            review.state.workflow.draft.selected_regions)[change.source.region_id]
        return (f"{self._label(change.source.cohort_id)} · {name}: "
                f"{_bounds_text(change.source.bounds_cm1)} → {_bounds_text(change.bounds_cm1)} cm⁻¹")

    def _align_regions(self, _event: Any = None) -> bool:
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

    @staticmethod
    def _assess_skip_reason(review: CohortReview) -> str | None:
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

    def _assess_all(self, _event: Any = None) -> None:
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

    @staticmethod
    def _accept_skip_reason(review: CohortReview) -> str | None:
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

    @staticmethod
    def _unambiguous_regions(review: CohortReview) -> tuple[str, ...]:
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

    def _accept_all(self, _event: Any = None) -> None:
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
                        lambda region_id=region_id: workflow.decide(region_id, choices[region_id]),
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

    def accept_scope_counts(self) -> dict[str, int]:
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

    def run_readiness_counts(self) -> dict[str, int]:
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

    def _render_accept_scope(self) -> None:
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

    def _ca_window_html(self) -> str:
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

    def _render_run_readiness(self) -> None:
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

    def _decision_rows(self) -> list[tuple[str, str, tuple[str, ...], str]]:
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

    def _outcome_html(self, actions: tuple[str, ...]) -> str:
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

    def _render_batch(self) -> None:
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

    def _render_range(self) -> None:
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

    def render(self) -> None:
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

    def layout(self) -> pn.Column:
        return self._layout

    def close(self) -> None:
        self._plan_digest_cache.clear()
        if self._assessment_pool is not None:
            self._assessment_pool.close()
        self.loader.close()
        for review in self.reviews.values():
            review.close()
        self._plans.cleanup()
