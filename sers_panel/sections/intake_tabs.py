"""Per-step cohort selection, applied ranges, and attention markers."""
from __future__ import annotations

from html import escape
from typing import Any, TYPE_CHECKING

import panel as pn

from sers_core.ui_text import tr

from .. import theme
from .intake_items import _bounds_text, short_label
from .intake_review import CohortReview

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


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
