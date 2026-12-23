"""Select a step and update the visible frame without changing the workflow."""
from __future__ import annotations

from html import escape
from typing import Any

import panel as pn

from sers_core.ui_text import tr

from . import theme
from .console_progress import step_purposes, step_ready_note, step_titles, unified_progress_flags
from .console_rail import StepRail
from .console_status import StepStatus
from .state import SessionState


#: Steps whose completion moves the view on by itself. Only the steps that
#: finish with one decisive analyst action: applying a cohort, and approving
#: the A result. Region selection can take several actions and the SPOT view is
#: completed automatically, so those wait for the next-step button.
_AUTO_ADVANCE_FROM = frozenset({"source", "review"})


class StepNavigator(StepStatus):
    """Shows one step at a time; switching steps never touches the workflow.

    Every step stays built, so entered values and widget state survive a
    switch. A step whose prerequisite is not yet published shows a one-line
    reason instead of its disabled controls. When the viewed step is one that
    ends with a single decisive action and a newly published state completes
    it, the view moves on to the next step; the analyst can always go back.
    """

    def __init__(
        self, state: SessionState, steps: dict[str, pn.Column], comparison_intake: Any = None,
        comparison: Any = None,
    ) -> None:
        css = [theme.component_css()]
        super().__init__(state, steps, comparison_intake, comparison)
        self.selector = StepRail(
            value=self.current,
            label=tr("Analysis steps", "분석 단계"),
            sizing_mode="stretch_width",
            stylesheets=[theme.component_css(), theme.RAIL_CSS],
        )
        self.selector.param.watch(self._on_select, "value")
        self.header = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.locked_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.gate_note = pn.pane.HTML(stylesheets=css)
        footer_css = [*css, theme.ACTION_BUTTON_CSS]
        self.previous_button = pn.widgets.Button(
            label=tr("← Previous step", "← 이전 단계"), stylesheets=footer_css)
        # Secondary on purpose: each step's own main action is its one primary.
        self.next_button = pn.widgets.Button(
            label=tr("Next step →", "다음 단계 →"), stylesheets=footer_css)
        self.previous_button.on_click(lambda _e: self.show(self._neighbour(-1)))
        self.next_button.on_click(lambda _e: self.show(self._neighbour(+1)))
        self.state.subscribe(self.render)
        self.render()

    def _items(self) -> list[dict[str, Any]]:
        items = []
        saved = self.showing_saved
        for position, key in enumerate(self.keys):
            open_ = self.is_open(key)
            done = self.flags[position] and open_
            status = "done" if done else "open" if open_ else "locked"
            stale = key == "potential" and open_ and self.results_stale
            progress = self.cohort_progress(key) if open_ and not done else None
            cohorts = (
                tr(f"{progress[0]} of {progress[1]} cohorts done",
                   f"코호트 {progress[1]}개 중 {progress[0]}개 완료")
                if progress is not None else ""
            )
            if key == self.current:
                note = tr("Current step", "현재 단계") + (
                    " · " + tr("saved result · read-only", "저장된 결과 · 읽기 전용")
                    if saved and key == "potential"
                    else " · " + tr("step done", "단계 완료") if done
                    else " · " + tr("stale · fit again", "최신 아님 · 다시 피팅") if stale
                    else " · " + cohorts if cohorts
                    else ""
                )
            elif stale:
                note = tr("Stale · fit again", "최신 아님 · 다시 피팅")
            elif saved and key == "potential":
                note = tr("Saved result · read-only", "저장된 결과 · 읽기 전용")
            elif done:
                note = self._done_note(key)
            elif cohorts:
                note = cohorts
            elif open_:
                note = self._waiting_note(key) or step_ready_note(key, self.multiple)
            elif (saved and key in {"background", "discovery", "review"}
                  and not self.comparison_intake.membership_current):
                note = tr("Not used by a saved result", "저장된 결과 보기에는 필요 없음")
            elif self.multiple and key == "save":
                # Multi mode never unlocks step 6; say where comparisons are saved.
                note = tr("Single dataset only · comparisons save in step 4",
                          "단일 자료 전용 · 비교는 4단계에서 저장")
            else:
                needed = self._prerequisite_label(key).split(" · ", 1)[0]
                note = tr(f"Locked · after step {needed}", f"잠김 · {needed}단계 후")
            items.append({
                "key": key,
                "number": position + 1,
                "title": step_titles(self.multiple)[key],
                "status": status,
                "note": note,
            })
        return items

    # -- navigation ----------------------------------------------------

    def _on_select(self, event: Any) -> None:
        if event.new and event.new != self.current:
            self.show(event.new)

    def show(self, key: str) -> None:
        """Change the visible step. This is presentation only."""
        with pn.io.hold():
            self.current = key
            self._apply()

    def render(self) -> None:
        previous = self.flags
        intake = self.comparison_intake
        if intake is not None and intake.multiple:
            reviews = tuple(intake.reviews.values())
            published = intake.comparison.stored is not None
            self.flags = (
                intake.membership_current,
                bool(reviews) and all(review.state.workflow.background is not None for review in reviews),
                bool(reviews) and all(
                    review.state.workflow.draft is not None
                    and bool(review.state.workflow.draft.selected_regions) for review in reviews
                ),
                # Earlier results remain visible when membership or plans change.
                published, published and not self.results_stale, False,
            )
        else:
            self.flags = unified_progress_flags(self.state.workflow)
        # A mode switch publishes nothing: the other mode's flags never make
        # the viewed step one that was finished just now.
        mode_changed = self.multiple != self._rendered_multiple
        self._rendered_multiple = self.multiple
        position = self.keys.index(self.current)
        completed_now = (self.flags[position] and not previous[position]
                         and not mode_changed)
        if (completed_now and self.current in _AUTO_ADVANCE_FROM
                and position + 1 < len(self.keys)):
            following = self.keys[position + 1]
            if self.is_open(following):
                self.current = following
        stored = intake.comparison.stored if intake is not None else None
        if stored is not None and stored is not self._stored and self.multiple:
            # A run has just finished or a saved comparison was loaded.
            self.current = "potential"
        self._stored = stored
        # A reset or an upstream change can close the viewed step.
        while not self.is_open(self.current):
            self.current = self.keys[self.keys.index(self.current) - 1]
        self._apply()

    def _apply(self) -> None:
        open_ = self.is_open(self.current)
        for key, step in self.steps.items():
            step.visible = key == self.current and open_
        position = self.keys.index(self.current)
        done_count = sum(
            1 for index, key in enumerate(self.keys)
            if self.flags[index] and self.is_open(key)
        )
        intake = self.comparison_intake
        self.selector.param.update(
            steps=self._items(),
            progress_text=(
                tr("Saved result", "저장된 결과")
                if self.showing_saved and intake is not None and not intake.membership_current
                else tr(f"{done_count} of {len(self.keys)} steps done",
                        f"{len(self.keys)}단계 중 {done_count}단계 완료")
            ),
        )
        if self.selector.value != self.current:
            self.selector.value = self.current
        self.header.object = (
            '<div class="sers-step-head">'
            f'<p class="sers-step-overline">'
            f'{escape(tr(f"Step {position + 1} of {len(self.keys)}", f"{position + 1}단계 / {len(self.keys)}"))}'
            '</p>'
            f'<h1 class="sers-step-title">{escape(step_titles(self.multiple)[self.current])}</h1>'
            f'<p class="sers-step-purpose">{escape(step_purposes(self.multiple)[self.current])}</p>'
            '</div>'
        )
        if open_:
            self.locked_notice.object = ""
        else:
            self.locked_notice.object = (
                '<p class="sers-blocked-step" role="status">'
                + escape(tr("This step is not open yet. ", "이 단계는 아직 열리지 않았습니다. "))
                + escape(self._unlock_hint(self.current)) + "</p>"
            )
        labels = self.labels
        self.previous_button.disabled = position == 0
        self.previous_button.label = (
            f"← {labels[self.keys[position - 1]]}" if position
            else tr("← Previous step", "← 이전 단계")
        )
        following = self.keys[position + 1] if position + 1 < len(self.keys) else None
        self.next_button.disabled = following is None or not self.is_open(following)
        self.next_button.label = (
            tr(f"Next: {labels[following]} →", f"다음 단계: {labels[following]} →")
            if following else tr("This is the last step", "마지막 단계입니다")
        )
        if following is not None and not self.is_open(following):
            if self._prerequisite_label(following) == labels[self.current]:
                gate = tr(
                    f"Finish this step to open {labels[following]}.",
                    f"이 단계를 마치면 {labels[following]}이(가) 열립니다.",
                )
            else:
                gate = tr(
                    f"{labels[following]} is locked. ",
                    f"{labels[following]}은(는) 아직 잠겨 있습니다. ",
                ) + self._unlock_hint(following)
        elif following is None:
            gate = tr("This is the last step. After saving, the status bar shows where "
                      "the package was saved.",
                      "마지막 단계입니다. 저장하면 상태줄에 저장 위치가 표시됩니다.")
        else:
            gate = ""
        self.gate_note.object = (
            f'<p class="sers-gate-note">{escape(gate)}</p>' if gate else ""
        )

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            self.selector, sizing_mode="stretch_width", stylesheets=css,
        )

    def footer(self) -> pn.FlexBox:
        return pn.FlexBox(
            self.previous_button, self.gate_note, self.next_button,
            flex_wrap="wrap",
            align_items="center",
            justify_content="space-between",
            gap="12px",
            styles={
                "background": theme.COLORS["surface"],
                "border": f"1px solid {theme.COLORS['border']}",
                "border-radius": "8px",
                "padding": f"{theme.SPACE['space-3']} {theme.SPACE['space-4']}",
                "margin-top": theme.SPACE["space-4"],
                "box-sizing": "border-box",
            },
            sizing_mode="stretch_width",
            stylesheets=[theme.component_css()],
        )
