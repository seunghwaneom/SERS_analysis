"""Independent cohort sections and their validated resolved-plan cache."""
from __future__ import annotations

from html import escape
from typing import Any, Callable

import panel as pn

from sers_core.types import AnalysisPlanDraft, ResolvedAnalysisPlan
from sers_core.ui_text import tr

from .. import theme
from ..display import format_status_text
from ..state import SessionState
from .candidates import CandidateSection
from .intake_items import (
    IntakeItem, _error_html, area_heading, range_mode, range_mode_field, search_bound_labels,
    short_label,
)
from .models import ModelSection
from .source import SourceSection
from .summary import SummarySection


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
        if {record.filepath for record in workflow.records} != set(self.item.entry.member_paths):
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
                from .comparison_intake import resolve_analysis_plan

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
