"""Step 4: fitted-model comparison and per-region confirmation.

The core owns the fit policy; this section presents its published choices.
Each region is one card: its name, range and status, its recommended and
decided model, its model comparison and the control that decides a model, so
the evidence and the decision sit together. A decided region folds to those
two lines until the analyst reopens it with "Change decision".
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import panel as pn

from sers_core.ui_text import count_noun, tr

from .. import theme
from ..display import model_label, region_names
from ..state import SessionState, SubmitForm


_EXTRA_SEARCH_TABLE_CSS = """
.sers-extra-search-table {
  width: 100%;
  border-collapse: collapse;
}
.sers-extra-search-table th, .sers-extra-search-table td {
  padding: var(--sers-space-2);
  text-align: left;
  vertical-align: top;
  white-space: nowrap;
}
"""


def _range(bounds: tuple[float, float]) -> str:
    return f"{bounds[0]:g}–{bounds[1]:g} cm⁻¹"


class ModelSection:
    """Assessment evidence and per-region fitted-model confirmation."""

    def __init__(self, state: SessionState, *, cohort: str | None = None) -> None:
        self.state = state
        #: The comparison cohort under review; ``None`` in single mode, where
        #: the summary names the workflow's own cohort.
        self.cohort = cohort
        css = [theme.component_css()]
        action_css = [*css, theme.ACTION_BUTTON_CSS]
        #: Confirmed regions the analyst reopened with "Change model".
        self._expanded: set[str] = set()
        #: Whether Step 4 options are temporarily unfolded for re-assessment.
        self._editing_fit_options: bool = False
        self.peak_name_forms: dict[str, SubmitForm] = {}
        self._peak_name_keys: dict[str, tuple] = {}
        self._peak_name_layouts: dict[str, pn.Column] = {}
        self.peak_names = pn.Column(sizing_mode="stretch_width", stylesheets=css)

        self.covariance_conditioning_select = pn.widgets.Select(
            label=tr("Covariance judgement", "공분산 판정"),
            options={
                tr("Unit-free (column-scaled · default)", "단위 무관 (열 정규화 · 기본)"): "column_scaled",
                tr("Unscaled (raw)", "비정규화 (raw)"): "raw",
            },
            value="column_scaled", disabled=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.width_parametrization_select = pn.widgets.Select(
            label=tr("Width variable", "폭 변수"),
            options={
                tr("Internal width sigma (default)", "내부 폭 σ (기본)"): "sigma",
                tr("True FWHM", "실제 FWHM"): "fwhm",
            },
            value="sigma", disabled=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.voltage_solver_select = pn.widgets.Select(
            label=tr("Global voltage solver", "전위 전역 해법"),
            options={
                tr("Dense QR/SVD (exact · default)", "직접 해법 dense_exact (기본)"): "dense_exact",
                tr("Iterative LSMR (legacy)", "반복 해법 LSMR (레거시)"): "lsmr",
            },
            value="dense_exact", disabled=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.noise_model_select = pn.widgets.Select(
            label=tr("Noise estimator", "잡음 추정 모형"),
            options={
                tr("ROI 1st-diff MAD (default)", "ROI 1차차분 MAD (기본)"): "roi_first_diff_mad",
                tr("Flank AR(1) profile", "측면 AR(1) 프로파일"): "flank_ar1_profile",
            },
            value="roi_first_diff_mad", disabled=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.fit_options_note = pn.pane.HTML(
            '<p class="sers-muted-note">' + escape(tr(
                "All fit options are recorded in the assessment audit; column-scaled covariance and dense_exact voltage solving are active by default in Panel.",
                "모든 피팅 옵션은 평가 감사 기록에 남으며, Panel에서는 열 정규화 공분산과 dense_exact 전역 해법이 기본 적용됩니다.",
            )) + "</p>", sizing_mode="stretch_width", stylesheets=css,
        )
        #: The applied fit options, read-only, once an assessment has used them.
        self.fit_options_summary = pn.pane.HTML(
            visible=False, sizing_mode="stretch_width", stylesheets=css)
        self.edit_fit_options_button = pn.widgets.Button(
            label=tr("Change fit options", "피팅 옵션 변경"),
            disabled=True, visible=False, stylesheets=action_css,
        )
        self.edit_fit_options_button.on_click(self._on_edit_fit_options)
        self.reassess_options_button = pn.widgets.Button(
            label=tr("Reassess with these options", "이 옵션으로 다시 평가"),
            disabled=True, visible=False, color="primary", stylesheets=action_css,
        )
        self.reassess_options_button.on_click(self._on_reassess_options)
        self.assess_button = pn.widgets.Button(
            label=tr("Assess models", "모델 피팅 평가"), disabled=True,
            color="primary", stylesheets=action_css,
            description=tr("Select fitting regions first.", "피팅 영역을 먼저 지정해야 합니다."))
        self.assess_button.on_click(self._on_assess)
        self.extra_search_button = pn.widgets.Button(
            label=tr(
                "Search further (x2 starts, x2 budget each ~ 4x work)",
                "같은 조건으로 더 탐색 (시작점 ×2, 시작점당 예산 ×2 · 총 계산 약 4배)",
            ),
            disabled=True, visible=False, stylesheets=action_css,
        )
        self.extra_search_button.on_click(lambda _event: self.state.execute(
            lambda: self.state.workflow.extra_search(2), tr("Search further", "추가 탐색"),
        ))
        self.extra_search_evidence = pn.pane.HTML(
            visible=False, sizing_mode="stretch_width",
            stylesheets=[*css, _EXTRA_SEARCH_TABLE_CSS],
        )
        # Model edits retire the A result; SessionState asks before an unsaved one.
        self.assess_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.decision_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.accept_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))

        self.evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: One card per region, in region order.
        self.decisions = pn.Column(sizing_mode="stretch_width", stylesheets=css)
        #: The confirm control row of each card, parallel to ``decisions``.
        self.decision_rows: list[pn.Row] = []

        # Historical recovery audits remain downloadable, but no new run
        # offers the retired retry/widen actions.
        self.audit_summary = pn.pane.HTML(sizing_mode="stretch_width",
                                          stylesheets=css)
        self.audit_download = pn.widgets.FileDownload(
            label=tr("Save iterative refit history (JSON)", "반복 피팅 이력 JSON 저장"),
            filename="sers-iterative-refit-audit.json",
            callback=self._audit_bytes,
            disabled=True, stylesheets=css,
        )

        self.accept_button = pn.widgets.Button(
            label=tr("Accept all recommended models", "권장 모델 모두 수락"),
            disabled=True, stylesheets=action_css,
            description=tr("Needs at least one region with a recommended model.",
                           "권장 모델이 있는 영역이 있어야 합니다."))
        self.accept_button.on_click(self._on_accept)
        #: What the accept button covers, from the eligibility it uses itself.
        self.accept_scope = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: Top of the step: the cohort, its regions and the decisions made.
        self.overview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        #: Single mode only: whether the final analysis below can run.
        self.readiness = pn.pane.HTML(
            visible=cohort is None, sizing_mode="stretch_width", stylesheets=css)
        #: The "Change decision" button of each folded, decided region.
        self.change_buttons: dict[str, pn.widgets.Button] = {}

        self.state.subscribe(self.render)
        self.render()

    # -- actions -------------------------------------------------------

    def _selected_fit_options(self) -> dict[str, str]:
        return {
            "covariance_conditioning": str(self.covariance_conditioning_select.value),
            "width_parametrization": str(self.width_parametrization_select.value),
            "voltage_solver": str(self.voltage_solver_select.value),
            "noise_model": str(self.noise_model_select.value),
        }

    def _on_assess(self, _event: Any) -> None:
        draft = self.state.workflow.draft
        # Assessment only runs on freshly selected regions; otherwise it is
        # refused before anything is retired, so there is nothing to confirm.
        if (
            draft is not None
            and draft.lifecycle == "regions_selected"
            and not self.state.confirm_discard(("assess",), self.assess_discard_notice)
        ):
            return
        selected = self._selected_fit_options()

        def assess() -> None:
            self.state.workflow.set_fit_options(**selected)
            self.state.workflow.assess()

        self.state.execute(assess, tr("Model assessment", "모델 평가"))

    def _on_edit_fit_options(self, _event: Any) -> None:
        """Unfold Step 4 fit options before any decision is confirmed."""
        self._editing_fit_options = True
        self.render()

    def _on_reassess_options(self, _event: Any) -> None:
        draft = self.state.workflow.draft
        if (
            draft is not None
            and draft.lifecycle in {"assessed", "awaiting_decisions"}
            and not draft.partial_decisions
            and not self.state.confirm_discard(("assess",), self.assess_discard_notice)
        ):
            return
        selected = self._selected_fit_options()
        self._editing_fit_options = False
        self.state.execute(
            lambda: self.state.workflow.reassess_with_fit_options(**selected),
            tr("Model reassessment", "모델 재평가"),
        )

    def _on_accept(self, _event: Any) -> None:
        if not self.state.confirm_discard(("accept",), self.accept_discard_notice):
            return
        self.state.execute(
            self.state.workflow.accept_recommendations,
            tr("Accepting recommended models", "권장 모델 수락"), background=False)

    def _on_decide(self, region_id: str, choice: Any) -> None:
        if not self.state.confirm_discard(
            ("decide", region_id, repr(choice)), self.decision_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.decide(region_id, choice),
            tr("Model decision", "모델 선택"), background=False)
        if not self.state.notice:
            # A newly confirmed region folds away again.
            self._expanded.discard(region_id)
            self.render()

    def _on_change(self, region_id: str) -> None:
        """Reopen a confirmed region. Presentation only."""
        self._expanded.add(region_id)
        self.render()

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        from sers_core.config import can_accept_recommended_decisions
        from sers_core.staged_views import (
            assessment_warning_categories,
            build_staged_assessment_cards,
            build_staged_assessment_table_html,
            build_staged_decision_cards,
        )

        workflow = self.state.workflow
        draft = workflow.draft
        ready = draft is not None and bool(draft.selected_regions)
        # The core assesses only freshly selected regions and refuses otherwise,
        # so the button is offered exactly while regions await assessment.
        awaiting = ready and getattr(draft, "lifecycle", None) == "regions_selected"
        can_edit_assessed = (
            ready and draft is not None
            and getattr(draft, "lifecycle", None) in {"assessed", "awaiting_decisions"}
            and not getattr(draft, "partial_decisions", ())
        )
        if not can_edit_assessed:
            self._editing_fit_options = False
        editing_assessed = can_edit_assessed and self._editing_fit_options
        self.assess_button.disabled = workflow.busy or not awaiting
        if not awaiting and not editing_assessed:
            # While regions await assessment or options are opened for reassessment,
            # preserve the analyst's pending choices (even during a busy refresh);
            # otherwise display the options stored in the workflow.
            options = workflow.fit_options
            self.covariance_conditioning_select.value = options["covariance_conditioning"]
            self.width_parametrization_select.value = options["width_parametrization"]
            self.voltage_solver_select.value = options.get("voltage_solver", "dense_exact")
            self.noise_model_select.value = options.get("noise_model", "roi_first_diff_mad")
        controls_disabled = workflow.busy or (not awaiting and not editing_assessed)
        self.covariance_conditioning_select.disabled = controls_disabled
        self.width_parametrization_select.disabled = controls_disabled
        self.voltage_solver_select.disabled = controls_disabled
        self.noise_model_select.disabled = controls_disabled
        # In a cohort tab the batch "Assess models in all cohorts" is the primary.
        self.assess_button.color = "primary" if awaiting and self.cohort is None else "default"
        self.assess_button.description = (
            tr("Select fitting regions first.", "피팅 영역을 먼저 지정해야 합니다.")
            if not ready else
            tr("These regions are already assessed. Select regions again in step 3 "
               "to assess again.",
               "이 영역들은 이미 평가했습니다. 다시 평가하려면 3단계에서 영역을 다시 "
               "지정하세요.")
            if not awaiting else
            tr("Fits every candidate model in each region and compares them.",
               "영역마다 후보 모델을 모두 피팅해 비교합니다.")
        )

        assessments = build_staged_assessment_cards(draft) if draft else ()
        decision_cards = build_staged_decision_cards(draft) if draft else ()
        self.extra_search_button.visible = bool(assessments)
        self.extra_search_button.disabled = (
            workflow.busy or draft is None
            or draft.lifecycle not in {"assessed", "awaiting_decisions"}
            or bool(draft.partial_decisions)
        )
        self.extra_search_button.description = (
            tr("Search further before confirming any model decisions.",
               "모델 선택을 확정하기 전에 추가 탐색하세요.")
            if draft is not None and draft.partial_decisions else
            tr("Repeats the assessment under the same conditions with twice the starts "
               "and twice the fitting budget per start, about four times the total work.",
               "같은 조건에서 시작점 수와 시작점당 피팅 예산을 각각 두 배로 늘려 "
               "다시 평가합니다. 총 계산량은 약 네 배입니다.")
        )
        # Once assessed, the fit options fold into a read-only line until the
        # analyst explicitly opens them before confirming model decisions.
        has_assessments = bool(assessments)
        folded = (not awaiting) and has_assessments and (not editing_assessed)
        for widget in (
            self.covariance_conditioning_select,
            self.width_parametrization_select,
            self.voltage_solver_select,
            self.noise_model_select,
            self.fit_options_note,
        ):
            widget.visible = not folded
        self.fit_options_summary.visible = folded
        self.fit_options_summary.object = self._fit_options_html() if folded else ""
        self.edit_fit_options_button.visible = folded
        self.edit_fit_options_button.disabled = workflow.busy or not can_edit_assessed
        self.reassess_options_button.visible = editing_assessed and has_assessments
        self.reassess_options_button.disabled = workflow.busy or not editing_assessed
        self._render_extra_search(workflow.extra_search_comparison)
        self.evidence.object = (
            "" if assessments else
            '<p class="sers-muted-note">' + escape(tr(
                "Run the model assessment to see AICc, BIC and fit warnings for "
                "each region.",
                "모델 피팅 평가를 실행하면 영역마다 AICc·BIC와 피팅 경고가 표시됩니다.",
            )) + "</p>"
        )

        names = region_names(card.region_id for card in decision_cards)
        tables = {
            card.region_id: build_staged_assessment_table_html(
                (card,), region_names=names, compact=True,
            )
            for card in assessments
        }
        # The option labels count warnings by the same categories as the table.
        warning_kinds = {
            (card.region_id, assessment.choice): len(assessment_warning_categories(assessment))
            for card in assessments for assessment in card.assessments
        }
        regions = {region.region_id: region for region in draft.selected_regions} if draft else {}
        for region_id in tuple(self.peak_name_forms):
            if not any(card.region_id == region_id and card.decision is not None
                       for card in decision_cards):
                self.peak_name_forms.pop(region_id)
                self._peak_name_keys.pop(region_id)
                self._peak_name_layouts.pop(region_id)
        first_open = next(
            (card.region_id for card in decision_cards if card.decision is None), None,
        )
        cards, rows = [], []
        self.change_buttons = {}
        for card in decision_cards:
            row = self._decision_row(card, names[card.region_id], warning_kinds)
            rows.append(row)
            cards.append(self._region_card(
                card, names[card.region_id], regions.get(card.region_id),
                tables.get(card.region_id, ""), row,
                current=card.region_id == first_open,
            ))
        self.decision_rows = rows
        self.decisions.objects = cards
        name_controls = [
            self._peak_names_form(card, names[card.region_id])
            for card in decision_cards if card.decision is not None
        ]
        if self.peak_names.objects != name_controls:
            self.peak_names.objects = name_controls

        self.accept_button.disabled = (
            workflow.busy or draft is None
            or not can_accept_recommended_decisions(draft)
            or len(draft.partial_decisions) == len(draft.selected_regions)
        )
        self.accept_button.label = (
            tr("Accept recommended models for the remaining regions",
               "남은 영역의 권장 모델 수락")
            if draft is not None and draft.partial_decisions
            else tr("Accept all recommended models", "권장 모델 모두 수락")
        )
        self._render_accept_scope(draft, decision_cards, names, bool(assessments))
        self._render_overview(draft)
        self._render_readiness(draft)
        self._render_audit(draft)

    def _fit_options_html(self) -> str:
        """The applied covariance, width, solver, and noise options as one read-only block."""
        facts, values = [], []
        for select in (
            self.covariance_conditioning_select,
            self.width_parametrization_select,
            self.voltage_solver_select,
            self.noise_model_select,
        ):
            names = {value: name for name, value in select.options.items()}
            values.append(str(select.value))
            facts.append(
                f'<li class="sers-fact">{escape(select.label)}: <span class="sers-fact__value">'
                f'{escape(names.get(select.value, str(select.value)))}</span></li>'
            )
        return (
            f'<ul class="sers-facts" data-covariance="{escape(values[0])}" '
            f'data-width="{escape(values[1])}" data-voltage-solver="{escape(values[2])}" '
            f'data-noise-model="{escape(values[3])}">' + "".join(facts) + "</ul>"
            '<p class="sers-muted-note">' + escape(tr(
                "Fit options of this assessment. Before confirming any model decision, "
                "use Change fit options to edit them and reassess without re-selecting regions.",
                "이번 평가에 쓴 피팅 옵션입니다. 모델 결정을 확정하기 전에는 '피팅 옵션 변경'으로 "
                "영역 재선택 없이 옵션을 바꾸어 다시 평가할 수 있습니다.",
            )) + "</p>"
        )

    def _render_accept_scope(self, draft: Any, cards: Any, names: dict[str, str],
                             assessed: bool) -> None:
        """Before the click: how many undecided regions the accept button takes.

        Eligibility is ``can_accept_recommended_decisions``, the rule the
        button and the core apply. It takes every undecided region or none, so
        an undecided region without a recommendation holds back the button.
        """
        from sers_core.config import can_accept_recommended_decisions

        self.accept_scope.visible = assessed and draft is not None
        if not self.accept_scope.visible:
            self.accept_scope.object = ""
            return
        undecided = [card for card in cards if card.decision is None]
        if undecided and draft is not None and can_accept_recommended_decisions(draft):
            accept, excluded = len(undecided), []
        else:
            accept = 0
            excluded = [card for card in undecided if card.recommendation is None]
        listed = ", ".join(names.get(card.region_id) or card.region_id for card in excluded)
        if not undecided:
            text = tr("Accept scope: every region already has a decided model; nothing "
                      "is left to accept.",
                      "수락 범위: 모든 영역의 모델이 이미 결정되어 수락할 영역이 없습니다.")
        elif accept:
            text = tr(
                f"Accept scope: the recommended model of "
                f"{count_noun(accept, 'undecided region')}; no region is left out. Each "
                "accepted model is recorded as your decision.",
                f"수락 범위: 미결정 영역 {accept}개의 권장 모델 · 제외되는 영역 없음. 수락한 "
                "모델은 분석자 결정으로 기록됩니다.",
            )
        elif excluded:
            text = tr(
                f"Accept scope: none. {count_noun(len(excluded), 'undecided region')} "
                f"without a recommended model need your decision ({listed}); this button "
                "accepts only when every remaining region has a recommendation.",
                f"수락 범위: 없음. 권장 모델이 없는 미결정 영역 {len(excluded)}개({listed})는 "
                "직접 결정해야 하며, 남은 모든 영역에 권장 모델이 있을 때만 이 버튼으로 "
                "수락합니다.",
            )
        else:
            text = tr("Accept scope: none for the current draft.",
                      "수락 범위: 현재 초안에서는 없음.")
        self.accept_scope.object = (
            f'<p class="sers-muted-note" role="status" data-accept="{accept}" '
            f'data-excluded="{len(excluded)}" data-undecided="{len(undecided)}">'
            + escape(text) + "</p>"
        )

    def _render_overview(self, draft: Any) -> None:
        """``<cohort> · n regions · model decisions k/n done``, from published state."""
        cohort = self.cohort
        if cohort is None:
            native = getattr(self.state.workflow, "native_cohort_id", None)
            cohort = (Path(str(native)).name or str(native)) if native else tr(
                "No cohort chosen", "코호트 미선택")
        regions = () if draft is None else draft.selected_regions
        decided = set() if draft is None else {
            item.region_id for item in draft.partial_decisions}
        count = len(regions)
        done = sum(1 for region in regions if region.region_id in decided)
        if not regions:
            stage, text = "no_regions", tr("no fitting regions yet (step 3)",
                                           "아직 피팅 영역 없음 (3단계)")
        elif draft is not None and draft.lifecycle == "regions_selected":
            stage, text = "not_assessed", tr(
                f"{count_noun(count, 'region')} · models not assessed yet",
                f"영역 {count}개 · 모델 평가 전")
        else:
            stage = "decided" if done == count else "deciding"
            text = tr(f"{count_noun(count, 'region')} · model decisions {done}/{count} done",
                      f"영역 {count}개 · 모델 결정 {done}/{count} 완료")
        self.overview.object = (
            f'<p role="status" data-stage="{stage}" data-regions="{count}" '
            f'data-decided="{done}"><strong>' + escape(f"{cohort} · {text}")
            + "</strong></p>"
        )

    def _render_readiness(self, draft: Any) -> None:
        """Single mode: can the final analysis below run, or has it run?

        Model-decided, ready-to-run and fitted are three different states; the
        final run needs a decided model for every region, as its gate does.
        """
        if self.cohort is not None:
            return
        regions = () if draft is None else draft.selected_regions
        decided = set() if draft is None else {
            item.region_id for item in draft.partial_decisions}
        left = sum(1 for region in regions if region.region_id not in decided)
        result = self.state.workflow.result
        if self.state.busy:
            code, text = "busy", tr(
                "Analysis task in progress · wait for completion before reviewing "
                "final-analysis readiness.",
                "분석 작업 진행 중 · 작업 완료 후 최종 분석 준비 상태를 확인하세요.")
        elif not regions:
            code, text = "no_regions", tr(
                "Final analysis: needs fitting regions from step 3.",
                "최종 분석: 3단계의 피팅 영역이 필요합니다.")
        elif draft is not None and draft.lifecycle == "regions_selected":
            code, text = "not_assessed", tr(
                "Final analysis: assess the models first.",
                "최종 분석: 먼저 모델을 평가하세요.")
        elif left:
            code, text = "needs_decision", tr(
                f"Final analysis: not ready · {count_noun(left, 'region')} still need a "
                "model decision.",
                f"최종 분석: 준비 전 · 영역 {left}개에 모델 결정이 필요합니다.")
        elif result is not None and result.plan is not None and result.draft is None:
            code, text = "fitted", tr(
                "Final analysis: fitted · review its result below.",
                "최종 분석: 피팅 완료 · 아래에서 결과를 검토하세요.")
        else:
            code, text = "ready", tr(
                "Final analysis: ready to run below · every region has a decided model. "
                "Nothing is fitted until you run it.",
                "최종 분석: 아래에서 실행 준비됨 · 모든 영역의 모델이 결정되었습니다. "
                "실행하기 전에는 피팅하지 않습니다.")
        self.readiness.object = (
            f'<p class="sers-gate-note" role="status" data-readiness="{code}">'
            + escape(text) + "</p>"
        )

    def _render_extra_search(self, comparison: dict[str, Any] | None) -> None:
        self.extra_search_evidence.visible = comparison is not None
        if comparison is None:
            self.extra_search_evidence.object = ""
            return

        def number(value: Any) -> str:
            text = "-" if value is None else (
                f"{value:g}" if isinstance(value, (int, float)) else str(value)
            )
            return escape(text)

        def starts(assessment: dict[str, Any] | None) -> str:
            observed = [
                number(item["observed"])
                for item in (assessment or {}).get("start_evidence", ())
                if item["observed"] is not None
            ]
            return ", ".join(observed) or "-"

        classifications = {
            "improved": tr("improved", "개선"),
            "unchanged": tr("unchanged", "동일"),
            "worse": tr("worse", "악화"),
            "not_comparable": tr("not comparable", "비교 불가"),
        }
        headings = (
            tr("Model", "모델"), tr("Prior -2logL", "이전 -2logL"),
            tr("New -2logL", "새 -2logL"), tr("Delta", "차이"),
            tr("Classification", "분류"),
            tr("Converged starts · prior", "수렴 시작점 · 이전"),
            tr("Converged starts · new", "수렴 시작점 · 새"),
        )
        sections = []
        names = region_names(region["region_id"] for region in comparison["regions"])
        attempts = comparison["fit_attempts"]
        for region in comparison["regions"]:
            rows = []
            for model in region["models"]:
                prior, new = model["prior"], model["new"]
                classification = model["classification"]
                rows.append(
                    f'<tr data-classification="{escape(classification)}">'
                    f'<td>{escape(model_label(model["family"], model["component_count"]))}</td>'
                    f'<td>{number((prior or {}).get("neg2_log_likelihood"))}</td>'
                    f'<td>{number((new or {}).get("neg2_log_likelihood"))}</td>'
                    f'<td>{number(model["delta_neg2_log_likelihood"])}</td>'
                    f'<td>{escape(classifications[classification])}</td>'
                    f'<td>{starts(prior)}</td><td>{starts(new)}</td></tr>'
                )
            recommendation = (
                tr("Recommendation changed.", "권장 모델이 바뀌었습니다.")
                if region["recommendation_changed"] else
                tr("Recommendation unchanged.", "권장 모델은 같습니다.")
            )
            sections.append(
                f'<h3 class="sers-heading">{escape(names[region["region_id"]])} · '
                f'{escape(region["region_id"])}</h3>'
                '<p class="sers-muted-note">' + escape(recommendation) + " "
                + escape(tr("Fit attempts", "시작점 수")) + ": "
                + number(attempts["prior"]) + " → " + number(attempts["new"])
                + '</p><div class="sers-evidence">'
                + '<table class="sers-extra-search-table"><thead><tr>'
                + "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
                + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            )
        self.extra_search_evidence.object = "".join(sections)

    def _audit_bytes(self) -> Any:
        import io

        from ..refit_audit import build_audit, to_json_bytes

        audit = build_audit(self.state.workflow.draft)
        return io.BytesIO(to_json_bytes(audit) if audit is not None else b"{}")

    def _render_audit(self, draft: Any) -> None:
        from ..refit_audit import build_audit, summarize, to_json_bytes

        audit = build_audit(draft)
        self.audit_summary.visible = audit is not None
        self.audit_download.visible = audit is not None
        if audit is None:
            self.audit_summary.object = ""
            self.audit_download.disabled = True
            return
        self.audit_download.disabled = bool(self.state.workflow.busy)
        self.audit_summary.object = (
            '<p class="sers-evidence">'
            + escape(tr("An iterative refit history exists.", "반복 피팅 이력이 있습니다."))
            + "</p><details><summary>"
            + escape(tr("Details · full iterative refit history", "상세 · 반복 피팅 전체 이력"))
            + "</summary>"
            f'<pre class="sers-evidence">{escape(summarize(audit))}\n'
            f'{escape(to_json_bytes(audit).decode("utf-8"))}</pre>'
            "</details>"
        )

    def _status(self, card: Any) -> tuple[str, str]:
        """The region's state in words and its tone: done, current or blocked."""
        if card.decision is not None:
            choice = card.decision.choice
            model = model_label(choice.family, choice.component_count)
            return tr(f"Model decided · {model}", f"모델 결정됨 · {model}"), "done"
        if card.status == "fit_failed" or not card.choices:
            return tr("No finite fit", "유한한 피팅 해 없음"), "blocked"
        if card.status == "review_required_no_finite_aicc":
            return tr("No recommendation · review", "권장 없음 · 직접 검토"), "current"
        return tr("Needs a model decision", "모델 결정 필요"), "current"

    @staticmethod
    def _decision_lines(card: Any) -> str:
        """The recommended model and the analyst's decision, as two labelled lines."""
        def key(choice: Any) -> str:
            return "none" if choice is None else f"{choice.family}:{choice.component_count}"

        recommendation = card.recommendation
        if recommendation is not None:
            recommended = model_label(recommendation.family, recommendation.component_count)
        elif card.status == "fit_failed" or not card.choices:
            recommended = tr("none · no finite fit", "없음 · 유한한 피팅 해 없음")
        else:
            recommended = tr("none · review the fitted models", "없음 · 피팅된 모델 직접 검토")
        choice = None if card.decision is None else card.decision.choice
        if choice is None:
            follows, decided = "none", tr("not decided yet", "아직 결정하지 않음")
        else:
            follows = "true" if choice == recommendation else "false"
            decided = model_label(choice.family, choice.component_count) + " · " + (
                tr("recommendation accepted", "권장 모델 채택") if choice == recommendation
                else tr("chosen instead of the recommendation", "권장 대신 선택")
                if recommendation is not None
                else tr("chosen by the analyst", "분석자가 선택")
            )
        lines = (
            ("recommended", tr("Recommended model", "권장 모델"), recommended),
            ("decided", tr("Analyst decision", "분석자 결정"), decided),
        )
        return (
            f'<ul class="sers-facts sers-facts--stack" data-recommended="{escape(key(recommendation))}" '
            f'data-decided="{escape(key(choice))}" data-follows="{follows}">' + "".join(
                f'<li class="sers-fact" data-line="{line}">{escape(label)}: '
                f'<span class="sers-fact__value">{escape(value)}</span></li>'
                for line, label, value in lines
            ) + "</ul>"
        )

    def _region_card(self, card: Any, name: str, region: Any, table: str,
                     row: pn.Row, *, current: bool) -> pn.Column:
        css = [theme.component_css()]
        word, tone = self._status(card)
        extent = ""
        if region is not None:
            members = len(region.candidate_ids)
            extent = _range(region.bounds_cm1) + " · " + (
                tr(count_noun(members, "candidate"), f"후보 {members}개") if members
                else tr("manual range", "직접 범위")
            )
        header = pn.pane.HTML(
            '<div class="sers-model-card__head">'
            f'<span class="sers-model-card__name">{escape(name)}</span>'
            f'<span class="sers-model-card__extent">{escape(extent)}</span>'
            f'<span class="sers-model-card__status" data-tone="{tone}">{escape(word)}</span>'
            "</div>",
            sizing_mode="stretch_width", stylesheets=css,
        )
        objects: list[Any] = [header, pn.pane.HTML(
            self._decision_lines(card), sizing_mode="stretch_width", stylesheets=css,
        )]
        if card.decision is not None and card.region_id not in self._expanded:
            # Decided: the two lines above stand in for the model inputs until
            # the analyst reopens them; the recorded decision is not touched.
            change = pn.widgets.Button(
                label=tr(f"Change decision · {name}", f"결정 변경 · {name}"),
                description=tr(
                    "Reopens this region's model choice; the recorded decision stays "
                    "until you confirm another model.",
                    "이 영역의 모델 선택을 다시 엽니다. 다른 모델을 확정하기 전까지 기록된 "
                    "결정은 그대로입니다.",
                ),
                stylesheets=css,
            )
            change.on_click(lambda _event, region_id=card.region_id: self._on_change(region_id))
            self.change_buttons[card.region_id] = change
            row.visible = False
            objects += [change, row]
        else:
            objects += [pn.pane.HTML(table, sizing_mode="stretch_width", stylesheets=css), row]
        style = {
            "background": theme.COLORS["white" if current else "surface"],
            "border": (f"2px solid {theme.COLORS['signal']}" if current
                       else f"1px solid {theme.COLORS['border']}"),
            "border-radius": "8px",
            "padding": theme.SPACE["space-3"],
            "margin-bottom": theme.SPACE["space-3"],
            "box-sizing": "border-box",
        }
        column = pn.Column(*objects, styles=style, sizing_mode="stretch_width",
                           stylesheets=css)
        column.region_id = card.region_id  # type: ignore[attr-defined]
        return column

    def apply_pending_peak_names(self) -> None:
        """The explicit comparison-run action also submits its name annotations."""
        for region_id, form in tuple(self.peak_name_forms.items()):
            decision = next(item for item in self.state.workflow.draft.partial_decisions
                            if item.region_id == region_id)
            entered = tuple(str(widget.value).strip() for widget in form.widgets.values())
            if entered == (decision.peak_names or ("",)*decision.choice.component_count):
                continue
            form.submit()
            if self.state.notice or self.state.workflow.error:
                raise ValueError(self.state.notice or self.state.workflow.error)

    def _peak_names_form(self, card: Any, name: str) -> pn.Column:
        """Keep pending names through refreshes until explicitly submitted."""
        workflow = self.state.workflow
        css = [theme.component_css()]
        key = (id(workflow.draft.candidates), card.decision.choice,
               card.decision.peak_names)
        previous = self._peak_name_keys.get(card.region_id)
        if previous is None or previous[:2] != key[:2]:
            saved = card.decision.peak_names
            widgets = {
                str(index): pn.widgets.TextInput(
                    label=tr(f"{name} · peak {index + 1} name",
                             f"{name} · 피크 {index + 1} 이름"),
                    value=saved[index] if saved else "",
                    placeholder=tr("Optional, e.g. CN stretch", "선택 입력 · 예: CN stretch"),
                    sizing_mode="stretch_width", stylesheets=css,
                )
                for index in range(card.decision.choice.component_count)
            }
            # A run click must also include text typed without pressing Enter.
            # Keep it pending in the form until Apply or the comparison run.
            for widget in widgets.values():
                widget.param.watch(
                    lambda event: setattr(event.obj, "value", event.new), "value_input",
                )

            def apply_names(values: dict[str, str]) -> None:
                self.state.execute(
                    lambda: workflow.set_peak_names(card.region_id, tuple(values.values())),
                    tr("Peak names", "피크 이름"), background=False,
                )

            self.peak_name_forms[card.region_id] = SubmitForm(
                widgets, submit_label=tr("Apply peak names", "피크 이름 적용"),
                on_submit=apply_names, stylesheets=css,
            )
            self.peak_name_forms[card.region_id].submit_button.color = "default"
            self._peak_name_layouts.pop(card.region_id, None)
        form = self.peak_name_forms[card.region_id]
        if previous != key:
            form.adopt({
                str(index): card.decision.peak_names[index]
                if card.decision.peak_names else ""
                for index in range(card.decision.choice.component_count)
            })
        self._peak_name_keys[card.region_id] = key
        disabled = workflow.busy or workflow.result is not None
        for widget in (*form.widgets.values(), form.submit_button):
            widget.disabled = disabled
        if card.region_id in self._peak_name_layouts:
            return self._peak_name_layouts[card.region_id]
        layout = pn.Column(
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Optional names for this model's component slots. Apply before final "
                    "fitting; blanks keep the default labels. Changing the model clears "
                    "the names. Running a comparison also applies entered names. "
                    "Names do not establish chemical identity.",
                    "최종 피팅 전에 모델의 각 성분 이름을 입력하고 적용하세요. 빈칸은 "
                    "기본 표시를 사용하며 모델을 바꾸면 이름이 초기화됩니다. "
                    "비교 피팅을 실행할 때도 입력한 이름을 함께 적용합니다. "
                    "이름은 화학적 동정을 뜻하지 않습니다.",
                )) + "</p>", stylesheets=css, sizing_mode="stretch_width",
            ),
            *form.widgets.values(), form.submit_button,
            sizing_mode="stretch_width", stylesheets=css,
        )
        self._peak_name_layouts[card.region_id] = layout
        return layout

    def _decision_row(self, card: Any, name: str | None = None,
                      warning_kinds: dict[Any, int] | None = None) -> pn.Row:
        css = [theme.component_css()]
        action_css = [*css, theme.ACTION_BUTTON_CSS]
        workflow = self.state.workflow
        warning_kinds = warning_kinds or {}

        def option(choice: Any) -> str:
            # Short labels: the table above carries every warning in full.
            label = model_label(choice.family, choice.component_count)
            if choice == card.recommendation:
                label += " · " + tr("recommended", "권장")
            kinds = warning_kinds.get((card.region_id, choice), 0)
            if kinds:
                label += " · " + tr(count_noun(kinds, "warning type"), f"경고 {kinds}종")
            return label

        choices = {option(choice): choice for choice in card.choices}
        chosen = card.decision.choice if card.decision else card.recommendation
        default = next((c for c in choices.values() if c == chosen), None)

        select = pn.widgets.Select(
            label=tr(f"{name or card.region_id} · fitted model",
                     f"{name or card.region_id} · 피팅된 모델"),
            options=choices,
            value=default, sizing_mode="stretch_width", stylesheets=css,
        )

        confirm = pn.widgets.Button(
            label=tr(f"Confirm model · {name or card.region_id}",
                     f"모델 확정 · {name or card.region_id}"),
            color="primary",
            disabled=workflow.busy or not choices, stylesheets=action_css,
            description=tr("Confirms the model chosen among the fitted models.",
                           "피팅된 모델 중에서 고른 모델을 확정합니다."))

        def on_confirm(_event: Any, control=select, region_id=card.region_id) -> None:
            if control.value is None:
                return
            self._on_decide(region_id, control.value)

        confirm.on_click(on_confirm)
        theme.bind_disabled_descriptions(confirm)
        objects: list[Any] = [select, confirm]
        if card.status == "fit_failed":
            objects.append(pn.pane.HTML(
                '<p role="status">' + escape(tr(
                    "No finite fit was found. Select the region again.",
                    "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.",
                )) + "</p>",
                stylesheets=css,
            ))
        elif card.status == "review_required_no_finite_aicc":
            objects.append(pn.pane.HTML(
                '<p role="status">' + escape(tr(
                    "No finite AICc, so there is no automatic recommendation. Review "
                    "the fitted models directly.",
                    "유한한 AICc가 없어 자동 권장이 없습니다. 피팅된 모델을 직접 검토하세요.",
                )) + "</p>",
                stylesheets=css,
            ))
        return theme.responsive_row(*objects, sizing_mode="stretch_width", align="end",
                      stylesheets=css)

    def layout(self, *lead: Any) -> pn.Column:
        """Step 4's model review; ``lead`` goes right under the summary line.

        A comparison cohort tab puts its status and cancel there.
        """
        css = [theme.component_css()]
        return pn.Column(
            self.overview, *lead,
            pn.pane.HTML(
                f'<h3 class="sers-heading">{escape(tr("Compare and confirm models", "모델 비교와 확정"))}</h3>',
                stylesheets=css),
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Models: pseudo-Voigt, asymmetric pseudo-Voigt, Generalized Gaussian "
                    "(super-Gaussian), and Uniform distribution–Lorentzian convolution. All are compared "
                    "by Assess models on the same selected observations. The two new "
                    "families always use exact FWHM; the width option applies to PV/APV.",
                    "비교 모델: pseudo-Voigt, asymmetric pseudo-Voigt, Generalized Gaussian "
                    "(super-Gaussian), Uniform distribution–Lorentzian convolution. 모델 피팅 평가에서 "
                    "같은 선택 데이터로 함께 비교합니다. 새 두 모델의 폭은 항상 FWHM이며, "
                    "폭 매개변수 옵션은 PV·APV에 적용됩니다.",
                )) + "</p>", stylesheets=css),
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Recommendation: the lowest finite AICc among fitted models. A near "
                    "tie in AICc or a different BIC winner is shown as a warning and does "
                    "not remove the recommendation. Reduced χ² describes fit quality; it does not "
                    "choose the model. Confirming records the chosen model together with "
                    "the explicit analyst decision.",
                    "권장 기준: 피팅된 모델 중 유한한 AICc가 가장 작은 모델입니다. AICc가 "
                    "비슷하거나 BIC가 다른 모델을 지지하면 경고를 표시하며, 권장은 유지됩니다. "
                    "축소 χ²는 적합도를 설명할 뿐 모델 선택 기준이 아닙니다. 모델 확정 시 선택한 "
                    "모델과 명시적 사용자 선택 기록이 함께 저장됩니다.",
                )) + "</p>", stylesheets=css),
            self.covariance_conditioning_select,
            self.width_parametrization_select,
            self.voltage_solver_select,
            self.noise_model_select,
            self.fit_options_note,
            self.reassess_options_button,
            self.fit_options_summary,
            self.edit_fit_options_button,
            pn.FlexBox(
                self.assess_button, self.extra_search_button, self.accept_button,
                flex_wrap="wrap", gap=theme.SPACE["space-2"],
                align_items="center", stylesheets=css,
            ),
            self.accept_scope,
            self.assess_discard_notice,
            self.accept_discard_notice,
            self.evidence,
            self.extra_search_evidence,
            self.decisions,
            self.peak_names,
            self.decision_discard_notice,
            self.readiness,
            self.audit_summary,
            self.audit_download,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
