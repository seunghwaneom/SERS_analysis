"""Step 4: fitted-model comparison and per-region confirmation.

The core owns the fit policy; this section presents its published choices.
Each region is one card: its name, range and status, its model comparison and
the control that confirms a model, so the evidence and the decision sit
together. A confirmed region folds to one line until the analyst reopens it.
"""

from __future__ import annotations

from html import escape
from typing import Any

import panel as pn

from sers_core.ui_text import count_noun, tr

from .. import theme
from ..display import model_label, region_names
from ..state import SessionState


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

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]
        action_css = [*css, theme.ACTION_BUTTON_CSS]
        #: Confirmed regions the analyst reopened with "Change model".
        self._expanded: set[str] = set()

        self.covariance_conditioning_select = pn.widgets.Select(
            label=tr("Covariance judgement", "공분산 판정"),
            options={
                tr("Default (raw)", "기본 (raw)"): "raw",
                tr("Unit-free (column-scaled)", "단위 무관 (열 정규화)"): "column_scaled",
            },
            value="raw", disabled=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.width_parametrization_select = pn.widgets.Select(
            label=tr("Width variable", "폭 변수"),
            options={
                tr("Internal width sigma (default)", "내부 폭 σ (기본)"): "sigma",
                tr("True FWHM", "실제 FWHM"): "fwhm",
            },
            value="sigma", disabled=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.fit_options_note = pn.pane.HTML(
            '<p class="sers-muted-note">' + escape(tr(
                "Both alternatives are opt-in and recorded in the audit.",
                "두 대안 모두 선택 적용하며 감사 기록에 남습니다.",
            )) + "</p>", sizing_mode="stretch_width", stylesheets=css,
        )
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

        self.state.subscribe(self.render)
        self.render()

    # -- actions -------------------------------------------------------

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
        covariance = self.covariance_conditioning_select.value
        width = self.width_parametrization_select.value

        def assess() -> None:
            self.state.workflow.set_fit_options(
                covariance_conditioning=covariance, width_parametrization=width,
            )
            self.state.workflow.assess()

        self.state.execute(assess, tr("Model assessment", "모델 평가"))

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
        from sers_core.explorer_redesign import (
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
        self.assess_button.disabled = workflow.busy or not awaiting
        if self.assess_button.disabled:
            # While regions await assessment the analyst's pending choice stays;
            # otherwise the selects show the options the workflow applied.
            options = workflow.fit_options
            self.covariance_conditioning_select.value = options["covariance_conditioning"]
            self.width_parametrization_select.value = options["width_parametrization"]
        self.covariance_conditioning_select.disabled = self.assess_button.disabled
        self.width_parametrization_select.disabled = self.assess_button.disabled
        self.assess_button.color = "primary" if awaiting else "default"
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
        first_open = next(
            (card.region_id for card in decision_cards if card.decision is None), None,
        )
        cards, rows = [], []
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
        self._render_audit(draft)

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
            return tr(f"Confirmed · {model}", f"확정됨 · {model}"), "done"
        if card.status == "fit_failed" or not card.choices:
            return tr("No finite fit", "유한한 피팅 해 없음"), "blocked"
        if card.status == "review_required_no_finite_aicc":
            return tr("No recommendation · review", "권장 없음 · 직접 검토"), "current"
        return tr("Needs a confirmed model", "모델 확정 필요"), "current"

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
        objects: list[Any] = [header]
        if card.decision is not None and card.region_id not in self._expanded:
            chosen = card.decision.choice
            how = (
                tr("The recommended model was accepted.", "권장 모델을 수락했습니다.")
                if chosen == card.recommendation
                else tr("Chosen by the analyst instead of the recommendation.",
                        "권장 대신 분석자가 골랐습니다.")
                if card.recommendation is not None
                else tr("Chosen by the analyst.", "분석자가 골랐습니다.")
            )
            change = pn.widgets.Button(
                label=tr(f"Change model · {name}", f"모델 바꾸기 · {name}"),
                stylesheets=css,
            )
            change.on_click(lambda _event, region_id=card.region_id: self._on_change(region_id))
            row.visible = False
            objects += [
                pn.pane.HTML(f'<p class="sers-muted-note">{escape(how)}</p>',
                             sizing_mode="stretch_width", stylesheets=css),
                change, row,
            ]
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

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML(
                f'<h3 class="sers-heading">{escape(tr("Compare and confirm models", "모델 비교와 확정"))}</h3>',
                stylesheets=css),
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Recommendation: the lowest AICc with a clear margin and an agreeing "
                    "BIC. Reduced χ² only describes how well a model fits; it does not "
                    "choose the model. Confirming records the chosen model together with "
                    "the explicit analyst decision.",
                    "권장 기준: AICc가 가장 작고 차이가 충분하며 BIC가 같은 모델입니다. 축소 "
                    "χ²는 적합도를 설명할 뿐 모델 선택 기준이 아닙니다. 모델 확정 시 선택한 "
                    "모델과 명시적 사용자 선택 기록이 함께 저장됩니다.",
                )) + "</p>", stylesheets=css),
            self.covariance_conditioning_select,
            self.width_parametrization_select,
            self.fit_options_note,
            pn.FlexBox(
                self.assess_button, self.extra_search_button, self.accept_button,
                flex_wrap="wrap", gap=theme.SPACE["space-2"],
                align_items="center", stylesheets=css,
            ),
            self.assess_discard_notice,
            self.accept_discard_notice,
            self.evidence,
            self.extra_search_evidence,
            self.decisions,
            self.decision_discard_notice,
            self.audit_summary,
            self.audit_download,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
