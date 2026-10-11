"""Step 4: fitted-model comparison and per-region confirmation.

The core owns the fit policy; this section presents its published choices.
"""

from __future__ import annotations

from html import escape
from typing import Any

import panel as pn

from sers_core.ui_text import tr

from .. import theme
from ..display import model_label, region_names
from ..state import SessionState


class ModelSection:
    """Assessment evidence and per-region fitted-model confirmation."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]

        self.assess_button = pn.widgets.Button(
            label=tr("Assess models", "모델 피팅 평가"), disabled=True, stylesheets=css,
            description=tr("Select fitting regions first.", "피팅 영역을 먼저 지정해야 합니다."))
        self.assess_button.on_click(self._on_assess)
        # Model edits retire the A result; SessionState asks before an unsaved one.
        self.assess_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.decision_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.accept_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))

        self.evidence = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.decisions = pn.Column(sizing_mode="stretch_width", stylesheets=css)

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
            disabled=True, stylesheets=css,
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
        self.state.execute(self.state.workflow.assess, tr("Model assessment", "모델 평가"))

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

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        from sers_core.config import can_accept_recommended_decisions
        from sers_core.explorer_redesign import (
            build_staged_assessment_cards,
            build_staged_assessment_table_html,
            build_staged_decision_cards,
        )

        workflow = self.state.workflow
        draft = workflow.draft
        ready = draft is not None and bool(draft.selected_regions)
        self.assess_button.disabled = workflow.busy or not ready

        assessments = build_staged_assessment_cards(draft) if draft else ()
        decision_cards = build_staged_decision_cards(draft) if draft else ()
        self.evidence.object = (
            build_staged_assessment_table_html(assessments, decision_cards)
            if assessments else
            '<p class="sers-muted-note">' + escape(tr(
                "Run the model assessment to see AICc, BIC and fit warnings in a table.",
                "모델 피팅 평가를 실행하면 AICc·BIC와 피팅 경고가 표로 표시됩니다.",
            )) + "</p>"
        )

        names = region_names(card.region_id for card in decision_cards)
        self.decisions.objects = [
            self._decision_row(card, names[card.region_id]) for card in decision_cards
        ]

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

    def _decision_row(self, card: Any, name: str | None = None) -> pn.Row:
        from sers_core.workspace_ux import format_rejection_ko

        css = [theme.component_css()]
        workflow = self.state.workflow
        choices = {
            model_label(choice.family, choice.component_count)
            + (" · " + tr("warnings", "경고") + ": " + ", ".join(
                item.detail_ko
                for code in warnings for item in (format_rejection_ko(code),)
            ) if warnings else ""): choice
            for choice, warnings in zip(card.choices, card.warning_codes)
        }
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
            disabled=workflow.busy or not choices, stylesheets=css,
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
        return pn.Row(*objects, sizing_mode="stretch_width", stylesheets=css)

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML(
                f'<h3 class="sers-heading">{escape(tr("Model comparison and choice", "모델 비교와 선택"))}</h3>',
                stylesheets=css),
            self.assess_button,
            self.assess_discard_notice,
            self.evidence,
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Confirming a model records the chosen model together with the "
                    "explicit analyst decision.",
                    "모델 확정 시 선택한 모델과 명시적 사용자 선택 기록이 저장됩니다.",
                )) + "</p>", stylesheets=css),
            self.decisions,
            self.decision_discard_notice,
            self.audit_summary,
            self.audit_download,
            self.accept_button,
            self.accept_discard_notice,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
