"""Stage 3: model eligibility, the per-region decision, and recovery actions.

Every gate here mirrors the surface this replaces: a model may only be
confirmed from the eligible list, a same-range retry is offered only where the
core says it is available, and widening is a separate offer again.
"""

from __future__ import annotations

from typing import Any

import panel as pn

from .. import theme
from ..state import SessionState


class ModelSection:
    """Assessment evidence, per-region confirmation, retry and widening."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]

        self.assess_button = pn.widgets.Button(
            label="3 · 모델 적격성 평가", disabled=True, stylesheets=css,
            description="피팅 영역을 먼저 지정해야 합니다.")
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

        # The recovery history as a file the analyst can keep. The desktop app
        # holds the same audit but offers no download for it, so this is what
        # makes retiring the notebook surface lossless.
        self.audit_summary = pn.pane.HTML(sizing_mode="stretch_width",
                                          stylesheets=css)
        self.audit_download = pn.widgets.FileDownload(
            label="반복 피팅 이력 JSON 저장",
            filename="sers-iterative-refit-audit.json",
            callback=self._audit_bytes,
            disabled=True, stylesheets=css,
        )

        self.accept_button = pn.widgets.Button(
            label="권장 모델 모두 수락", disabled=True, stylesheets=css,
            description="권장 모델이 있는 영역이 있어야 합니다.")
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
        self.state.execute(self.state.workflow.assess, "모델 평가")

    def _on_accept(self, _event: Any) -> None:
        if not self.state.confirm_discard(("accept",), self.accept_discard_notice):
            return
        self.state.execute(
            self.state.workflow.accept_recommendations,
            "권장 모델 수락", background=False)

    def _on_decide(self, region_id: str, choice: Any) -> None:
        if not self.state.confirm_discard(
            ("decide", region_id, repr(choice)), self.decision_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.decide(region_id, choice),
            "모델 선택", background=False)

    def _on_refit(self, region_id: str) -> None:
        if not self.state.confirm_discard(
            ("refit", region_id), self.decision_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.refit_region(region_id), "반복 피팅")

    def _on_widen(self, region_id: str) -> None:
        if not self.state.confirm_discard(
            ("widen", region_id), self.decision_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.widen_region(region_id), "범위 확장 · 재평가")

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        from sers_core.config import (
            can_accept_recommended_decisions,
            can_iterative_refit_region,
            can_widen_no_eligible_region,
        )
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
            '<p class="sers-muted-note">모델 적격성 평가를 실행하면 '
            'AICc·BIC와 거부 사유가 표로 표시됩니다.</p>'
        )

        self.decisions.objects = [
            self._decision_row(
                card, draft,
                can_iterative_refit_region(draft, card.region_id),
                can_widen_no_eligible_region(draft, card.region_id),
            )
            for card in decision_cards
        ]

        self.accept_button.disabled = (
            workflow.busy or draft is None
            or not can_accept_recommended_decisions(draft)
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
        if audit is None:
            self.audit_summary.object = ""
            self.audit_download.disabled = True
            return
        self.audit_download.disabled = bool(self.state.workflow.busy)
        self.audit_summary.object = (
            f'<pre class="sers-evidence">{summarize(audit)}</pre>'
            "<details><summary>반복 피팅 전체 이력</summary>"
            f'<pre class="sers-evidence">{to_json_bytes(audit).decode("utf-8")}</pre>'
            "</details>"
        )

    def _decision_row(self, card: Any, draft: Any, can_refit: bool,
                      can_widen: bool) -> pn.Row:
        css = [theme.component_css()]
        workflow = self.state.workflow
        choices = {
            f"{choice.family} · {choice.component_count}개 성분": choice
            for choice in card.eligible_choices
        }
        chosen = card.decision.choice if card.decision else card.recommendation
        default = next((c for c in choices.values() if c == chosen), None)

        select = pn.widgets.Select(
            label=f"{card.region_id} · 적격 모델", options=choices,
            value=default, sizing_mode="stretch_width", stylesheets=css,
        )

        confirm = pn.widgets.Button(
            label=f"모델 확정 · {card.region_id}",
            disabled=workflow.busy or not choices, stylesheets=css,
            description="적격 모델 목록에서 고른 모델만 확정할 수 있습니다.")

        def on_confirm(_event: Any, control=select, region_id=card.region_id) -> None:
            if control.value is None:
                return
            self._on_decide(region_id, control.value)

        confirm.on_click(on_confirm)

        refit = pn.widgets.Button(
            label=f"반복 피팅 · {card.region_id}",
            disabled=workflow.busy or not can_refit, stylesheets=css,
            description="같은 범위에서 한 번만 재시도할 수 있는 영역에서만 활성화됩니다.")
        refit.on_click(lambda _e, region_id=card.region_id: self._on_refit(region_id))

        widen = pn.widgets.Button(
            label=f"범위 확장 후 재평가 · {card.region_id}",
            disabled=workflow.busy or not can_widen, stylesheets=css,
            description="적격 모델이 없는 영역에서만 활성화됩니다.")
        widen.on_click(lambda _e, region_id=card.region_id: self._on_widen(region_id))
        theme.bind_disabled_descriptions(confirm, refit, widen)

        return pn.Row(select, confirm, refit, widen,
                      sizing_mode="stretch_width", stylesheets=css)

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML('<h2 class="sers-heading">3 · 모델 비교와 선택</h2>',
                         stylesheets=css),
            self.assess_button,
            self.assess_discard_notice,
            self.evidence,
            pn.pane.HTML(
                '<p class="sers-muted-note">모델 확정 시 선택한 모델과 명시적 '
                '사용자 선택 기록이 저장됩니다.</p>', stylesheets=css),
            self.decisions,
            self.decision_discard_notice,
            self.audit_summary,
            self.audit_download,
            self.accept_button,
            self.accept_discard_notice,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
